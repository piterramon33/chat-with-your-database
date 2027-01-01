"""SQL generation and result explanation with a language model.

The pipeline depends only on the small ``Generator`` protocol below, so tests
run offline with a scripted stand-in and the model provider can be swapped
without touching the rest of the code. Two clients are included, and both send
the same prompts: ``ClaudeGenerator`` for the Claude API, and
``OpenAICompatibleGenerator`` for Gemini, OpenAI and any other service with an
OpenAI-style chat completions endpoint.

Each call is a single, self-contained request: when a query fails, the earlier
attempts and their errors are written into the next prompt rather than replayed
as conversation history.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from pydantic import BaseModel, ValidationError

from .config import API_KEY_VARIABLES
from .executor import QueryResult
from .retrieval import RetrievedContext

FALLBACK_BETA = "server-side-fallback-2026-07-01"
MAX_RESULT_ROWS_IN_PROMPT = 30

DIALECT_NOTES = {
    "sqlite": (
        "The database is SQLite. Dates are stored as 'YYYY-MM-DD' text: use strftime('%Y', col), "
        "strftime('%Y-%m', col) and julianday(col) for date parts and differences, and compare dates as "
        "strings ('2025-01-01'). Booleans are stored as 0 and 1. Integer division truncates, so multiply "
        "by 1.0 or 100.0 before dividing when you need a ratio or percentage."
    ),
    "postgres": (
        "The database is PostgreSQL. Use EXTRACT, DATE_TRUNC and TO_CHAR for date parts, and cast to "
        "numeric before dividing when you need a ratio or percentage. Boolean columns are true or false, "
        "not 1 and 0: compare them with TRUE or FALSE, and cast them to integer to count or sum them."
    ),
}

SQL_SYSTEM_PROMPT = """\
You turn business questions into one read-only SQL query for an analytics assistant. A person who may \
not know SQL asked the question; your query is validated, run against the database, and its result is \
shown to them, so the query must return exactly what they asked for.

{dialect_notes}

How to answer:
- Use only the tables and columns in the schema you are given. Their descriptions define the business \
terms (for example what counts as revenue); follow those definitions.
- Write a single SELECT statement. Common table expressions and window functions are fine.
- Apply every filter the question implies (for example "completed orders only") in WHERE, so rows \
that fail it are removed before anything is counted or summed. Use LEFT JOIN only when rows without \
a match must still appear in the result, and then never filter the joined table in its ON clause \
while aggregating its columns: rows that fail an ON condition are kept with NULLs, not removed.
- Return the columns the question asks for, with clear aliases, and nothing extra. For a question \
about named things (customers, products, categories), return their names, not only their ids.
- Sort the result when the question implies a ranking or a time series. Add LIMIT only when the \
question asks for a specific number of rows; a row cap is applied automatically.
- The data covers {data_start} to {data_end}. There is no "today": if a question depends on the \
current date, treat {data_end} as the latest date.

When not to write SQL:
- If the schema does not contain the information needed (the data is simply not recorded), or the \
question asks for a forecast, an opinion or a reason that data cannot show, set "answerable" to false, \
leave "sql" empty and say in "reason" what is missing. A wrong but plausible-looking number is worse \
than saying the data is not there, so do not substitute a loosely related column.
- This assistant can only read. If the request is to add, change or delete data or the schema, set \
"answerable" to false and say so in "reason".

In "reason", write one short sentence: for an answerable question, what the query computes; otherwise, \
why it cannot be answered.
"""

EXPLAIN_SYSTEM_PROMPT = """\
You explain the result of a database query to the person who asked the question. They may not know \
SQL. Answer their question directly in plain English in one to three sentences, citing the key figures \
from the result. Base every statement on the rows you are shown: do not add causes, trends or advice \
that the rows do not show. If the result is empty, say that no matching records were found. If you are \
told the result was cut off at a row limit, say that only the first rows are shown. Format money with a \
currency symbol and thousands separators. Do not describe the SQL.
"""

REWRITE_SYSTEM_PROMPT = """\
You turn the latest question in a conversation about a database into a question that stands on its own. \
You are given the earlier questions, each with the SQL that answered it, and the latest question. If the \
latest question depends on the earlier ones (for example "and in 2024?", "what about Spain?", "only the \
top 3", "break that down by month"), rewrite it as one complete question that keeps every filter, \
grouping and time period it carries over, and changes only what the latest question changes. If it \
already stands on its own, return it unchanged. Write it in the language of the latest question. Return \
only the question, with no explanation and no quotation marks.
"""

MAX_FOLLOW_UP_TURNS = 3


@dataclass
class Turn:
    """An earlier question in the conversation and the SQL that answered it."""

    question: str
    sql: str


SQL_OUTPUT_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "sql": {"type": "string"},
        "reason": {"type": "string"},
    },
    "required": ["answerable", "sql", "reason"],
    "additionalProperties": False,
}


class SQLDraft(BaseModel):
    answerable: bool
    sql: str = ""
    reason: str = ""


@dataclass(frozen=True)
class FailedAttempt:
    sql: str
    error: str


class GenerationError(Exception):
    """The model call failed or returned something unusable."""


class Generator(Protocol):
    def draft_sql(
        self, question: str, context: RetrievedContext, overview: str, failures: list[FailedAttempt]
    ) -> SQLDraft: ...

    def explain(self, question: str, sql: str, result: QueryResult) -> str: ...

    # Optional: ``rewrite_follow_up(question, history) -> str``. The pipeline uses it when present.


def build_sql_prompt(question: str, context: RetrievedContext, overview: str, failures: list[FailedAttempt]) -> str:
    """The user message for SQL generation: schema, examples, earlier failures, then the question."""
    parts = []
    schema_text = "\n\n".join(table.prompt_text() for table in context.tables)
    if context.is_full_schema:
        parts.append(f"<schema>\nThis is the complete schema.\n\n{schema_text}\n</schema>")
    else:
        parts.append(
            "<schema>\nThese are the tables judged most relevant to the question, in full detail.\n\n"
            f"{schema_text}\n</schema>"
        )
        parts.append(
            "<all_tables>\nEvery table in the database, in one line each. If the question needs a table "
            "whose columns are not detailed above, set answerable to false and name that table in "
            f"reason; you will then be shown the complete schema.\n{overview}\n</all_tables>"
        )
    rules = [f"- {table.name}: {rule}" for table in context.tables for rule in table.rules]
    if rules:
        # Rules written only in a table description were sometimes ignored when the question did not
        # mention that table, so they get their own block.
        parts.append(
            "<rules>\nBusiness rules for these tables. Apply every rule that concerns data your query "
            "reads, even when the question does not mention it.\n" + "\n".join(rules) + "\n</rules>"
        )
    if context.examples:
        examples = "\n\n".join(f"Question: {e.question}\nSQL: {e.sql}" for e in context.examples)
        parts.append(
            "<examples>\nSimilar questions with correct SQL for this database. Use them for conventions "
            f"and join paths; the question below may need something different.\n\n{examples}\n</examples>"
        )
    if failures:
        lines = []
        for number, failure in enumerate(failures, start=1):
            shown = failure.sql.strip() or "(no SQL was written)"
            lines.append(f"Attempt {number}:\n{shown}\nResult: {failure.error}")
        parts.append(
            "<previous_attempts>\nEarlier attempts at this question did not work. Fix the problem rather "
            "than repeating the same query.\n\n" + "\n\n".join(lines) + "\n</previous_attempts>"
        )
    parts.append(f"<question>\n{question.strip()}\n</question>")
    return "\n\n".join(parts)


def build_explain_prompt(question: str, sql: str, result: QueryResult) -> str:
    shown = result.rows[:MAX_RESULT_ROWS_IN_PROMPT]
    table = json.dumps({"columns": result.columns, "rows": [list(row) for row in shown]}, default=str)
    notes = [f"The query returned {result.row_count} row(s)."]
    if result.truncated:
        notes.append("The result was cut off at the row limit, so more rows exist than were returned.")
    if len(shown) < result.row_count:
        notes.append(f"Only the first {len(shown)} rows are shown below.")
    return (
        f"<question>\n{question.strip()}\n</question>\n\n<sql>\n{sql}\n</sql>\n\n"
        f"<result>\n{' '.join(notes)}\n{table}\n</result>"
    )


def build_rewrite_prompt(question: str, history: list[Turn]) -> str:
    turns = "\n".join(
        f"<turn>\n<question>{turn.question.strip()}</question>\n<sql>{turn.sql}</sql>\n</turn>"
        for turn in history[-MAX_FOLLOW_UP_TURNS:]
    )
    return f"<earlier>\n{turns}\n</earlier>\n\n<latest_question>\n{question.strip()}\n</latest_question>"


def credentials_available(provider: str = "claude") -> bool:
    """True when the client for ``provider`` is likely to find credentials."""
    if provider in API_KEY_VARIABLES:
        return bool(os.environ.get(API_KEY_VARIABLES[provider]))
    # The Anthropic SDK also accepts a token variable or a saved login profile.
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return True
    return (Path.home() / ".config" / "anthropic").is_dir()


class _PromptedGenerator:
    """The prompts and output parsing shared by every provider. Subclasses implement ``_complete``."""

    def __init__(
        self, model: str, effort: str, dialect: str, data_range: tuple[str, str], dialect_notes: str | None = None
    ) -> None:
        self.model = model
        self.effort = effort
        self.system_prompt = SQL_SYSTEM_PROMPT.format(
            dialect_notes=dialect_notes or DIALECT_NOTES.get(dialect, f"The database dialect is {dialect}."),
            data_start=data_range[0],
            data_end=data_range[1],
        )
        self.usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0}

    def draft_sql(
        self, question: str, context: RetrievedContext, overview: str, failures: list[FailedAttempt]
    ) -> SQLDraft:
        text = self._complete(
            system=self.system_prompt,
            user=build_sql_prompt(question, context, overview, failures),
            effort=self.effort,
            schema=SQL_OUTPUT_SCHEMA,
        )
        try:
            return SQLDraft.model_validate_json(text)
        except ValidationError as exc:
            raise GenerationError(f"The model returned output that does not match the expected format: {exc}") from exc

    def explain(self, question: str, sql: str, result: QueryResult) -> str:
        return self._complete(
            system=EXPLAIN_SYSTEM_PROMPT,
            user=build_explain_prompt(question, sql, result),
            effort="low" if self.effort else "",
        ).strip()

    def rewrite_follow_up(self, question: str, history: list[Turn]) -> str:
        """The latest question rewritten to stand on its own, or the question itself if nothing came back."""
        text = self._complete(
            system=REWRITE_SYSTEM_PROMPT,
            user=build_rewrite_prompt(question, history),
            effort="low" if self.effort else "",
        ).strip().strip('"').strip()
        return text if 0 < len(text) <= 1000 else question

    def _complete(self, system: str, user: str, effort: str, schema: dict | None = None) -> str:
        """Send one request and return the reply's text, which follows ``schema`` when one is given."""
        raise NotImplementedError

    def _count(self, input_tokens: int | None, output_tokens: int | None) -> None:
        self.usage["requests"] += 1
        self.usage["input_tokens"] += input_tokens or 0
        self.usage["output_tokens"] += output_tokens or 0


class ClaudeGenerator(_PromptedGenerator):
    """Writes SQL and explains results with the Claude API."""

    def __init__(
        self,
        model: str = "claude-opus-5-5",
        effort: str = "medium",
        fallbacks: bool = True,
        dialect: str = "sqlite",
        data_range: tuple[str, str] = ("", ""),
        client=None,
        dialect_notes: str | None = None,
    ) -> None:
        import anthropic  # imported here so the rest of the package works without the SDK configured

        super().__init__(model, effort, dialect, data_range, dialect_notes)
        self._anthropic = anthropic
        self.client = client or anthropic.Anthropic()
        self.fallbacks = fallbacks

    def _complete(self, system: str, user: str, effort: str, schema: dict | None = None) -> str:
        anthropic = self._anthropic
        output_config: dict = {"effort": effort} if effort else {}
        if schema is not None:
            output_config["format"] = {"type": "json_schema", "schema": schema}
        request = {
            "model": self.model,
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": output_config,
        }
        try:
            if self.fallbacks:
                # If the model declines a request, the API re-runs it on a fallback model in the same call.
                response = self.client.beta.messages.create(betas=[FALLBACK_BETA], fallbacks="default", **request)
            else:
                response = self.client.messages.create(**request)
        except anthropic.AuthenticationError as exc:
            raise GenerationError("The Claude API rejected the credentials. Check ANTHROPIC_API_KEY.") from exc
        except anthropic.RateLimitError as exc:
            raise GenerationError("The Claude API rate limit was reached. Try again in a moment.") from exc
        except anthropic.APIStatusError as exc:
            raise GenerationError(f"The Claude API returned an error ({exc.status_code}): {exc.message}") from exc
        except anthropic.APIConnectionError as exc:
            raise GenerationError("Could not reach the Claude API. Check the network connection.") from exc
        except TypeError as exc:
            # Raised by the SDK when no credentials can be resolved at request time.
            raise GenerationError(f"The Claude client is not configured: {exc}") from exc

        self._count(getattr(response.usage, "input_tokens", 0), getattr(response.usage, "output_tokens", 0))

        if response.stop_reason == "refusal":
            raise GenerationError("The model declined to respond to this request.")
        if response.stop_reason == "max_tokens":
            raise GenerationError("The model's response was cut off before it finished.")
        text = next((block.text for block in response.content if block.type == "text"), "")
        if not text.strip():
            raise GenerationError("The model returned an empty response.")
        return text


class OpenAICompatibleGenerator(_PromptedGenerator):
    """Writes SQL and explains results through an OpenAI-style chat completions endpoint (Gemini, OpenAI, ...)."""

    def __init__(
        self,
        model: str,
        api_key: str = "",
        base_url: str = "",
        effort: str = "",
        dialect: str = "sqlite",
        data_range: tuple[str, str] = ("", ""),
        client=None,
        dialect_notes: str | None = None,
    ) -> None:
        import openai

        # Claude's two highest effort levels do not exist on most of these models.
        super().__init__(model, {"xhigh": "high", "max": "high"}.get(effort, effort), dialect, data_range, dialect_notes)
        self._openai = openai
        # Free tiers allow few requests per minute, so wait and retry more than the SDK's default of 2 times.
        self.client = client or openai.OpenAI(api_key=api_key, base_url=base_url or None, max_retries=6, timeout=120.0)

    def _complete(self, system: str, user: str, effort: str, schema: dict | None = None) -> str:
        openai = self._openai
        request: dict = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        }
        if effort:
            request["reasoning_effort"] = effort
        if schema is not None:
            request["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "sql_draft", "strict": True, "schema": schema},
            }
        try:
            response = self.client.chat.completions.create(**request)
        except (openai.AuthenticationError, openai.PermissionDeniedError) as exc:
            raise GenerationError("The model API rejected the key. Check the API key in .env.") from exc
        except openai.RateLimitError as exc:
            raise GenerationError("The model API's rate limit or quota was reached. Try again later.") from exc
        except openai.APIStatusError as exc:
            raise GenerationError(f"The model API returned an error ({exc.status_code}): {exc.message}") from exc
        except openai.APIConnectionError as exc:
            raise GenerationError("Could not reach the model API. Check the network connection.") from exc

        usage = response.usage
        self._count(getattr(usage, "prompt_tokens", 0), getattr(usage, "completion_tokens", 0))

        if not response.choices:
            raise GenerationError("The model returned an empty response.")
        choice = response.choices[0]
        if choice.finish_reason == "content_filter" or getattr(choice.message, "refusal", None):
            raise GenerationError("The model declined to respond to this request.")
        if choice.finish_reason == "length":
            raise GenerationError("The model's response was cut off before it finished.")
        text = choice.message.content or ""
        if not text.strip():
            raise GenerationError("The model returned an empty response.")
        return text


def build_generator(
    settings, dialect: str, data_range: tuple[str, str], dialect_notes: str | None = None
) -> Generator:
    if settings.provider in API_KEY_VARIABLES:
        return OpenAICompatibleGenerator(
            model=settings.model,
            api_key=os.environ.get(API_KEY_VARIABLES[settings.provider], ""),
            base_url=settings.base_url,
            effort=settings.effort,
            dialect=dialect,
            data_range=data_range,
            dialect_notes=dialect_notes,
        )
    return ClaudeGenerator(
        model=settings.model,
        effort=settings.effort,
        fallbacks=settings.fallbacks,
        dialect=dialect,
        data_range=data_range,
        dialect_notes=dialect_notes,
    )
