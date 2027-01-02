"""Question -> retrieve -> generate -> validate -> execute -> explain.

One question can end in five ways:

* ``answered``      a validated query ran and returned a result
* ``unanswerable``  the model said the data cannot answer the question
* ``blocked``       the model wrote something unsafe (not a plain SELECT); nothing was run
* ``failed``        every attempt produced SQL that did not validate or execute
* ``error``         the model call itself failed

Honest mistakes (a syntax error, an invented table, a database error, a
timeout) are sent back to the model to fix, up to ``max_retries`` times.
Unsafe SQL is never retried: it ends the request.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import schema as sample_schema
from .config import Settings
from .datasets import get_dataset
from .embeddings import build_embedder
from .executor import QueryFailed, QueryResult, QueryTimeout, ReadOnlyExecutor
from .generation import FailedAttempt, GenerationError, Generator, Turn
from .guard import SQLGuard
from .retrieval import RetrievedContext, SchemaRetriever, load_examples
from .schema import TableInfo, one_line_overview

ANSWERED = "answered"
UNANSWERABLE = "unanswerable"
BLOCKED = "blocked"
FAILED = "failed"
ERROR = "error"


@dataclass
class Attempt:
    number: int
    sql: str
    status: str  # ok | guard_rejected | guard_blocked | execution_error | timeout | declined
    error: str = ""
    guard_code: str = ""
    full_schema: bool = False
    generate_ms: float = 0.0
    query_ms: float = 0.0


@dataclass
class Answer:
    question: str
    outcome: str
    sql: str = ""  # the SQL that was executed (normalised and row-limited)
    standalone_question: str = ""  # a follow-up as the model rewrote it, when it differs from the question
    columns: list[str] = field(default_factory=list)
    rows: list[tuple[Any, ...]] = field(default_factory=list)
    truncated: bool = False
    explanation: str = ""
    message: str = ""  # why there is no result, for every outcome except "answered"
    attempts: list[Attempt] = field(default_factory=list)
    retrieved_tables: list[str] = field(default_factory=list)
    example_questions: list[str] = field(default_factory=list)
    timings_ms: dict[str, float] = field(default_factory=dict)
    answer_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])  # links a rating to its trace line

    @property
    def sql_attempts(self) -> list[Attempt]:
        return [a for a in self.attempts if a.sql.strip()]

    @property
    def retries(self) -> int:
        """How many times SQL had to be rewritten after a failed attempt."""
        return max(0, len(self.sql_attempts) - 1)

    def to_record(self, max_rows: int = 20) -> dict[str, Any]:
        return {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "answer_id": self.answer_id,
            "question": self.question,
            "standalone_question": self.standalone_question,
            "outcome": self.outcome,
            "sql": self.sql,
            "message": self.message,
            "explanation": self.explanation,
            "columns": self.columns,
            "rows": [list(row) for row in self.rows[:max_rows]],
            "row_count": len(self.rows),
            "truncated": self.truncated,
            "retries": self.retries,
            "attempts": [asdict(a) for a in self.attempts],
            "retrieved_tables": self.retrieved_tables,
            "timings_ms": {k: round(v, 1) for k, v in self.timings_ms.items()},
        }


class TraceLog:
    """Appends one JSON line per question, for debugging and for measuring the app in use."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, answer: Answer) -> None:
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(answer.to_record(), default=str) + "\n")


class Pipeline:
    def __init__(
        self,
        retriever: SchemaRetriever,
        generator: Generator | None,
        guard: SQLGuard,
        executor: ReadOnlyExecutor,
        max_retries: int = 3,
        trace: TraceLog | None = None,
    ) -> None:
        self.retriever = retriever
        self.generator = generator
        self.guard = guard
        self.executor = executor
        self.max_retries = max_retries
        self.trace = trace
        self.overview = one_line_overview(retriever.tables)

    def ask(self, question: str, explain: bool = True, history: list[Answer] | None = None) -> Answer:
        """Answer ``question``. With ``history`` (earlier answers in the conversation), a follow-up such as
        "and in 2024?" is first rewritten into a question that stands on its own."""
        started = time.perf_counter()
        question = question.strip()
        standalone, rewrite_ms = self._standalone(question, history or [])
        answer = self._ask(standalone, explain)
        answer.question = question
        if standalone != question:
            answer.standalone_question = standalone
        answer.timings_ms["rewrite"] = rewrite_ms
        answer.timings_ms["total"] = (time.perf_counter() - started) * 1000.0
        if self.trace is not None:
            self.trace.write(answer)
        return answer

    def _standalone(self, question: str, history: list[Answer]) -> tuple[str, float]:
        # Only answered turns carry SQL that says what the earlier question meant.
        turns = [Turn(a.standalone_question or a.question, a.sql) for a in history if a.outcome == ANSWERED and a.sql]
        rewrite = getattr(self.generator, "rewrite_follow_up", None)
        if not question or not turns or rewrite is None:
            return question, 0.0
        t0 = time.perf_counter()
        try:
            standalone = rewrite(question, turns).strip() or question
        except GenerationError:
            standalone = question  # answer the question as asked rather than fail
        return standalone, (time.perf_counter() - t0) * 1000.0

    def _ask(self, question: str, explain: bool) -> Answer:
        answer = Answer(question=question, outcome=FAILED)
        timings = answer.timings_ms
        timings.update({"retrieve": 0.0, "generate": 0.0, "query": 0.0, "explain": 0.0})
        if not question:
            answer.outcome, answer.message = ERROR, "The question is empty."
            return answer
        if self.generator is None:
            answer.outcome, answer.message = ERROR, "No language model is configured."
            return answer

        t0 = time.perf_counter()
        context = self.retriever.retrieve(question)
        timings["retrieve"] = (time.perf_counter() - t0) * 1000.0
        answer.retrieved_tables = context.table_names
        answer.example_questions = [e.question for e in context.examples]
        covers_everything = len(context.tables) == len(self.retriever.tables)

        failures: list[FailedAttempt] = []
        for number in range(1, self.max_retries + 2):
            # The first attempt sees only the retrieved tables. Any later attempt sees the whole schema,
            # in case the first one failed because retrieval missed a table.
            use_full = number > 1 and not covers_everything
            current: RetrievedContext = self.retriever.full_context(question) if use_full else context
            attempt = Attempt(number=number, sql="", status="ok", full_schema=use_full or covers_everything)
            answer.attempts.append(attempt)

            t0 = time.perf_counter()
            try:
                draft = self.generator.draft_sql(question, current, self.overview, failures)
            except GenerationError as exc:
                attempt.status, attempt.error = "generation_error", str(exc)
                answer.outcome, answer.message = ERROR, str(exc)
                return answer
            finally:
                attempt.generate_ms = (time.perf_counter() - t0) * 1000.0
                timings["generate"] += attempt.generate_ms

            if not draft.answerable:
                attempt.status, attempt.error = "declined", draft.reason
                if not attempt.full_schema and number <= self.max_retries:
                    # Declined after seeing only part of the schema: confirm against all of it once.
                    failures.append(
                        FailedAttempt(
                            sql="",
                            error=(
                                f"Declined with only part of the schema visible ({draft.reason}). The complete "
                                "schema is now shown. Answer if it makes the question answerable; otherwise "
                                "decline again."
                            ),
                        )
                    )
                    continue
                answer.outcome = UNANSWERABLE
                answer.message = draft.reason or "The available data cannot answer this question."
                return answer

            attempt.sql = draft.sql
            check = self.guard.check(draft.sql)
            attempt.guard_code = check.code
            if not check.ok:
                attempt.error = check.message
                if check.is_unsafe:
                    attempt.status = "guard_blocked"
                    answer.outcome = BLOCKED
                    answer.message = f"The generated SQL was blocked and not run. {check.message}"
                    return answer
                attempt.status = "guard_rejected"
                failures.append(FailedAttempt(draft.sql, check.message))
                continue

            try:
                result = self.executor.run(check.sql)
            except QueryTimeout as exc:
                attempt.status, attempt.error = "timeout", str(exc)
                failures.append(FailedAttempt(draft.sql, f"{exc} Write a cheaper query."))
                continue
            except QueryFailed as exc:
                attempt.status, attempt.error = "execution_error", str(exc)
                failures.append(FailedAttempt(draft.sql, f"Database error: {exc}"))
                continue

            attempt.query_ms = result.elapsed_ms
            timings["query"] += result.elapsed_ms
            answer.outcome = ANSWERED
            answer.sql = check.sql
            answer.columns, answer.rows, answer.truncated = result.columns, result.rows, result.truncated
            if explain:
                answer.explanation = self._explain(question, check.sql, result, timings)
            return answer

        answer.outcome = FAILED
        last_error = failures[-1].error if failures else "unknown error"
        answer.message = f"No working query after {len(answer.attempts)} attempts. Last problem: {last_error}"
        return answer

    def _explain(self, question: str, sql: str, result: QueryResult, timings: dict[str, float]) -> str:
        t0 = time.perf_counter()
        try:
            return self.generator.explain(question, sql, result)
        except GenerationError as exc:
            return f"(The result is shown below, but the explanation could not be generated: {exc})"
        finally:
            timings["explain"] = (time.perf_counter() - t0) * 1000.0


@dataclass
class Components:
    tables: dict[str, TableInfo]
    retriever: SchemaRetriever
    guard: SQLGuard
    executor: ReadOnlyExecutor
    data_range: tuple[str, str]
    title: str = "Sample store data"
    dialect_notes: str | None = None


def build_components(settings: Settings) -> Components:
    """Everything except the language model, for the chosen sample database (or CHATDB_DATABASE_URL)."""
    if settings.database_url:
        executor = ReadOnlyExecutor.for_url(settings.database_url, settings.max_rows, settings.timeout_seconds)
    else:
        dataset = get_dataset(settings.dataset)
        if not dataset.db_path.exists():
            dataset.build(dataset.db_path)
        executor = ReadOnlyExecutor.for_sqlite(dataset.db_path, settings.max_rows, settings.timeout_seconds)
    return components_for(executor, settings)


def components_for(executor: ReadOnlyExecutor, settings: Settings) -> Components:
    dataset = get_dataset(settings.dataset)
    tables = sample_schema.describe(dataset.metadata)
    dialect = executor.sqlglot_dialect
    retriever = SchemaRetriever(
        tables,
        load_examples(dataset.examples_path, dialect=dialect),
        embedder=build_embedder(settings.embedder, settings.embedding_model),
        top_k_tables=settings.top_k_tables,
        top_k_examples=settings.top_k_examples,
    )
    guard = SQLGuard(list(tables), dialect=dialect, max_rows=settings.max_rows, schema=tables)
    return Components(tables, retriever, guard, executor, dataset.data_range, dataset.title, dataset.dialect_notes)


def build_pipeline(settings: Settings, generator: Generator | None, components: Components | None = None) -> Pipeline:
    parts = components or build_components(settings)
    trace = TraceLog(settings.trace_path) if settings.trace_path else None
    return Pipeline(parts.retriever, generator, parts.guard, parts.executor, settings.max_retries, trace)
