"""The model client wrappers, exercised with fake clients (no network, no API key).

These tests pin down what is sent to the API and how each kind of response is
handled. They do not prove the live API accepts the request; only a real call does.
"""

from __future__ import annotations

import inspect
import json
from types import SimpleNamespace

import anthropic
import httpx2  # the HTTP library both SDKs use
import openai
import pytest

from chatdb import config, generation
from chatdb.config import GEMINI_BASE_URL, Settings
from chatdb.generation import (
    FALLBACK_BETA,
    SQL_OUTPUT_SCHEMA,
    ClaudeGenerator,
    GenerationError,
    OpenAICompatibleGenerator,
    SQLDraft,
    build_generator,
)


def text_block(text: str):
    return SimpleNamespace(type="text", text=text)


def thinking_block():
    return SimpleNamespace(type="thinking", thinking="")


def response(*blocks, stop_reason: str = "end_turn", input_tokens: int = 100, output_tokens: int = 20):
    return SimpleNamespace(
        content=list(blocks),
        stop_reason=stop_reason,
        usage=SimpleNamespace(input_tokens=input_tokens, output_tokens=output_tokens),
    )


class FakeMessages:
    def __init__(self, replies: list, calls: list, name: str) -> None:
        self.replies, self.calls, self.name = replies, calls, name

    def create(self, **kwargs):
        self.calls.append((self.name, kwargs))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


class FakeClient:
    def __init__(self, *replies) -> None:
        self.calls: list[tuple[str, dict]] = []
        queue = list(replies)
        self.messages = FakeMessages(queue, self.calls, "messages")
        self.beta = SimpleNamespace(messages=FakeMessages(queue, self.calls, "beta.messages"))


DRAFT = json.dumps({"answerable": True, "sql": "SELECT COUNT(*) FROM customers", "reason": "Counts customers."})


@pytest.fixture
def context(components):
    return components.retriever.retrieve("How many customers do we have?")


def make(client, fallbacks: bool = True) -> ClaudeGenerator:
    return ClaudeGenerator(
        model="claude-opus-5-5", effort="medium", fallbacks=fallbacks, dialect="sqlite",
        data_range=("2024-01-01", "2025-12-31"), client=client,
    )  # fmt: skip


def test_installed_sdk_accepts_the_parameters_we_send():
    client = anthropic.Anthropic(api_key="not-a-real-key")
    plain = inspect.signature(client.messages.create).parameters
    beta = inspect.signature(client.beta.messages.create).parameters
    assert {"model", "max_tokens", "system", "messages", "output_config"} <= set(plain)
    assert {"model", "max_tokens", "system", "messages", "output_config", "betas", "fallbacks"} <= set(beta)


def test_draft_sql_request_shape_with_fallbacks(context):
    client = FakeClient(response(text_block(DRAFT)))
    draft = make(client).draft_sql("How many customers do we have?", context, "- customers: People.", [])
    assert draft == SQLDraft(answerable=True, sql="SELECT COUNT(*) FROM customers", reason="Counts customers.")

    (endpoint, request), = client.calls
    assert endpoint == "beta.messages"
    assert request["betas"] == [FALLBACK_BETA] and request["fallbacks"] == "default"
    assert request["model"] == "claude-opus-5-5"
    assert request["output_config"] == {"effort": "medium", "format": {"type": "json_schema", "schema": SQL_OUTPUT_SCHEMA}}
    assert "SQLite" in request["system"] and "2024-01-01 to 2025-12-31" in request["system"]
    assert request["messages"][0]["role"] == "user" and "TABLE customers" in request["messages"][0]["content"]
    # Parameters current Claude models reject must not be sent.
    assert not {"temperature", "top_p", "top_k", "thinking", "tool_choice"} & set(request)


def test_fallbacks_can_be_switched_off(context):
    client = FakeClient(response(text_block(DRAFT)))
    make(client, fallbacks=False).draft_sql("How many customers?", context, "", [])
    (endpoint, request), = client.calls
    assert endpoint == "messages"
    assert "betas" not in request and "fallbacks" not in request


def test_text_is_found_after_a_thinking_block(context):
    client = FakeClient(response(thinking_block(), text_block(DRAFT)))
    assert make(client).draft_sql("How many customers?", context, "", []).answerable


def test_declined_question_is_parsed(context):
    declined = json.dumps({"answerable": False, "sql": "", "reason": "There is no carrier data."})
    draft = make(FakeClient(response(text_block(declined)))).draft_sql("Delivery time by carrier?", context, "", [])
    assert not draft.answerable and draft.sql == "" and "carrier" in draft.reason


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (response(stop_reason="refusal"), "declined"),
        (response(text_block('{"answerable": true, "sq'), stop_reason="max_tokens"), "cut off"),
        (response(text_block("Sure! Here is the SQL you asked for.")), "does not match"),
        (response(text_block('{"sql": "SELECT 1"}')), "does not match"),
        (response(thinking_block()), "empty response"),
        (TypeError("Could not resolve authentication method."), "not configured"),
    ],
)
def test_unusable_responses_become_generation_errors(context, reply, expected):
    with pytest.raises(GenerationError, match=expected):
        make(FakeClient(reply)).draft_sql("How many customers?", context, "", [])


def test_explain_uses_low_effort_and_plain_text(components):
    result = components.executor.run("SELECT COUNT(*) AS customers FROM customers")
    client = FakeClient(response(text_block("  You have 160 customers.  ")))
    explanation = make(client).explain("How many customers?", "SELECT COUNT(*) FROM customers", result)
    assert explanation == "You have 160 customers."
    (_, request), = client.calls
    assert request["output_config"] == {"effort": "low"}  # free text, so no JSON schema
    assert "160" in request["messages"][0]["content"]
    assert "plain English" in request["system"]


def test_token_usage_is_accumulated(context, components):
    result = components.executor.run("SELECT 1 AS one")
    client = FakeClient(response(text_block(DRAFT)), response(text_block("One.")))
    generator = make(client)
    generator.draft_sql("How many customers?", context, "", [])
    generator.explain("q", "SELECT 1", result)
    assert generator.usage == {"requests": 2, "input_tokens": 200, "output_tokens": 40}


def test_output_schema_matches_the_draft_model():
    assert set(SQL_OUTPUT_SCHEMA["properties"]) == set(SQLDraft.model_fields)
    assert SQL_OUTPUT_SCHEMA["additionalProperties"] is False
    assert set(SQL_OUTPUT_SCHEMA["required"]) == set(SQLDraft.model_fields)


def test_credentials_detection(monkeypatch, tmp_path):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
    monkeypatch.setattr(generation.Path, "home", lambda: tmp_path)
    assert not generation.credentials_available()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-real-key")
    assert generation.credentials_available()


# ----------------------------------------------------------------- Gemini and other OpenAI-style endpoints


def completion(text: str | None, finish_reason: str = "stop", refusal: str | None = None):
    message = SimpleNamespace(content=text, refusal=refusal)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=message, finish_reason=finish_reason)],
        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=20),
    )


class FakeOpenAI:
    def __init__(self, *replies) -> None:
        self.calls: list[tuple[str, dict]] = []
        self.chat = SimpleNamespace(completions=FakeMessages(list(replies), self.calls, "chat.completions"))


def make_gemini(client, effort: str = "medium") -> OpenAICompatibleGenerator:
    return OpenAICompatibleGenerator(
        model="gemini-3.5-flash-lite", effort=effort, data_range=("2024-01-01", "2025-12-31"), client=client
    )


REQUEST = httpx2.Request("POST", "https://example.invalid")


def status_error(cls, status: int):
    return cls("detail from the server", response=httpx2.Response(status, request=REQUEST), body=None)


def test_installed_openai_sdk_accepts_the_parameters_we_send():
    client = openai.OpenAI(api_key="not-a-real-key", base_url=GEMINI_BASE_URL)
    parameters = inspect.signature(client.chat.completions.create).parameters
    assert {"model", "messages", "response_format", "reasoning_effort"} <= set(parameters)


def test_gemini_draft_request_shape(context):
    client = FakeOpenAI(completion(DRAFT))
    generator = make_gemini(client)
    draft = generator.draft_sql("How many customers do we have?", context, "", [])
    assert draft.answerable and draft.sql == "SELECT COUNT(*) FROM customers"
    (_, request), = client.calls
    assert request["model"] == "gemini-3.5-flash-lite" and request["reasoning_effort"] == "medium"
    assert request["response_format"]["json_schema"]["schema"] == SQL_OUTPUT_SCHEMA
    system, user = request["messages"]
    # Same prompts as Claude, so scores from different providers are comparable.
    assert system == {"role": "system", "content": make(FakeClient()).system_prompt}
    assert user["role"] == "user" and "TABLE customers" in user["content"]
    assert generator.usage == {"requests": 1, "input_tokens": 100, "output_tokens": 20}


def test_gemini_explain_is_free_text_at_low_effort(components):
    result = components.executor.run("SELECT COUNT(*) AS customers FROM customers")
    client = FakeOpenAI(completion(" You have 160 customers. "))
    assert make_gemini(client).explain("How many customers?", "SELECT 1", result) == "You have 160 customers."
    (_, request), = client.calls
    assert request["reasoning_effort"] == "low" and "response_format" not in request


@pytest.mark.parametrize(("effort", "sent"), [("max", "high"), ("xhigh", "high"), ("low", "low"), ("", None)])
def test_effort_is_translated_or_left_out(context, effort, sent):
    client = FakeOpenAI(completion(DRAFT))
    make_gemini(client, effort).draft_sql("How many customers?", context, "", [])
    assert client.calls[0][1].get("reasoning_effort") == sent


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        (completion(None, finish_reason="content_filter"), "declined"),
        (completion(None, refusal="I can't help with that."), "declined"),
        (completion('{"answerable": true, "sq', finish_reason="length"), "cut off"),
        (completion("Here is your SQL"), "does not match"),
        (completion(None), "empty response"),
        (SimpleNamespace(choices=[], usage=None), "empty response"),
        (status_error(openai.AuthenticationError, 401), "rejected the key"),
        (status_error(openai.RateLimitError, 429), "rate limit or quota"),
        (status_error(openai.InternalServerError, 503), "503"),
        (openai.APIConnectionError(request=REQUEST), "Could not reach"),
    ],
)
def test_unusable_openai_responses_become_generation_errors(context, reply, expected):
    with pytest.raises(GenerationError, match=expected):
        make_gemini(FakeOpenAI(reply)).draft_sql("How many customers?", context, "", [])


@pytest.fixture
def clean_env(monkeypatch):
    """No keys or chatdb settings from the machine or a local .env file."""
    for name in list(config.os.environ):
        if name.startswith("CHATDB_") or name in ("GEMINI_API_KEY", "OPENAI_API_KEY"):
            monkeypatch.delenv(name)
    monkeypatch.setattr(config, "load_dotenv", lambda: None)
    return monkeypatch


def test_provider_defaults_to_claude_and_switches_with_a_gemini_key(clean_env):
    clean_env.setenv("OPENAI_API_KEY", "not-a-real-key")  # never picked automatically: it has no default model
    assert Settings.from_env() == Settings()
    clean_env.setenv("GEMINI_API_KEY", "not-a-real-key")
    settings = Settings.from_env()
    assert (settings.provider, settings.model, settings.base_url) == ("gemini", "gemini-3.5-flash-lite", GEMINI_BASE_URL)
    assert generation.credentials_available("gemini")
    assert isinstance(build_generator(settings, "sqlite", ("a", "b")), OpenAICompatibleGenerator)
    clean_env.setenv("CHATDB_PROVIDER", "claude")
    assert Settings.from_env().provider == "claude"


def test_openai_provider_needs_a_model_and_unknown_providers_are_rejected(clean_env):
    clean_env.setenv("CHATDB_PROVIDER", "openai")
    with pytest.raises(ValueError, match="CHATDB_MODEL"):
        Settings.from_env()
    clean_env.setenv("CHATDB_MODEL", "some-model")
    settings = Settings.from_env()
    assert (settings.model, settings.effort, settings.base_url) == ("some-model", "", "")
    assert not generation.credentials_available("openai")
    clean_env.setenv("CHATDB_PROVIDER", "nonsense")
    with pytest.raises(ValueError, match="nonsense"):
        Settings.from_env()
