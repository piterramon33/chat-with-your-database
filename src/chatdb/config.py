"""Runtime settings, read from the environment (and an optional ``.env`` file)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "store.db"


def load_dotenv(path: Path | None = None) -> None:
    """Load ``KEY=VALUE`` lines from ``.env`` without overriding variables that are already set."""
    path = path or PROJECT_ROOT / ".env"
    if not path.is_file():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key, value = key.strip(), value.strip().strip("'\"")
        if key and value and key not in os.environ:
            os.environ[key] = value


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Providers reached through an OpenAI-style endpoint, and the variable that holds each one's key.
API_KEY_VARIABLES = {"gemini": "GEMINI_API_KEY", "openai": "OPENAI_API_KEY"}
# "openai" also covers any compatible service, so it has no default model: CHATDB_MODEL must name one.
DEFAULT_MODELS = {"claude": "claude-opus-5-5", "gemini": "gemini-3.5-flash-lite", "openai": ""}
DEFAULT_EFFORTS = {"claude": "medium", "gemini": "medium", "openai": ""}
DEFAULT_BASE_URLS = {"claude": "", "gemini": GEMINI_BASE_URL, "openai": ""}


def resolve_provider(choice: str) -> str:
    """Turn ``auto`` into a provider: Gemini when its key is set, otherwise Claude.

    ``openai`` is never picked automatically, because it has no default model.
    """
    choice = (choice or "auto").strip().lower()
    if choice == "auto":
        return "gemini" if os.environ.get(API_KEY_VARIABLES["gemini"]) else "claude"
    if choice not in DEFAULT_MODELS:
        raise ValueError(f"Unknown CHATDB_PROVIDER {choice!r}. Use auto, claude, gemini or openai.")
    return choice


def _feedback_path(value: str) -> str:
    if value.strip().lower() in ("off", "0", "false", "no", "none"):
        return ""
    return value.strip() or str(PROJECT_ROOT / "feedback" / "feedback.jsonl")


@dataclass(frozen=True)
class Settings:
    # Database. Empty means the bundled SQLite sample named by dataset.
    database_url: str = ""
    dataset: str = "store"  # store | legacy
    # Safety limits applied to every query.
    max_rows: int = 200
    timeout_seconds: float = 5.0
    # How many times a failed query is sent back to the model for repair.
    max_retries: int = 3
    # Retrieval.
    top_k_tables: int = 3
    top_k_examples: int = 3
    embedder: str = "hashing"  # hashing | fastembed
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    # Language model.
    provider: str = "claude"  # claude | gemini | openai (any OpenAI-style endpoint)
    model: str = DEFAULT_MODELS["claude"]
    effort: str = "medium"  # low | medium | high | xhigh | max; empty sends no effort setting
    base_url: str = ""  # endpoint for gemini and openai
    fallbacks: bool = True  # Claude only: re-run a declined request on a fallback model
    # Optional JSONL trace of every question.
    trace_path: str = ""
    # Ratings given in the app (thumbs up or down); empty turns the buttons off.
    feedback_path: str = str(PROJECT_ROOT / "feedback" / "feedback.jsonl")

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        env = os.environ
        provider = resolve_provider(env.get("CHATDB_PROVIDER", ""))
        model = env.get("CHATDB_MODEL") or DEFAULT_MODELS[provider]
        if not model:
            raise ValueError("Set CHATDB_MODEL to the model to use with CHATDB_PROVIDER=openai.")
        return cls(
            database_url=env.get("CHATDB_DATABASE_URL", ""),
            dataset=env.get("CHATDB_DATASET", cls.dataset),
            max_rows=_int("CHATDB_MAX_ROWS", cls.max_rows),
            timeout_seconds=_float("CHATDB_TIMEOUT_SECONDS", cls.timeout_seconds),
            max_retries=_int("CHATDB_MAX_RETRIES", cls.max_retries),
            top_k_tables=_int("CHATDB_TOP_K_TABLES", cls.top_k_tables),
            top_k_examples=_int("CHATDB_TOP_K_EXAMPLES", cls.top_k_examples),
            embedder=env.get("CHATDB_EMBEDDER", cls.embedder),
            embedding_model=env.get("CHATDB_EMBEDDING_MODEL", cls.embedding_model),
            provider=provider,
            model=model,
            effort=env.get("CHATDB_EFFORT") or DEFAULT_EFFORTS[provider],
            base_url=env.get("CHATDB_BASE_URL") or DEFAULT_BASE_URLS[provider],
            fallbacks=env.get("CHATDB_FALLBACKS", "on").lower() not in ("off", "0", "false", "no"),
            trace_path=env.get("CHATDB_TRACE", ""),
            feedback_path=_feedback_path(env.get("CHATDB_FEEDBACK", "")),
        )
