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


@dataclass(frozen=True)
class Settings:
    # Database. Empty means the bundled SQLite sample at data/store.db.
    database_url: str = ""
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
    # Claude.
    model: str = "claude-opus-5-5"
    effort: str = "medium"  # low | medium | high | xhigh | max
    fallbacks: bool = True  # re-run a declined request on a fallback model
    # Optional JSONL trace of every question.
    trace_path: str = ""

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        env = os.environ
        return cls(
            database_url=env.get("CHATDB_DATABASE_URL", ""),
            max_rows=_int("CHATDB_MAX_ROWS", cls.max_rows),
            timeout_seconds=_float("CHATDB_TIMEOUT_SECONDS", cls.timeout_seconds),
            max_retries=_int("CHATDB_MAX_RETRIES", cls.max_retries),
            top_k_tables=_int("CHATDB_TOP_K_TABLES", cls.top_k_tables),
            top_k_examples=_int("CHATDB_TOP_K_EXAMPLES", cls.top_k_examples),
            embedder=env.get("CHATDB_EMBEDDER", cls.embedder),
            embedding_model=env.get("CHATDB_EMBEDDING_MODEL", cls.embedding_model),
            model=env.get("CHATDB_MODEL", cls.model),
            effort=env.get("CHATDB_EFFORT", cls.effort),
            fallbacks=env.get("CHATDB_FALLBACKS", "on").lower() not in ("off", "0", "false", "no"),
            trace_path=env.get("CHATDB_TRACE", ""),
        )
