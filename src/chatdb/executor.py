"""Read-only query execution with a row limit and a timeout.

This is the second safety layer, independent of the SQL guard. Even if a
write statement reached this module, the database connection itself would
refuse it:

* SQLite: the file is opened with ``mode=ro`` and ``PRAGMA query_only = ON``, and
  an authorizer callback denies every operation that is not a read (so PRAGMA,
  ATTACH and transaction statements are refused too).
* PostgreSQL: every query runs inside ``SET TRANSACTION READ ONLY``, and is sent
  so that the server accepts exactly one statement (see ``_fetch_postgres``). Use a
  database role that only has ``SELECT`` privileges as well (see the README).

Every query is also capped at ``max_rows`` rows and cancelled after
``timeout_seconds``.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import Engine, create_engine
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.pool import NullPool

# SQLite calls the progress handler every N virtual-machine instructions; this is how the timeout fires.
_PROGRESS_INTERVAL = 5_000


# The only operations a query may perform on the SQLite connection: run a SELECT, read a column,
# call a function, and recurse inside a CTE. Writes, DDL, PRAGMA, ATTACH/DETACH and transaction
# control are all different action codes and are denied.
_READ_ACTIONS = frozenset({sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE})
_DENIED_FUNCTIONS = frozenset({"load_extension", "readfile", "writefile", "edit", "fts3_tokenizer"})


# SQLAlchemy reads this setting once when it first connects. Reading it changes nothing; a PRAGMA
# that assigns a value (arg2 is not None) is never allowed.
_READABLE_PRAGMAS = frozenset({"read_uncommitted"})


def _authorize_reads_only(action: int, arg1, arg2, database, source) -> int:
    if action == sqlite3.SQLITE_PRAGMA and arg2 is None and str(arg1).lower() in _READABLE_PRAGMAS:
        return sqlite3.SQLITE_OK
    if action not in _READ_ACTIONS:
        return sqlite3.SQLITE_DENY
    if action == sqlite3.SQLITE_FUNCTION and str(arg2).lower() in _DENIED_FUNCTIONS:
        return sqlite3.SQLITE_DENY
    return sqlite3.SQLITE_OK


class QueryFailed(Exception):
    """The database rejected or failed the query. The message is safe to show to the model."""


class QueryTimeout(QueryFailed):
    """The query ran longer than the allowed time and was cancelled."""


@dataclass
class QueryResult:
    columns: list[str]
    rows: list[tuple[Any, ...]]
    truncated: bool  # True when the query had more rows than max_rows
    elapsed_ms: float

    @property
    def row_count(self) -> int:
        return len(self.rows)


class ReadOnlyExecutor:
    def __init__(self, engine: Engine, max_rows: int = 200, timeout_seconds: float = 5.0) -> None:
        self.engine = engine
        self.max_rows = max_rows
        self.timeout_seconds = timeout_seconds

    @property
    def backend(self) -> str:
        return self.engine.dialect.name  # "sqlite" or "postgresql"

    @property
    def sqlglot_dialect(self) -> str:
        return {"sqlite": "sqlite", "postgresql": "postgres"}.get(self.backend, self.backend)

    @classmethod
    def for_sqlite(cls, path: str | Path, max_rows: int = 200, timeout_seconds: float = 5.0) -> "ReadOnlyExecutor":
        """Open an existing SQLite file strictly read-only."""
        resolved = Path(path).resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"SQLite database not found: {resolved}")
        uri = f"{resolved.as_uri()}?mode=ro"

        def connect() -> sqlite3.Connection:
            connection = sqlite3.connect(uri, uri=True, check_same_thread=False)
            connection.execute("PRAGMA query_only = ON")
            # From here on SQLite itself rejects everything that is not a read. This matters for
            # statements the read-only flags do not stop, such as ATTACH, which would otherwise
            # create a new database file on disk.
            connection.set_authorizer(_authorize_reads_only)
            return connection

        # NullPool: one short-lived connection per query, so nothing is shared between Streamlit threads.
        return cls(create_engine("sqlite://", creator=connect, poolclass=NullPool), max_rows, timeout_seconds)

    @classmethod
    def for_url(cls, url: str, max_rows: int = 200, timeout_seconds: float = 5.0) -> "ReadOnlyExecutor":
        """Connect to a database by SQLAlchemy URL (PostgreSQL, or a ``sqlite:///path`` URL)."""
        if url.startswith("sqlite:///") and "mode=" not in url:
            return cls.for_sqlite(url.removeprefix("sqlite:///"), max_rows, timeout_seconds)
        return cls(create_engine(url, poolclass=NullPool), max_rows, timeout_seconds)

    def run(self, sql: str, max_rows: int | None = None) -> QueryResult:
        """Run one query and return at most ``max_rows`` rows."""
        limit = self.max_rows if max_rows is None else max_rows
        started = time.perf_counter()
        try:
            with self.engine.connect() as connection:
                self._restrict(connection)
                if self.backend == "postgresql":
                    columns, fetched = _fetch_postgres(connection, sql, limit + 1)
                else:
                    cursor = connection.exec_driver_sql(sql)
                    if not cursor.returns_rows:
                        raise QueryFailed(NO_ROWS)
                    columns = list(cursor.keys())
                    fetched = cursor.fetchmany(limit + 1)
        except QueryFailed:
            raise
        except (SQLAlchemyError, *self._driver_errors) as exc:
            message = _clean(exc)
            if "interrupted" in message.lower() or "statement timeout" in message.lower():
                raise QueryTimeout(f"The query was cancelled after {self.timeout_seconds:g} seconds.") from exc
            raise QueryFailed(message) from exc
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return QueryResult(
            columns=columns,
            rows=[tuple(row) for row in fetched[:limit]],
            truncated=len(fetched) > limit,
            elapsed_ms=elapsed_ms,
        )

    @property
    def _driver_errors(self) -> tuple[type[BaseException], ...]:
        """The database driver's own error class, raised by statements sent past SQLAlchemy."""
        dialect = self.engine.dialect
        error = getattr(getattr(dialect, "loaded_dbapi", None) or getattr(dialect, "dbapi", None), "Error", None)
        return (error,) if isinstance(error, type) else ()

    def _restrict(self, connection) -> None:
        """Apply the per-query read-only setting and timeout."""
        if self.backend == "sqlite":
            raw = connection.connection.dbapi_connection
            deadline = time.monotonic() + self.timeout_seconds
            # Returning a non-zero value makes SQLite abort the running statement.
            raw.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, _PROGRESS_INTERVAL)
        elif self.backend == "postgresql":
            connection.exec_driver_sql("SET TRANSACTION READ ONLY")
            connection.exec_driver_sql(f"SET LOCAL statement_timeout = {int(self.timeout_seconds * 1000)}")


NO_ROWS = "The statement did not return rows; only SELECT queries are supported."


def _fetch_postgres(connection, sql: str, size: int) -> tuple[list[str], list[tuple[Any, ...]]]:
    """Run ``sql`` as exactly one statement and fetch up to ``size`` rows.

    Without parameters psycopg sends a query with PostgreSQL's simple protocol, which runs every
    statement of a semicolon-separated string. ``SET TRANSACTION READ WRITE; DELETE ...`` or
    ``COMMIT; DELETE ...`` would then leave the read-only transaction. Asking for binary results
    makes psycopg use the extended protocol, which accepts a single statement only.
    """
    raw = connection.connection.dbapi_connection
    with raw.cursor(binary=True) as cursor:
        cursor.execute(sql)
        if cursor.description is None:
            raise QueryFailed(NO_ROWS)
        return [column.name for column in cursor.description], cursor.fetchmany(size)


def _clean(exc: BaseException) -> str:
    """The driver's own error message, without SQLAlchemy's SQL echo and documentation link."""
    original = getattr(exc, "orig", None)
    text = str(original if original is not None else exc).strip()
    return text.splitlines()[0][:400] if text else type(exc).__name__
