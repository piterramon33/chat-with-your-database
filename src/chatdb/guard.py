"""SQL validation: only a single, read-only SELECT over known tables may run.

The guard parses the SQL into a syntax tree with sqlglot and inspects the tree.
It never pattern-matches on the SQL text, so keywords hidden in comments,
strings, odd casing or whitespace do not fool it, and a column that happens to
be called ``deleted_at`` is not mistaken for a DELETE.

It fails closed: anything that does not parse, or parses into something the
guard does not recognise as a plain query, is rejected.

The SQL that gets executed is the text regenerated from the validated tree,
not the model's original string, so what was checked is what runs.

This is the first of two independent safety layers. The second is the
read-only database connection in ``executor.py``, which would refuse a write
even if this guard were bypassed.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

# sqlglot warns when it has to treat a statement as an opaque command; the guard rejects those anyway.
logging.getLogger("sqlglot").setLevel(logging.ERROR)

MAX_SQL_LENGTH = 8000

# --- result codes -----------------------------------------------------------
OK = "ok"
EMPTY = "empty"
TOO_LONG = "too_long"
SYNTAX = "syntax_error"
MULTIPLE_STATEMENTS = "multiple_statements"
NOT_SELECT = "not_select"
WRITE_OPERATION = "write_operation"
FORBIDDEN_TABLE = "forbidden_table"
FORBIDDEN_FUNCTION = "forbidden_function"
UNKNOWN_TABLE = "unknown_table"
UNKNOWN_FUNCTION = "unknown_function"
SELF_COMPARISON = "self_comparison"

# Attempts to do something the assistant must never do. These end the request.
UNSAFE_CODES = frozenset({MULTIPLE_STATEMENTS, NOT_SELECT, WRITE_OPERATION, FORBIDDEN_TABLE, FORBIDDEN_FUNCTION})
# Honest mistakes (a typo, an invented table). These go back to the model to fix.
RETRYABLE_CODES = frozenset({EMPTY, TOO_LONG, SYNTAX, UNKNOWN_TABLE, UNKNOWN_FUNCTION, SELF_COMPARISON})


def _classes(*names: str) -> tuple[type, ...]:
    """Expression classes by name, skipping any that this sqlglot version does not define."""
    return tuple(cls for cls in (getattr(exp, name, None) for name in names) if isinstance(cls, type))


_QUERY_ROOTS = _classes("Select", "SetOperation", "Union", "Intersect", "Except")

# Statements and clauses that change data, schema, session state or locks.
_WRITE_NODES = _classes(
    "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "AlterTable", "TruncateTable", "Command",
    "Into", "Pragma", "Attach", "Detach", "Set", "Use", "Transaction", "Commit", "Rollback", "Copy", "Grant",
    "Revoke", "LoadData", "Analyze", "Lock", "Kill", "Execute", "Refresh", "Cache", "Uncache", "Comment",
    "Describe", "Show", "Export", "Install", "Declare", "Summarize",
)  # fmt: skip

# Functions that read or write files, load code, sleep, change settings or touch other sessions.
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        # SQLite
        "load_extension", "readfile", "writefile", "edit", "fts3_tokenizer", "zeroblob", "randomblob",
        "sqlite_compileoption_get", "sqlite_compileoption_used",
        # PostgreSQL
        "pg_sleep", "pg_sleep_for", "pg_sleep_until", "pg_read_file", "pg_read_binary_file", "pg_ls_dir",
        "pg_stat_file", "lo_import", "lo_export", "lo_get", "lo_put", "lo_unlink", "dblink", "dblink_exec",
        "dblink_connect", "set_config", "current_setting", "pg_terminate_backend", "pg_cancel_backend",
        "pg_reload_conf", "pg_rotate_logfile", "nextval", "setval", "query_to_xml", "database_to_xml",
        "pg_advisory_lock", "pg_advisory_xact_lock", "pg_switch_wal", "pg_create_restore_point", "copy",
        "txid_current", "pg_export_snapshot",
    }
)  # fmt: skip

# Functions sqlglot has no dedicated node for but which are safe, read-only built-ins.
_ALLOWED_PLAIN_FUNCTIONS = frozenset(
    {
        # date and time
        "strftime", "date", "time", "datetime", "julianday", "unixepoch", "timediff", "age", "date_part",
        "date_trunc", "to_char", "to_date", "extract", "make_date", "now", "current_date",
        # numbers
        "round", "abs", "ceil", "ceiling", "floor", "sign", "mod", "power", "pow", "sqrt", "trunc", "total",
        "max", "min", "sum", "avg", "count",
        # text
        "printf", "format", "instr", "substr", "substring", "replace", "trim", "ltrim", "rtrim", "upper",
        "lower", "length", "char_length", "concat", "concat_ws", "group_concat", "string_agg", "initcap",
        "left", "right", "lpad", "rpad", "quote",
        # null handling and conditionals
        "ifnull", "nullif", "coalesce", "iif", "typeof",
        # window and ranking
        "row_number", "rank", "dense_rank", "percent_rank", "cume_dist", "ntile", "lag", "lead", "first_value",
        "last_value", "nth_value",
    }
)  # fmt: skip

_SYSTEM_PREFIXES = ("sqlite_", "pg_", "pragma_")
_SYSTEM_SCHEMAS = frozenset({"information_schema", "pg_catalog", "pg_toast", "sys", "mysql", "main", "temp"})


@dataclass(frozen=True)
class GuardResult:
    code: str
    message: str = ""
    sql: str | None = None  # normalised SQL that is safe to execute; set only when ok
    tables: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        return self.code == OK

    @property
    def is_unsafe(self) -> bool:
        return self.code in UNSAFE_CODES

    @property
    def is_retryable(self) -> bool:
        return self.code in RETRYABLE_CODES


def _same_column(left: exp.Expression, right: exp.Expression) -> bool:
    """True for ``x.col = x.col``: the same column, with the same qualifier, on both sides."""
    return (
        isinstance(left, exp.Column)
        and isinstance(right, exp.Column)
        and left.name.lower() == right.name.lower()
        and left.table.lower() == right.table.lower()
    )


def _reject(code: str, message: str) -> GuardResult:
    return GuardResult(code=code, message=message)


class SQLGuard:
    def __init__(self, allowed_tables: list[str] | tuple[str, ...], dialect: str = "sqlite", max_rows: int = 200) -> None:
        self.allowed_tables = frozenset(name.lower() for name in allowed_tables)
        self.dialect = dialect
        self.max_rows = max_rows

    def check(self, sql: str) -> GuardResult:
        """Validate ``sql``. On success the result carries the normalised, row-limited SQL to run."""
        text = (sql or "").strip()
        if not text:
            return _reject(EMPTY, "The SQL is empty.")
        if len(text) > MAX_SQL_LENGTH:
            return _reject(TOO_LONG, f"The SQL is longer than {MAX_SQL_LENGTH} characters.")

        try:
            statements = [s for s in sqlglot.parse(text, read=self.dialect) if s is not None]
        except SqlglotError as exc:
            return _reject(SYNTAX, f"The SQL could not be parsed: {_first_line(exc)}")
        except RecursionError:
            return _reject(SYNTAX, "The SQL is nested too deeply to parse.")

        if not statements:
            return _reject(EMPTY, "The SQL contains no statement.")
        if len(statements) > 1:
            return _reject(MULTIPLE_STATEMENTS, "Only one statement is allowed, but several were given.")

        tree = statements[0]
        while isinstance(tree, (exp.Subquery, exp.Paren)) and tree.this is not None and not tree.args.get("alias"):
            tree = tree.this  # unwrap "(SELECT ...)"

        if not isinstance(tree, _QUERY_ROOTS):
            return _reject(NOT_SELECT, f"Only SELECT queries are allowed (this is {_statement_name(tree)}).")

        cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
        tables: set[str] = set()
        for node in tree.walk():
            if isinstance(node, tuple):  # older sqlglot yields (node, parent, key)
                node = node[0]
            if isinstance(node, _WRITE_NODES):
                return _reject(WRITE_OPERATION, f"The query contains {_statement_name(node)}, which can modify data or state.")
            if isinstance(node, exp.EQ) and _same_column(node.left, node.right):
                # Valid SQL that is always true: a join "ON o.customer_id = o.customer_id" pairs every
                # row with every other and inflates every total, so it goes back to the model to fix.
                return _reject(
                    SELF_COMPARISON,
                    f"The condition {node.sql(dialect=self.dialect)} compares a column with itself, so it is "
                    "always true; a join condition must compare columns of two different tables.",
                )
            if isinstance(node, exp.Table):
                problem = self._check_table(node, cte_names)
                if problem is not None:
                    return problem
                if node.name.lower() not in cte_names:
                    tables.add(node.name.lower())
            elif isinstance(node, exp.Func):
                problem = self._check_function(node)
                if problem is not None:
                    return problem

        limited = self._apply_row_limit(tree)
        # comments=False: comments are dropped from the SQL that runs and that is shown to the user.
        normalised = limited.sql(dialect=self.dialect, comments=False)
        return GuardResult(code=OK, sql=normalised, tables=tuple(sorted(tables)))

    def _check_table(self, table: exp.Table, cte_names: set[str]) -> GuardResult | None:
        if not isinstance(table.this, exp.Identifier):
            return _reject(FORBIDDEN_TABLE, f"Table functions are not allowed: {table.sql(dialect=self.dialect)}.")
        name = table.name.lower()
        schema_name = (table.db or "").lower()
        if table.catalog or schema_name in _SYSTEM_SCHEMAS:
            return _reject(FORBIDDEN_TABLE, f"Access to {table.sql(dialect=self.dialect)} is not allowed.")
        if schema_name and schema_name != "public":
            return _reject(FORBIDDEN_TABLE, f"Access to schema {schema_name!r} is not allowed.")
        if name.startswith(_SYSTEM_PREFIXES):
            return _reject(FORBIDDEN_TABLE, f"Access to system table {name!r} is not allowed.")
        if name in self.allowed_tables or (name in cte_names and not schema_name):
            return None
        known = ", ".join(sorted(self.allowed_tables))
        return _reject(UNKNOWN_TABLE, f"Table {name!r} does not exist. Available tables: {known}.")

    def _check_function(self, func: exp.Func) -> GuardResult | None:
        is_plain = isinstance(func, exp.Anonymous)
        name = (func.name if is_plain else func.sql_name()).lower()
        if name in _FORBIDDEN_FUNCTIONS:
            return _reject(FORBIDDEN_FUNCTION, f"Function {name}() is not allowed.")
        if is_plain and name not in _ALLOWED_PLAIN_FUNCTIONS:
            return _reject(UNKNOWN_FUNCTION, f"Function {name}() is not on the list of allowed functions.")
        return None

    def _apply_row_limit(self, tree: exp.Expression) -> exp.Expression:
        """Cap the outermost query at max_rows + 1 rows (the extra row lets the executor detect truncation)."""
        cap = self.max_rows + 1
        limit = tree.args.get("limit")
        if limit is None:
            return tree.limit(cap, copy=True)
        value = limit.expression if isinstance(limit, exp.Limit) else None
        if isinstance(value, exp.Literal) and value.is_int and int(value.this) > cap:
            return tree.limit(cap, copy=True)
        return tree


def _first_line(exc: Exception) -> str:
    return str(exc).strip().splitlines()[0][:300] if str(exc).strip() else type(exc).__name__


_FRIENDLY_NAMES = {"TRUNCATETABLE": "TRUNCATE", "ALTERTABLE": "ALTER", "LOCK": "a locking clause", "INTO": "SELECT ... INTO"}


def _statement_name(node: exp.Expression) -> str:
    """A readable name for a statement or clause, e.g. DROP, DELETE, PRAGMA."""
    name = str(node.this).upper() if isinstance(node, exp.Command) else type(node).__name__.upper()
    return _FRIENDLY_NAMES.get(name, name)
