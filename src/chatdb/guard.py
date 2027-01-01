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
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError
from sqlglot.optimizer.scope import Scope, traverse_scope

if TYPE_CHECKING:
    from .schema import TableInfo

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
UNLINKED_JOIN = "unlinked_join"
FAN_OUT = "fan_out"

# Attempts to do something the assistant must never do. These end the request.
UNSAFE_CODES = frozenset({MULTIPLE_STATEMENTS, NOT_SELECT, WRITE_OPERATION, FORBIDDEN_TABLE, FORBIDDEN_FUNCTION})
# Honest mistakes (a typo, an invented table). These go back to the model to fix.
# Valid SQL that answers a different question than it seems to (see ``_lint_scope``). Also sent back.
RETRYABLE_CODES = frozenset(
    {EMPTY, TOO_LONG, SYNTAX, UNKNOWN_TABLE, UNKNOWN_FUNCTION, SELF_COMPARISON, UNLINKED_JOIN, FAN_OUT}
)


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


_PREDICATES = (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Like, exp.ILike, exp.In, exp.Between, exp.Is)


def _own(node: exp.Expression, kinds: tuple[type, ...]) -> list[exp.Expression]:
    """Nodes of the given kinds in ``node`` (itself included) but not inside a nested query."""
    found = []
    for child in node.walk(prune=lambda n: n is not node and isinstance(n, (exp.Select, exp.Subquery))):
        child = child[0] if isinstance(child, tuple) else child
        if isinstance(child, kinds) and not isinstance(child, (exp.Select, exp.Subquery)):
            found.append(child)
    return found


def _closure(name: str, parents: dict[str, set[str]]) -> frozenset[str]:
    """Every table reachable from ``name`` by following foreign keys to the referenced table."""
    seen: set[str] = set()
    stack = list(parents.get(name, ()))
    while stack:
        table = stack.pop()
        if table not in seen:
            seen.add(table)
            stack.extend(parents.get(table, ()))
    return frozenset(seen)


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
    def __init__(
        self,
        allowed_tables: list[str] | tuple[str, ...],
        dialect: str = "sqlite",
        max_rows: int = 200,
        schema: Mapping[str, TableInfo] | None = None,
    ) -> None:
        self.allowed_tables = frozenset(name.lower() for name in allowed_tables)
        self.dialect = dialect
        self.max_rows = max_rows
        # With the schema (columns and foreign keys) the guard also rejects joins that multiply rows.
        self._columns = {n.lower(): {c.name.lower() for c in t.columns} for n, t in (schema or {}).items()}
        parents = {n.lower(): {p.lower() for p in t.foreign_tables} for n, t in (schema or {}).items()}
        self._ancestors = {name: _closure(name, parents) for name in parents}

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
        # An unsafe finding ends the check at once. A fixable one waits until the whole tree has been
        # walked, so a typo placed before a forbidden function cannot make the statement look fixable.
        fixable: GuardResult | None = None
        for node in tree.walk():
            if isinstance(node, tuple):  # older sqlglot yields (node, parent, key)
                node = node[0]
            problem = None
            if isinstance(node, _WRITE_NODES):
                return _reject(WRITE_OPERATION, f"The query contains {_statement_name(node)}, which can modify data or state.")
            if isinstance(node, exp.EQ) and _same_column(node.left, node.right):
                # Valid SQL that is always true: a join "ON o.customer_id = o.customer_id" pairs every
                # row with every other and inflates every total, so it goes back to the model to fix.
                problem = _reject(
                    SELF_COMPARISON,
                    f"The condition {node.sql(dialect=self.dialect)} compares a column with itself, so it is "
                    "always true; a join condition must compare columns of two different tables.",
                )
            elif isinstance(node, exp.Table):
                problem = self._check_table(node, cte_names)
                if problem is None and node.name.lower() not in cte_names:
                    tables.add(node.name.lower())
            elif isinstance(node, exp.Func):
                problem = self._check_function(node)
            if problem is not None:
                if problem.is_unsafe:
                    return problem
                fixable = fixable or problem
        if fixable is not None:
            return fixable
        problem = self._lint(tree)
        if problem is not None:
            return problem

        limited = self._apply_row_limit(tree)
        # comments=False: comments are dropped from the SQL that runs and that is shown to the user.
        normalised = limited.sql(dialect=self.dialect, comments=False)
        return GuardResult(code=OK, sql=normalised, tables=tuple(sorted(tables)))

    # ------------------------------------------------------------------ joins that multiply rows

    def _lint(self, tree: exp.Expression) -> GuardResult | None:
        """Reject two kinds of valid SQL that silently answer with wrong totals. Each SELECT (CTEs,
        subqueries and UNION branches included) is checked on its own. Anything the analysis cannot
        resolve passes: a false rejection costs a retry and can turn a right answer into a failure."""
        if not self._columns:
            return None
        try:
            scopes = traverse_scope(tree.copy())
        except Exception:  # the analysis must never block a query it cannot read
            return None
        for scope in scopes:
            problem = self._lint_scope(scope)
            if problem is not None:
                return problem
        return None

    def _lint_scope(self, scope: Scope) -> GuardResult | None:
        select = scope.expression
        if not isinstance(select, exp.Select):
            return None
        base: dict[str, str] = {}  # alias -> table, for real tables
        derived: dict[str, set[str] | None] = {}  # alias -> output columns, for subqueries and CTEs
        for alias, (_, source) in scope.selected_sources.items():
            if isinstance(source, exp.Table):
                name = source.name.lower()
                if name not in self._columns:
                    return None
                base[alias.lower()] = name
            else:
                try:
                    derived[alias.lower()] = {n.lower() for n in source.expression.named_selects}
                except Exception:
                    derived[alias.lower()] = None
        if len(base) < 2:
            return None

        def resolve(column: exp.Column) -> str | None:
            qualifier = column.table.lower()
            if qualifier:
                return qualifier if qualifier in base or qualifier in derived else None
            name = column.name.lower()
            hits = [a for a, t in base.items() if name in self._columns[t]]
            hits += [a for a, cols in derived.items() if cols is None or name in cols]
            return hits[0] if len(hits) == 1 else None

        # 1. Unlinked join: the real tables must be connected by conditions (ON or WHERE) that compare
        #    their columns. Subqueries and CTEs may be joined freely: a one-row total is a normal source.
        joins = select.args.get("joins") or []
        if not any(j.args.get("using") or j.args.get("method") for j in joins):
            group = {alias: alias for alias in [*base, *derived]}

            def find(alias: str) -> str:
                while group[alias] != alias:
                    alias = group[alias]
                return alias

            conditions = [j.args.get("on") for j in joins] + [select.args.get("where")]
            for condition in filter(None, conditions):
                for predicate in _own(condition, _PREDICATES):
                    aliases = {resolve(c) for c in _own(predicate, (exp.Column,))}
                    if None in aliases:
                        return None
                    first, *rest = list(aliases) or [None]
                    for other in rest:
                        group[find(other)] = find(first)
            components = {find(alias) for alias in base}
            if len(components) > 1:
                names = sorted({base[a] for a in base})
                return _reject(
                    UNLINKED_JOIN,
                    f"The tables {', '.join(names)} are joined without a condition that links all of them, so "
                    "rows are paired with every row of the other table and totals are multiplied. Join them on "
                    "their key columns.",
                )

        # 2. Fan-out: an aggregate over one table's rows is only safe if every other joined table is a
        #    parent of it (many-to-one). Joining a child or a sibling repeats each row once per match.
        for aggregate in _own(select, (exp.Sum, exp.Avg, exp.Count)):
            if isinstance(aggregate.parent, exp.Window):
                continue
            argument = aggregate.this
            if argument is None or isinstance(argument, (exp.Star, exp.Distinct)):
                continue
            aliases = {resolve(c) for c in _own(aggregate, (exp.Column,))}
            if not aliases or None in aliases or aliases & set(derived):
                continue
            grain = next(
                (a for a in aliases if all(o == a or base[o] in self._ancestors.get(base[a], ()) for o in aliases)),
                None,
            )
            if grain is None:
                continue
            repeated = [o for o in base if o != grain and base[o] not in self._ancestors.get(base[grain], ())]
            if repeated:
                table, other = base[grain], base[repeated[0]]
                return _reject(
                    FAN_OUT,
                    f"{aggregate.sql(dialect=self.dialect)} adds up rows of {table}, but the query also joins "
                    f"{other}, which has several rows for each {table} row, so every value is counted once per "
                    f"matching {other} row. Use COUNT(DISTINCT ...), or aggregate {other} in a subquery first.",
                )
        return None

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
