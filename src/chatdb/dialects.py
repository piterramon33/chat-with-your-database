"""Translate the project's own SQL (bundled examples, gold answers) from SQLite to another dialect.

Everything the project ships is written for SQLite. sqlglot transpiles most of it; the things it
leaves broken on PostgreSQL are fixed here:

* ``JULIANDAY(x)`` has no PostgreSQL equivalent, so it becomes the number of days since the Unix
  epoch, ``EXTRACT(EPOCH FROM CAST(x AS TIMESTAMP)) / 86400.0``. The two differ by a constant, so
  differences between dates (the only way the project uses them) are identical.
* ``ROUND(x, n)`` only exists for ``numeric`` on PostgreSQL, and ``x`` is often double precision
  there, so its argument is cast to ``DECIMAL``.
* Boolean columns hold 0 and 1 on SQLite, so the SQL compares and sums them as numbers. On
  PostgreSQL they are real booleans, so every reference to one is cast to ``INTEGER``.
* SQLite turns a number into text when a text function needs one (``SUBSTR(20250131, 1, 4)``);
  PostgreSQL does not, so the first argument of ``SUBSTRING`` is cast to ``TEXT``.
"""

from __future__ import annotations

from functools import lru_cache

import sqlglot
from sqlglot import exp

SOURCE_DIALECT = "sqlite"


@lru_cache(maxsize=1)
def _boolean_columns() -> frozenset[str]:
    """Names of the boolean columns in the bundled samples."""
    from sqlalchemy import Boolean

    from . import legacy, schema

    return frozenset(
        column.name
        for md in (schema.metadata, legacy.metadata)
        for table in md.tables.values()
        for column in table.columns
        if isinstance(column.type, Boolean)
    )


def _postgres_fixes(node: exp.Expression) -> exp.Expression:
    if isinstance(node, exp.Anonymous) and str(node.this).lower() == "julianday" and len(node.expressions) == 1:
        # The replacement's children are not visited again, so fix the argument first.
        argument = node.expressions[0].copy().transform(_postgres_fixes)
        epoch = exp.Extract(this=exp.var("EPOCH"), expression=exp.cast(argument, "TIMESTAMP"))
        return exp.paren(exp.Div(this=epoch, expression=exp.Literal.number("86400.0")))
    if isinstance(node, exp.Round) and node.args.get("decimals") is not None and not isinstance(node.this, exp.Cast):
        node.set("this", exp.cast(node.this.copy(), "DECIMAL"))
    if isinstance(node, exp.Substring) and not isinstance(node.this, exp.Cast):
        node.set("this", exp.cast(node.this.copy(), "TEXT"))
    if isinstance(node, exp.Column) and node.name in _boolean_columns() and not isinstance(node.parent, exp.Cast):
        return exp.cast(node.copy(), "INTEGER")
    return node


@lru_cache(maxsize=2048)
def translate(sql: str, dialect: str) -> str:
    """``sql``, written for SQLite, in ``dialect`` (a sqlglot dialect name such as "postgres")."""
    if dialect == SOURCE_DIALECT:
        return sql
    tree = sqlglot.parse_one(sql, read=SOURCE_DIALECT)
    if dialect == "postgres":
        tree = tree.transform(_postgres_fixes)
    return tree.sql(dialect=dialect)
