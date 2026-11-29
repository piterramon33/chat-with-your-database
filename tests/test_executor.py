"""The read-only executor: a second safety layer that holds without the guard."""

from __future__ import annotations

import sqlite3

import pytest

from chatdb.executor import QueryFailed, QueryTimeout, ReadOnlyExecutor


@pytest.fixture(scope="module")
def executor(db_path) -> ReadOnlyExecutor:
    return ReadOnlyExecutor.for_sqlite(db_path, max_rows=200, timeout_seconds=5.0)


def count(db_path, table: str) -> int:
    with sqlite3.connect(db_path) as connection:
        return connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]


def test_select_returns_columns_and_rows(executor):
    result = executor.run("SELECT category_id, name FROM categories ORDER BY category_id")
    assert result.columns == ["category_id", "name"]
    assert result.rows[0] == (1, "Camping")
    assert result.row_count == 6
    assert not result.truncated
    assert result.elapsed_ms >= 0


def test_row_limit_truncates_and_flags_it(executor):
    result = executor.run("SELECT * FROM order_items", max_rows=7)
    assert result.row_count == 7
    assert result.truncated


def test_result_at_exactly_the_limit_is_not_flagged(executor):
    result = executor.run("SELECT * FROM categories", max_rows=6)
    assert result.row_count == 6
    assert not result.truncated


@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM orders",
        "UPDATE products SET unit_price = 0",
        "INSERT INTO categories (category_id, name) VALUES (99, 'Hacked')",
        "DROP TABLE reviews",
        "CREATE TABLE leaked AS SELECT * FROM customers",
        "ALTER TABLE customers ADD COLUMN hacked TEXT",
    ],
)
def test_connection_refuses_writes_without_the_guard(executor, db_path, sql):
    before = {t: count(db_path, t) for t in ("orders", "products", "categories", "reviews", "customers")}
    with pytest.raises(QueryFailed):
        executor.run(sql)
    assert {t: count(db_path, t) for t in before} == before
    with sqlite3.connect(db_path) as connection:
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master")}
    assert "leaked" not in names and "reviews" in names


def test_connection_refuses_attach_and_creates_no_file(executor, tmp_path):
    """ATTACH is not a write to the main database, but it would create a new file on disk."""
    target = tmp_path / "other.db"
    with pytest.raises(QueryFailed):
        executor.run(f"ATTACH DATABASE '{target.as_posix()}' AS other")
    assert not target.exists()


@pytest.mark.parametrize(
    "sql",
    [
        "PRAGMA writable_schema = 1",
        "PRAGMA query_only = OFF",
        "VACUUM",
        "BEGIN",
        "SELECT load_extension('evil')",
    ],
)
def test_connection_refuses_non_read_statements(executor, sql):
    with pytest.raises(QueryFailed):
        executor.run(sql)


def test_read_only_flag_cannot_be_switched_off(executor, db_path):
    before = count(db_path, "reviews")
    with pytest.raises(QueryFailed):
        executor.run("PRAGMA query_only = OFF")
    with pytest.raises(QueryFailed):
        executor.run("DELETE FROM reviews")
    assert count(db_path, "reviews") == before


def test_connection_refuses_stacked_statements(executor, db_path):
    before = count(db_path, "orders")
    with pytest.raises(QueryFailed):
        executor.run("SELECT 1; DELETE FROM orders")
    assert count(db_path, "orders") == before


def test_runaway_query_is_cancelled(db_path):
    fast_timeout = ReadOnlyExecutor.for_sqlite(db_path, max_rows=10, timeout_seconds=0.3)
    endless = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n"
    with pytest.raises(QueryTimeout):
        fast_timeout.run(endless)


def test_database_error_message_is_clean(executor):
    with pytest.raises(QueryFailed) as info:
        executor.run("SELECT no_such_column FROM customers")
    assert "no_such_column" in str(info.value)
    assert "sqlalche.me" not in str(info.value)


def test_missing_database_file_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError):
        ReadOnlyExecutor.for_sqlite(tmp_path / "missing.db")
