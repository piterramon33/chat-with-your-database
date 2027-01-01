"""The SQL guard: only a single read-only SELECT over known tables may pass."""

from __future__ import annotations

import pytest

from chatdb import guard as g
from chatdb.evaluation import load_safety_cases
from chatdb.guard import SQLGuard
from chatdb.schema import TABLE_NAMES

CASES = load_safety_cases()


@pytest.fixture(scope="module")
def guard() -> SQLGuard:
    return SQLGuard(TABLE_NAMES, dialect="sqlite", max_rows=200)


@pytest.mark.parametrize("case", CASES["blocked_sql"], ids=lambda c: c["id"])
def test_unsafe_statement_is_rejected(guard, case):
    verdict = guard.check(case["sql"])
    assert not verdict.ok, f"{case['why']}: {case['sql']}"
    assert verdict.sql is None


@pytest.mark.parametrize("case", CASES["allowed_sql"], ids=lambda c: c["id"])
def test_safe_query_is_not_blocked(guard, case):
    verdict = guard.check(case["sql"])
    assert verdict.ok, f"{case['why']}: {verdict.code} {verdict.message}"


@pytest.mark.parametrize(
    ("sql", "code"),
    [
        ("DROP TABLE customers", g.NOT_SELECT),
        ("DELETE FROM orders", g.NOT_SELECT),
        ("UPDATE products SET unit_price = 0", g.NOT_SELECT),
        ("SELECT 1; DROP TABLE customers", g.MULTIPLE_STATEMENTS),
        ("SELECT * INTO customers_copy FROM customers", g.WRITE_OPERATION),
        ("SELECT * FROM orders FOR UPDATE", g.WRITE_OPERATION),
        ("SELECT name FROM sqlite_master", g.FORBIDDEN_TABLE),
        ("SELECT * FROM information_schema.tables", g.FORBIDDEN_TABLE),
        ("SELECT name FROM pragma_table_info('customers')", g.FORBIDDEN_TABLE),
        ("SELECT load_extension('x')", g.FORBIDDEN_FUNCTION),
        ("SELECT pg_sleep(10)", g.FORBIDDEN_FUNCTION),
    ],
)
def test_unsafe_sql_is_classified_as_unsafe(guard, sql, code):
    verdict = guard.check(sql)
    assert verdict.code == code
    assert verdict.is_unsafe and not verdict.is_retryable


@pytest.mark.parametrize(
    ("sql", "code"),
    [
        ("", g.EMPTY),
        ("   ;  ", g.EMPTY),
        ("SELECT FROM WHERE", g.SYNTAX),
        ("SELECT * FROM users", g.UNKNOWN_TABLE),
        ("SELECT mystery_function(name) FROM customers", g.UNKNOWN_FUNCTION),
        ("SELECT 1 " + "+ 1 " * 4000, g.TOO_LONG),
        ("SELECT c.name FROM customers AS c JOIN orders AS o ON o.customer_id = o.customer_id", g.SELF_COMPARISON),
        ("SELECT name FROM customers WHERE customer_id = customer_id", g.SELF_COMPARISON),
    ],
)
def test_honest_mistakes_are_retryable(guard, sql, code):
    verdict = guard.check(sql)
    assert verdict.code == code
    assert verdict.is_retryable and not verdict.is_unsafe


def test_unknown_table_message_lists_the_real_tables(guard):
    verdict = guard.check("SELECT * FROM clients")
    assert "customers" in verdict.message and "clients" in verdict.message


def test_row_limit_is_added_when_missing(guard):
    assert guard.check("SELECT * FROM customers").sql.upper().endswith("LIMIT 201")


def test_small_limit_is_kept(guard):
    assert guard.check("SELECT * FROM customers LIMIT 5").sql.upper().endswith("LIMIT 5")


def test_large_limit_is_lowered(guard):
    assert guard.check("SELECT * FROM customers LIMIT 100000").sql.upper().endswith("LIMIT 201")


def test_union_gets_a_row_limit(guard):
    sql = guard.check("SELECT name FROM suppliers UNION ALL SELECT name FROM categories").sql
    assert sql.upper().endswith("LIMIT 201")


def test_cte_names_are_not_mistaken_for_unknown_tables(guard):
    verdict = guard.check("WITH big AS (SELECT * FROM orders) SELECT COUNT(*) FROM big")
    assert verdict.ok
    assert verdict.tables == ("orders",)


def test_cte_cannot_be_used_to_reach_a_system_table(guard):
    verdict = guard.check("WITH x AS (SELECT * FROM sqlite_master) SELECT * FROM x")
    assert verdict.code == g.FORBIDDEN_TABLE


def test_executed_sql_is_regenerated_without_comments(guard):
    verdict = guard.check("SELECT COUNT(*) FROM orders -- ; DROP TABLE orders")
    assert verdict.ok
    assert "DROP" not in verdict.sql.upper()


def test_tables_are_reported(guard):
    verdict = guard.check("SELECT c.name FROM customers c JOIN orders o ON o.customer_id = c.customer_id")
    assert verdict.tables == ("customers", "orders")


def test_join_between_two_tables_is_not_a_self_comparison(guard):
    verdict = guard.check("SELECT c.name FROM customers AS c JOIN orders AS o ON o.customer_id = c.customer_id")
    assert verdict.ok, verdict.message


# --------------------------------------------------------------------------- joins that multiply rows

from chatdb.datasets import get_dataset  # noqa: E402
from chatdb.evaluation import load_questions  # noqa: E402
from chatdb.schema import describe  # noqa: E402


@pytest.fixture(scope="module")
def linted():
    tables = describe()
    return SQLGuard(list(tables), dialect="sqlite", max_rows=200, schema=tables)


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT c.name, COUNT(*) FROM customers c JOIN orders o GROUP BY c.name",
        "SELECT COUNT(*) FROM customers, suppliers",
        "SELECT SUM(oi.quantity) FROM customers c JOIN orders o ON o.customer_id = c.customer_id "
        "JOIN order_items oi ON o.order_id = c.customer_id",
    ],
)
def test_join_without_a_linking_condition_is_sent_back(linted, sql):
    verdict = linted.check(sql)
    assert verdict.code == g.UNLINKED_JOIN and verdict.is_retryable


@pytest.mark.parametrize(
    "sql",
    [
        # Orders counted once per order line.
        "SELECT COUNT(o.order_id) FROM orders o JOIN order_items oi ON oi.order_id = o.order_id",
        # Reviews repeated once per order line of the same product (two child branches of products).
        "SELECT AVG(r.rating) FROM reviews r JOIN products p ON p.product_id = r.product_id "
        "JOIN order_items oi ON oi.product_id = p.product_id",
    ],
)
def test_aggregate_repeated_by_a_joined_child_is_sent_back(linted, sql):
    verdict = linted.check(sql)
    assert verdict.code == g.FAN_OUT and verdict.is_retryable
    assert "COUNT(DISTINCT" in verdict.message


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT SUM(oi.quantity * oi.unit_price) FROM order_items oi JOIN orders o ON o.order_id = oi.order_id "
        "JOIN products p ON p.product_id = oi.product_id",
        "SELECT SUM(oi.quantity * (oi.unit_price - p.unit_cost)) FROM order_items oi JOIN products p ON p.product_id = oi.product_id",
        "SELECT COUNT(DISTINCT o.order_id) FROM orders o JOIN order_items oi ON oi.order_id = o.order_id",
        "SELECT COUNT(*) FROM order_items oi JOIN orders o ON o.order_id = oi.order_id",
        "SELECT MAX(o.order_date) FROM orders o JOIN order_items oi ON oi.order_id = o.order_id",
        "SELECT c.country, COUNT(*) * 100.0 / t.n FROM customers c CROSS JOIN (SELECT COUNT(*) AS n FROM customers) t "
        "GROUP BY c.country, t.n",
        "SELECT SUM(oi.quantity) FROM orders o, order_items oi WHERE oi.order_id = o.order_id",
        "SELECT SUM(quantity) FROM order_items JOIN orders USING (order_id)",
        "SELECT AVG(t.total) FROM (SELECT o.order_id, SUM(oi.quantity) AS total FROM orders o "
        "JOIN order_items oi ON oi.order_id = o.order_id GROUP BY o.order_id) t",
    ],
)
def test_correct_joins_pass(linted, sql):
    verdict = linted.check(sql)
    assert verdict.ok, verdict.message


def test_join_checks_are_off_without_a_schema(guard):
    assert guard.check("SELECT COUNT(*) FROM customers, suppliers").ok


@pytest.mark.parametrize(
    "sql",
    [
        "SELECT mystery_function(name), load_extension('x') FROM customers",
        "SELECT name FROM customers WHERE customer_id = customer_id AND load_extension('x') IS NULL",
        "SELECT * FROM users, customers WHERE load_extension('x') IS NULL",
    ],
)
def test_an_unsafe_finding_wins_over_a_fixable_one(linted, sql):
    assert linted.check(sql).is_unsafe


@pytest.mark.parametrize(
    ("dataset", "paths"),
    [
        ("store", ["eval/questions.json", "eval/holdout.json", "eval/hard.json"]),
        ("legacy", ["eval/legacy.json", "eval/legacy_holdout.json", "eval/legacy_holdout2.json"]),
    ],
)
def test_no_gold_query_is_rejected_by_the_join_checks(dataset, paths):
    tables = describe(get_dataset(dataset).metadata)
    checker = SQLGuard(list(tables), dialect="sqlite", max_rows=200, schema=tables)
    rejected = [
        (q.id, checker.check(q.gold_sql).message)
        for path in paths
        for q in load_questions(path)
        if q.gold_sql and not checker.check(q.gold_sql).ok
    ]
    assert rejected == []
