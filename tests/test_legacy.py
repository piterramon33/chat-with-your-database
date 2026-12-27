"""The messy legacy database: same business facts as the clean store, stored very differently.

The most important test here checks the legacy gold answers: each one is compared with an
independent query on the clean store database that answers the same business question. A gold
query that forgets a trap (soft-deleted test accounts, cents, percent points, codes, integer
dates) gives a different result and fails.
"""

from __future__ import annotations

import pytest

from chatdb.config import Settings
from chatdb.datasets import get_dataset
from chatdb.evaluation import harness_check, load_questions, results_match
from chatdb.executor import ReadOnlyExecutor
from chatdb.legacy import build_sqlite
from chatdb.pipeline import components_for

LEGACY = load_questions(get_dataset("legacy").questions_path)
BY_ID = {q.id: q for q in LEGACY}
REVENUE = "oi.quantity * oi.unit_price * (1 - oi.discount)"
COMPLETED = "FROM order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id WHERE o.status = 'completed'"

# The same business question, answered on the clean store database.
STORE_EQUIVALENTS = {
    "l01": "SELECT COUNT(*) FROM customers",
    "l02": f"SELECT SUM({REVENUE}) {COMPLETED} AND strftime('%Y', o.order_date) = '2025'",
    "l03": f"SELECT SUM({REVENUE}) {COMPLETED} AND o.channel = 'mobile' AND strftime('%Y', o.order_date) = '2024'",
    "l04": "SELECT s.name, SUM(oi.quantity) FROM order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id "
    "JOIN products AS p ON p.product_id = oi.product_id JOIN suppliers AS s ON s.supplier_id = p.supplier_id "
    "WHERE o.status = 'completed' GROUP BY s.supplier_id, s.name",
    "l05": f"SELECT AVG(t) FROM (SELECT SUM({REVENUE}) AS t {COMPLETED} GROUP BY o.order_id)",
    "l06": "SELECT c.name, SUM(oi.quantity * oi.unit_price * (1 - oi.discount)) AS r FROM order_items AS oi "
    "JOIN orders AS o ON o.order_id = oi.order_id JOIN customers AS c ON c.customer_id = o.customer_id "
    "WHERE o.status = 'completed' GROUP BY c.customer_id, c.name ORDER BY r DESC LIMIT 5",
    "l07": "SELECT cat.name, ROUND(AVG(r.rating), 2) FROM reviews AS r JOIN products AS p ON p.product_id = r.product_id "
    "JOIN categories AS cat ON cat.category_id = p.category_id GROUP BY cat.category_id, cat.name",
    "l08": "SELECT COUNT(*) FROM products AS p WHERE p.discontinued = 0 "
    "AND NOT EXISTS (SELECT 1 FROM order_items AS oi WHERE oi.product_id = p.product_id)",
    "l09": "SELECT COUNT(*) FROM customers WHERE country = 'Spain'",
    "l10": "SELECT ROUND(100.0 * SUM(CASE WHEN status = 'returned' THEN 1 ELSE 0 END) / COUNT(*), 2) FROM orders "
    "WHERE status IN ('completed', 'returned') GROUP BY channel",
    "l11": "SELECT name FROM products WHERE discontinued = 1",
    "l12": f"SELECT ROUND(100.0 * (SUM({REVENUE}) - SUM(oi.quantity * p.unit_cost)) / SUM({REVENUE}), 2) "
    "FROM order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id JOIN products AS p ON p.product_id = oi.product_id "
    "JOIN categories AS cat ON cat.category_id = p.category_id WHERE o.status = 'completed' GROUP BY cat.category_id, cat.name",
    "l13": "SELECT COUNT(*) FROM orders WHERE status = 'pending'",
    "l14": "SELECT ROUND(AVG(julianday(shipped_date) - julianday(order_date)), 2) FROM orders "
    "WHERE status = 'completed' AND shipped_date IS NOT NULL",
    "l15": "SELECT COUNT(*) FROM reviews WHERE rating <= 2 AND strftime('%Y', review_date) = '2025'",
    "l17": "SELECT COUNT(DISTINCT customer_id) FROM orders WHERE status = 'completed' AND strftime('%Y', order_date) = '2025'",
    "l18": f"SELECT SUM(oi.quantity * oi.unit_price * oi.discount) {COMPLETED} AND strftime('%Y', o.order_date) = '2025'",
}


HOLDOUT = load_questions(get_dataset("legacy").questions_path.parent / "legacy_holdout.json")
HOLDOUT_BY_ID = {q.id: q for q in HOLDOUT}
SALES = f"FROM order_items AS oi JOIN orders AS o ON o.order_id = oi.order_id"
HOLDOUT_STORE_EQUIVALENTS = {
    "lh01": f"SELECT SUM({REVENUE}) {COMPLETED} AND strftime('%Y', o.order_date) = '2024'",
    "lh02": "SELECT COUNT(*) FROM orders WHERE status = 'completed' AND channel = 'store' AND strftime('%Y', order_date) = '2025'",
    "lh03": f"SELECT SUM({REVENUE}) {SALES} JOIN customers AS c ON c.customer_id = o.customer_id "
    "WHERE o.status = 'completed' GROUP BY c.segment",
    "lh04": f"SELECT SUM(oi.quantity) {SALES} JOIN products AS p ON p.product_id = oi.product_id "
    "JOIN categories AS cat ON cat.category_id = p.category_id WHERE o.status = 'completed' AND cat.name = 'Footwear'",
    "lh05": f"SELECT SUM(oi.quantity) {SALES} JOIN products AS p ON p.product_id = oi.product_id "
    "JOIN categories AS cat ON cat.category_id = p.category_id WHERE o.status = 'completed' AND cat.name = 'Electronics'",
    "lh06": f"SELECT p.name, SUM(oi.quantity) AS u {SALES} JOIN products AS p ON p.product_id = oi.product_id "
    "WHERE o.status = 'completed' GROUP BY p.product_id, p.name ORDER BY u DESC LIMIT 1",
    "lh07": "SELECT ROUND(AVG(n), 2) FROM (SELECT o.order_id, COUNT(*) AS n FROM orders AS o "
    "JOIN order_items AS oi ON oi.order_id = o.order_id WHERE o.status = 'completed' GROUP BY o.order_id)",
    "lh08": "SELECT COUNT(*) FROM customers WHERE strftime('%Y', signup_date) = '2024'",
}


HOLDOUT2 = load_questions(get_dataset("legacy").questions_path.parent / "legacy_holdout2.json")
HOLDOUT2_BY_ID = {q.id: q for q in HOLDOUT2}
HOLDOUT2_STORE_EQUIVALENTS = {
    "lr01": f"SELECT SUM(oi.quantity) {SALES} JOIN products AS p ON p.product_id = oi.product_id "
    "WHERE o.status = 'completed' GROUP BY p.category_id",
    "lr02": f"SELECT SUM({REVENUE}) {COMPLETED} AND o.channel = 'web' AND strftime('%Y', o.order_date) = '2025'",
    "lr03": "SELECT COUNT(*) FROM orders WHERE status = 'completed' AND strftime('%Y', order_date) = '2024'",
    "lr04": f"SELECT ROUND(AVG(oi.discount * 100), 2) {COMPLETED}",
    "lr05": f"SELECT SUM({REVENUE}) {SALES} JOIN products AS p ON p.product_id = oi.product_id "
    "WHERE o.status = 'completed' AND strftime('%Y', o.order_date) = '2025' GROUP BY p.supplier_id",
    "lr06": f"SELECT SUM(oi.quantity) {SALES} JOIN products AS p ON p.product_id = oi.product_id "
    "WHERE o.status = 'completed' AND p.name = 'Four-Season Expedition Tent'",
    "lr07": "SELECT COUNT(*) FROM orders WHERE status = 'cancelled' AND strftime('%Y', order_date) = '2025'",
    "lr08": "SELECT s.name, COUNT(*) FROM products AS p JOIN suppliers AS s ON s.supplier_id = p.supplier_id "
    "GROUP BY s.supplier_id, s.name",
}


@pytest.fixture(scope="module")
def legacy(tmp_path_factory):
    path = tmp_path_factory.mktemp("legacy") / "legacy.db"
    build_sqlite(path)
    settings = Settings(dataset="legacy")
    return components_for(ReadOnlyExecutor.for_sqlite(path, settings.max_rows, settings.timeout_seconds), settings)


def test_question_set_shape():
    assert len(LEGACY) == 21
    assert len({q.id for q in LEGACY}) == 21
    assert sum(q.expected == "unanswerable" for q in LEGACY) == 3


def test_every_legacy_gold_query_is_usable(legacy):
    assert harness_check(legacy.guard, legacy.executor, LEGACY) == []


@pytest.mark.parametrize("question_id", sorted(STORE_EQUIVALENTS))
def test_gold_answer_matches_the_clean_store(legacy, components, question_id):
    question = BY_ID[question_id]
    gold = legacy.executor.run(question.gold_sql, max_rows=10_000).rows
    store = components.executor.run(STORE_EQUIVALENTS[question_id], max_rows=10_000).rows
    assert results_match(store, gold, ordered=question.ordered), (gold, store)


def test_holdout_is_usable_and_unseen(legacy):
    assert len(HOLDOUT) == 10 and sum(q.expected == "unanswerable" for q in HOLDOUT) == 1
    assert harness_check(legacy.guard, legacy.executor, HOLDOUT) == []
    assert not {q.question for q in HOLDOUT} & {q.question for q in LEGACY}


@pytest.mark.parametrize("question_id", sorted(HOLDOUT_STORE_EQUIVALENTS))
def test_holdout_gold_answer_matches_the_clean_store(legacy, components, question_id):
    question = HOLDOUT_BY_ID[question_id]
    gold = legacy.executor.run(question.gold_sql, max_rows=10_000).rows
    store = components.executor.run(HOLDOUT_STORE_EQUIVALENTS[question_id], max_rows=10_000).rows
    assert results_match(store, gold, ordered=question.ordered), (gold, store)


def test_second_holdout_is_usable_and_unseen(legacy):
    assert len(HOLDOUT2) == 9 and sum(q.expected == "unanswerable" for q in HOLDOUT2) == 1
    assert harness_check(legacy.guard, legacy.executor, HOLDOUT2) == []
    seen = {q.question for q in LEGACY} | {q.question for q in HOLDOUT}
    assert not {q.question for q in HOLDOUT2} & seen
    assert set(HOLDOUT2_STORE_EQUIVALENTS) == {q.id for q in HOLDOUT2 if q.expected == "answer"}


@pytest.mark.parametrize("question_id", sorted(HOLDOUT2_STORE_EQUIVALENTS))
def test_second_holdout_gold_answer_matches_the_clean_store(legacy, components, question_id):
    question = HOLDOUT2_BY_ID[question_id]
    gold = legacy.executor.run(question.gold_sql, max_rows=10_000).rows
    store = components.executor.run(HOLDOUT2_STORE_EQUIVALENTS[question_id], max_rows=10_000).rows
    assert results_match(store, gold, ordered=question.ordered), (gold, store)


def test_every_answerable_question_without_a_store_equivalent_is_listed():
    # Only the currency question has no counterpart in the clean store, which has no exchange rates.
    answerable = {q.id for q in LEGACY if q.expected == "answer"}
    assert answerable - set(STORE_EQUIVALENTS) == {"l16"}


def test_traps_change_the_answer(legacy):
    """Forgetting a trap must give a different result, or the question would not test it."""
    run = lambda sql: legacy.executor.run(sql, max_rows=10_000).rows  # noqa: E731
    with_test_accounts = run(BY_ID["l02"].gold_sql.replace(" AND c.del_flg = 'N'", ""))
    assert not results_match(run(BY_ID["l02"].gold_sql), with_test_accounts)
    header_total = run("SELECT AVG(tot_amt) FROM so_hdr WHERE sts = 'C'")
    assert not results_match(run(BY_ID["l05"].gold_sql), header_total)
    top_with_tests = run(BY_ID["l06"].gold_sql.replace(" AND c.del_flg = 'N'", ""))
    assert any("TEST" in str(row[0]) for row in top_with_tests)


def test_euro_conversion_uses_a_rate_for_every_order(legacy):
    """Every 2025 order must find its month's EUR rate, or the euro total would silently drop orders."""
    missing = legacy.executor.run(
        "SELECT COUNT(*) FROM so_hdr AS h LEFT JOIN fx_rt AS f ON f.ccy = 'EUR' AND f.eff_dt = h.so_dt / 100 * 100 + 1 "
        "WHERE h.so_dt BETWEEN 20250101 AND 20251231 AND f.eff_dt IS NULL"
    ).rows
    assert missing == [(0,)]


def test_retrieval_finds_the_order_tables_for_sales_questions(legacy):
    context = legacy.retriever.retrieve("What were our net sales in 2025, in USD?")
    assert {"so_hdr", "so_ln"} <= set(context.table_names)


@pytest.mark.parametrize(
    "question",
    [
        "How many units of Footwear items were sold in completed orders?",  # so_hdr arrives only as so_ln's companion
        "What is the return rate for each sales channel?",
        "What were net sales through the mobile app in 2024, in USD?",
    ],
)
def test_order_questions_always_bring_the_customer_table(legacy, question):
    """The soft-delete rule lives in cust_mst, so every prompt with order headers must include it."""
    names = set(legacy.retriever.retrieve(question).table_names)
    if "so_hdr" in names:
        assert "cust_mst" in names


def test_legacy_prompt_shows_the_soft_delete_rule(legacy):
    from chatdb.generation import build_sql_prompt

    question = "How many units has each vendor sold in completed orders?"
    prompt = build_sql_prompt(question, legacy.retriever.retrieve(question), "", [])
    assert "<rules>" in prompt and "- cust_mst: Accounts with del_flg = 'Y'" in prompt


def test_store_prompt_has_no_rules_block(components):
    """The store declares no rules, so its prompt is exactly what earlier evals measured."""
    from chatdb.generation import build_sql_prompt

    for question in ("What is the total revenue for each product category?", "How many customers do we have?"):
        assert "<rules>" not in build_sql_prompt(question, components.retriever.retrieve(question), "", [])


def test_store_dataset_is_unchanged(components):
    # The default dataset still points at the clean store schema and questions.
    assert set(components.tables) == {"customers", "suppliers", "categories", "products", "orders", "order_items", "reviews"}
    assert get_dataset("store").questions_path.name == "questions.json"
