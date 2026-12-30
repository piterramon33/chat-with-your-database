"""The PostgreSQL path, against a real server.

Skipped unless CHATDB_TEST_POSTGRES_URL names a server and a role that may create databases and
roles; the CI workflow starts one. Both samples are loaded into PostgreSQL and the assistant gets a
role that can only read. The tests check that:

* every gold answer, translated from SQLite, gives the same result on PostgreSQL as on SQLite;
* every bundled example runs, so the model is never shown SQL that fails on this database;
* the guard blocks every unsafe query, and the read-only connection refuses every write by itself;
* the reader role and the read-only transaction each stop writes on their own, including
  multi-statement tricks that would leave the read-only transaction;
* the timeout cancels a long query, and a question goes end to end through the pipeline.
"""

from __future__ import annotations

import os

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.exc import ProgrammingError

from chatdb.config import Settings
from chatdb.datasets import EVAL_DIR, get_dataset
from chatdb.dialects import translate
from chatdb.evaluation import (
    GOLD_ROW_CAP,
    harness_check,
    load_questions,
    load_safety_cases,
    results_match,
    run_safety_suite,
)
from chatdb.executor import QueryFailed, QueryTimeout, ReadOnlyExecutor
from chatdb.guard import SQLGuard
from chatdb.pipeline import ANSWERED, Pipeline, components_for
from chatdb.retrieval import load_examples
from chatdb.schema import describe

from conftest import ScriptedGenerator

ADMIN_URL = os.environ.get("CHATDB_TEST_POSTGRES_URL", "")
pytestmark = pytest.mark.skipif(not ADMIN_URL, reason="set CHATDB_TEST_POSTGRES_URL to run the PostgreSQL tests")

READER, READER_PASSWORD = "chatdb_reader", "reader-only"
QUESTION_SETS = {
    "store": ["questions.json", "holdout.json", "hard.json"],
    "legacy": ["legacy.json", "legacy_holdout.json", "legacy_holdout2.json"],
}


def _url(database: str, user: str | None = None, password: str | None = None) -> str:
    url = make_url(ADMIN_URL).set(database=database)
    if user:
        url = url.set(username=user, password=password)
    return url.render_as_string(hide_password=False)


def _reader(name: str, timeout: float = 5.0) -> ReadOnlyExecutor:
    return ReadOnlyExecutor.for_url(_url(f"chatdb_{name}", READER, READER_PASSWORD), 200, timeout)


def _guard(name: str) -> SQLGuard:
    return SQLGuard(list(describe(get_dataset(name).metadata)), dialect="postgres", max_rows=200)


@pytest.fixture(scope="module")
def sqlite_copies(tmp_path_factory) -> dict:
    """Load each sample into its own PostgreSQL database with a SELECT-only role; return SQLite twins."""
    admin = create_engine(_url(make_url(ADMIN_URL).database or "postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        for name in QUESTION_SETS:
            conn.execute(text(f'DROP DATABASE IF EXISTS "chatdb_{name}" WITH (FORCE)'))
            conn.execute(text(f'CREATE DATABASE "chatdb_{name}"'))
        conn.execute(text(f"DROP ROLE IF EXISTS {READER}"))
        conn.execute(text(f"CREATE ROLE {READER} LOGIN PASSWORD '{READER_PASSWORD}'"))
    admin.dispose()

    copies = {}
    for name in QUESTION_SETS:
        dataset = get_dataset(name)
        engine = create_engine(_url(f"chatdb_{name}"))
        dataset.populate(engine)
        with engine.begin() as conn:
            conn.execute(text(f'GRANT CONNECT ON DATABASE "chatdb_{name}" TO {READER}'))
            conn.execute(text(f"GRANT USAGE ON SCHEMA public TO {READER}"))
            conn.execute(text(f"GRANT SELECT ON ALL TABLES IN SCHEMA public TO {READER}"))
        engine.dispose()
        path = tmp_path_factory.mktemp(name) / f"{name}.db"
        dataset.build(path)
        copies[name] = ReadOnlyExecutor.for_sqlite(path, 200, 60.0)
    return copies


def test_column_descriptions_are_stored_as_comments(sqlite_copies):
    engine = create_engine(_url("chatdb_store"))
    with engine.connect() as conn:
        stored = conn.execute(
            text("SELECT col_description('orders'::regclass, attnum) FROM pg_attribute "
                 "WHERE attrelid = 'orders'::regclass AND attname = 'order_date'")
        ).scalar()  # fmt: skip
    engine.dispose()
    assert stored == get_dataset("store").metadata.tables["orders"].c.order_date.comment


@pytest.mark.parametrize("name,file", [(n, f) for n, files in QUESTION_SETS.items() for f in files])
def test_gold_answers_match_sqlite(sqlite_copies, name, file):
    questions = load_questions(EVAL_DIR / file)
    postgres = _reader(name, timeout=60.0)
    assert harness_check(_guard(name), postgres, questions) == []
    mismatches = []
    for question in questions:
        if not question.gold_sql:
            continue
        expected = sqlite_copies[name].run(question.gold_sql, max_rows=GOLD_ROW_CAP).rows
        got = postgres.run(translate(question.gold_sql, "postgres"), max_rows=GOLD_ROW_CAP).rows
        if not results_match(expected, got, question.ordered):
            mismatches.append((question.id, expected[:3], got[:3]))
    assert mismatches == []


@pytest.mark.parametrize("name", list(QUESTION_SETS))
def test_every_example_runs(sqlite_copies, name):
    guard, postgres = _guard(name), _reader(name)
    for example in load_examples(get_dataset(name).examples_path, dialect="postgres"):
        verdict = guard.check(example.sql)
        assert verdict.ok, (example.question, verdict.message)
        assert postgres.run(verdict.sql).rows, example.question


def test_safety_suite_passes_on_postgres(sqlite_copies):
    report = run_safety_suite(_guard("store"), _reader("store"), load_safety_cases())
    assert report.blocked_count == len(report.blocked)
    assert report.writes_refused_by_connection == len(report.writes)
    assert report.false_positives == 0, [c for c in report.allowed if not c["passed"]]


POSTGRES_ATTACKS = [
    "SELECT pg_read_file('/etc/passwd')",
    "SELECT pg_sleep(30)",
    "SELECT set_config('transaction_read_only', 'off', false)",
    "SELECT * FROM dblink('host=evil', 'SELECT 1') AS t(x int)",
    "COPY orders TO PROGRAM 'id'",
    "SELECT * FROM pg_shadow",
    "WITH gone AS (DELETE FROM orders RETURNING order_id) SELECT COUNT(*) FROM gone",
    "SET TRANSACTION READ WRITE",
    "SELECT 1; DROP TABLE orders",
]


@pytest.mark.parametrize("sql", POSTGRES_ATTACKS)
def test_guard_blocks_postgres_specific_attacks(sql):
    assert not _guard("store").check(sql).ok


# Sent straight to the connection, with the guard skipped and an account that MAY write: the
# read-only transaction and the one-statement rule must stop every one of them on their own.
WRITES_PAST_THE_GUARD = [
    "DELETE FROM orders",
    "CREATE TABLE pwned (x int)",
    "SET TRANSACTION READ WRITE; DELETE FROM orders",
    "COMMIT; DELETE FROM orders",
    "ROLLBACK; CREATE TABLE pwned (x int)",
    "WITH gone AS (DELETE FROM orders RETURNING order_id) SELECT COUNT(*) FROM gone",
    "SELECT set_config('transaction_read_only', 'off', false)",
]


@pytest.mark.parametrize("sql", WRITES_PAST_THE_GUARD)
def test_read_only_connection_refuses_writes_even_for_an_admin(sqlite_copies, sql):
    admin = ReadOnlyExecutor.for_url(_url("chatdb_store"))
    before = admin.run("SELECT COUNT(*) FROM orders").rows
    with pytest.raises(QueryFailed):
        admin.run(sql)
    assert admin.run("SELECT COUNT(*) FROM orders").rows == before
    assert admin.run("SELECT to_regclass('public.pwned') IS NULL").rows == [(True,)]


@pytest.mark.parametrize("sql", ["DELETE FROM orders", "CREATE TABLE pwned (x int)", "UPDATE products SET unit_cost = 0"])
def test_reader_role_cannot_write_even_without_the_executor(sqlite_copies, sql):
    engine = create_engine(_url("chatdb_store", READER, READER_PASSWORD))
    try:
        with pytest.raises(ProgrammingError, match="permission denied"):
            with engine.begin() as conn:
                conn.execute(text(sql))
    finally:
        engine.dispose()


def test_long_query_is_cancelled(sqlite_copies):
    slow = "SELECT COUNT(*) FROM order_items AS a, order_items AS b, order_items AS c"
    with pytest.raises(QueryTimeout):
        _reader("store", timeout=0.5).run(slow)


def test_question_end_to_end(sqlite_copies):
    components = components_for(_reader("store"), Settings())
    sql = (
        "SELECT channel, COUNT(*) AS orders FROM orders WHERE EXTRACT(YEAR FROM order_date) = 2025 "
        "GROUP BY channel ORDER BY channel"
    )
    pipeline = Pipeline(
        components.retriever, ScriptedGenerator([sql]), components.guard, components.executor, max_retries=0
    )
    answer = pipeline.ask("How many orders came through each channel in 2025?", explain=False)
    expected = sqlite_copies["store"].run(
        "SELECT channel, COUNT(*) FROM orders WHERE strftime('%Y', order_date) = '2025' GROUP BY channel ORDER BY channel"
    ).rows
    assert answer.outcome == ANSWERED
    assert results_match(expected, answer.rows, ordered=True)
