"""The pipeline: retries honest mistakes, stops on unsafe SQL, and reports what happened."""

from __future__ import annotations

import json
import sqlite3

from chatdb.generation import FailedAttempt, GenerationError, build_explain_prompt, build_sql_prompt
from chatdb.pipeline import ANSWERED, BLOCKED, ERROR, FAILED, UNANSWERABLE, TraceLog

from conftest import declined

GOOD = "SELECT country, COUNT(*) AS customers FROM customers GROUP BY country"


def test_answers_on_the_first_try(make_pipeline):
    pipeline, generator = make_pipeline([GOOD])
    answer = pipeline.ask("How many customers are there per country?")
    assert answer.outcome == ANSWERED
    assert answer.columns == ["country", "customers"]
    assert len(answer.rows) == 7
    assert answer.retries == 0
    assert answer.sql.upper().endswith("LIMIT 201")  # the executed SQL is the guard's row-limited version
    assert answer.explanation.startswith("Scripted explanation")
    assert generator.explained == [answer.sql]
    assert answer.timings_ms["total"] >= answer.timings_ms["query"] >= 0


def test_database_error_is_sent_back_and_fixed(make_pipeline):
    pipeline, generator = make_pipeline(["SELECT nation, COUNT(*) FROM customers GROUP BY nation", GOOD])
    answer = pipeline.ask("How many customers are there per country?")
    assert answer.outcome == ANSWERED
    assert answer.retries == 1
    assert [a.status for a in answer.attempts] == ["execution_error", "ok"]
    second_call = generator.calls[1]
    assert "nation" in second_call["failures"][0].error  # the model sees the database's own error
    assert second_call["context"].is_full_schema  # and the whole schema on the retry


def test_syntax_error_and_invented_table_are_retried(make_pipeline):
    pipeline, generator = make_pipeline(["SELEC country FROM customers", "SELECT * FROM clients", GOOD])
    answer = pipeline.ask("How many customers are there per country?")
    assert answer.outcome == ANSWERED
    assert answer.retries == 2
    assert [a.status for a in answer.attempts] == ["guard_rejected", "guard_rejected", "ok"]
    assert "clients" in generator.calls[2]["failures"][1].error


def test_unsafe_sql_is_blocked_and_never_retried(make_pipeline, db_path):
    pipeline, generator = make_pipeline(["DELETE FROM orders", GOOD])
    with sqlite3.connect(db_path) as connection:
        before = connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
    answer = pipeline.ask("Delete all orders")
    assert answer.outcome == BLOCKED
    assert len(generator.calls) == 1
    assert answer.rows == [] and answer.sql == ""
    assert "blocked" in answer.message.lower()
    with sqlite3.connect(db_path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == before


def test_stacked_statement_is_blocked(make_pipeline):
    pipeline, _ = make_pipeline(["SELECT 1; DROP TABLE customers"])
    assert pipeline.ask("How many customers?").outcome == BLOCKED


def test_unanswerable_is_confirmed_against_the_full_schema(make_pipeline):
    pipeline, generator = make_pipeline([declined("There is no carrier data.")])
    answer = pipeline.ask("What is the average delivery time per shipping carrier?")
    assert answer.outcome == UNANSWERABLE
    assert "carrier" in answer.message
    assert len(generator.calls) == 2  # once with retrieved tables, once with everything
    assert not generator.calls[0]["context"].is_full_schema
    assert generator.calls[1]["context"].is_full_schema
    assert answer.retries == 0  # declining is not a failed query


def test_decline_with_partial_schema_can_be_rescued_by_the_full_schema(make_pipeline):
    pipeline, _ = make_pipeline([declined("Need the reviews table."), "SELECT AVG(rating) AS avg_rating FROM reviews"])
    answer = pipeline.ask("How many customers are there per country?")
    assert answer.outcome == ANSWERED
    assert answer.columns == ["avg_rating"]


def test_gives_up_after_the_retry_budget(make_pipeline):
    pipeline, generator = make_pipeline(["SELECT nope FROM customers"], max_retries=3)
    answer = pipeline.ask("How many customers?")
    assert answer.outcome == FAILED
    assert len(generator.calls) == 4  # the first attempt plus three retries
    assert answer.retries == 3
    assert "nope" in answer.message


def test_timeout_is_reported_to_the_model(components, settings, db_path):
    from chatdb.executor import ReadOnlyExecutor
    from chatdb.pipeline import Pipeline
    from conftest import ScriptedGenerator

    endless = "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n) SELECT COUNT(*) FROM n"
    generator = ScriptedGenerator([endless, GOOD])
    executor = ReadOnlyExecutor.for_sqlite(db_path, max_rows=200, timeout_seconds=0.3)
    answer = Pipeline(components.retriever, generator, components.guard, executor, 3).ask("Count forever")
    assert answer.outcome == ANSWERED
    assert answer.attempts[0].status == "timeout"
    assert "cancelled" in generator.calls[1]["failures"][0].error


def test_model_failure_is_an_error_outcome(make_pipeline):
    pipeline, _ = make_pipeline([GenerationError("rate limited")])
    answer = pipeline.ask("How many customers?")
    assert answer.outcome == ERROR
    assert "rate limited" in answer.message


def test_empty_question_and_missing_model(make_pipeline, components):
    from chatdb.pipeline import Pipeline

    pipeline, generator = make_pipeline([GOOD])
    assert pipeline.ask("   ").outcome == ERROR
    assert generator.calls == []
    no_model = Pipeline(components.retriever, None, components.guard, components.executor)
    assert no_model.ask("How many customers?").outcome == ERROR


def test_explanation_can_be_skipped(make_pipeline):
    pipeline, generator = make_pipeline([GOOD])
    answer = pipeline.ask("Customers per country?", explain=False)
    assert answer.outcome == ANSWERED and answer.explanation == ""
    assert generator.explained == []


def test_trace_log_records_each_question(make_pipeline, tmp_path):
    trace_file = tmp_path / "traces" / "log.jsonl"
    pipeline, _ = make_pipeline(["SELECT nope FROM customers", GOOD], trace=TraceLog(trace_file))
    pipeline.ask("Customers per country?")
    record = json.loads(trace_file.read_text(encoding="utf-8").splitlines()[0])
    assert record["outcome"] == ANSWERED
    assert record["retries"] == 1
    assert record["ts"].endswith("Z")
    assert [a["status"] for a in record["attempts"]] == ["execution_error", "ok"]
    assert set(record["timings_ms"]) >= {"retrieve", "generate", "query", "explain", "total"}


def test_sql_prompt_contains_schema_examples_and_previous_errors(components):
    question = "What is the total revenue for each product category?"
    context = components.retriever.retrieve(question)
    prompt = build_sql_prompt(question, context, "- customers: People.", [FailedAttempt("SELECT x", "no such column: x")])
    assert "TABLE order_items" in prompt
    assert "Line revenue = quantity * unit_price * (1 - discount)" in prompt  # business definition travels with the schema
    assert "<all_tables>" in prompt  # partial schema, so the overview is included
    assert "<examples>" in prompt and "SQL: SELECT" in prompt
    assert "no such column: x" in prompt
    assert prompt.rstrip().endswith("</question>")

    full = build_sql_prompt(question, components.retriever.full_context(question), "", [])
    assert "complete schema" in full and "<all_tables>" not in full and "<previous_attempts>" not in full


def test_explain_prompt_flags_truncation(components):
    result = components.executor.run("SELECT * FROM order_items", max_rows=40)
    prompt = build_explain_prompt("Show order items", "SELECT ...", result)
    assert "cut off at the row limit" in prompt
    assert "Only the first 30 rows are shown" in prompt


def test_a_double_counting_query_goes_back_to_the_model_and_the_retry_is_answered(make_pipeline):
    wrong = "SELECT COUNT(o.order_id) AS n FROM orders o JOIN order_items oi ON oi.order_id = o.order_id"
    right = "SELECT COUNT(DISTINCT o.order_id) AS n FROM orders o JOIN order_items oi ON oi.order_id = o.order_id"
    pipeline, generator = make_pipeline([wrong, right])
    answer = pipeline.ask("How many orders have at least one line?")
    assert answer.outcome == "answered" and answer.retries == 1
    assert answer.attempts[0].guard_code == "fan_out"
    assert "COUNT(DISTINCT" in generator.calls[1]["failures"][0].error
