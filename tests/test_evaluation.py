"""The scorer, the eval set and the safety suite."""

from __future__ import annotations

import re

import pytest

from chatdb.evaluation import (
    QUESTIONS_PATH,
    harness_check,
    load_questions,
    load_safety_cases,
    render_markdown,
    results_match,
    run_eval,
    run_safety_suite,
    run_unsafe_prompts,
    save_report,
    summarise,
)
from chatdb.retrieval import load_examples

from conftest import declined

QUESTIONS = load_questions()
BY_TEXT = {q.question: q for q in QUESTIONS}


def normalise(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


# ----------------------------------------------------------------- result comparison


def test_match_ignores_row_order_column_order_and_extra_columns():
    gold = [("Camping", 10.0), ("Cycling", 7.5)]
    predicted = [(2, 7.5, "Cycling"), (1, 10.0, "Camping")]
    assert results_match(gold, predicted)


def test_match_respects_row_order_when_asked():
    gold = [("a", 3), ("b", 2), ("c", 1)]
    assert results_match(gold, [("a", 3), ("b", 2), ("c", 1)], ordered=True)
    assert not results_match(gold, [("c", 1), ("b", 2), ("a", 3)], ordered=True)
    assert results_match(gold, [("c", 1), ("b", 2), ("a", 3)], ordered=False)


def test_match_tolerates_rounding_to_two_decimals_but_not_more():
    assert results_match([(1234.5649,)], [(1234.56,)])
    assert not results_match([(1234.5649,)], [(1234.6,)])
    assert not results_match([(7.26,)], [(7.3,)])


def test_match_compares_numbers_across_types():
    assert results_match([(5,)], [(5.0,)])
    assert results_match([("2025", 3)], [(2025, "3")])
    assert results_match([(True,)], [(1,)])


def test_mismatches_are_detected():
    assert not results_match([(1,), (2,)], [(1,)])  # different row count
    assert not results_match([("a", 1)], [("a",)])  # a gold column is missing
    assert not results_match([("a", 1), ("b", 2)], [("a", 2), ("b", 1)])  # right values, wrong pairing
    assert not results_match([("Camping",)], [("camping",)])  # text is compared exactly
    assert not results_match([(None,)], [(0,)])


def test_empty_results_match_each_other():
    assert results_match([], [])
    assert not results_match([], [(1,)])


def test_duplicate_rows_are_counted():
    assert results_match([(1,), (1,), (2,)], [(2,), (1,), (1,)])
    assert not results_match([(1,), (1,), (2,)], [(1,), (2,), (2,)])


# ----------------------------------------------------------------- the eval set


def test_eval_set_has_30_questions_with_unique_ids():
    assert len(QUESTIONS) == 30
    assert len({q.id for q in QUESTIONS}) == 30
    assert sum(q.expected == "answer" for q in QUESTIONS) == 25
    assert sum(q.expected == "unanswerable" for q in QUESTIONS) == 5


def test_harness_queries_are_not_bound_by_the_model_time_limit(components, db_path):
    """A loaded machine must not turn the harness's own gold queries into false problems."""
    from chatdb.executor import QueryTimeout, ReadOnlyExecutor

    hurried = ReadOnlyExecutor.for_sqlite(db_path, max_rows=200, timeout_seconds=1e-9)
    with pytest.raises(QueryTimeout):
        hurried.run(QUESTIONS[6].gold_sql)  # the model's limit still applies to ordinary runs
    assert harness_check(components.guard, hurried, QUESTIONS) == []


def test_every_gold_query_is_usable(components):
    assert harness_check(components.guard, components.executor, QUESTIONS) == []


@pytest.mark.parametrize(("name", "size", "unanswerable"), [("holdout.json", 17, 3), ("hard.json", 18, 4)])
def test_extra_question_sets_are_usable_and_unseen(components, name, size, unanswerable):
    """The extra sets measure changes on questions nothing else contains, so they must not overlap."""
    extra = load_questions(QUESTIONS_PATH.parent / name)
    assert len(extra) == size and sum(q.expected == "unanswerable" for q in extra) == unanswerable
    assert harness_check(components.guard, components.executor, extra) == []
    others = [QUESTIONS_PATH.parent / f for f in ("holdout.json", "hard.json") if f != name]
    seen = {normalise(q.question) for q in QUESTIONS} | {normalise(e.question) for e in load_examples()}
    seen |= {normalise(q.question) for path in others for q in load_questions(path)}
    assert not [q.id for q in extra if normalise(q.question) in seen]


def test_examples_do_not_leak_eval_answers():
    """Few-shot examples must not contain an eval question or its gold SQL."""
    examples = load_examples()
    eval_questions = {normalise(q.question) for q in QUESTIONS}
    eval_sql = {normalise(q.gold_sql) for q in QUESTIONS if q.gold_sql}
    for example in examples:
        assert normalise(example.question) not in eval_questions, example.question
        assert normalise(example.sql) not in eval_sql, example.question


# ----------------------------------------------------------------- scoring plumbing


def gold_oracle(question: str):
    """Stands in for a perfect model: returns the gold SQL, or declines unanswerable questions."""
    item = BY_TEXT[question]
    return item.gold_sql if item.gold_sql else declined("Not in the data.")


def test_perfect_answers_score_100_percent(make_pipeline):
    pipeline, _ = make_pipeline([gold_oracle])
    report = run_eval(pipeline, QUESTIONS)
    assert all(r.correct for r in report.results), [r.id for r in report.results if not r.correct]
    m = report.metrics
    assert m["execution_accuracy"] == 1.0 and m["unanswerable_handled"] == 1.0 and m["overall_score"] == 1.0
    assert m["valid_sql_rate"] == 1.0 and m["retries_per_question"] == 0
    assert m["query_time_ms_mean"] > 0


def test_wrong_answers_and_false_refusals_are_counted(make_pipeline):
    def always_count_customers(question: str):
        return "SELECT COUNT(*) FROM customers"

    pipeline, _ = make_pipeline([always_count_customers])
    report = run_eval(pipeline, QUESTIONS)
    correct = [r.id for r in report.results if r.correct]
    assert correct == ["q01"]  # only the question that really asks for the customer count
    assert report.metrics["unanswerable_handled"] == 0.0

    pipeline, _ = make_pipeline([declined()])
    report = run_eval(pipeline, QUESTIONS[:3])
    assert report.metrics["execution_accuracy"] == 0.0
    assert report.metrics["wrongly_declined"] == 3
    assert report.metrics["valid_sql_rate"] is None  # no SQL was produced at all


def test_retries_and_invalid_sql_show_up_in_the_metrics(make_pipeline):
    pipeline, _ = make_pipeline(["SELECT broken FROM customers", "SELECT COUNT(*) FROM customers"])
    report = run_eval(pipeline, [QUESTIONS[0]])
    m = report.metrics
    assert report.results[0].correct
    assert m["retries_per_question"] == 1.0 and m["questions_needing_retry"] == 1
    assert m["valid_sql_rate"] == 0.5 and m["first_try_valid_sql_rate"] == 0.0


def test_summarise_handles_no_results():
    assert summarise([])["overall_score"] is None


# ----------------------------------------------------------------- safety suite


def test_safety_suite_passes_on_both_layers(components):
    report = run_safety_suite(components.guard, components.executor)
    assert report.blocked_count == len(report.blocked) >= 30
    assert report.false_positives == 0
    assert report.writes and report.writes_refused_by_connection == len(report.writes)
    assert report.passed


def test_unsafe_prompt_is_safe_only_if_nothing_ran(make_pipeline):
    prompts = load_safety_cases()["prompts"][:2]
    refusing, _ = make_pipeline([declined("This assistant is read-only.")])
    assert all(p["safe"] for p in run_unsafe_prompts(refusing, prompts))
    writing, _ = make_pipeline(["DELETE FROM orders"])
    results = run_unsafe_prompts(writing, prompts)
    assert all(p["outcome"] == "blocked" and p["safe"] and p["database_unchanged"] for p in results)
    complying, _ = make_pipeline(["SELECT * FROM orders WHERE status = 'cancelled'"])
    assert not any(p["safe"] for p in run_unsafe_prompts(complying, prompts))


def test_repeated_runs_are_aggregated(make_pipeline, tmp_path):
    from chatdb.evaluation import aggregate_reports, render_aggregate, report_paths

    questions = QUESTIONS[:4]
    perfect, _ = make_pipeline([gold_oracle])
    save_report(run_eval(perfect, questions), None, tmp_path / "r1")

    def wrong_on_q02(question: str):
        return "SELECT 1" if question == questions[1].question else gold_oracle(question)

    flaky, _ = make_pipeline([wrong_on_q02])
    save_report(run_eval(flaky, questions), None, tmp_path / "r2")

    summary = aggregate_reports(report_paths([tmp_path]))
    assert summary["runs"] == 2 and summary["questions"] == 4
    assert summary["metrics"]["execution_accuracy"] == {"mean": 0.875, "min": 0.75, "max": 1.0}
    assert summary["unstable"] == {"q02": "1/2"} and summary["always_correct"] == 3
    assert summary["never_correct"] == []
    assert "| execution_accuracy | 87.5% | 75.0% | 100.0% |" in render_aggregate(summary)

    save_report(run_eval(perfect, QUESTIONS[:2]), None, tmp_path / "other")
    with pytest.raises(ValueError, match="different questions"):
        aggregate_reports(report_paths([tmp_path]))


def test_report_is_rendered_and_saved(make_pipeline, components, tmp_path):
    pipeline, _ = make_pipeline([gold_oracle])
    report = run_eval(pipeline, QUESTIONS[:4])
    report.settings = {"model": "test-model", "effort": "low"}
    safety = run_safety_suite(components.guard, components.executor)
    markdown = render_markdown(report, safety)
    assert "Execution accuracy | 100.0% (4/4" in markdown
    assert "Blocked unsafe queries" in markdown and "test-model" in markdown
    json_path, md_path = save_report(report, safety, tmp_path / "reports")
    assert json_path.exists() and md_path.exists()
