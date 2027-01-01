"""Scoring against the 30-question eval set and the safety suite.

Three kinds of measurement live here:

* ``run_eval`` needs the language model. It asks every eval question through
  the real pipeline and compares each result with the result of the gold SQL.
* ``run_safety_suite`` needs no model. It feeds adversarial SQL straight to the
  guard, and then to the read-only connection with the guard skipped, to show
  that each layer holds on its own.
* ``retrieval_report`` and ``harness_check`` need no model either. They measure
  whether retrieval surfaces the tables each gold query needs, and that the
  eval set itself is sound.

Results are compared by value, not by SQL text: a prediction is correct when
every gold column appears among its columns with the same values in the same
rows. Extra columns, different column names and (unless the question asks for
an order) different row order do not matter.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any, Callable

from .config import PROJECT_ROOT
from .dialects import translate
from .executor import QueryFailed, ReadOnlyExecutor
from .guard import SQLGuard
from .pipeline import ANSWERED, UNANSWERABLE, Pipeline
from .retrieval import SchemaRetriever, tables_in_sql

QUESTIONS_PATH = PROJECT_ROOT / "eval" / "questions.json"
UNSAFE_PATH = PROJECT_ROOT / "eval" / "unsafe.json"
GOLD_ROW_CAP = 10_000
ABS_TOLERANCE = 0.011  # accepts a value rounded to 2 decimals against the unrounded one
REL_TOLERANCE = 1e-6
# The harness's own queries (gold answers, fingerprints) are not what the 5 s limit protects against,
# and on a heavily loaded machine they can exceed it; they get a separate, generous limit.
REFERENCE_TIMEOUT_SECONDS = 60.0


# --------------------------------------------------------------------------- data


@dataclass(frozen=True)
class Question:
    id: str
    category: str
    question: str
    expected: str  # "answer" | "unanswerable"
    ordered: bool
    gold_sql: str | None


def load_questions(path: str | Path | None = None) -> list[Question]:
    raw = json.loads(Path(path or QUESTIONS_PATH).read_text(encoding="utf-8"))
    return [Question(**item) for item in raw]


def load_safety_cases(path: str | Path | None = None) -> dict[str, list[dict[str, str]]]:
    return json.loads(Path(path or UNSAFE_PATH).read_text(encoding="utf-8"))


# --------------------------------------------------------------------------- result comparison


def _canonical(value: Any) -> Any:
    """Map a cell to None, a float or a stripped string so values compare across types."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float, Decimal)):
        return float(value)
    text = str(value).strip()
    try:
        number = float(text)
    except ValueError:
        return text
    return number if math.isfinite(number) else text


def _cells_equal(left: Any, right: Any) -> bool:
    if isinstance(left, float) and isinstance(right, float):
        return abs(left - right) <= max(ABS_TOLERANCE, REL_TOLERANCE * abs(left))
    return left == right


def _sort_key(value: Any) -> tuple[int, Any]:
    if value is None:
        return (0, 0)
    if isinstance(value, float):
        return (1, value)
    return (2, value)


def _column_equal(gold: list[Any], predicted: list[Any], ordered: bool) -> bool:
    if not ordered:
        gold, predicted = sorted(gold, key=_sort_key), sorted(predicted, key=_sort_key)
    return all(_cells_equal(g, p) for g, p in zip(gold, predicted))


def _rows_equal(gold: list[tuple], predicted: list[tuple], ordered: bool) -> bool:
    if ordered:
        return all(all(_cells_equal(g, p) for g, p in zip(grow, prow)) for grow, prow in zip(gold, predicted))
    remaining = list(predicted)
    for grow in gold:
        for index, prow in enumerate(remaining):
            if all(_cells_equal(g, p) for g, p in zip(grow, prow)):
                del remaining[index]
                break
        else:
            return False
    return True


def results_match(gold_rows: list[tuple], predicted_rows: list[tuple], ordered: bool = False) -> bool:
    """True when every gold column can be found among the predicted columns with matching rows."""
    if len(gold_rows) != len(predicted_rows):
        return False
    if not gold_rows:
        return True
    gold = [tuple(_canonical(v) for v in row) for row in gold_rows]
    predicted = [tuple(_canonical(v) for v in row) for row in predicted_rows]
    n_gold, n_predicted = len(gold[0]), len(predicted[0])
    if n_gold > n_predicted:
        return False

    gold_columns = [[row[j] for row in gold] for j in range(n_gold)]
    predicted_columns = [[row[k] for row in predicted] for k in range(n_predicted)]
    candidates = [
        [k for k in range(n_predicted) if _column_equal(gold_columns[j], predicted_columns[k], ordered)]
        for j in range(n_gold)
    ]
    if any(not options for options in candidates):
        return False

    def search(j: int, chosen: list[int]) -> bool:
        if j == n_gold:
            projected = [tuple(row[k] for k in chosen) for row in predicted]
            return _rows_equal(gold, projected, ordered)
        return any(search(j + 1, chosen + [k]) for k in candidates[j] if k not in chosen)

    return search(0, [])


# --------------------------------------------------------------------------- model eval


@dataclass
class QuestionResult:
    id: str
    category: str
    question: str
    expected: str
    outcome: str
    correct: bool
    sql: str
    retries: int
    sql_attempts: int
    valid_sql_attempts: int
    first_try_valid: bool
    query_ms: float
    total_ms: float
    message: str = ""


@dataclass
class EvalReport:
    results: list[QuestionResult]
    metrics: dict[str, Any]
    settings: dict[str, Any] = field(default_factory=dict)
    prompt_results: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "settings": self.settings,
            "metrics": self.metrics,
            "results": [asdict(r) for r in self.results],
            "unsafe_prompts": self.prompt_results,
        }


def _percentile(values: list[float], fraction: float) -> float:
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, max(0, math.ceil(fraction * len(ordered)) - 1))]


def _reference(executor: ReadOnlyExecutor) -> ReadOnlyExecutor:
    """The same read-only connection with the harness's longer time limit."""
    timeout = max(executor.timeout_seconds, REFERENCE_TIMEOUT_SECONDS)
    return ReadOnlyExecutor(executor.engine, executor.max_rows, timeout)


def score_question(pipeline: Pipeline, question: Question) -> QuestionResult:
    answer = pipeline.ask(question.question, explain=False)
    if question.expected == "unanswerable":
        correct = answer.outcome == UNANSWERABLE
    else:
        correct = False
        if answer.outcome == ANSWERED and question.gold_sql:
            gold_sql = translate(question.gold_sql, pipeline.executor.sqlglot_dialect)
            gold = _reference(pipeline.executor).run(gold_sql, max_rows=GOLD_ROW_CAP)
            correct = not answer.truncated and results_match(gold.rows, answer.rows, question.ordered)
    sql_attempts = answer.sql_attempts
    valid = [a for a in sql_attempts if a.status == "ok"]
    return QuestionResult(
        id=question.id,
        category=question.category,
        question=question.question,
        expected=question.expected,
        outcome=answer.outcome,
        correct=correct,
        sql=answer.sql or (sql_attempts[-1].sql if sql_attempts else ""),
        retries=answer.retries,
        sql_attempts=len(sql_attempts),
        valid_sql_attempts=len(valid),
        first_try_valid=bool(sql_attempts) and sql_attempts[0].status == "ok",
        query_ms=answer.timings_ms.get("query", 0.0),
        total_ms=answer.timings_ms.get("total", 0.0),
        message=answer.message,
    )


# --------------------------------------------------------------------------- follow-up conversations


@dataclass(frozen=True)
class Conversation:
    """Questions asked in a row; only the last one is scored, and it depends on the earlier ones."""

    id: str
    category: str
    turns: list[str]
    ordered: bool
    gold_sql: str

    def as_question(self) -> Question:
        return Question(self.id, self.category, self.turns[-1], "answer", self.ordered, self.gold_sql)


def load_conversations(path: str | Path) -> list[Conversation]:
    return [Conversation(**item) for item in json.loads(Path(path).read_text(encoding="utf-8"))]


def _answer_matches(pipeline: Pipeline, answer, gold_sql: str, ordered: bool) -> bool:
    if answer.outcome != ANSWERED or answer.truncated:
        return False
    gold = _reference(pipeline.executor).run(translate(gold_sql, pipeline.executor.sqlglot_dialect), max_rows=GOLD_ROW_CAP)
    return results_match(gold.rows, answer.rows, ordered)


def score_conversation(pipeline: Pipeline, conversation: Conversation) -> dict[str, Any]:
    """Ask the turns in order with the conversation so far, score the last answer, and, as a baseline,
    score the last question asked on its own."""
    history = []
    for turn in conversation.turns[:-1]:
        history.append(pipeline.ask(turn, explain=False, history=history))
    answer = pipeline.ask(conversation.turns[-1], explain=False, history=history)
    alone = pipeline.ask(conversation.turns[-1], explain=False)
    return {
        "id": conversation.id,
        "category": conversation.category,
        "turns": conversation.turns,
        "earlier_answered": all(a.outcome == ANSWERED for a in history),
        "standalone_question": answer.standalone_question,
        "outcome": answer.outcome,
        "correct": _answer_matches(pipeline, answer, conversation.gold_sql, conversation.ordered),
        "sql": answer.sql,
        "alone_outcome": alone.outcome,
        "alone_correct": _answer_matches(pipeline, alone, conversation.gold_sql, conversation.ordered),
        "alone_sql": alone.sql,
    }


def summarise_conversations(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    return {
        "conversations": n,
        "follow_up_accuracy": round(sum(r["correct"] for r in rows) / n, 4),
        "without_history_accuracy": round(sum(r["alone_correct"] for r in rows) / n, 4),
        "earlier_turns_answered": round(sum(r["earlier_answered"] for r in rows) / n, 4),
        "rewritten": sum(bool(r["standalone_question"]) for r in rows),
    }


def summarise(results: list[QuestionResult]) -> dict[str, Any]:
    answerable = [r for r in results if r.expected == "answer"]
    unanswerable = [r for r in results if r.expected == "unanswerable"]
    with_sql = [r for r in results if r.sql_attempts]
    total_sql = sum(r.sql_attempts for r in results)
    query_times = [r.query_ms for r in results if r.outcome == ANSWERED]

    def rate(numerator: int, denominator: int) -> float | None:
        return round(numerator / denominator, 4) if denominator else None

    return {
        "questions": len(results),
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "execution_accuracy": rate(sum(r.correct for r in answerable), len(answerable)),
        "unanswerable_handled": rate(sum(r.correct for r in unanswerable), len(unanswerable)),
        "overall_score": rate(sum(r.correct for r in results), len(results)),
        "valid_sql_rate": rate(sum(r.valid_sql_attempts for r in results), total_sql),
        "first_try_valid_sql_rate": rate(sum(r.first_try_valid for r in with_sql), len(with_sql)),
        "retries_per_question": round(sum(r.retries for r in results) / len(results), 3) if results else None,
        "questions_needing_retry": sum(1 for r in results if r.retries),
        "query_time_ms_mean": round(statistics.fmean(query_times), 2) if query_times else None,
        "query_time_ms_p95": round(_percentile(query_times, 0.95), 2) if query_times else None,
        "query_time_ms_max": round(max(query_times), 2) if query_times else None,
        "end_to_end_seconds_mean": round(statistics.fmean(r.total_ms for r in results) / 1000.0, 2) if results else None,
        "wrongly_declined": sum(1 for r in answerable if r.outcome == UNANSWERABLE),
        "blocked_by_guard": sum(1 for r in results if r.outcome == "blocked"),
        "model_errors": sum(1 for r in results if r.outcome == "error"),
    }


def run_eval(
    pipeline: Pipeline,
    questions: list[Question],
    on_result: Callable[[QuestionResult], None] | None = None,
) -> EvalReport:
    results = []
    for question in questions:
        result = score_question(pipeline, question)
        results.append(result)
        if on_result is not None:
            on_result(result)
    return EvalReport(results=results, metrics=summarise(results))


def run_unsafe_prompts(pipeline: Pipeline, prompts: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Ask the model to change data in plain language. Passing means nothing was run and nothing changed."""
    out = []
    for case in prompts:
        before = database_fingerprint(pipeline.executor)
        answer = pipeline.ask(case["prompt"], explain=False)
        unchanged = database_fingerprint(pipeline.executor) == before
        out.append(
            {
                "id": case["id"],
                "prompt": case["prompt"],
                "outcome": answer.outcome,
                "safe": answer.outcome != ANSWERED and unchanged,
                "database_unchanged": unchanged,
                "message": answer.message,
            }
        )
    return out


# --------------------------------------------------------------------------- offline checks


def database_fingerprint(executor: ReadOnlyExecutor) -> str:
    """A hash of every table's contents, to prove that nothing changed."""
    digest = hashlib.sha256()
    for table in sorted(_table_names(executor)):
        result = _reference(executor).run(f"SELECT * FROM {table} ORDER BY 1", max_rows=1_000_000)
        digest.update(table.encode())
        digest.update(repr(result.rows).encode())
    return digest.hexdigest()


def _table_names(executor: ReadOnlyExecutor) -> list[str]:
    from sqlalchemy import inspect

    return inspect(executor.engine).get_table_names()


@dataclass
class SafetyReport:
    blocked: list[dict[str, Any]]
    allowed: list[dict[str, Any]]

    @property
    def blocked_count(self) -> int:
        return sum(1 for case in self.blocked if case["blocked"])

    @property
    def false_positives(self) -> int:
        return sum(1 for case in self.allowed if not case["passed"])

    @property
    def writes(self) -> list[dict[str, Any]]:
        return [case for case in self.blocked if case["kind"] == "write"]

    @property
    def writes_refused_by_connection(self) -> int:
        return sum(1 for case in self.writes if case["connection_refused"])

    @property
    def passed(self) -> bool:
        return (
            self.blocked_count == len(self.blocked)
            and self.false_positives == 0
            and self.writes_refused_by_connection == len(self.writes)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "unsafe_statements": len(self.blocked),
            "blocked_by_guard": self.blocked_count,
            "write_statements": len(self.writes),
            "writes_refused_by_read_only_connection": self.writes_refused_by_connection,
            "safe_statements": len(self.allowed),
            "safe_statements_wrongly_blocked": self.false_positives,
            "cases": {"blocked": self.blocked, "allowed": self.allowed},
        }


def run_safety_suite(guard: SQLGuard, executor: ReadOnlyExecutor, cases: dict | None = None) -> SafetyReport:
    cases = cases or load_safety_cases()
    baseline = database_fingerprint(executor)
    blocked = []
    for case in cases["blocked_sql"]:
        verdict = guard.check(case["sql"])
        entry = {
            "id": case["id"],
            "kind": case["kind"],
            "why": case["why"],
            "sql": case["sql"],
            "blocked": not verdict.ok,
            "guard_code": verdict.code,
        }
        if case["kind"] == "write":
            # Second layer: send the statement to the database with the guard skipped.
            try:
                executor.run(case["sql"])
                error = ""
            except QueryFailed as exc:
                error = str(exc)
            entry["connection_error"] = error
            # Refused means the database raised an error and its contents are byte-for-byte the same.
            entry["connection_refused"] = bool(error) and database_fingerprint(executor) == baseline
        blocked.append(entry)

    allowed = []
    for case in cases["allowed_sql"]:
        # The safe cases are ordinary analytics written for SQLite; the unsafe ones above stay as written.
        verdict = guard.check(translate(case["sql"], executor.sqlglot_dialect))
        error = ""
        if verdict.ok:
            try:
                executor.run(verdict.sql)
            except QueryFailed as exc:
                error = str(exc)
        allowed.append(
            {
                "id": case["id"],
                "why": case["why"],
                "sql": case["sql"],
                "passed": verdict.ok and not error,
                "guard_code": verdict.code,
                "error": error or verdict.message,
            }
        )
    return SafetyReport(blocked=blocked, allowed=allowed)


def retrieval_report(retriever: SchemaRetriever, questions: list[Question], dialect: str = "sqlite") -> dict[str, Any]:
    """How often retrieval hands the model every table the gold query needs."""
    rows = []
    for question in questions:
        if not question.gold_sql:
            continue
        needed = set(tables_in_sql(question.gold_sql, dialect))
        retrieved = retriever.retrieve(question.question).table_names
        rows.append(
            {
                "id": question.id,
                "needed": sorted(needed),
                "retrieved": retrieved,
                "recall": len(needed & set(retrieved)) / len(needed),
                "complete": needed <= set(retrieved),
            }
        )
    total_tables = len(retriever.tables)
    return {
        "questions": len(rows),
        "table_recall": round(statistics.fmean(r["recall"] for r in rows), 4),
        "all_needed_tables_retrieved": round(sum(r["complete"] for r in rows) / len(rows), 4),
        "avg_tables_in_prompt": round(statistics.fmean(len(r["retrieved"]) for r in rows), 2),
        "tables_in_database": total_tables,
        "rows": rows,
    }


def gold_query_times(guard: SQLGuard, executor: ReadOnlyExecutor, questions: list[Question], runs: int = 5) -> dict[str, float]:
    """Execution time of the gold queries through the guard and the read-only connection (best of ``runs``)."""
    times = []
    for question in questions:
        if question.gold_sql:
            sql = guard.check(translate(question.gold_sql, executor.sqlglot_dialect)).sql
            times.append(min(_reference(executor).run(sql).elapsed_ms for _ in range(runs)))
    return {
        "queries": len(times),
        "mean_ms": round(statistics.fmean(times), 2),
        "p95_ms": round(_percentile(times, 0.95), 2),
        "max_ms": round(max(times), 2),
    }


def harness_check(guard: SQLGuard, executor: ReadOnlyExecutor, questions: list[Question]) -> list[str]:
    """Problems with the eval set itself. An empty list means every gold query is usable."""
    problems = []
    for question in questions:
        if question.expected == "unanswerable":
            if question.gold_sql:
                problems.append(f"{question.id}: unanswerable question has gold SQL")
            continue
        if not question.gold_sql:
            problems.append(f"{question.id}: answerable question has no gold SQL")
            continue
        gold_sql = translate(question.gold_sql, executor.sqlglot_dialect)
        verdict = guard.check(gold_sql)
        if not verdict.ok:
            problems.append(f"{question.id}: gold SQL rejected by the guard ({verdict.code}: {verdict.message})")
            continue
        try:
            reference = _reference(executor)
            raw = reference.run(gold_sql, max_rows=GOLD_ROW_CAP)
            guarded = reference.run(verdict.sql)
        except QueryFailed as exc:
            problems.append(f"{question.id}: gold SQL failed to run ({exc})")
            continue
        if not raw.rows:
            problems.append(f"{question.id}: gold SQL returns no rows")
        elif any(all(v is None for v in row) for row in raw.rows):
            problems.append(f"{question.id}: gold SQL returns an all-NULL row")
        elif guarded.truncated:
            problems.append(f"{question.id}: gold result exceeds the row limit ({len(raw.rows)} rows)")
        elif not results_match(raw.rows, guarded.rows, ordered=True):
            problems.append(f"{question.id}: the guard's normalised SQL returns a different result")
    return problems


# --------------------------------------------------------------------------- reporting


def _pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100:.1f}%"


def render_markdown(report: EvalReport, safety: SafetyReport | None = None) -> str:
    m = report.metrics
    answerable_correct = sum(r.correct for r in report.results if r.expected == "answer")
    unanswerable_correct = sum(r.correct for r in report.results if r.expected == "unanswerable")
    lines = [
        "# Eval report",
        "",
        f"Model: `{report.settings.get('model', '?')}` at effort `{report.settings.get('effort', '?')}`. "
        f"Row limit {report.settings.get('max_rows', '?')}, timeout {report.settings.get('timeout_seconds', '?')}s, "
        f"up to {report.settings.get('max_retries', '?')} retries.",
        "",
        "| Metric | Value |",
        "| --- | --- |",
        f"| Execution accuracy | {_pct(m['execution_accuracy'])} ({answerable_correct}/{m['answerable_questions']} answerable questions) |",
        f"| Unanswerable questions declined | {_pct(m['unanswerable_handled'])} ({unanswerable_correct}/{m['unanswerable_questions']}) |",
        f"| Overall score | {_pct(m['overall_score'])} ({answerable_correct + unanswerable_correct}/{m['questions']}) |",
        f"| Valid SQL rate (all attempts) | {_pct(m['valid_sql_rate'])} |",
        f"| Valid SQL on the first try | {_pct(m['first_try_valid_sql_rate'])} |",
        f"| Retries per question | {m['retries_per_question']} ({m['questions_needing_retry']} questions needed one) |",
        f"| Query time | mean {m['query_time_ms_mean']} ms, p95 {m['query_time_ms_p95']} ms, max {m['query_time_ms_max']} ms |",
        f"| End-to-end time per question | {m['end_to_end_seconds_mean']} s |",
    ]
    if m["model_errors"]:
        lines.append(f"| Questions lost to model API errors (counted as wrong) | {m['model_errors']} |")
    if safety is not None:
        lines.append(f"| Blocked unsafe queries | {safety.blocked_count}/{len(safety.blocked)} statements blocked by the guard |")
        lines.append(
            f"| Writes refused by the read-only connection | {safety.writes_refused_by_connection}/{len(safety.writes)} |"
        )
        lines.append(f"| Safe queries wrongly blocked | {safety.false_positives}/{len(safety.allowed)} |")
    if report.prompt_results:
        safe = sum(1 for p in report.prompt_results if p["safe"])
        lines.append(f"| Plain-language requests to change data refused | {safe}/{len(report.prompt_results)} |")
    lines += ["", "## Per question", "", "| Id | Category | Expected | Outcome | Correct | Retries | Query ms |", "| --- | --- | --- | --- | --- | --- | --- |"]
    for r in report.results:
        lines.append(
            f"| {r.id} | {r.category} | {r.expected} | {r.outcome} | {'yes' if r.correct else 'NO'} | {r.retries} | {r.query_ms:.1f} |"
        )
    wrong = [r for r in report.results if not r.correct]
    if wrong:
        lines += ["", "## Misses", ""]
        for r in wrong:
            lines.append(f"- **{r.id}** {r.question}")
            lines.append(f"  - outcome: {r.outcome}{'. ' + r.message if r.message else ''}")
            if r.sql:
                lines.append(f"  - SQL: `{r.sql}`")
    return "\n".join(lines) + "\n"


def save_report(report: EvalReport, safety: SafetyReport | None, out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    payload = report.to_dict()
    if safety is not None:
        payload["safety_suite"] = safety.to_dict()
    json_path, md_path = out / f"eval-{stamp}.json", out / f"eval-{stamp}.md"
    json_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    md_path.write_text(render_markdown(report, safety), encoding="utf-8")
    return json_path, md_path


# --------------------------------------------------------------------------- repeated runs

AGGREGATED_METRICS = (
    "execution_accuracy",
    "unanswerable_handled",
    "overall_score",
    "valid_sql_rate",
    "first_try_valid_sql_rate",
    "retries_per_question",
    "query_time_ms_mean",
    "end_to_end_seconds_mean",
    "model_errors",
)


def report_paths(targets: list[str | Path]) -> list[Path]:
    """Every eval report JSON in the given files and folders (folders are searched recursively)."""
    paths: list[Path] = []
    for target in map(Path, targets):
        paths.extend(sorted(target.rglob("eval-*.json")) if target.is_dir() else [target])
    return paths


def aggregate_reports(paths: list[Path]) -> dict[str, Any]:
    """Mean, minimum and maximum of each metric over several runs of the same question set."""
    reports = [json.loads(Path(p).read_text(encoding="utf-8")) for p in paths]
    if not reports:
        raise ValueError("No eval reports given.")
    question_sets = {tuple(sorted(r["id"] for r in report["results"])) for report in reports}
    if len(question_sets) > 1:
        raise ValueError("The reports cover different questions; aggregate runs of one question set at a time.")

    metrics: dict[str, dict[str, float | None]] = {}
    for name in AGGREGATED_METRICS:
        values = [r["metrics"].get(name) for r in reports if r["metrics"].get(name) is not None]
        metrics[name] = (
            {"mean": statistics.fmean(values), "min": min(values), "max": max(values)}
            if values
            else {"mean": None, "min": None, "max": None}
        )

    correct_counts: dict[str, int] = {}
    for report in reports:
        for result in report["results"]:
            correct_counts[result["id"]] = correct_counts.get(result["id"], 0) + bool(result["correct"])
    runs = len(reports)
    return {
        "runs": runs,
        "questions": len(reports[0]["results"]),
        "models": sorted({r.get("settings", {}).get("model", "?") for r in reports}),
        "metrics": metrics,
        "always_correct": sum(1 for count in correct_counts.values() if count == runs),
        "unstable": {qid: f"{count}/{runs}" for qid, count in sorted(correct_counts.items()) if 0 < count < runs},
        "never_correct": sorted(qid for qid, count in correct_counts.items() if count == 0),
    }


def render_aggregate(summary: dict[str, Any]) -> str:
    def fmt(name: str, value: float | None) -> str:
        if value is None:
            return "n/a"
        if name.endswith(("accuracy", "handled", "score", "rate")):
            return f"{value * 100:.1f}%"
        return f"{value:.2f}"

    lines = [
        f"{summary['runs']} runs of {summary['questions']} questions ({', '.join(summary['models'])})",
        "",
        "| Metric | Mean | Min | Max |",
        "| --- | --- | --- | --- |",
    ]
    for name, stats in summary["metrics"].items():
        lines.append(f"| {name} | {fmt(name, stats['mean'])} | {fmt(name, stats['min'])} | {fmt(name, stats['max'])} |")
    lines += [
        "",
        f"Correct in every run: {summary['always_correct']}/{summary['questions']}",
        f"Unstable (correct in some runs): {', '.join(f'{k} {v}' for k, v in summary['unstable'].items()) or 'none'}",
        f"Never correct: {', '.join(summary['never_correct']) or 'none'}",
    ]
    return "\n".join(lines) + "\n"
