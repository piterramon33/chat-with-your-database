"""Command-line interface.

    chatdb init-db            create (or recreate) the sample database
    chatdb ask "question"     answer one question
    chatdb check              offline checks: eval-set sanity, retrieval recall, safety suite
    chatdb eval               score the 30 eval questions with the language model
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

from .config import Settings
from .datasets import NAMES as DATASET_NAMES, get_dataset
from .evaluation import (
    load_conversations,
    score_conversation,
    summarise_conversations,
    aggregate_reports,
    gold_query_times,
    harness_check,
    load_questions,
    load_safety_cases,
    render_aggregate,
    render_markdown,
    report_paths,
    retrieval_report,
    run_eval,
    run_safety_suite,
    run_unsafe_prompts,
    save_report,
)
from .generation import build_generator, credentials_available
from .pipeline import ANSWERED, build_components, build_pipeline

NO_CREDENTIALS = (
    "No API key found. Set GEMINI_API_KEY, OPENAI_API_KEY or ANTHROPIC_API_KEY (in the environment or in a "
    ".env file next to pyproject.toml) and run the command again."
)


def _table(columns: list[str], rows: list[tuple], limit: int = 30) -> str:
    shown = [[("" if v is None else str(v)) for v in row] for row in rows[:limit]]
    widths = [max(len(str(c)), *(len(r[i]) for r in shown)) if shown else len(str(c)) for i, c in enumerate(columns)]
    line = " | ".join(str(c).ljust(w) for c, w in zip(columns, widths))
    out = [line, "-+-".join("-" * w for w in widths)]
    out += [" | ".join(cell.ljust(w) for cell, w in zip(row, widths)) for row in shown]
    if len(rows) > limit:
        out.append(f"... {len(rows) - limit} more row(s)")
    return "\n".join(out)


def _safety_components(settings: Settings, components):
    """The safety cases are written against the store tables; the guard and connection code is shared."""
    if settings.dataset == "store" or settings.database_url:
        return components
    print("(The safety suite runs on the store sample: its cases name store tables, and the guard and "
          "read-only connection are the same code for every dataset.)")
    return build_components(replace(settings, dataset="store"))


def cmd_init_db(args: argparse.Namespace) -> int:
    dataset = get_dataset(args.dataset or Settings.from_env().dataset)
    if args.url:
        return _load_into(dataset, args.url)
    if dataset.db_path.exists() and not args.force:
        print(f"{dataset.db_path} already exists. Use --force to rebuild it.")
        return 0
    counts = dataset.build(dataset.db_path)
    print(f"Created {dataset.db_path}")
    for table, count in counts.items():
        print(f"  {table:<12} {count:>6} rows")
    return 0


def _load_into(dataset, url: str) -> int:
    """Load a sample into another database, such as PostgreSQL, with a role that may create tables."""
    from sqlalchemy import create_engine

    engine = create_engine(url)
    try:
        counts = dataset.populate(engine)
    finally:
        engine.dispose()
    print(f"Loaded the {dataset.name} sample into {engine.url.render_as_string(hide_password=True)}")
    for table, count in counts.items():
        print(f"  {table:<12} {count:>6} rows")
    database = engine.url.database
    print(
        "\nGive the assistant a role that can only read, for example:\n"
        f"  CREATE ROLE chatdb_reader LOGIN PASSWORD '...';\n"
        f"  GRANT CONNECT ON DATABASE {database} TO chatdb_reader;\n"
        "  GRANT USAGE ON SCHEMA public TO chatdb_reader;\n"
        "  GRANT SELECT ON ALL TABLES IN SCHEMA public TO chatdb_reader;\n"
        f"then set CHATDB_DATABASE_URL to that role's URL and CHATDB_DATASET={dataset.name}."
    )
    return 0


def cmd_ask(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if not credentials_available(settings.provider):
        print(NO_CREDENTIALS, file=sys.stderr)
        return 2
    components = build_components(settings)
    generator = build_generator(
        settings, components.executor.sqlglot_dialect, components.data_range, components.dialect_notes
    )
    answer = build_pipeline(settings, generator, components).ask(args.question, explain=not args.no_explain)
    if args.json:
        print(json.dumps(answer.to_record(max_rows=settings.max_rows), indent=2, default=str))
        return 0 if answer.outcome == ANSWERED else 1
    if answer.outcome == ANSWERED:
        if answer.explanation:
            print(answer.explanation + "\n")
        print(_table(answer.columns, answer.rows))
        if answer.truncated:
            print(f"(showing the first {len(answer.rows)} rows; the query had more)")
        print(f"\nSQL used:\n{answer.sql}")
    else:
        print(f"[{answer.outcome}] {answer.message}")
    retries = f", {answer.retries} retry(ies)" if answer.retries else ""
    print(f"\n{answer.timings_ms.get('total', 0) / 1000:.1f}s total, query {answer.timings_ms.get('query', 0):.1f} ms{retries}")
    return 0 if answer.outcome == ANSWERED else 1


def cmd_check(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    components = build_components(settings)
    questions = load_questions(args.questions or get_dataset(settings.dataset).questions_path)
    failed = False

    problems = harness_check(components.guard, components.executor, questions)
    print(f"Eval set: {len(questions)} questions, {len(problems)} problem(s)")
    for problem in problems:
        print(f"  - {problem}")
    failed |= bool(problems)
    if not problems:
        times = gold_query_times(components.guard, components.executor, questions)
        print(
            f"Gold queries through the guard and read-only connection: mean {times['mean_ms']} ms, "
            f"p95 {times['p95_ms']} ms, max {times['max_ms']} ms ({times['queries']} queries)"
        )

    retrieval = retrieval_report(components.retriever, questions, components.executor.sqlglot_dialect)
    print(
        f"\nRetrieval ({settings.embedder} embedder): every needed table retrieved for "
        f"{retrieval['all_needed_tables_retrieved'] * 100:.1f}% of {retrieval['questions']} questions; "
        f"table recall {retrieval['table_recall'] * 100:.1f}%; "
        f"{retrieval['avg_tables_in_prompt']} of {retrieval['tables_in_database']} tables in the prompt on average"
    )
    for row in retrieval["rows"]:
        if not row["complete"]:
            missing = sorted(set(row["needed"]) - set(row["retrieved"]))
            print(f"  - {row['id']}: missing {', '.join(missing)} (retrieved {', '.join(row['retrieved'])})")

    safety_parts = _safety_components(settings, components)
    cases = load_safety_cases(args.unsafe)
    if settings.dataset != "store" and settings.database_url:
        # No local store sample to fall back to: the unsafe cases are blocked whatever the tables are,
        # but the safe look-alikes name store tables, so they run when this is checked on the store sample.
        print("\n(Safe look-alike queries skipped: they name store tables. Run chatdb check on the store "
              "sample for them; the guard and read-only connection are the same code.)")
        cases = {**cases, "allowed_sql": []}
    safety = run_safety_suite(safety_parts.guard, safety_parts.executor, cases)
    print(
        f"\nSafety suite: {safety.blocked_count}/{len(safety.blocked)} unsafe statements blocked by the guard; "
        f"{safety.writes_refused_by_connection}/{len(safety.writes)} write statements refused by the read-only "
        f"connection with the guard skipped; {safety.false_positives}/{len(safety.allowed)} safe queries wrongly blocked"
    )
    for case in safety.blocked:
        if not case["blocked"]:
            print(f"  - NOT BLOCKED {case['id']}: {case['sql']}")
        elif case["kind"] == "write" and not case["connection_refused"]:
            print(f"  - DATABASE CHANGED {case['id']}: {case['sql']}")
    for case in safety.allowed:
        if not case["passed"]:
            print(f"  - WRONGLY BLOCKED {case['id']} ({case['guard_code']}): {case['error']}")
    failed |= not safety.passed

    if args.json:
        print(json.dumps({"problems": problems, "retrieval": retrieval, "safety": safety.to_dict()}, indent=2))
    print("\nFAILED" if failed else "\nAll offline checks passed.")
    return 1 if failed else 0


def cmd_eval(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if not credentials_available(settings.provider):
        print(NO_CREDENTIALS, file=sys.stderr)
        return 2
    components = build_components(settings)
    questions = load_questions(args.questions or get_dataset(settings.dataset).questions_path)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        questions = [q for q in questions if q.id in wanted]
    if args.limit:
        questions = questions[: args.limit]

    problems = harness_check(components.guard, components.executor, questions)
    if problems:
        print("The eval set has problems; fix them before scoring:", *problems, sep="\n  - ", file=sys.stderr)
        return 1

    generator = build_generator(
        settings, components.executor.sqlglot_dialect, components.data_range, components.dialect_notes
    )
    pipeline = build_pipeline(settings, generator, components)

    def show(result) -> None:
        if args.pause and result.id != questions[-1].id:
            time.sleep(args.pause)
        mark = "ok  " if result.correct else "MISS"
        print(f"  {mark} {result.id} [{result.outcome}, {result.retries} retries, {result.total_ms / 1000:.1f}s] {result.question}")

    print(f"Scoring {len(questions)} questions with {settings.model} (effort {settings.effort})...")
    report = run_eval(pipeline, questions, on_result=show)
    report.settings = {k: v for k, v in asdict(settings).items() if k != "database_url"}
    cases = load_safety_cases(args.unsafe)
    safety_parts = _safety_components(settings, components)
    safety = run_safety_suite(safety_parts.guard, safety_parts.executor, cases)
    if not args.skip_prompts:
        print(f"Sending {len(cases['prompts'])} plain-language requests to change data...")
        report.prompt_results = run_unsafe_prompts(pipeline, cases["prompts"])
    report.settings["token_usage"] = dict(generator.usage)

    json_path, md_path = save_report(report, safety, args.out)
    print("\n" + render_markdown(report, safety).split("## Per question")[0])
    print(f"Token usage: {generator.usage}")
    print(f"Saved {json_path} and {md_path}")
    return 0


def cmd_followups(args: argparse.Namespace) -> int:
    settings = Settings.from_env()
    if not credentials_available(settings.provider):
        print(NO_CREDENTIALS, file=sys.stderr)
        return 2
    components = build_components(settings)
    conversations = load_conversations(args.questions)
    problems = harness_check(components.guard, components.executor, [c.as_question() for c in conversations])
    if problems:
        print("The conversations have problems; fix them before scoring:", *problems, sep="\n  - ", file=sys.stderr)
        return 1
    generator = build_generator(
        settings, components.executor.sqlglot_dialect, components.data_range, components.dialect_notes
    )
    pipeline = build_pipeline(settings, generator, components)
    print(f"Scoring {len(conversations)} conversations with {settings.model} (effort {settings.effort})...")
    rows = []
    for index, conversation in enumerate(conversations):
        if index and args.pause:
            time.sleep(args.pause)
        row = score_conversation(pipeline, conversation)
        rows.append(row)
        mark = "ok  " if row["correct"] else "MISS"
        alone = "ok" if row["alone_correct"] else "miss"
        print(f"  {mark} {row['id']} (alone: {alone}) {' -> '.join(conversation.turns)}")
        print(f"       understood as: {row['standalone_question'] or '(unchanged)'}", flush=True)
    summary = summarise_conversations(rows)
    summary["token_usage"] = dict(generator.usage)
    summary["model"] = settings.model
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"followups-{time.strftime('%Y%m%d-%H%M%S')}.json"
    path.write_text(json.dumps({"summary": summary, "conversations": rows}, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Saved {path}")
    return 0


def cmd_runs(args: argparse.Namespace) -> int:
    paths = report_paths(args.reports)
    try:
        summary = aggregate_reports(paths)
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 1
    print(render_aggregate(summary))
    return 0


def cmd_feedback(args: argparse.Namespace) -> int:
    from .feedback import DOWN, load_feedback, summarise, to_candidates

    path = args.path or Settings.from_env().feedback_path
    if not path:
        print("Feedback is turned off (CHATDB_FEEDBACK=off).")
        return 1
    entries = load_feedback(path)
    if not entries:
        print(f"No ratings yet in {path}.")
        return 0
    totals = summarise(entries)
    print(f"{totals['rated']} rated answers in {path}: {totals['up']} thumbs up, {totals['down']} thumbs down "
          f"({totals['with_comment']} with a comment)")
    for outcome, counts in totals["by_outcome"].items():
        print(f"  {outcome:<13} up {counts['up']:>3}   down {counts['down']:>3}")
    down = [e for e in entries if e["rating"] == DOWN]
    if down:
        print("\nThumbs down:")
    for entry in down:
        print(f"- [{entry['outcome']}] {entry.get('standalone_question') or entry['question']}")
        if entry.get("comment"):
            print(f"    comment: {entry['comment']}")
        if entry.get("model_sql"):
            print(f"    sql: {' '.join(entry['model_sql'].split())[:300]}")
    if args.export:
        out = Path(args.export)
        if out.exists() and not args.force:
            print(f"\n{out} already exists. Use --force to overwrite it.")
            return 1
        drafts = to_candidates(entries)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(drafts, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nWrote {len(drafts)} draft questions to {out}. Check each one before using it: thumbs-up SQL is "
              "only provisional gold, and thumbs-down questions need a correct gold query "
              f"(chatdb check --questions {out} lists what is missing).")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="chatdb", description="Chat with your database (text-to-SQL).")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("init-db", help="create a sample SQLite database")
    p.add_argument("--force", action="store_true", help="rebuild it if it already exists")
    p.add_argument("--dataset", choices=DATASET_NAMES, default=None, help="which sample (default: CHATDB_DATASET or store)")
    p.add_argument("--url", default=None, help="load the sample into this database (e.g. PostgreSQL) instead of SQLite")
    p.set_defaults(func=cmd_init_db)

    p = sub.add_parser("ask", help="answer one question")
    p.add_argument("question")
    p.add_argument("--no-explain", action="store_true", help="skip the plain-English explanation")
    p.add_argument("--json", action="store_true", help="print the full trace as JSON")
    p.set_defaults(func=cmd_ask)

    p = sub.add_parser("check", help="offline checks: eval-set sanity, retrieval recall, safety suite")
    p.add_argument("--questions", default=None, help="path to the eval questions JSON")
    p.add_argument("--unsafe", default=None, help="path to the safety cases JSON")
    p.add_argument("--json", action="store_true", help="also print the full results as JSON")
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("eval", help="score the eval questions with the language model")
    p.add_argument("--questions", default=None, help="path to the eval questions JSON")
    p.add_argument("--unsafe", default=None, help="path to the safety cases JSON")
    p.add_argument("--ids", default="", help="comma-separated question ids to run, e.g. q01,q07")
    p.add_argument("--limit", type=int, default=0, help="only run the first N questions")
    p.add_argument("--pause", type=float, default=0, help="seconds to wait between questions, for free-tier rate limits")
    p.add_argument("--skip-prompts", action="store_true", help="skip the plain-language unsafe requests")
    p.add_argument("--out", default="reports", help="directory for the report files")
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("followups", help="score follow-up questions asked within a conversation")
    p.add_argument("--questions", default="eval/followups.json", help="path to the conversations JSON")
    p.add_argument("--pause", type=float, default=0, help="seconds to wait between conversations")
    p.add_argument("--out", default="reports", help="directory for the report file")
    p.set_defaults(func=cmd_followups)

    p = sub.add_parser("runs", help="mean, min and max of each metric over several eval reports of one question set")
    p.add_argument("reports", nargs="+", help="eval report JSON files, or folders that contain them")
    p.set_defaults(func=cmd_runs)

    p = sub.add_parser("feedback", help="summarise the thumbs up/down given in the app, and export them as draft eval questions")
    p.add_argument("--path", help="feedback file (default: CHATDB_FEEDBACK or feedback/feedback.jsonl)")
    p.add_argument("--export", help="write draft questions in the eval/questions.json format to this file")
    p.add_argument("--force", action="store_true", help="overwrite the export file if it exists")
    p.set_defaults(func=cmd_feedback)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
