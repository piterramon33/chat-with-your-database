"""Thumbs up/down from the app: storage, summary, export as draft eval questions, and the CLI."""

from __future__ import annotations

import json

import pytest

from chatdb.cli import main
from chatdb.config import Settings
from chatdb.evaluation import Question, harness_check
from chatdb.feedback import DOWN, UP, FeedbackLog, load_feedback, summarise, to_candidates

from conftest import declined

GOOD = "SELECT country, COUNT(*) AS customers FROM customers GROUP BY country"


@pytest.fixture
def answers(make_pipeline):
    """One answered, one declined and one blocked answer, produced by the real pipeline."""
    answered = make_pipeline([GOOD])[0].ask("How many customers are there per country?")
    refused = make_pipeline([declined()])[0].ask("What is the weather tomorrow?")
    blocked = make_pipeline(["DROP TABLE customers"])[0].ask("Remove the customers table")
    assert (answered.outcome, refused.outcome, blocked.outcome) == ("answered", "unanswerable", "blocked")
    return answered, refused, blocked


def test_each_answer_has_its_own_id(answers):
    ids = {a.answer_id for a in answers}
    assert len(ids) == 3 and all(len(i) == 12 for i in ids)
    assert answers[0].to_record()["answer_id"] == answers[0].answer_id  # so a rating joins its trace line


def test_the_latest_rating_of_an_answer_wins(tmp_path, answers):
    log = FeedbackLog(tmp_path / "sub" / "feedback.jsonl")
    answered, refused, _ = answers
    log.record(answered, UP)
    log.record(refused, UP)
    log.record(answered, DOWN, "  counted every country twice ")
    entries = load_feedback(log.path)
    assert [(e["answer_id"], e["rating"]) for e in entries] == [(refused.answer_id, UP), (answered.answer_id, DOWN)]
    assert entries[1]["comment"] == "counted every country twice"
    assert entries[1]["model_sql"] == GOOD  # as the model wrote it, without the guard's row limit
    assert summarise(entries) == {
        "rated": 2, "up": 1, "down": 1, "with_comment": 1,
        "by_outcome": {"answered": {"up": 0, "down": 1}, "unanswerable": {"up": 1, "down": 0}},
    }


def test_a_rating_must_be_up_or_down(tmp_path, answers):
    with pytest.raises(ValueError):
        FeedbackLog(tmp_path / "f.jsonl").record(answers[0], "meh")


def test_broken_lines_are_skipped(tmp_path, answers):
    path = tmp_path / "f.jsonl"
    FeedbackLog(path).record(answers[0], UP)
    with path.open("a", encoding="utf-8") as handle:
        handle.write("not json\n{\"rating\": \"up\"}\n")
    assert len(load_feedback(path)) == 1
    assert load_feedback(tmp_path / "missing.jsonl") == []


def test_ratings_become_draft_questions_that_a_person_must_complete(tmp_path, answers, components):
    answered, refused, blocked = answers
    log = FeedbackLog(tmp_path / "f.jsonl")
    log.record(answered, UP)
    log.record(refused, UP)
    log.record(blocked, UP)  # blocked answers are not questions with a right answer: left out
    drafts = to_candidates(load_feedback(log.path))
    assert [(d["id"], d["expected"], d["gold_sql"]) for d in drafts] == [
        ("fb01", "answer", GOOD),
        ("fb02", "unanswerable", None),
    ]
    questions = [Question(**d) for d in drafts]  # same format as eval/questions.json
    assert harness_check(components.guard, components.executor, questions) == []

    log.record(answered, DOWN, "wrong grouping")
    thumbs_down = to_candidates(load_feedback(log.path))[-1]
    assert thumbs_down["gold_sql"] is None and "wrong grouping" in thumbs_down["category"]
    assert harness_check(components.guard, components.executor, [Question(**thumbs_down)])  # flagged until fixed


def test_cli_summarises_and_exports_without_overwriting(tmp_path, answers, capsys):
    path, out = tmp_path / "f.jsonl", tmp_path / "drafts.json"
    FeedbackLog(path).record(answers[0], DOWN, "wrong")
    assert main(["feedback", "--path", str(path), "--export", str(out)]) == 0
    printed = capsys.readouterr().out
    assert "1 thumbs down" in printed and "comment: wrong" in printed and GOOD in printed
    assert json.loads(out.read_text(encoding="utf-8"))[0]["gold_sql"] is None
    assert main(["feedback", "--path", str(path), "--export", str(out)]) == 1  # exists: needs --force
    assert main(["feedback", "--path", str(path), "--export", str(out), "--force"]) == 0


def test_feedback_can_be_turned_off(monkeypatch):
    monkeypatch.setenv("CHATDB_FEEDBACK", "off")
    assert Settings.from_env().feedback_path == ""
    monkeypatch.setenv("CHATDB_FEEDBACK", "")
    assert Settings.from_env().feedback_path.endswith("feedback.jsonl")
