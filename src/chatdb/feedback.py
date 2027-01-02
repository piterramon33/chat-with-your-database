"""Ratings given in the app, and how they become new evaluation questions.

Each thumbs up or down is appended to a JSONL file, one line per rating, with the question, what the
assistant did and the SQL it ran. Changing a rating or adding a comment appends another line for the
same answer; the latest line wins. Nothing here changes the evaluation by itself: ``to_candidates``
writes a draft in the format of ``eval/questions.json`` for a person to check and complete.

The file holds the questions people typed, so it stays on the machine that runs the app (it is in
.gitignore) and is never sent anywhere.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

UP, DOWN = "up", "down"


class FeedbackLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def record(self, answer: Any, rating: str, comment: str = "", dataset: str = "", model: str = "") -> dict:
        """Append one rating of ``answer`` (a pipeline Answer) and return the stored entry."""
        if rating not in (UP, DOWN):
            raise ValueError(f"rating must be {UP!r} or {DOWN!r}, not {rating!r}")
        attempts = [a for a in getattr(answer, "attempts", []) if a.sql.strip()]
        entry = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "answer_id": answer.answer_id,
            "rating": rating,
            "comment": comment.strip(),
            "question": answer.question,
            "standalone_question": answer.standalone_question,
            "outcome": answer.outcome,
            "model_sql": attempts[-1].sql if attempts else "",  # as the model wrote it, before the row limit
            "message": answer.message,
            "row_count": len(answer.rows),
            "dataset": dataset,
            "model": model,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
        return entry


def load_feedback(path: str | Path) -> list[dict]:
    """The latest rating of each answer, oldest first. Unreadable lines are skipped."""
    path = Path(path)
    if not path.exists():
        return []
    latest: dict[str, dict] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(entry, dict) and entry.get("answer_id") and entry.get("rating") in (UP, DOWN):
            latest.pop(entry["answer_id"], None)  # re-insert so the order follows the latest rating
            latest[entry["answer_id"]] = entry
    return list(latest.values())


def summarise(entries: list[dict]) -> dict:
    down = [e for e in entries if e["rating"] == DOWN]
    return {
        "rated": len(entries),
        "up": len(entries) - len(down),
        "down": len(down),
        "with_comment": sum(1 for e in entries if e.get("comment")),
        "by_outcome": {
            outcome: {
                "up": sum(1 for e in entries if e["outcome"] == outcome and e["rating"] == UP),
                "down": sum(1 for e in entries if e["outcome"] == outcome and e["rating"] == DOWN),
            }
            for outcome in sorted({e["outcome"] for e in entries})
        },
    }


def to_candidates(entries: list[dict], prefix: str = "fb") -> list[dict]:
    """Draft eval questions from ratings, in the format of eval/questions.json.

    A thumbs up on an answer keeps the model's SQL as a provisional gold query; a thumbs up on a
    refusal becomes an unanswerable question. A thumbs down gets no gold SQL, so ``chatdb check``
    reports it until a person writes the correct query (or marks it unanswerable). Blocked and failed
    answers are left out: they are not questions with a right answer to measure.
    """
    drafts = []
    for entry in entries:
        outcome, rating = entry["outcome"], entry["rating"]
        if outcome not in ("answered", "unanswerable"):
            continue
        question = entry.get("standalone_question") or entry["question"]
        if rating == UP:
            expected = "unanswerable" if outcome == "unanswerable" else "answer"
            gold = (entry.get("model_sql") or None) if expected == "answer" else None
            category = "feedback: thumbs up, check the gold SQL"
        else:
            expected, gold = "answer", None
            note = f" ({entry['comment']})" if entry.get("comment") else ""
            category = f"feedback: thumbs down, write the correct gold SQL{note}"
        drafts.append({
            "id": f"{prefix}{len(drafts) + 1:02d}",
            "category": category,
            "question": question,
            "expected": expected,
            "ordered": False,
            "gold_sql": gold,
        })
    return drafts
