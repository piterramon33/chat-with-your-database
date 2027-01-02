"""Follow-up questions: a question that depends on earlier turns is rewritten before it is answered."""

from __future__ import annotations

import pytest

from conftest import ScriptedGenerator

from chatdb.generation import GenerationError, Turn, _PromptedGenerator, build_rewrite_prompt
from chatdb.pipeline import ANSWERED, Pipeline

REVENUE_2025 = (
    "SELECT ROUND(SUM(oi.quantity * oi.unit_price * (1 - oi.discount)), 2) AS revenue FROM orders o "
    "JOIN order_items oi ON oi.order_id = o.order_id WHERE o.status = 'completed' AND o.order_date LIKE '2025%'"
)
REVENUE_2024 = REVENUE_2025.replace("2025%", "2024%")


class RewritingGenerator(ScriptedGenerator):
    def __init__(self, script, rewrite):
        super().__init__(script)
        self.rewrite = rewrite
        self.rewrites: list[tuple[str, list[Turn]]] = []

    def rewrite_follow_up(self, question, history):
        self.rewrites.append((question, list(history)))
        if isinstance(self.rewrite, Exception):
            raise self.rewrite
        return self.rewrite


def pipeline_with(components, settings, generator) -> Pipeline:
    return Pipeline(components.retriever, generator, components.guard, components.executor, settings.max_retries)


def first_answer(components, settings):
    pipeline = pipeline_with(components, settings, ScriptedGenerator([REVENUE_2025]))
    answer = pipeline.ask("What was the total revenue in 2025?")
    assert answer.outcome == ANSWERED
    return answer


def test_follow_up_is_rewritten_with_the_earlier_turn(components, settings):
    earlier = first_answer(components, settings)
    generator = RewritingGenerator([REVENUE_2024], "What was the total revenue in 2024?")
    answer = pipeline_with(components, settings, generator).ask("And in 2024?", history=[earlier])

    question, turns = generator.rewrites[0]
    assert question == "And in 2024?"
    assert turns == [Turn("What was the total revenue in 2025?", earlier.sql)]
    # The rewritten question is what retrieval, SQL generation and the explanation see ...
    assert generator.calls[0]["question"] == "What was the total revenue in 2024?"
    # ... while the answer keeps what the person typed, and shows how it was understood.
    assert answer.question == "And in 2024?"
    assert answer.standalone_question == "What was the total revenue in 2024?"
    assert answer.outcome == ANSWERED
    assert answer.rows[0][0] != earlier.rows[0][0]


def test_no_rewrite_without_history(components, settings):
    generator = RewritingGenerator([REVENUE_2025], "should not be used")
    answer = pipeline_with(components, settings, generator).ask("What was the total revenue in 2025?")
    assert generator.rewrites == []
    assert answer.standalone_question == ""


def test_unanswered_turns_are_not_used_as_history(components, settings):
    earlier = first_answer(components, settings)
    earlier.outcome, earlier.sql = "unanswerable", ""
    generator = RewritingGenerator([REVENUE_2025], "should not be used")
    pipeline_with(components, settings, generator).ask("And in 2024?", history=[earlier])
    assert generator.rewrites == []


def test_a_standalone_question_is_kept_as_is(components, settings):
    earlier = first_answer(components, settings)
    generator = RewritingGenerator([REVENUE_2025], "How many customers are there?")
    answer = pipeline_with(components, settings, generator).ask("How many customers are there?", history=[earlier])
    assert answer.standalone_question == ""  # unchanged, so nothing extra is shown


def test_a_failed_rewrite_falls_back_to_the_question(components, settings):
    earlier = first_answer(components, settings)
    generator = RewritingGenerator([REVENUE_2024], GenerationError("network"))
    answer = pipeline_with(components, settings, generator).ask("And in 2024?", history=[earlier])
    assert generator.calls[0]["question"] == "And in 2024?"
    assert answer.standalone_question == ""


def test_generator_without_rewrite_ignores_history(components, settings):
    earlier = first_answer(components, settings)
    generator = ScriptedGenerator([REVENUE_2024])
    answer = pipeline_with(components, settings, generator).ask("And in 2024?", history=[earlier])
    assert generator.calls[0]["question"] == "And in 2024?"
    assert answer.outcome == ANSWERED


def test_rewrite_prompt_carries_earlier_questions_and_sql_and_keeps_the_last_three():
    turns = [Turn(f"question {i}", f"SELECT {i}") for i in range(5)]
    prompt = build_rewrite_prompt("and by month?", turns)
    assert "question 0" not in prompt and "question 1" not in prompt
    assert "question 4" in prompt and "SELECT 4" in prompt
    assert prompt.rstrip().endswith("and by month?\n</latest_question>")


class FixedReply(_PromptedGenerator):
    def __init__(self, reply):
        super().__init__("model", "", "sqlite", ("2024-01-01", "2025-12-31"))
        self.reply = reply

    def _complete(self, system, user, effort, schema=None):
        return self.reply


def test_rewrite_strips_quotes_and_falls_back_on_an_empty_reply():
    turn = [Turn("What was the total revenue in 2025?", "SELECT 1")]
    assert FixedReply('"What was the total revenue in 2024?"\n').rewrite_follow_up("And 2024?", turn) == (
        "What was the total revenue in 2024?"
    )
    assert FixedReply("   ").rewrite_follow_up("And 2024?", turn) == "And 2024?"


def test_score_conversation_compares_with_and_without_history(components, settings):
    from chatdb.evaluation import Conversation, score_conversation, summarise_conversations

    conversation = Conversation("t1", "change the period", ["What was the total revenue in 2025?", "And in 2024?"], False, REVENUE_2024)
    # Turn 1 -> 2025 SQL; follow-up with history -> 2024 SQL; the follow-up alone -> 2025 SQL (wrong year).
    generator = RewritingGenerator([REVENUE_2025, REVENUE_2024, REVENUE_2025], "What was the total revenue in 2024?")
    row = score_conversation(pipeline_with(components, settings, generator), conversation)
    assert row["earlier_answered"] and row["correct"] and not row["alone_correct"]
    assert row["standalone_question"] == "What was the total revenue in 2024?"
    summary = summarise_conversations([row])
    assert summary["follow_up_accuracy"] == 1.0 and summary["without_history_accuracy"] == 0.0


@pytest.mark.parametrize("path", ["eval/followups.json", "eval/followups_hard.json"])
def test_bundled_conversations_load_and_gold_queries_pass_the_harness(components, path):
    from chatdb.evaluation import harness_check, load_conversations

    conversations = load_conversations(path)
    assert len(conversations) >= 10 and all(len(c.turns) >= 2 for c in conversations)
    assert len({c.id for c in conversations}) == len(conversations)
    assert harness_check(components.guard, components.executor, [c.as_question() for c in conversations]) == []


def test_hard_conversations_are_new_and_longer():
    from chatdb.evaluation import load_conversations

    easy = load_conversations("eval/followups.json")
    hard = load_conversations("eval/followups_hard.json")
    assert not {c.id for c in easy} & {c.id for c in hard}
    assert not {c.turns[-1] for c in easy} & {c.turns[-1] for c in hard}
    assert sum(len(c.turns) >= 3 for c in hard) >= len(hard) // 2
