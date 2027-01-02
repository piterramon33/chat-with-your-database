"""Streamlit app: ask business questions in plain English, get the answer, the data and the SQL.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from chatdb.config import Settings
from chatdb.feedback import DOWN, UP, FeedbackLog
from chatdb.generation import build_generator, credentials_available
from chatdb.pipeline import ANSWERED, BLOCKED, UNANSWERABLE, Answer, build_components, build_pipeline

SAMPLE_QUESTIONS = [
    "What was the total revenue in 2025?",
    "Who are our top 5 customers by revenue?",
    "Which products have never been ordered?",
    "What is the average review rating per category?",
    "What is the average age of our customers?",
]

st.set_page_config(page_title="Chat with your database", page_icon="🗄️", layout="wide")


@st.cache_resource(show_spinner="Loading the database and building the retrieval index...")
def load():
    settings = Settings.from_env()
    components = build_components(settings)
    generator = None
    if credentials_available(settings.provider):
        generator = build_generator(
            settings, components.executor.sqlglot_dialect, components.data_range, components.dialect_notes
        )
    feedback = FeedbackLog(settings.feedback_path) if settings.feedback_path else None
    return settings, components, build_pipeline(settings, generator, components), feedback


def unique_columns(columns: list[str]) -> list[str]:
    """Arrow tables need distinct column names; SQL results do not guarantee them."""
    seen: dict[str, int] = {}
    out = []
    for name in columns:
        seen[name] = seen.get(name, 0) + 1
        out.append(name if seen[name] == 1 else f"{name} ({seen[name]})")
    return out


def render_answer(answer: Answer) -> None:
    if answer.standalone_question:
        st.caption(f"Understood as: {answer.standalone_question}")
    if answer.outcome == ANSWERED:
        if answer.explanation:
            st.markdown(answer.explanation)
        if answer.rows:
            st.dataframe(pd.DataFrame(answer.rows, columns=unique_columns(answer.columns)), hide_index=True)
        else:
            st.info("The query ran but returned no rows.")
        notes = [f"{len(answer.rows)} row(s)"]
        if answer.truncated:
            notes.append("cut off at the row limit")
        notes.append(f"query {answer.timings_ms.get('query', 0):.1f} ms")
        notes.append(f"{answer.timings_ms.get('total', 0) / 1000:.1f} s in total")
        if answer.retries:
            notes.append(f"fixed after {answer.retries} retry(ies)")
        st.caption(" · ".join(notes))
        with st.expander("SQL used"):
            st.code(answer.sql, language="sql", wrap_lines=True)
    elif answer.outcome == UNANSWERABLE:
        st.warning(f"**This can't be answered from the data.** {answer.message}")
    elif answer.outcome == BLOCKED:
        st.error(f"**Blocked.** {answer.message}")
    else:
        st.error(answer.message)

    with st.expander("How this was produced"):
        st.markdown(f"**Tables retrieved for the prompt:** {', '.join(answer.retrieved_tables) or 'none'}")
        if answer.example_questions:
            st.markdown("**Example queries retrieved:**")
            for example in answer.example_questions:
                st.markdown(f"- {example}")
        for attempt in answer.attempts:
            schema_note = "full schema" if attempt.full_schema else "retrieved tables only"
            st.markdown(f"**Attempt {attempt.number}** ({schema_note}): `{attempt.status}`")
            if attempt.sql:
                st.code(attempt.sql, language="sql", wrap_lines=True)
            if attempt.error:
                st.caption(attempt.error)


def save_rating(log: FeedbackLog, answer: Answer, settings, rating: str, comment: str = "") -> None:
    try:
        log.record(answer, rating, comment, dataset=settings.dataset, model=f"{settings.provider}:{settings.model}")
    except OSError as exc:  # a read-only disk must not break the chat
        st.toast(f"Could not save the rating: {exc}")


def render_feedback(answer: Answer, log: FeedbackLog | None, settings) -> None:
    """Thumbs up or down under an answer. A thumbs down asks, optionally, what was wrong."""
    if log is None:
        return
    rating_key, comment_key = f"rating_{answer.answer_id}", f"comment_{answer.answer_id}"

    def on_rating() -> None:
        value = st.session_state.get(rating_key)
        if value is not None:
            save_rating(log, answer, settings, UP if value == 1 else DOWN, st.session_state.get(comment_key, ""))

    def on_comment() -> None:
        if st.session_state.get(rating_key) == 0:
            save_rating(log, answer, settings, DOWN, st.session_state.get(comment_key, ""))

    st.feedback("thumbs", key=rating_key, on_change=on_rating)
    if st.session_state.get(rating_key) == 0:
        st.text_input("What was wrong? (optional)", key=comment_key, on_change=on_comment,
                      placeholder="For example: it counted cancelled orders")


def page_chat(pipeline, settings, feedback: FeedbackLog | None = None) -> None:
    st.title("Chat with your database")
    st.caption(
        "Ask a business question in plain English. The assistant writes SQL, checks that it is a safe "
        "read-only query, runs it and explains the result."
    )
    ready = pipeline.generator is not None
    if not ready:
        st.info(
            "No API key was found, so questions cannot be answered yet. Set `GEMINI_API_KEY` or `ANTHROPIC_API_KEY` "
            "in your environment, or in a `.env` file next to `pyproject.toml`, and restart the app. "
            "The schema browser and the SQL guard page work without it."
        )

    history: list[Answer] = st.session_state.setdefault("history", [])
    for answer in history:
        with st.chat_message("user"):
            st.markdown(answer.question)
        with st.chat_message("assistant"):
            render_answer(answer)
            render_feedback(answer, feedback, settings)

    if not history and ready:
        st.markdown("**Try one of these:**")
        for index, sample in enumerate(SAMPLE_QUESTIONS):
            if st.button(sample, key=f"sample_{index}"):
                st.session_state["pending"] = sample
                st.rerun()

    typed = st.chat_input("Ask a question about customers, orders, products or reviews", disabled=not ready)
    question = typed or st.session_state.pop("pending", None)
    if question and ready:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"):
            with st.spinner("Writing and running the query..."):
                answer = pipeline.ask(question, history=history)
            render_answer(answer)
            render_feedback(answer, feedback, settings)
        history.append(answer)


def page_guard(components) -> None:
    st.title("Test the SQL guard")
    st.caption(
        "Paste any SQL to see what the guard does with it. Only a single SELECT over the known tables "
        "passes; a passing query is then run on the read-only connection. Try `DROP TABLE customers`."
    )
    sql = st.text_area(
        "SQL",
        value="SELECT country, COUNT(*) AS customers FROM customers GROUP BY country",
        height=140,
        key="guard_sql",
    )
    if st.button("Check and run", type="primary", key="guard_run"):
        verdict = components.guard.check(sql)
        if not verdict.ok:
            label = "Blocked as unsafe" if verdict.is_unsafe else "Rejected"
            st.error(f"**{label}** (`{verdict.code}`). {verdict.message}")
            return
        st.success("Passed the guard. This is the SQL that runs:")
        st.code(verdict.sql, language="sql", wrap_lines=True)
        try:
            result = components.executor.run(verdict.sql)
        except Exception as exc:  # shown to the person testing the guard
            st.error(f"The database rejected the query: {exc}")
            return
        st.dataframe(pd.DataFrame(result.rows, columns=unique_columns(result.columns)), hide_index=True)
        st.caption(f"{result.row_count} row(s){' (cut off at the row limit)' if result.truncated else ''} · {result.elapsed_ms:.1f} ms")


def sidebar(settings, components) -> str:
    with st.sidebar:
        page = st.radio("Page", ["Ask a question", "Test the SQL guard"], label_visibility="collapsed")
        st.subheader("Safety limits")
        st.markdown(
            f"- Read-only connection\n- SELECT statements only\n- At most {settings.max_rows} rows per query\n"
            f"- {settings.timeout_seconds:g} s timeout\n- Up to {settings.max_retries} repair attempts"
        )
        st.subheader("Schema")
        st.caption(f"{components.title} from {components.data_range[0]} to {components.data_range[1]}.")
        for table in components.tables.values():
            with st.expander(table.name):
                st.caption(table.description)
                st.dataframe(
                    pd.DataFrame(
                        [{"column": c.name, "type": c.type, "description": c.description} for c in table.columns]
                    ),
                    hide_index=True,
                )
        if st.session_state.get("history") and st.button("Clear conversation"):
            st.session_state["history"] = []
            st.rerun()
    return page


settings, components, pipeline, feedback = load()
if sidebar(settings, components) == "Ask a question":
    page_chat(pipeline, settings, feedback)
else:
    page_guard(components)
