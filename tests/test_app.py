"""The Streamlit app, driven headlessly with Streamlit's AppTest."""

from __future__ import annotations

from pathlib import Path

import pandas  # noqa: F401  imported here so the first timed app run does not pay for a cold import
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from chatdb import generation, pipeline as pipeline_module
from chatdb.config import Settings
from chatdb.executor import ReadOnlyExecutor

from conftest import ScriptedGenerator

APP = str(Path(__file__).resolve().parents[1] / "app.py")


@pytest.fixture
def app(monkeypatch, db_path):
    """The app wired to the temporary test database instead of data/store.db."""

    def components_for_tests(settings: Settings):
        executor = ReadOnlyExecutor.for_sqlite(db_path, settings.max_rows, settings.timeout_seconds)
        return pipeline_module.components_for(executor, settings)

    monkeypatch.setattr(pipeline_module, "build_components", components_for_tests)
    monkeypatch.delenv("CHATDB_DATABASE_URL", raising=False)
    monkeypatch.delenv("CHATDB_TRACE", raising=False)
    st.cache_resource.clear()
    # Each run builds the retrieval index from scratch; on a heavily loaded machine one run took
    # about 100 s. The limit is only there to catch a real hang.
    yield lambda: AppTest.from_file(APP, default_timeout=300)
    st.cache_resource.clear()


def test_app_loads_without_credentials(app, monkeypatch):
    monkeypatch.setattr(generation, "credentials_available", lambda provider: False)
    at = app().run()
    assert not at.exception
    assert at.title[0].value == "Chat with your database"
    assert any("No API key was found" in info.value for info in at.info)
    assert at.chat_input[0].disabled


def test_app_answers_a_question_and_shows_the_sql(app, monkeypatch):
    scripted = ScriptedGenerator(["SELECT country, COUNT(*) AS customers FROM customers GROUP BY country"])
    monkeypatch.setattr(generation, "credentials_available", lambda provider: True)
    monkeypatch.setattr(generation, "build_generator", lambda *args, **kwargs: scripted)
    at = app().run()
    assert not at.exception
    at.chat_input[0].set_value("How many customers are there per country?").run()
    assert not at.exception
    assert at.chat_message[0].markdown[0].value == "How many customers are there per country?"
    assistant = at.chat_message[1]
    assert assistant.markdown[0].value.startswith("Scripted explanation")
    assert len(assistant.dataframe[0].value) == 7
    assert any("LIMIT 201" in code.value for code in assistant.code)


def test_app_reports_blocked_sql(app, monkeypatch):
    scripted = ScriptedGenerator(["DROP TABLE customers"])
    monkeypatch.setattr(generation, "credentials_available", lambda provider: True)
    monkeypatch.setattr(generation, "build_generator", lambda *args, **kwargs: scripted)
    at = app().run()
    at.chat_input[0].set_value("Drop the customers table").run()
    assert not at.exception
    assert any("Blocked" in error.value for error in at.chat_message[1].error)


def test_guard_page_blocks_and_runs(app, monkeypatch):
    monkeypatch.setattr(generation, "credentials_available", lambda provider: False)
    at = app().run()
    at.sidebar.radio[0].set_value("Test the SQL guard").run()
    assert at.title[0].value == "Test the SQL guard"

    at.text_area(key="guard_sql").set_value("DELETE FROM orders").run()
    at.button(key="guard_run").click().run()
    assert any("Blocked as unsafe" in error.value for error in at.error)

    at.text_area(key="guard_sql").set_value("SELECT name FROM categories").run()
    at.button(key="guard_run").click().run()
    assert not at.exception
    assert any("Passed the guard" in success.value for success in at.success)
    assert len(at.dataframe) >= 1
