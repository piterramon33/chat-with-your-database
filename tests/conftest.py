"""Shared test fixtures: a seeded temporary database and a scripted stand-in for the language model."""

from __future__ import annotations

from typing import Callable

import pytest

from chatdb.config import Settings
from chatdb.executor import ReadOnlyExecutor
from chatdb.generation import GenerationError, SQLDraft
from chatdb.pipeline import Components, Pipeline, components_for
from chatdb.seed import build_sqlite


class ScriptedGenerator:
    """Returns pre-written drafts in order, and records what the pipeline sent it."""

    def __init__(self, script: list) -> None:
        self.script = list(script)
        self.calls: list[dict] = []
        self.explained: list[str] = []

    def draft_sql(self, question, context, overview, failures):
        self.calls.append({"question": question, "context": context, "failures": list(failures)})
        step = self.script[min(len(self.calls) - 1, len(self.script) - 1)]
        if isinstance(step, Exception):
            raise step
        if isinstance(step, Callable):
            step = step(question)
        if isinstance(step, str):
            return SQLDraft(answerable=True, sql=step, reason="scripted")
        return step

    def explain(self, question, sql, result):
        self.explained.append(sql)
        return f"Scripted explanation of {result.row_count} row(s)."


def declined(reason: str = "The data does not include this.") -> SQLDraft:
    return SQLDraft(answerable=False, sql="", reason=reason)


@pytest.fixture(scope="session")
def db_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "store.db"
    build_sqlite(path)
    return path


@pytest.fixture(scope="session")
def settings() -> Settings:
    return Settings()  # defaults only; never read the developer's environment in tests


@pytest.fixture(scope="session")
def components(db_path, settings) -> Components:
    executor = ReadOnlyExecutor.for_sqlite(db_path, settings.max_rows, settings.timeout_seconds)
    return components_for(executor, settings)


@pytest.fixture
def make_pipeline(components, settings):
    def build(script: list, max_retries: int | None = None, trace=None) -> tuple[Pipeline, ScriptedGenerator]:
        generator = ScriptedGenerator(script)
        pipeline = Pipeline(
            components.retriever,
            generator,
            components.guard,
            components.executor,
            settings.max_retries if max_retries is None else max_retries,
            trace,
        )
        return pipeline, generator

    return build


__all__ = ["ScriptedGenerator", "declined", "GenerationError"]
