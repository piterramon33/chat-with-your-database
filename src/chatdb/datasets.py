"""The sample databases the assistant can be pointed at.

* ``store``: a clean, well-documented outdoor-gear store (the default).
* ``legacy``: the same business facts stored the way an old ERP would keep them: cryptic table and
  column names, status and channel codes, prices in cents, discounts in percent points, integer
  dates, soft-deleted test accounts, a header total nobody maintains and distractor tables.

Both are generated from the same seeded data, so a question about the business has the same
answer on either database. The tests use that to check the legacy gold answers.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Callable

from sqlalchemy import Engine, MetaData

from .config import PROJECT_ROOT

EVAL_DIR = PROJECT_ROOT / "eval"


@dataclass(frozen=True)
class Dataset:
    name: str
    title: str  # shown in the app, e.g. "Sample store data"
    metadata: MetaData  # tables and columns, with their descriptions as comments
    build: Callable[[Path], dict[str, int]]  # creates the SQLite file and returns row counts
    populate: Callable[[Engine], dict[str, int]]  # loads the same rows into any database, e.g. PostgreSQL
    db_path: Path
    examples_path: Path
    questions_path: Path
    data_range: tuple[str, str]
    # Replaces the generic SQL-dialect notes in the prompt; None keeps the defaults.
    dialect_notes: str | None = None


def _store() -> Dataset:
    from . import schema, seed

    return Dataset(
        name="store",
        title="Sample store data",
        metadata=schema.metadata,
        build=seed.build_sqlite,
        populate=seed.populate,
        db_path=PROJECT_ROOT / "data" / "store.db",
        examples_path=Path(str(resources.files("chatdb").joinpath("data/examples.json"))),
        questions_path=EVAL_DIR / "questions.json",
        data_range=(schema.DATA_START, schema.DATA_END),
    )


def _legacy() -> Dataset:
    from . import legacy

    return Dataset(
        name="legacy",
        title="Legacy ERP data",
        metadata=legacy.metadata,
        build=legacy.build_sqlite,
        populate=legacy.populate,
        db_path=PROJECT_ROOT / "data" / "legacy.db",
        examples_path=Path(str(resources.files("chatdb").joinpath("data/examples_legacy.json"))),
        questions_path=EVAL_DIR / "legacy.json",
        data_range=(legacy.DATA_START, legacy.DATA_END),
        dialect_notes=legacy.DIALECT_NOTES,
    )


_FACTORIES: dict[str, Callable[[], Dataset]] = {"store": _store, "legacy": _legacy}
NAMES = tuple(_FACTORIES)


def get_dataset(name: str) -> Dataset:
    try:
        return _FACTORIES[name]()
    except KeyError:
        raise ValueError(f"Unknown dataset {name!r}. Use one of: {', '.join(NAMES)}.") from None
