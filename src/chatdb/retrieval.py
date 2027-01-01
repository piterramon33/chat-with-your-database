"""Vector retrieval of the schema and example queries relevant to a question.

Table descriptions and example question/SQL pairs are embedded once into two
small in-memory vector indexes. For each question we take the nearest tables
and the nearest examples, then widen the table set in two cheap ways so the
model can actually write the joins:

1. the tables used by the nearest example are added, if that example is a
   close match,
2. any table that sits on the foreign-key path between two selected tables is
   added (asking about "revenue by category" must bring in ``order_items`` and
   ``products`` even if only ``orders`` and ``categories`` matched), and
3. a table's declared companions are added (``order_items`` always travels
   with ``orders``, because only the order header says whether a sale counts).
"""

from __future__ import annotations

import json
from collections import deque
from dataclasses import dataclass, field
from importlib import resources
from pathlib import Path
from typing import Generic, TypeVar

import numpy as np
import sqlglot
from sqlglot import exp

from .dialects import translate
from .embeddings import Embedder, HashingEmbedder
from .schema import TableInfo

T = TypeVar("T")

# The nearest example must be at least this similar to the question before its tables are pulled in.
# Chosen by comparing settings on the eval questions (see README, "Measured results").
EXAMPLE_TABLE_THRESHOLD = 0.40
# Dialect the bundled example queries are written in.
EXAMPLES_DIALECT = "sqlite"


@dataclass(frozen=True)
class Example:
    question: str
    sql: str
    tables: tuple[str, ...]


@dataclass
class RetrievedContext:
    tables: list[TableInfo]
    examples: list[Example]
    table_scores: dict[str, float] = field(default_factory=dict)
    example_scores: list[float] = field(default_factory=list)
    is_full_schema: bool = False

    @property
    def table_names(self) -> list[str]:
        return [t.name for t in self.tables]


class VectorIndex(Generic[T]):
    """A minimal in-memory vector store: cosine similarity over a NumPy matrix."""

    def __init__(self, vectors: np.ndarray, payloads: list[T]) -> None:
        if len(vectors) != len(payloads):
            raise ValueError("vectors and payloads must have the same length")
        self._vectors = vectors
        self._payloads = payloads

    def __len__(self) -> int:
        return len(self._payloads)

    def search(self, query: np.ndarray, k: int) -> list[tuple[T, float]]:
        if not self._payloads or k <= 0:
            return []
        scores = self._vectors @ query  # rows and query are L2-normalised, so this is cosine similarity
        order = np.argsort(-scores, kind="stable")[:k]
        return [(self._payloads[i], float(scores[i])) for i in order]


def tables_in_sql(sql: str, dialect: str = "sqlite") -> tuple[str, ...]:
    """Names of the real tables a query reads (CTE names are excluded)."""
    tree = sqlglot.parse_one(sql, read=dialect)
    cte_names = {cte.alias_or_name.lower() for cte in tree.find_all(exp.CTE)}
    names = {t.name.lower() for t in tree.find_all(exp.Table) if t.name}
    return tuple(sorted(names - cte_names))


def load_examples(path: str | Path | None = None, dialect: str = "sqlite") -> list[Example]:
    """Load example question/SQL pairs. Defaults to the examples bundled with the package.

    The bundled examples are written for SQLite. For another database they are transpiled to its
    dialect, so the model is never shown SQL in the wrong dialect.
    """
    if path is None:
        raw = resources.files("chatdb").joinpath("data/examples.json").read_text(encoding="utf-8")
    else:
        raw = Path(path).read_text(encoding="utf-8")
    examples = []
    for item in json.loads(raw):
        sql = item["sql"]
        tables = tables_in_sql(sql, EXAMPLES_DIALECT)
        if dialect != EXAMPLES_DIALECT:
            sql = translate(sql, dialect)
        examples.append(Example(item["question"], sql, tables))
    return examples


class SchemaRetriever:
    def __init__(
        self,
        tables: dict[str, TableInfo],
        examples: list[Example],
        embedder: Embedder | None = None,
        top_k_tables: int = 3,
        top_k_examples: int = 3,
    ) -> None:
        self.tables = tables
        self.examples = examples
        self.embedder = embedder or HashingEmbedder()
        self.top_k_tables = top_k_tables
        self.top_k_examples = top_k_examples

        table_list = list(tables.values())
        table_texts = [t.retrieval_text() for t in table_list]
        example_texts = [e.question for e in examples]
        self.embedder.fit(table_texts + example_texts)
        self._table_index: VectorIndex[TableInfo] = VectorIndex(self.embedder.embed(table_texts), table_list)
        self._example_index: VectorIndex[Example] = VectorIndex(self.embedder.embed(example_texts), examples)

        self._neighbours: dict[str, set[str]] = {name: set() for name in tables}
        for table in table_list:
            for other in table.foreign_tables:
                if other in self._neighbours:
                    self._neighbours[table.name].add(other)
                    self._neighbours[other].add(table.name)

    def _path(self, start: str, goal: str) -> list[str]:
        """Shortest foreign-key path between two tables (inclusive), or [] if they are not connected."""
        previous: dict[str, str | None] = {start: None}
        queue = deque([start])
        while queue:
            node = queue.popleft()
            if node == goal:
                path = []
                while node is not None:
                    path.append(node)
                    node = previous[node]
                return path[::-1]
            for neighbour in sorted(self._neighbours[node]):
                if neighbour not in previous:
                    previous[neighbour] = node
                    queue.append(neighbour)
        return []

    def retrieve(self, question: str) -> RetrievedContext:
        # Embedders may embed a question differently from a stored text (BGE's search instruction).
        embed_query = getattr(self.embedder, "embed_query", self.embedder.embed)
        query = embed_query([question])[0]
        table_hits = self._table_index.search(query, len(self.tables))
        example_hits = self._example_index.search(query, self.top_k_examples)
        scores = {table.name: score for table, score in table_hits}

        selected = [table.name for table, _ in table_hits[: self.top_k_tables]]
        if example_hits and example_hits[0][1] >= EXAMPLE_TABLE_THRESHOLD:
            selected.extend(name for name in example_hits[0][0].tables if name in self.tables)
        selected = list(dict.fromkeys(selected))

        widened = list(selected)
        for i, left in enumerate(selected):
            for right in selected[i + 1 :]:
                widened.extend(self._path(left, right))
        # Companions chain (order lines bring the header, the header brings the customer table),
        # so keep adding until nothing new appears.
        names = list(dict.fromkeys(widened))
        for name in names:  # the list grows while it is walked
            names.extend(c for c in self.tables[name].companions if c in self.tables and c not in names)
        names.sort(key=lambda name: -scores.get(name, 0.0))

        return RetrievedContext(
            tables=[self.tables[name] for name in names],
            examples=[example for example, _ in example_hits],
            table_scores=scores,
            example_scores=[score for _, score in example_hits],
        )

    def full_context(self, question: str) -> RetrievedContext:
        """Every table plus the nearest examples. Used when a first attempt with partial schema fails."""
        context = self.retrieve(question)
        return RetrievedContext(
            tables=list(self.tables.values()),
            examples=context.examples,
            table_scores=context.table_scores,
            example_scores=context.example_scores,
            is_full_schema=True,
        )
