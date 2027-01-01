"""Retrieval: the right tables and examples reach the prompt, without sending the whole schema."""

from __future__ import annotations

import numpy as np

from chatdb.embeddings import HashingEmbedder, tokenize
from chatdb.evaluation import load_questions, retrieval_report
from chatdb.retrieval import VectorIndex, load_examples, tables_in_sql
from chatdb.schema import TABLE_NAMES, describe


def test_tokenizer_drops_stopwords_and_stems_plurals():
    assert tokenize("How many orders are in the Categories?") == ["order", "category"]


def test_hashing_embedder_returns_unit_vectors_and_ranks_related_text_higher():
    embedder = HashingEmbedder()
    corpus = ["customer orders and revenue", "product reviews and star ratings", "supplier countries"]
    embedder.fit(corpus)
    vectors = embedder.embed(corpus)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    query = embedder.embed(["which products have the best ratings"])[0]
    assert int(np.argmax(vectors @ query)) == 1


def test_hashing_embedder_is_deterministic():
    a, b = HashingEmbedder(), HashingEmbedder()
    a.fit(["x y z"]), b.fit(["x y z"])
    assert np.array_equal(a.embed(["revenue by month"]), b.embed(["revenue by month"]))


def test_vector_index_returns_nearest_first():
    index = VectorIndex(np.array([[1.0, 0.0], [0.0, 1.0], [0.7071, 0.7071]]), ["east", "north", "north-east"])
    hits = index.search(np.array([1.0, 0.0]), k=2)
    assert [payload for payload, _ in hits] == ["east", "north-east"]
    assert hits[0][1] > hits[1][1]
    assert index.search(np.array([1.0, 0.0]), k=0) == []


def test_tables_in_sql_ignores_cte_names():
    sql = "WITH recent AS (SELECT * FROM orders) SELECT * FROM recent JOIN customers USING (customer_id)"
    assert tables_in_sql(sql) == ("customers", "orders")


def test_bundled_examples_load_and_only_use_real_tables():
    examples = load_examples()
    assert len(examples) >= 12
    for example in examples:
        assert example.tables, example.question
        assert set(example.tables) <= set(TABLE_NAMES), example.question


def test_every_column_has_a_description():
    for table in describe().values():
        assert table.description, table.name
        for column in table.columns:
            assert len(column.description) > 10, f"{table.name}.{column.name}"


def test_join_tables_are_bridged(components):
    context = components.retriever.retrieve("What is the total revenue for each product category?")
    assert {"order_items", "orders", "products", "categories"} <= set(context.table_names)
    assert len(context.examples) == 3
    assert not context.is_full_schema


def test_simple_question_does_not_pull_in_the_whole_schema(components):
    context = components.retriever.retrieve("How many suppliers are based in each country?")
    assert "suppliers" in context.table_names
    assert len(context.tables) < len(TABLE_NAMES)


def test_full_context_has_every_table(components):
    context = components.retriever.full_context("anything")
    assert set(context.table_names) == set(TABLE_NAMES)
    assert context.is_full_schema


def test_retrieval_covers_the_eval_questions(components):
    report = retrieval_report(components.retriever, load_questions())
    # Every table a gold query needs should reach the prompt for nearly all questions, while the
    # prompt still carries clearly fewer tables than the database has.
    assert report["all_needed_tables_retrieved"] >= 0.9, [r for r in report["rows"] if not r["complete"]]
    assert report["avg_tables_in_prompt"] < report["tables_in_database"] - 1


def test_retriever_embeds_the_question_with_embed_query_when_the_embedder_has_one():
    from chatdb.retrieval import SchemaRetriever

    class RecordingEmbedder(HashingEmbedder):
        def __init__(self):
            super().__init__()
            self.queries = []

        def embed_query(self, texts):
            self.queries.extend(texts)
            return self.embed(texts)

    embedder = RecordingEmbedder()
    retriever = SchemaRetriever(describe(), load_examples(), embedder=embedder)
    retriever.retrieve("How many customers are there?")
    assert embedder.queries == ["How many customers are there?"]
