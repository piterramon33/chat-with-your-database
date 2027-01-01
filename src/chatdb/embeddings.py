"""Text embedders used for retrieval.

Two implementations sit behind one small interface:

* ``HashingEmbedder`` (default) needs no model download and no network. It
  hashes words, word pairs and character n-grams into a fixed-size vector and
  weights them by inverse document frequency. That is a lexical embedding: it
  matches shared and similar-looking words, not meaning.
* ``FastEmbedEmbedder`` (optional) wraps a real sentence-embedding model from
  ``fastembed`` for semantic matching.
"""

from __future__ import annotations

import hashlib
import math
import re
from typing import Protocol

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")
# Words too common to carry meaning in a question about data.
_STOPWORDS = frozenset(
    "a an and are as at be by did do does each for from had has have how in is it its many me much of on or our "
    "per show that the their them there these this to was we were what when which who with you your list give "
    "get find all any".split()
)


def _stem(word: str) -> str:
    """Very light stemming so 'orders'/'order' and 'categories'/'category' share a token."""
    if len(word) > 4 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("es") and word[-3] in "sxz":
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    return [_stem(w) for w in _WORD.findall(text.lower()) if w not in _STOPWORDS]


class Embedder(Protocol):
    def fit(self, corpus: list[str]) -> None:
        """Learn corpus statistics. A no-op for pretrained models."""

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return one L2-normalised row vector per text."""


class HashingEmbedder:
    """Offline lexical embedding: hashed word, bigram and character n-gram features with IDF weights."""

    def __init__(self, dim: int = 2048) -> None:
        self.dim = dim
        self._idf: np.ndarray | None = None

    def _bucket(self, feature: str) -> tuple[int, float]:
        digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
        value = int.from_bytes(digest, "little")
        return value % self.dim, 1.0 if (value >> 63) & 1 else -1.0  # signed hashing reduces collision bias

    def _features(self, text: str) -> dict[str, float]:
        tokens = tokenize(text)
        counts: dict[str, float] = {}
        for token in tokens:
            counts[f"w:{token}"] = counts.get(f"w:{token}", 0.0) + 1.0
            # Character n-grams give partial credit for related word forms (ship / shipped / shipment).
            padded = f"<{token}>"
            for n in (3, 4):
                for i in range(len(padded) - n + 1):
                    key = f"c:{padded[i : i + n]}"
                    counts[key] = counts.get(key, 0.0) + 0.3
        for left, right in zip(tokens, tokens[1:]):
            counts[f"b:{left} {right}"] = counts.get(f"b:{left} {right}", 0.0) + 0.6
        return counts

    def _raw(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float64)
        for feature, count in self._features(text).items():
            index, sign = self._bucket(feature)
            vector[index] += sign * (1.0 + math.log(count)) if count >= 1.0 else sign * count
        return vector

    def fit(self, corpus: list[str]) -> None:
        document_frequency = np.zeros(self.dim, dtype=np.float64)
        for text in corpus:
            document_frequency += self._raw(text) != 0
        self._idf = np.log((1.0 + len(corpus)) / (1.0 + document_frequency)) + 1.0

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.vstack([self._raw(t) for t in texts]) if texts else np.zeros((0, self.dim))
        if self._idf is not None:
            matrix = matrix * self._idf
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0.0, 1.0, norms)


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class FastEmbedEmbedder:
    """Dense sentence embeddings from ``fastembed`` (``pip install "chatdb[dense]"``)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        try:
            from fastembed import TextEmbedding
        except ImportError as exc:  # pragma: no cover - depends on an optional package
            raise RuntimeError('fastembed is not installed. Run: pip install "chatdb[dense]"') from exc
        self._model = TextEmbedding(model_name=model_name)
        self._query_prefix = BGE_QUERY_PREFIX if "bge" in model_name.lower() else ""

    def fit(self, corpus: list[str]) -> None:
        return None

    def embed(self, texts: list[str]) -> np.ndarray:
        matrix = np.asarray(list(self._model.embed(texts)), dtype=np.float64)
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        return matrix / np.where(norms == 0.0, 1.0, norms)

    def embed_query(self, texts: list[str]) -> np.ndarray:
        """Embed questions. BGE models expect a search instruction before a short query (fastembed
        0.10's ``query_embed`` does not add it for them); the table descriptions are embedded without it."""
        return self.embed([self._query_prefix + text for text in texts])


def build_embedder(kind: str = "hashing", model_name: str = "BAAI/bge-small-en-v1.5") -> Embedder:
    if kind == "hashing":
        return HashingEmbedder()
    if kind == "fastembed":
        return FastEmbedEmbedder(model_name)
    raise ValueError(f"Unknown embedder {kind!r}. Use 'hashing' or 'fastembed'.")
