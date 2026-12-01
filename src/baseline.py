"""Metadata-only baseline: BM25 over concatenated title/artist/date/culture/medium/classification/tags.

Uses the same queries and the same artworks as CLIP so the two can be compared directly.
"""
from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from src.data import metadata_text

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset("""a an the of and or in on at to with by for from as is are was were be been this that these those
its it his her their them he she they who which what where when into over under than then there here very
showing shows show depicting depicts depicted made""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]


class BM25Baseline:
    def __init__(self, dataset, k1: float = 1.5, b: float = 0.75, fields: list[str] | None = None):
        self.ids = dataset.object_ids
        kwargs = {"fields": fields} if fields else {}
        self.docs = [tokenize(metadata_text(dataset.load_metadata(oid), **kwargs)) for oid in self.ids]
        # rank_bm25 cannot handle an all-empty corpus; pad empty docs with a sentinel token
        self.bm25 = BM25Okapi([d if d else ["<empty>"] for d in self.docs], k1=k1, b=b)

    def rank(self, query_text: str, top_k: int | None = None, decimals: int = 6) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query_text))
        pairs = [(oid, round(float(s), decimals)) for oid, s in zip(self.ids, scores)]
        pairs.sort(key=lambda x: (-x[1], x[0]))  # ties broken by objectID
        return pairs if top_k is None else pairs[:top_k]
