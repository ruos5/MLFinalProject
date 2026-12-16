"""CLIP retrieval: cosine similarity between a query text embedding and cached image embeddings.

Ranking is deterministic: scores are rounded to `decimals` places and ties are broken by
ascending objectID. Objects whose score is not finite (e.g. NaN embedding) are ranked last.

Optional score centering: raw cosine scores sit on a different level for every query, so one
threshold does not transfer between queries. With a `center` vector (the mean image embedding
of the reference collection) the score becomes  cosine(image, text) - dot(center, text),
i.e. how far the image stands above that query's average image. The offset is a constant per
query, so the ranking is unchanged; only the thresholded value moves.
"""
from __future__ import annotations

import math

import numpy as np


def score_all(text_emb: np.ndarray, cache, object_ids: list[int]) -> dict[int, float | None]:
    """Cosine similarity per object (vectors are L2-normalised, so cosine = dot product).

    Returns None for objects with no cache entry.
    """
    out: dict[int, float | None] = {}
    t = np.asarray(text_emb, dtype=np.float32)
    for oid in object_ids:
        v = cache.vector(oid)
        if v is None:
            out[oid] = None
            continue
        with np.errstate(invalid="ignore"):
            out[oid] = float(np.dot(v.astype(np.float32), t))
    return out


def collection_center(cache, object_ids: list[int]) -> np.ndarray:
    """Mean of the valid (present, finite) image embeddings of a collection, as float32."""
    vecs = []
    for oid in object_ids:
        v = cache.vector(oid)
        if v is not None and np.all(np.isfinite(v)):
            vecs.append(np.asarray(v, dtype=np.float32))
    if not vecs:
        raise ValueError("no valid image embeddings to compute a score center from")
    return np.mean(np.stack(vecs), axis=0, dtype=np.float64).astype(np.float32)


def center_offset(text_emb: np.ndarray, center: np.ndarray | None) -> float:
    """Per-query constant subtracted from every cosine score (0.0 when centering is off)."""
    if center is None:
        return 0.0
    return float(np.dot(np.asarray(center, dtype=np.float32), np.asarray(text_emb, dtype=np.float32)))


def round_score(s: float | None, decimals: int) -> float | None:
    if s is None or not math.isfinite(s):
        return None
    return round(float(s), decimals)


def rank(scores: dict[int, float | None], top_k: int | None = None, decimals: int = 6) -> list[tuple[int, float | None]]:
    """Sort by (-rounded score, objectID); missing / non-finite scores go last (by objectID)."""
    finite = [(oid, round_score(s, decimals)) for oid, s in scores.items() if round_score(s, decimals) is not None]
    missing = [(oid, None) for oid, s in scores.items() if round_score(s, decimals) is None]
    ordered = sorted(finite, key=lambda x: (-x[1], x[0])) + sorted(missing, key=lambda x: x[0])
    return ordered if top_k is None else ordered[:top_k]
