"""Rewording check (OBL_REWORDING): a verified match must not depend on the exact wording of the query.

The query is re-scored under a fixed list of rewordings ("a photo of {q}", "an artwork showing {q}", ...).
Each rewording is scored exactly like the query itself (same model, same image embedding, same score
definition). The obligation passes when every reworded score is at least

    floor = verify_threshold - tolerance

A missing or non-finite reworded score gives `unknown`, which counts as a fail for verification.

The templates are fixed in this file and are not selected per query or per result. The tolerance is the
only fitted value. It is chosen on the validation split only (see `calibrate_tolerance`), stored in
artifacts/calibration/thresholds.json next to the thresholds, and held fixed for the test split.
Rankings do not change: the rewordings are used only by this check.
"""
from __future__ import annotations

import math

import numpy as np

from src.retrieve import center_offset, round_score

OBLIGATION = "OBL_REWORDING"
TEMPLATES: tuple[str, ...] = (
    "a photo of {q}",
    "a picture of {q}",
    "an image of {q}",
    "an artwork showing {q}",
    "a museum photograph of {q}",
    "{q}, in a museum collection",
    "this is {q}",
    "a close-up photo of {q}",
)
RULE = ("tolerance = smallest grid value (0, step, ..., max) for which no relevant validation result with "
        "score >= verify_threshold fails the check; if no grid value qualifies, the largest one is used. "
        "Unjudged results count as non-relevant.")


def reword(text: str) -> list[str]:
    return [t.format(q=str(text).strip()) for t in TEMPLATES]


def embed_rewordings(encoder, text: str, memo: dict) -> np.ndarray | None:
    """Text embeddings of the rewordings of one query text, computed once per text. None without an encoder."""
    if encoder is None:
        return None
    if text not in memo:
        memo[text] = np.asarray(encoder.encode_texts(reword(text)), dtype=np.float32)
    return memo[text]


def reworded_scores(encoder, cache, center, decimals: int, memo: dict, text: str, oid: int) -> list[float | None]:
    """One score per template for (query text, object), in template order. None marks an unavailable score."""
    embs = embed_rewordings(encoder, text, memo)
    v = cache.vector(int(oid))
    if embs is None or v is None:
        return [None] * len(TEMPLATES)
    v = v.astype(np.float32)
    out = []
    for e in embs:
        with np.errstate(invalid="ignore"):
            raw = float(np.dot(v, e))
        out.append(round_score(raw - center_offset(e, center), decimals))
    return out


def floor_for(verify_threshold: float, tolerance: float) -> float:
    return round(float(verify_threshold) - float(tolerance), 6)


def status(reworded, verify_threshold: float, tolerance: float | None) -> tuple[str, str]:
    """(pass|fail|unknown, reason). Also used by replay, so it depends only on recorded values."""
    if tolerance is None:
        return "pass", "rewording check is not enabled for this run"
    if not reworded:
        return "unknown", "no reworded scores were computed"
    bad = [i for i, s in enumerate(reworded) if s is None or not math.isfinite(float(s))]
    if bad:
        return "unknown", f"{len(bad)} of {len(reworded)} reworded scores are missing or not finite"
    floor = floor_for(verify_threshold, tolerance)
    lowest = min(range(len(reworded)), key=lambda i: (float(reworded[i]), i))
    low = float(reworded[lowest])
    if low >= floor:
        return "pass", f"all {len(reworded)} reworded scores >= {floor:.4f} (lowest {low:.6f})"
    return "fail", f"reworded score {low:.6f} (rewording {lowest + 1} of {len(reworded)}) < {floor:.4f}"


def calibrate_tolerance(rows: list[tuple[float, int, float | None]], verify_threshold: float, step: float = 0.005,
                        max_tolerance: float = 0.05) -> dict:
    """rows: (score, relevant 0/1, lowest reworded score or None) for every validation top-k result."""
    admitted = [r for r in rows if r[0] is not None and r[0] >= verify_threshold]
    n = int(round(max_tolerance / step))
    table = []
    for i in range(n + 1):
        tol = round(i * step, 6)
        floor = floor_for(verify_threshold, tol)
        kept = [r for r in admitted if r[2] is not None and r[2] >= floor]
        table.append({"tolerance": tol, "floor": floor, "kept": len(kept), "relevant_kept": sum(r[1] for r in kept),
                      "blocked": len(admitted) - len(kept),
                      "relevant_blocked": sum(r[1] for r in admitted) - sum(r[1] for r in kept)})
    chosen = next((row for row in table if row["relevant_blocked"] == 0), None)
    met = chosen is not None
    chosen = chosen or table[-1]
    return {"enabled": True, "tolerance": chosen["tolerance"], "floor": chosen["floor"], "templates": list(TEMPLATES),
            "split": "val", "rule": RULE, "rule_met": met, "grid": {"step": float(step), "max": float(max_tolerance)},
            "val_metrics": {"n_admitted": len(admitted), "n_relevant_admitted": sum(r[1] for r in admitted),
                            "at_tolerance": chosen},
            "grid_table": table}
