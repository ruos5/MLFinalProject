"""Threshold calibration on the val split only (A2 interface).

Rule (deterministic, documented in thresholds.json):
  * Candidate thresholds: fixed grid start..stop (inclusive) with `step`.
  * Admissions at threshold t = val CLIP top-k results with score >= t.
  * verify_threshold = smallest grid t whose admission set has at least `min_admissions`
    results and a false-admission rate (non-relevant / admitted) <= `target_false_admission_rate`.
    If no t qualifies, the most conservative grid value (stop) is used.
  * suggest_threshold = largest grid t <= verify_threshold such that at least
    `suggest_relevant_coverage` of the relevant val top-k results have score >= t
    (so most relevant items are at least suggested). If there are no relevant results,
    suggest_threshold = verify_threshold.
Unjudged results count as non-relevant. Thresholds are then held fixed for the test split.
"""
from __future__ import annotations


def _grid(start: float, stop: float, step: float) -> list[float]:
    n = int(round((stop - start) / step))
    return [round(start + i * step, 6) for i in range(n + 1)]


def calibrate(val_results: list[tuple[str, int, float]], qrels: dict[str, dict[int, int]], cfg: dict,
              labels_status: str) -> dict:
    """val_results: (query_id, object_id, score) for every val top-k result."""
    grid = _grid(float(cfg.get("grid_start", 0.15)), float(cfg.get("grid_stop", 0.40)), float(cfg.get("grid_step", 0.0025)))
    target = float(cfg.get("target_false_admission_rate", 0.2))
    min_adm = int(cfg.get("min_admissions", 5))
    cover = float(cfg.get("suggest_relevant_coverage", 0.9))
    rows = [(q, o, s, int(qrels.get(q, {}).get(o, 0))) for q, o, s in val_results if s is not None]

    def stats(t):
        adm = [r for r in rows if r[2] >= t]
        rel = sum(r[3] for r in adm)
        far = (len(adm) - rel) / len(adm) if adm else None
        return {"threshold": t, "admitted": len(adm), "relevant_admitted": rel,
                "admission_precision": (rel / len(adm)) if adm else None, "false_admission_rate": far}

    table = [stats(t) for t in grid]
    verify, met = grid[-1], False
    for st in table:
        if st["admitted"] >= min_adm and st["false_admission_rate"] is not None and st["false_admission_rate"] <= target:
            verify, met = st["threshold"], True
            break
    rel_scores = sorted(r[2] for r in rows if r[3] == 1)
    if rel_scores:
        suggest = grid[0]
        for t in grid:
            if t > verify:
                break
            if sum(1 for s in rel_scores if s >= t) / len(rel_scores) >= cover:
                suggest = t
    else:
        suggest = verify
    suggest = min(suggest, verify)
    n_rel = len(rel_scores)
    at_verify = stats(verify)
    return {
        "verify_threshold": verify,
        "suggest_threshold": suggest,
        "split": "val",
        "labels_status": labels_status,
        "rule": {
            "description": __doc__.strip(),
            "grid": {"start": grid[0], "stop": grid[-1], "step": float(cfg.get("grid_step", 0.0025)), "n": len(grid)},
            "target_false_admission_rate": target,
            "min_admissions": min_adm,
            "suggest_relevant_coverage": cover,
            "target_met": met,
        },
        "val_metrics": {
            "n_val_results": len(rows),
            "n_val_queries": len({r[0] for r in rows}),
            "n_relevant_results": n_rel,
            "at_verify_threshold": at_verify,
            "relevant_coverage_at_suggest": (sum(1 for s in rel_scores if s >= suggest) / n_rel) if n_rel else None,
            "relevant_coverage_at_verify": (sum(1 for s in rel_scores if s >= verify) / n_rel) if n_rel else None,
        },
        "grid_table": table,
    }
