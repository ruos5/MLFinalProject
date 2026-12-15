"""Queries and relevance labels."""
from __future__ import annotations

from pathlib import Path

from src.runtime import read_jsonl, resolve


def load_queries(path: str | Path, query_ids: list[str] | None = None, splits: list[str] | None = None) -> list[dict]:
    qs = read_jsonl(resolve(path))
    if query_ids:
        wanted = set(query_ids)
        qs = [q for q in qs if q["query_id"] in wanted]
    if splits:
        qs = [q for q in qs if q.get("split") in splits]
    return sorted(qs, key=lambda q: q["query_id"])


def _rows(path: Path) -> list[dict]:
    return read_jsonl(path) if path.exists() and path.stat().st_size > 0 else []


def label_sources(labels_cfg: dict) -> dict:
    """Which label source is used for each query.

    A query with at least one manual label uses ONLY its manual labels (anything not judged by hand
    counts as non-relevant). A query with no manual labels falls back to the auto-generated draft
    pool. labels_status is 'manual' when no query falls back, 'mixed' when some do, 'draft' when
    there are no manual labels at all, and 'none' when there are no labels.
    """
    manual_path = resolve(labels_cfg.get("manual", "data/queries/qrels.jsonl"))
    draft_path = resolve(labels_cfg.get("draft", "data/queries/qrels_draft.jsonl"))
    manual, draft = _rows(manual_path), _rows(draft_path)
    manual_q = sorted({r["query_id"] for r in manual})
    draft_q = sorted({r["query_id"] for r in draft} - set(manual_q))
    if manual and draft_q:
        status = "mixed"
    elif manual:
        status = "manual"
    elif draft:
        status = "draft"
    else:
        status = "none"
    return {"labels_status": status,
            "manual_path": manual_path.as_posix() if manual else "",
            "draft_path": draft_path.as_posix() if (draft and status in ("draft", "mixed")) else "",
            "manual_queries": manual_q, "draft_queries": draft_q if status != "manual" else [],
            "n_manual_pairs": len(manual),
            "n_draft_pairs_used": sum(1 for r in draft if r["query_id"] in set(draft_q)) if status != "manual" else 0}


def load_qrels(labels_cfg: dict) -> tuple[dict[str, dict[int, int]], str, str]:
    """Return ({query_id: {object_id: relevance}}, labels_status, path of the primary label file).

    See label_sources for the per-query rule. Manual labels are in data/queries/qrels.jsonl
    (source='manual'); the draft pool (source='draft_auto') is never presented as manual.
    """
    src = label_sources(labels_cfg)
    status = src["labels_status"]
    if status == "none":
        return {}, "none", ""
    manual_q = set(src["manual_queries"])
    rows = _rows(Path(src["manual_path"])) if src["manual_path"] else []
    if src["draft_path"]:
        rows += [r for r in _rows(Path(src["draft_path"])) if r["query_id"] not in manual_q]
    q: dict[str, dict[int, int]] = {}
    for r in rows:
        q.setdefault(r["query_id"], {})[int(r["object_id"])] = int(r["relevance"])
    return q, status, src["manual_path"] or src["draft_path"]
