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


def load_qrels(labels_cfg: dict) -> tuple[dict[str, dict[int, int]], str, str]:
    """Return ({query_id: {object_id: relevance}}, labels_status, path).

    Manual labels (data/queries/qrels.jsonl) take precedence; otherwise the auto-generated
    draft pool (source='draft_auto') is used and labels_status is 'draft'.
    """
    manual = resolve(labels_cfg.get("manual", "data/queries/qrels.jsonl"))
    draft = resolve(labels_cfg.get("draft", "data/queries/qrels_draft.jsonl"))
    if manual.exists() and manual.stat().st_size > 0:
        rows, status, path = read_jsonl(manual), "manual", manual
    elif draft.exists():
        rows, status, path = read_jsonl(draft), "draft", draft
    else:
        return {}, "none", ""
    q: dict[str, dict[int, int]] = {}
    for r in rows:
        q.setdefault(r["query_id"], {})[int(r["object_id"])] = int(r["relevance"])
    return q, status, Path(path).as_posix()
