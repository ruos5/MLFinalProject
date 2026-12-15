"""Label sources: manual labels win per query, drafts are only a fallback and are never called manual."""
from __future__ import annotations

import json

from src.queries import label_sources, load_qrels


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return str(path)


def _cfg(tmp_path, manual_rows, draft_rows):
    cfg = {"manual": str(tmp_path / "qrels.jsonl"), "draft": str(tmp_path / "qrels_draft.jsonl")}
    if manual_rows is not None:
        _write(tmp_path / "qrels.jsonl", manual_rows)
    if draft_rows is not None:
        _write(tmp_path / "qrels_draft.jsonl", draft_rows)
    return cfg


DRAFT = [{"query_id": "q1", "object_id": 1, "relevance": 1, "source": "draft_auto"},
         {"query_id": "q1", "object_id": 2, "relevance": 1, "source": "draft_auto"},
         {"query_id": "q2", "object_id": 3, "relevance": 1, "source": "draft_auto"}]


def test_draft_only(tmp_path):
    qrels, status, path = load_qrels(_cfg(tmp_path, None, DRAFT))
    assert status == "draft" and path.endswith("qrels_draft.jsonl") and qrels["q1"] == {1: 1, 2: 1}


def test_full_manual_ignores_drafts(tmp_path):
    manual = [{"query_id": "q1", "object_id": 1, "relevance": 0, "source": "manual"},
              {"query_id": "q2", "object_id": 3, "relevance": 1, "source": "manual"}]
    qrels, status, path = load_qrels(_cfg(tmp_path, manual, DRAFT))
    assert status == "manual" and path.endswith("qrels.jsonl")
    assert qrels == {"q1": {1: 0}, "q2": {3: 1}}  # q1/object 2 is unjudged by hand -> not relevant, draft not used


def test_partial_manual_is_mixed_and_falls_back_per_query(tmp_path):
    manual = [{"query_id": "q1", "object_id": 1, "relevance": 0, "source": "manual"}]
    cfg = _cfg(tmp_path, manual, DRAFT)
    qrels, status, _ = load_qrels(cfg)
    assert status == "mixed" and qrels == {"q1": {1: 0}, "q2": {3: 1}}
    src = label_sources(cfg)
    assert src["manual_queries"] == ["q1"] and src["draft_queries"] == ["q2"] and src["n_draft_pairs_used"] == 1


def test_no_labels(tmp_path):
    assert load_qrels(_cfg(tmp_path, None, None)) == ({}, "none", "")
