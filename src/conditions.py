"""Evaluation conditions (evaluated next to 'clean' on the test split).

  missing_metadata  a seeded `fraction` of objects get artistDisplayName/objectDate blanked
                    (temp metadata copies). Affects BM25 and the OBL_META_FIELDS obligation.
  corrupted_images  a seeded `fraction` of objects get garbage image bytes (temp copies).
                    Local repair cannot restore them -> they must defer.
  shifted_queries   distribution shift on the query side: a seeded perturbation drops ~30% of
                    the words and lower-cases the text (CLIP and BM25 both see the shifted text).
  adversarial       only the adversarial queries (clean data).
All conditions work on temporary / in-memory copies; the frozen dataset is never modified.
"""
from __future__ import annotations

import json
import random
import tempfile
from pathlib import Path

from src.baseline import BM25Baseline
from src.data import blank_fields
from src.failures import garbage_bytes
from src.pipeline import Context, run_queries

CONDITIONS = ["missing_metadata", "corrupted_images", "shifted_queries", "adversarial"]


def _pick(ids: list[int], fraction: float, seed: str) -> list[int]:
    ids = sorted(ids)
    n = max(1, int(round(len(ids) * fraction)))
    return sorted(random.Random(seed).sample(ids, n))


def shift_query(text: str, seed: str, drop: float = 0.3) -> str:
    rng = random.Random(seed)
    words = text.split()
    kept = [w for w in words if rng.random() >= drop] or words[:1]
    return " ".join(kept).lower()


def run_condition(name: str, base: Context, queries: list[dict], text_embs: dict, encoder, bm25_kwargs: dict,
                  seed: int, fraction: float) -> tuple[list[dict], list[dict], dict]:
    """Returns (trace, bm25_runs, info)."""
    info: dict = {"condition": name}
    with tempfile.TemporaryDirectory(prefix=f"cond_{name}_") as td:
        tmp = Path(td)
        ctx, qs, embs = base.derive(cache=base.cache.copy()), list(queries), dict(text_embs)
        if name == "missing_metadata":
            ids = _pick(base.dataset.object_ids, fraction, f"{seed}:{name}")
            paths = {}
            for oid in ids:
                meta = json.loads(base.dataset.record(oid).metadata_path.read_text(encoding="utf-8"))
                p = tmp / f"{oid}.json"
                p.write_bytes((json.dumps(blank_fields(meta, ["artistDisplayName", "objectDate"]), indent=2, sort_keys=True) + "\n").encode())
                paths[oid] = p
            ctx = base.derive(dataset=base.dataset.derive(name, metadata_paths=paths), cache=base.cache.copy())
            info.update(n_affected_objects=len(ids), affected_objects=ids, fraction=fraction)
        elif name == "corrupted_images":
            ids = _pick(base.dataset.object_ids, fraction, f"{seed}:{name}")
            paths = {}
            for oid in ids:
                p = tmp / f"{oid}.jpg"
                p.write_bytes(garbage_bytes(f"cond:{oid}"))
                paths[oid] = p
            ctx = base.derive(dataset=base.dataset.derive(name, image_paths=paths), cache=base.cache.copy())
            info.update(n_affected_objects=len(ids), affected_objects=ids, fraction=fraction)
        elif name == "shifted_queries":
            if encoder is None:
                raise RuntimeError("shifted_queries needs the text encoder")
            qs = [dict(q, text=shift_query(q["text"], f"{seed}:{q['query_id']}"), original_text=q["text"]) for q in queries]
            vecs = encoder.encode_texts([q["text"] for q in qs])
            embs = {q["query_id"]: v for q, v in zip(qs, vecs)}
            info.update(shifted_texts={q["query_id"]: q["text"] for q in qs}, drop_fraction=0.3)
        elif name == "adversarial":
            qs = [q for q in queries if q.get("adversarial")]
            info.update(n_adversarial_queries=len(qs))
        else:
            raise KeyError(f"unknown condition '{name}'")
        bm25 = BM25Baseline(ctx.dataset, **bm25_kwargs)
        trace, bm25_runs = run_queries(ctx, qs, embs, bm25, condition=name)
    info["n_queries"] = len(qs)
    return trace, bm25_runs, info
