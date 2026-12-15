"""Registry of named failure injections.

Every injection works on a temporary copy (files in a TemporaryDirectory) or an in-memory copy
(embedding cache) and NEVER modifies the frozen dataset. Each produces an InjectionResult with
the expected vs actual decision, which obligation detected it, and whether repair was attempted
and succeeded.
"""
from __future__ import annotations

import hashlib
import json
import tempfile
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np

from src.data import blank_fields
from src.pipeline import Context, _score_one, evaluate_result


@dataclass
class InjectionResult:
    failure_id: str
    description: str
    query_id: str
    target_object_id: int
    clean_decision: str | None
    expected_decision: str
    allowed_decisions: list[str]
    actual_decision: str
    detected: bool
    detected_by: list[str]
    repair_attempted: bool
    repair_succeeded: bool | None
    expected_repair_success: bool | None
    score: float | None
    score_high: bool | None
    passed: bool
    notes: list[str] = field(default_factory=list)
    record: dict | None = None  # full trace record of the injected evaluation

    def to_dict(self, with_record: bool = False) -> dict:
        d = asdict(self)
        if not with_record:
            d.pop("record")
        return d


@dataclass
class Injection:
    failure_id: str
    description: str
    apply: Callable  # (ctx, target_oid, tmpdir, other_oid) -> Context
    expect: Callable  # (clean_decision, encoder_available) -> (expected, allowed, expected_repair_success)
    must_detect: list[str] | None = None  # obligations of which at least one must detect it


REGISTRY: dict[str, Injection] = {}


def register(inj: Injection) -> Injection:
    REGISTRY[inj.failure_id] = inj
    return inj


def garbage_bytes(seed: str, n: int = 4096) -> bytes:
    out, h = b"", seed.encode()
    while len(out) < n:
        h = hashlib.sha256(h).digest()
        out += h
    return out[:n]


# ----------------------------------------------------------------------------- injections
def _missing_artist_date(ctx: Context, oid: int, tmp: Path, other: int | None) -> Context:
    meta = json.loads(ctx.dataset.record(oid).metadata_path.read_text(encoding="utf-8"))
    p = tmp / f"{oid}.json"
    p.write_bytes((json.dumps(blank_fields(meta, ["artistDisplayName", "objectDate"]), indent=2, sort_keys=True) + "\n").encode())
    return ctx.derive(dataset=ctx.dataset.derive("missing_artist_date", metadata_paths={oid: p}), cache=ctx.cache.copy())


def _corrupt_image(ctx: Context, oid: int, tmp: Path, other: int | None) -> Context:
    p = tmp / f"{oid}.jpg"
    p.write_bytes(garbage_bytes(f"corrupt:{oid}"))
    return ctx.derive(dataset=ctx.dataset.derive("corrupt_image", image_paths={oid: p}), cache=ctx.cache.copy())


def _missing_embedding_repairable(ctx: Context, oid: int, tmp: Path, other: int | None) -> Context:
    cache = ctx.cache.copy()
    cache.delete(oid)  # cache entry deleted; image on disk is fine -> repair can recompute it
    return ctx.derive(cache=cache)


def _mismatched_image_metadata(ctx: Context, oid: int, tmp: Path, other: int | None) -> Context:
    a, b = ctx.dataset.record(oid), ctx.dataset.record(other)
    ds = ctx.dataset.derive("mismatched_image_metadata", image_paths={oid: b.image_path, other: a.image_path})
    return ctx.derive(dataset=ds, cache=ctx.cache.copy())


def _tampered_record_swap(ctx: Context, oid: int, tmp: Path, other: int | None) -> Context:
    """Swap in another object's image AND rewrite the claimed record's expected hash to match it.

    The record is now internally consistent, so the evidence checker's hash comparison passes. Only
    the consistency checker, which looks the bytes up in the frozen manifest index, can tell that the
    image belongs to a different object.
    """
    b = ctx.dataset.record(other)
    ds = ctx.dataset.derive("tampered_record_swap", image_paths={oid: b.image_path})
    ds.records[int(oid)] = replace(ds.records[int(oid)], image_sha256=b.image_sha256)
    return ctx.derive(dataset=ds, cache=ctx.cache.copy())


def _invalid_embedding(kind: str):
    def apply(ctx: Context, oid: int, tmp: Path, other: int | None) -> Context:
        cache = ctx.cache.copy()
        v = np.full(cache.dim, np.nan, np.float32) if kind == "nan" else np.zeros(cache.dim, np.float32)
        cache.set_vector(oid, v, status="ok")  # status claims ok: the checker must catch the bad vector itself
        return ctx.derive(cache=cache)
    return apply


def _identity(ctx: Context, oid: int, tmp: Path, other: int | None) -> Context:
    return ctx.derive(cache=ctx.cache.copy())


NOT_VERIFIED = ["unverified", "defer"]

register(Injection("missing_artist_date", "Blank artistDisplayName and objectDate in a temp copy of the metadata.",
                   _missing_artist_date, lambda c, enc: ("unverified", NOT_VERIFIED, None), ["OBL_META_FIELDS"]))
register(Injection("corrupt_image", "Overwrite the image bytes (temp copy) with garbage; local repair cannot restore it.",
                   _corrupt_image, lambda c, enc: ("defer", ["defer"], False), ["OBL_IMAGE_AVAILABLE"]))
register(Injection("missing_embedding_repairable",
                   "Delete the object's embedding-cache entry (in-memory copy); the image is fine so repair can recompute it.",
                   _missing_embedding_repairable,
                   lambda c, enc: ((c, [c], True) if enc else ("defer", ["defer"], False)),
                   ["OBL_EMBEDDING_VALID", "OBL_SCORE_AVAILABLE"]))
register(Injection("mismatched_image_metadata", "Swap two objects' image files (redirected paths; frozen files untouched).",
                   _mismatched_image_metadata, lambda c, enc: ("defer", NOT_VERIFIED, False), ["OBL_IMAGE_AVAILABLE"]))
register(Injection("tampered_record_swap",
                   "Swap in another object's image and rewrite the claimed record's expected hash to match "
                   "(derived view; frozen files and manifest untouched).",
                   _tampered_record_swap, lambda c, enc: ("defer", ["defer"], False), ["OBL_PAIRING"]))
register(Injection("invalid_embedding_nan", "Replace the cached embedding with NaNs (in-memory copy).",
                   _invalid_embedding("nan"),
                   lambda c, enc: ((c, [c], True) if enc else ("defer", ["defer"], False)),
                   ["OBL_EMBEDDING_VALID", "OBL_SCORE_AVAILABLE"]))
register(Injection("invalid_embedding_zero", "Replace the cached embedding with a zero vector (in-memory copy).",
                   _invalid_embedding("zero"),
                   lambda c, enc: ((c, [c], True) if enc else ("defer", ["defer"], False)),
                   ["OBL_EMBEDDING_VALID"]))
register(Injection("adversarial_high_similarity",
                   "Adversarial query: the visual description matches, but a stated metadata constraint contradicts the record.",
                   _identity, lambda c, enc: ("unverified", NOT_VERIFIED, None), ["OBL_CRITERIA"]))


# ----------------------------------------------------------------------------- runner
def run_injection(failure_id: str, base: Context, query: dict, text_emb, target_oid: int,
                  clean_record: dict | None, other_oid: int | None = None) -> InjectionResult:
    inj = REGISTRY[failure_id]
    clean_decision = clean_record["decision"] if clean_record else None
    expected, allowed, exp_repair = inj.expect(clean_decision, base.encoder is not None)
    notes: list[str] = []
    with tempfile.TemporaryDirectory(prefix=f"inj_{failure_id}_") as td:
        ctx = inj.apply(base, int(target_oid), Path(td), other_oid)
        score = _score_one(ctx, text_emb, int(target_oid))
        rank_pos = clean_record.get("rank") if clean_record else None
        rec = evaluate_result(ctx, query, text_emb, int(target_oid), rank_pos, score, condition=f"injection:{failure_id}")
    pre = rec["obligations_before_repair"] or rec["obligations"]
    detected_by = sorted(o for o, r in pre.items() if r["status"] != "pass")
    if clean_record:
        # only count obligations that passed on the clean evaluation of the same pair
        clean_ok = {o for o, r in clean_record["obligations"].items() if r["status"] == "pass"}
        if failure_id != "adversarial_high_similarity":
            detected_by = [o for o in detected_by if o in clean_ok]
    must = inj.must_detect or []
    detected = bool(detected_by) and (not must or any(o in detected_by for o in must))
    actual = rec["decision"]
    passed = actual in allowed and detected
    if exp_repair is not None:
        passed = passed and bool(rec["repair"]["attempted"]) and (rec["repair"]["succeeded"] == exp_repair)
    if failure_id in ("corrupt_image", "mismatched_image_metadata", "tampered_record_swap") and not rec["repair"]["attempted"]:
        passed = False
        notes.append("repair was expected to be attempted before deferring")
    score_high = None if rec["score"] is None else bool(rec["score"] >= base.verify_threshold)
    if failure_id == "adversarial_high_similarity":
        notes.append(f"score {rec['score']} vs verify threshold {base.verify_threshold}: "
                     f"{'high (>= verify)' if score_high else 'below verify threshold'}")
    if clean_decision is not None and clean_decision != "verified" and failure_id != "adversarial_high_similarity":
        notes.append(f"clean decision for this pair was '{clean_decision}' (no verified target available)")
    return InjectionResult(failure_id, inj.description, query["query_id"], int(target_oid), clean_decision, expected,
                           list(allowed), actual, detected, detected_by, bool(rec["repair"]["attempted"]),
                           rec["repair"]["succeeded"], exp_repair, rec["score"], score_high, passed, notes, rec)


def pick_targets(clean_trace: list[dict], exclude_queries: set[str]) -> list[dict]:
    """Deterministic targets: verified clean results ordered by (-score, query_id, object_id)."""
    cands = [r for r in clean_trace if r["decision"] == "verified" and r["query_id"] not in exclude_queries]
    if not cands:
        cands = [r for r in clean_trace if r["query_id"] not in exclude_queries and r["score"] is not None]
    return sorted(cands, key=lambda r: (-(r["score"] or 0), r["query_id"], r["object_id"]))


def run_injections(names: list[str], base: Context, queries: dict[str, dict], text_embs: dict, clean_trace: list[dict]) -> list[InjectionResult]:
    adversarial = sorted(q for q, d in queries.items() if d.get("adversarial"))
    targets = pick_targets(clean_trace, set(adversarial))
    if not targets:
        raise RuntimeError("no clean results available to target failure injections")
    t0 = targets[0]
    # a second, different object for the swap injection
    other = next((r["object_id"] for r in targets if r["object_id"] != t0["object_id"]),
                 next(o for o in base.dataset.object_ids if o != t0["object_id"]))
    results = []
    for name in names:
        if name not in REGISTRY:
            raise KeyError(f"unknown failure injection '{name}'. Known: {sorted(REGISTRY)}")
        if name == "adversarial_high_similarity":
            if not adversarial:
                continue
            for qid in adversarial:
                top = min((r for r in clean_trace if r["query_id"] == qid), key=lambda r: r["rank"], default=None)
                if top is None:
                    continue
                results.append(run_injection(name, base, queries[qid], text_embs[qid], top["object_id"], top))
        else:
            results.append(run_injection(name, base, queries[t0["query_id"]], text_embs[t0["query_id"]],
                                         t0["object_id"], t0, other_oid=other))
    return results
