"""Per-result evaluation: checks -> (bounded repair) -> claims -> gate decision -> trace record."""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from src import gate, rewording
from src.checkers.consistency_checker import ConsistencyChecker
from src.checkers.evidence_checker import EvidenceChecker
from src.claims import build_claims
from src.repair import attempt_repair
from src.retrieve import center_offset, rank, round_score, score_all


@dataclass
class Context:
    dataset: object
    cache: object
    encoder: object | None
    identity: dict
    required_fields: list[str]
    verify_threshold: float
    suggest_threshold: float
    top_k: int = 10
    decimals: int = 6
    repair_enabled: bool = True
    repair_max_attempts: int = 2
    norm_tol: float = 1e-3
    check_timeout_s: float = 10.0
    cache_hash: str | None = None
    score_center: np.ndarray | None = None      # reference mean image embedding; None = raw cosine scores
    rewording_tolerance: float | None = None    # None = rewording check off (OBL_REWORDING passes)
    reword_memo: dict = field(default_factory=dict)   # query text -> embeddings of its rewordings (shared by derive)
    checker: EvidenceChecker = field(init=False)
    consistency: ConsistencyChecker = field(init=False)

    def __post_init__(self):
        self.checker = EvidenceChecker(self.dataset, self.cache, self.identity, self.required_fields,
                                       self.verify_threshold, self.norm_tol, self.check_timeout_s,
                                       self.rewording_tolerance)
        self.consistency = ConsistencyChecker(self.dataset, self.check_timeout_s)

    def reworded(self, query: dict, oid: int) -> list[float | None] | None:
        """Scores of (query, object) under the fixed rewordings; None when the check is off."""
        if self.rewording_tolerance is None:
            return None
        return rewording.reworded_scores(self.encoder, self.cache, self.score_center, self.decimals,
                                         self.reword_memo, query.get("text", ""), oid)

    def check(self, query: dict, oid: int, score: float | None, reworded: list | None = None) -> dict[str, dict]:
        """Run both independent checkers and return every required obligation, in gate order."""
        out = dict(self.checker.check(query, oid, score, reworded))
        out.update(self.consistency.check(query, oid, score))
        return {o: out[o] for o in gate.REQUIRED_OBLIGATIONS}

    def invalidate(self, oid: int) -> None:
        self.checker.invalidate(oid)
        self.consistency.invalidate(oid)

    def derive(self, dataset=None, cache=None) -> "Context":
        """New context over a derived dataset view and/or cache copy (fresh checker memo)."""
        return Context(dataset or self.dataset, cache or self.cache, self.encoder, self.identity,
                       self.required_fields, self.verify_threshold, self.suggest_threshold, self.top_k,
                       self.decimals, self.repair_enabled, self.repair_max_attempts, self.norm_tol,
                       self.check_timeout_s, self.cache_hash, self.score_center, self.rewording_tolerance,
                       self.reword_memo)

    @property
    def thresholds(self) -> dict:
        th = {"verify": self.verify_threshold, "suggest": self.suggest_threshold}
        if self.rewording_tolerance is not None:
            th["rewording_tolerance"] = self.rewording_tolerance
        return th


def _score_one(ctx: Context, text_emb, oid: int) -> float | None:
    v = ctx.cache.vector(oid)
    if v is None:
        return None
    with np.errstate(invalid="ignore"):
        raw = float(np.dot(v.astype(np.float32), np.asarray(text_emb, np.float32)))
    return round_score(raw - center_offset(text_emb, ctx.score_center), ctx.decimals)


def evaluate_result(ctx: Context, query: dict, text_emb, oid: int, rank_pos: int | None,
                    score: float | None, condition: str = "clean") -> dict:
    oid = int(oid)
    score_initial = score
    reworded = ctx.reworded(query, oid)
    checks = ctx.check(query, oid, score, reworded)
    repair = {"attempted": False, "succeeded": None, "actions": [], "reason": ""}
    checks_before = None
    if ctx.repair_enabled and any(checks[o]["status"] != "pass" for o in gate.CORE_OBLIGATIONS):
        checks_before = checks
        repair = attempt_repair(oid, ctx.dataset, ctx.cache, ctx.encoder, checks, ctx.repair_max_attempts, ctx.norm_tol)
        ctx.invalidate(oid)
        score = _score_one(ctx, text_emb, oid)
        reworded = ctx.reworded(query, oid)
        checks = ctx.check(query, oid, score, reworded)
        repair["succeeded"] = all(checks[o]["status"] == "pass" for o in gate.CORE_OBLIGATIONS)
    g = gate.decide(checks, score, ctx.suggest_threshold)
    meta = ctx.dataset.load_metadata(oid)
    claims = build_claims(query, oid, score, meta, ctx.dataset.record(oid), checks,
                          ctx.identity.get("model_tag", ""), ctx.cache_hash)
    return {
        "condition": condition,
        "query_id": query["query_id"],
        "split": query.get("split"),
        "adversarial": bool(query.get("adversarial", False)),
        "object_id": oid,
        "rank": rank_pos,
        "score_initial": score_initial,
        "score": score,
        "reworded_scores": reworded,
        "thresholds": ctx.thresholds,
        "obligations": checks,
        "obligations_before_repair": checks_before,
        "repair": repair,
        "claims": [c.to_dict() for c in claims],
        "decision": g["decision"],
        "decision_reasons": g["reasons"],
    }


def retrieve_clip(ctx: Context, text_emb, top_k: int | None = None) -> list[tuple[int, float | None]]:
    scores = score_all(text_emb, ctx.cache, ctx.dataset.object_ids)
    off = center_offset(text_emb, ctx.score_center)
    if off:
        scores = {oid: (None if s is None else s - off) for oid, s in scores.items()}
    return rank(scores, top_k if top_k is not None else ctx.top_k, ctx.decimals)


def run_queries(ctx: Context, queries: list[dict], text_embs: dict[str, np.ndarray], bm25=None,
                condition: str = "clean") -> tuple[list[dict], list[dict]]:
    """Gate the CLIP top-k for every query; also produce BM25 rankings. Returns (trace, bm25_runs)."""
    trace, bm25_runs = [], []
    for q in sorted(queries, key=lambda q: q["query_id"]):
        ranked = retrieve_clip(ctx, text_embs[q["query_id"]])
        for i, (oid, s) in enumerate(ranked, start=1):
            trace.append(evaluate_result(ctx, q, text_embs[q["query_id"]], oid, i, s, condition))
        if bm25 is not None:
            br = bm25.rank(q["text"], ctx.top_k, ctx.decimals)
            bm25_runs.append({"condition": condition, "query_id": q["query_id"], "split": q.get("split"),
                              "ranking": [[int(o), s] for o, s in br]})
    return trace, bm25_runs


# ---------------------------------------------------------------------------- replay
def replay_decision(record: dict) -> str:
    """Recompute the gate decision from a trace record alone (no model, no data files).

    The threshold obligation is re-derived from the recorded score and thresholds, and the rewording
    obligation from the recorded reworded scores and tolerance. All other obligations are taken from
    the recorded checker output.
    """
    checks = {o: dict(record["obligations"].get(o) or {"status": "unknown"}) for o in gate.REQUIRED_OBLIGATIONS}
    s = record.get("score")
    vt = record["thresholds"]["verify"]
    if s is None or not math.isfinite(float(s)):
        checks["OBL_THRESHOLD"] = {"status": "unknown"}
    else:
        checks["OBL_THRESHOLD"] = {"status": "pass" if float(s) >= vt else "fail"}
    tol = record["thresholds"].get("rewording_tolerance")
    if tol is not None:
        checks[rewording.OBLIGATION] = {"status": rewording.status(record.get("reworded_scores"), vt, tol)[0]}
    return gate.decide(checks, s, record["thresholds"]["suggest"])["decision"]


def replay_trace(records: list[dict]) -> dict:
    mismatches = []
    for r in records:
        d = replay_decision(r)
        if d != r["decision"]:
            mismatches.append({"query_id": r["query_id"], "object_id": r["object_id"], "condition": r.get("condition"),
                               "recorded": r["decision"], "replayed": d})
    return {"n_records": len(records), "n_mismatches": len(mismatches), "mismatches": mismatches[:50]}
