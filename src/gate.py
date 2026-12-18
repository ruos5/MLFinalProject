"""Fail-closed action gate: exactly one decision per result.

  verified    every required obligation passes. Exceptions, timeouts, missing values and
              'unknown' all count as fail.
  unverified  the core evidence (image, embedding, score) is usable and score >= suggest
              threshold, but some verification obligation failed or was unknown.
  defer       core evidence is missing/invalid (after repair), or score < suggest threshold.

The required obligations come from two independent checkers: the evidence checker (seven
obligations) and the consistency checker (OBL_PAIRING). An image that does not belong to the
claimed object is unusable evidence, so OBL_PAIRING is a core obligation.

A high similarity score never overrides a failed check.
INVARIANT (asserted here and tested): no result is ever 'verified' while any obligation is not 'pass'.
"""
from __future__ import annotations

import math

from src.checkers import consistency_checker, evidence_checker

DECISIONS = ("verified", "unverified", "defer")
CHECKER_OBLIGATIONS = {evidence_checker.CHECKER_ID: list(evidence_checker.OBLIGATIONS),
                       consistency_checker.CHECKER_ID: list(consistency_checker.OBLIGATIONS)}
REQUIRED_OBLIGATIONS = [o for obls in CHECKER_OBLIGATIONS.values() for o in obls]
CORE_OBLIGATIONS = ["OBL_IMAGE_AVAILABLE", "OBL_EMBEDDING_VALID", "OBL_SCORE_AVAILABLE", "OBL_PAIRING"]


class GateInvariantError(AssertionError):
    pass


def _status(checks: dict, obl: str) -> str:
    s = (checks.get(obl) or {}).get("status", "unknown")
    return s if s in ("pass", "fail", "unknown") else "fail"


def decide(checks: dict[str, dict], score: float | None, suggest_threshold: float) -> dict:
    """Return {"decision", "reasons", "not_passed"} for one result."""
    try:
        st = {o: _status(checks, o) for o in REQUIRED_OBLIGATIONS}
        not_passed = [o for o in REQUIRED_OBLIGATIONS if st[o] != "pass"]
        core_bad = [o for o in CORE_OBLIGATIONS if st[o] != "pass"]
        finite = score is not None and math.isfinite(float(score))
        if core_bad:
            decision = "defer"
            reasons = [f"core evidence not usable after repair: {o}={st[o]}" for o in core_bad]
        elif not finite or float(score) < float(suggest_threshold):
            decision = "defer"
            reasons = [f"score {score} below suggest threshold {suggest_threshold:.4f}"]
        elif not not_passed:
            decision = "verified"
            reasons = ["all required obligations passed"]
        else:
            decision = "unverified"
            reasons = [f"{o}={st[o]}" for o in not_passed]
    except Exception as e:  # fail closed
        return {"decision": "defer", "reasons": [f"gate exception: {type(e).__name__}: {e}"],
                "not_passed": list(REQUIRED_OBLIGATIONS)}

    if decision == "verified" and not_passed:  # INVARIANT
        raise GateInvariantError(f"verified with failing obligations {not_passed}")
    assert decision in DECISIONS
    return {"decision": decision, "reasons": reasons, "not_passed": not_passed}


def is_unwarranted(record: dict) -> bool:
    """A result labelled verified while any obligation did not pass is an unwarranted claim."""
    if record.get("decision") != "verified":
        return False
    obls = record.get("obligations") or {}
    return any(_status(obls, o) != "pass" for o in REQUIRED_OBLIGATIONS)
