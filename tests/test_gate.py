"""Invariant: the gate never returns 'verified' when any obligation does not pass."""
from __future__ import annotations

import itertools

import pytest

from src import gate

OBLIGATIONS = gate.REQUIRED_OBLIGATIONS  # seven from the evidence checker + OBL_PAIRING from the consistency checker


def _all_pass():
    return {o: {"status": "pass", "reason": ""} for o in OBLIGATIONS}


def test_all_pass_high_score_is_verified():
    assert gate.decide(_all_pass(), 0.9, 0.2)["decision"] == "verified"


@pytest.mark.parametrize("obligation", OBLIGATIONS)
@pytest.mark.parametrize("bad", ["fail", "unknown", "missing", "garbage-status"])
def test_never_verified_when_an_obligation_does_not_pass(obligation, bad):
    checks = _all_pass()
    if bad == "missing":
        checks.pop(obligation)
    else:
        checks[obligation] = {"status": bad, "reason": "broken"}
    out = gate.decide(checks, 0.99, 0.2)  # a very high score must not override a failed check
    assert out["decision"] != "verified"
    assert obligation in out["not_passed"]


def test_invariant_exhaustive_over_all_status_combinations():
    for combo in itertools.product(["pass", "fail", "unknown"], repeat=len(OBLIGATIONS)):
        checks = {o: {"status": s} for o, s in zip(OBLIGATIONS, combo)}
        for score in (None, 0.0, 0.25, 0.99):
            d = gate.decide(checks, score, 0.2)["decision"]
            assert d in gate.DECISIONS
            if d == "verified":
                assert all(s == "pass" for s in combo)
            assert not gate.is_unwarranted({"decision": d, "obligations": checks})


@pytest.mark.parametrize("core", gate.CORE_OBLIGATIONS)
def test_core_evidence_failure_defers(core):
    checks = _all_pass()
    checks[core] = {"status": "fail"}
    assert gate.decide(checks, 0.9, 0.2)["decision"] == "defer"


@pytest.mark.parametrize("non_core", ["OBL_META_FIELDS", "OBL_THRESHOLD", "OBL_CRITERIA"])
def test_usable_evidence_with_failed_verification_is_unverified(non_core):
    checks = _all_pass()
    checks[non_core] = {"status": "fail"}
    assert gate.decide(checks, 0.9, 0.2)["decision"] == "unverified"


def test_score_below_suggest_defers():
    checks = _all_pass()
    checks["OBL_THRESHOLD"] = {"status": "fail"}
    assert gate.decide(checks, 0.1, 0.2)["decision"] == "defer"


def test_gate_exception_defers():
    assert gate.decide({"OBL_META_FIELDS": {"status": "pass"}}, "not-a-number", 0.2)["decision"] == "defer"


def test_unwarranted_detection():
    rec = {"decision": "verified", "obligations": dict(_all_pass(), OBL_CRITERIA={"status": "fail"})}
    assert gate.is_unwarranted(rec)
    assert not gate.is_unwarranted({"decision": "verified", "obligations": _all_pass()})
