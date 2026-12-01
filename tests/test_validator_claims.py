"""Validator accepts a good receipt and rejects missing fields / bad hashes; claims serialise."""
from __future__ import annotations

import json

import pytest

from conftest import model_free_cfg
from src.claims import Claim, Evidence
from src.run import run_pipeline
from utilities.verification.validate import main as validate_main
from utilities.verification.validate import validate


@pytest.fixture(scope="module")
def good_receipt(tmp_path_factory):
    from src.embed import HashEncoder

    tmp = tmp_path_factory.mktemp("val")
    cfg = model_free_cfg(tmp, injections=["corrupt_image"], conditions=[])
    run_pipeline(cfg, "cpu", encoder=HashEncoder(16), copy_receipt=False, log=lambda *a: None)
    return tmp / "run" / "receipt.json"


def _write(tmp_path, receipt):
    p = tmp_path / "receipt.json"
    p.write_text(json.dumps(receipt), encoding="utf-8")
    return p


def test_validator_accepts_good_receipt(good_receipt):
    assert validate(good_receipt, strict=True) == []
    assert validate_main([str(good_receipt), "--strict"]) == 0


@pytest.mark.parametrize("field", ["run_id", "dataset", "unwarranted_claim_count", "peak_memory_mb", "a3_interface"])
def test_validator_rejects_missing_field(good_receipt, tmp_path, field):
    r = json.loads(good_receipt.read_text(encoding="utf-8"))
    r.pop(field)
    p = _write(tmp_path, r)
    probs = validate(p, strict=True)
    assert probs and any(field in x for x in probs)
    assert validate_main([str(p), "--strict"]) != 0


def test_validator_rejects_bad_artifact_hash(good_receipt, tmp_path):
    r = json.loads(good_receipt.read_text(encoding="utf-8"))
    key = next(iter(r["artifacts"]))
    r["artifacts"][key] = "0" * 64
    probs = validate(_write(tmp_path, r), strict=True)
    assert any("hash mismatch" in x for x in probs)


@pytest.mark.parametrize("mutate,needle", [
    (lambda r: r["compute"].__setitem__("gpu_used", True), "gpu_used"),
    (lambda r: r["compute"].__setitem__("api_calls", 3), "api_calls"),
    (lambda r: r.__setitem__("failure_injections", []) or r.__setitem__("n_failure_injections", 0), "failure injection"),
    (lambda r: r["runtime_seconds"].__setitem__("total", 0), "runtime"),
    (lambda r: r.__setitem__("peak_memory_mb", 0), "peak_memory"),
    (lambda r: r.__setitem__("model", None), "model"),
])
def test_validator_strict_checks(good_receipt, tmp_path, mutate, needle):
    r = json.loads(good_receipt.read_text(encoding="utf-8"))
    mutate(r)
    probs = validate(_write(tmp_path, r), strict=True)
    assert any(needle in x for x in probs), probs


def test_claim_roundtrip_and_no_causal_claims():
    c = Claim("q:1:metadata", "q", 1, "metadata", "s", [Evidence("museum_record", "p", "title", "T", "h")], "low",
              ["OBL_META_FIELDS"], {"OBL_META_FIELDS": {"status": "pass"}}, "supported")
    d = json.loads(c.to_json())
    assert d["causal"] == "not_applicable" and Claim.from_dict(d) == c
    with pytest.raises(ValueError):
        Claim("x", "q", 1, "metadata", "s", [], "low", [], causal="X causes Y")
    with pytest.raises(ValueError):
        Claim("x", "q", 1, "made_up_type", "s", [], "low", [])


def test_trace_claims_have_typed_fields(good_receipt):
    from src.runtime import read_jsonl

    trace = read_jsonl(good_receipt.parent / "trace.jsonl")
    types = {c["claim_type"]: c["risk_tier"] for c in trace[0]["claims"]}
    assert types == {"metadata": "low", "visual_match": "high", "search_result": "medium", "evidence_completeness": "low"}
    for c in trace[0]["claims"]:
        assert c["status"] in ("supported", "unsupported", "unknown") and c["causal"] == "not_applicable"
        assert all({"source_type", "source", "field", "value", "hash"} <= set(e) for e in c["evidence"])
