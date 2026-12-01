"""The checker passes on a clean object and fails each obligation when that obligation's evidence is broken."""
from __future__ import annotations

import json

import numpy as np
import pytest

from src.checkers.evidence_checker import OBLIGATIONS, EvidenceChecker, check_criterion
from src.failures import garbage_bytes


def _checker(ctx):
    return EvidenceChecker(ctx.dataset, ctx.cache, ctx.identity, ctx.required_fields, ctx.verify_threshold)


def test_clean_object_passes_every_obligation(make_ctx, query, target):
    ctx = make_ctx(verify=0.5)
    res = _checker(ctx).check(query, target, 0.9)
    assert set(res) == set(OBLIGATIONS)
    assert all(r["status"] == "pass" for r in res.values()), res


def _meta_copy(dataset, oid, tmp_path, mutate):
    meta = json.loads(dataset.record(oid).metadata_path.read_text(encoding="utf-8"))
    mutate(meta)
    p = tmp_path / f"{oid}.json"
    p.write_text(json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dataset.derive("t", metadata_paths={oid: p})


@pytest.mark.parametrize("field", ["title", "artistDisplayName", "objectDate", "department", "medium"])
def test_meta_fields_fails_on_missing_field(make_ctx, dataset, query, target, tmp_path, field):
    ds = _meta_copy(dataset, target, tmp_path, lambda m: m.__setitem__(field, ""))
    res = _checker(make_ctx(ds=ds)).check(query, target, 0.9)
    assert res["OBL_META_FIELDS"]["status"] == "fail"
    assert field in res["OBL_META_FIELDS"]["reason"]


def test_meta_fields_fails_on_hash_mismatch_only(make_ctx, dataset, query, target, tmp_path):
    # same content, different bytes (re-serialised) -> hash check must catch it
    raw = dataset.record(target).metadata_path.read_bytes()
    p = tmp_path / f"{target}.json"
    p.write_bytes(raw + b"\n")
    res = _checker(make_ctx(ds=dataset.derive("t", metadata_paths={target: p}))).check(query, target, 0.9)
    assert res["OBL_META_FIELDS"]["status"] == "fail" and "hash mismatch" in res["OBL_META_FIELDS"]["reason"]


def test_image_fails_when_corrupt_missing_or_swapped(make_ctx, dataset, query, target, tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(garbage_bytes("x"))
    other = dataset.object_ids[1]
    for img in (bad, tmp_path / "missing.jpg", dataset.record(other).image_path):
        res = _checker(make_ctx(ds=dataset.derive("t", image_paths={target: img}))).check(query, target, 0.9)
        assert res["OBL_IMAGE_AVAILABLE"]["status"] == "fail", img


def test_image_fails_when_bytes_match_hash_but_do_not_decode(make_ctx, dataset, query, target, tmp_path):
    # a manifest entry whose hash matches garbage bytes: decode check must still fail
    from dataclasses import replace

    from src.runtime import sha256_bytes

    junk = garbage_bytes("y")
    p = tmp_path / "junk.jpg"
    p.write_bytes(junk)
    ds = dataset.derive("t", image_paths={target: p})
    ds.records[target] = replace(ds.records[target], image_sha256=sha256_bytes(junk))
    res = _checker(make_ctx(ds=ds)).check(query, target, 0.9)
    assert res["OBL_IMAGE_AVAILABLE"]["status"] == "fail" and "decode" in res["OBL_IMAGE_AVAILABLE"]["reason"]


@pytest.mark.parametrize("breakage", ["nan", "zero", "unnormalised", "deleted", "sidecar_dataset", "sidecar_model", "status"])
def test_embedding_fails_when_broken(make_ctx, base_cache, query, target, breakage):
    cache = base_cache.copy()
    if breakage == "nan":
        cache.set_vector(target, np.full(cache.dim, np.nan, np.float32))
    elif breakage == "zero":
        cache.set_vector(target, np.zeros(cache.dim, np.float32))
    elif breakage == "unnormalised":
        cache.set_vector(target, cache.vector(target) * 2)
    elif breakage == "deleted":
        cache.delete(target)
    elif breakage == "sidecar_dataset":
        cache.sidecar["dataset_hash"] = "0" * 64
    elif breakage == "sidecar_model":
        cache.sidecar["weight_sha256"] = "other-model"
    elif breakage == "status":
        cache.sidecar["per_object_status"][str(target)] = "failed: OSError"
    res = _checker(make_ctx(cache=cache)).check(query, target, 0.9)
    assert res["OBL_EMBEDDING_VALID"]["status"] == "fail", res["OBL_EMBEDDING_VALID"]


@pytest.mark.parametrize("score", [None, float("nan"), float("inf")])
def test_score_available_fails_without_finite_score(make_ctx, query, target, score):
    res = _checker(make_ctx()).check(query, target, score)
    assert res["OBL_SCORE_AVAILABLE"]["status"] == "fail"
    assert res["OBL_THRESHOLD"]["status"] != "pass"


def test_threshold_fails_below_verify(make_ctx, query, target):
    res = _checker(make_ctx(verify=0.5)).check(query, target, 0.49)
    assert res["OBL_THRESHOLD"]["status"] == "fail"
    assert _checker(make_ctx(verify=0.5)).check(query, target, 0.5)["OBL_THRESHOLD"]["status"] == "pass"


def test_criteria_pass_fail_unknown(make_ctx, dataset, query, target, tmp_path):
    meta = dataset.load_metadata(target)
    year = int(meta["objectEndDate"])
    ck = _checker(make_ctx())
    assert ck.check(dict(query, required_criteria={"date_before": year + 1}), target, 0.9)["OBL_CRITERIA"]["status"] == "pass"
    assert ck.check(dict(query, required_criteria={"date_before": year - 500}), target, 0.9)["OBL_CRITERIA"]["status"] == "fail"
    assert ck.check(dict(query, required_criteria={"artist_contains": "zzz-nobody"}), target, 0.9)["OBL_CRITERIA"]["status"] == "fail"
    assert ck.check(dict(query, required_criteria={"no_such_key": 1}), target, 0.9)["OBL_CRITERIA"]["status"] == "unknown"
    # missing field -> unknown (counts as fail for verification in the gate)
    ds = _meta_copy(dataset, target, tmp_path, lambda m: m.__setitem__("culture", ""))
    res = _checker(make_ctx(ds=ds)).check(dict(query, required_criteria={"culture_contains": "China"}), target, 0.9)
    assert res["OBL_CRITERIA"]["status"] == "unknown"


def test_check_criterion_dates_missing_is_unknown():
    assert check_criterion("date_before", 1800, {"objectDate": "", "objectEndDate": 1700})[0] == "unknown"
    assert check_criterion("date_after", 1800, {"objectDate": "1900", "objectBeginDate": 1900})[0] == "pass"


def test_checker_exception_is_fail_closed(make_ctx, query, target, monkeypatch):
    ck = _checker(make_ctx())

    def boom(oid):
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(ck.dataset, "record", boom)
    res = ck.check(query, target, 0.9)
    for o in ("OBL_META_FIELDS", "OBL_IMAGE_AVAILABLE"):
        assert res[o]["status"] == "fail" and "exception" in res[o]["reason"]


def test_checker_timeout_is_fail(make_ctx, query, target):
    ck = _checker(make_ctx())
    ck.timeout_s = -1.0  # every check "exceeds" the budget
    res = ck.check(query, target, 0.9)
    assert all(r["status"] == "fail" and "timeout" in r["reason"] for r in res.values())
