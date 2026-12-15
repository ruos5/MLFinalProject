"""Each failure injection produces its expected decision; repair succeeds with a local source and defers without."""
from __future__ import annotations

import numpy as np
import pytest

from conftest import text_emb_for
from src.failures import REGISTRY, run_injection
from src.pipeline import _score_one, evaluate_result
from src.repair import attempt_repair
from src.runtime import sha256_file


def _clean(ctx, query, oid, emb):
    return evaluate_result(ctx, query, emb, oid, 1, _score_one(ctx, emb, oid))


EXPECTED = {
    "missing_artist_date": ("unverified", "OBL_META_FIELDS", None),
    "corrupt_image": ("defer", "OBL_IMAGE_AVAILABLE", False),
    "missing_embedding_repairable": ("verified", "OBL_EMBEDDING_VALID", True),
    "mismatched_image_metadata": ("defer", "OBL_IMAGE_AVAILABLE", False),
    "tampered_record_swap": ("defer", "OBL_PAIRING", False),
    "invalid_embedding_nan": ("verified", "OBL_EMBEDDING_VALID", True),
    "invalid_embedding_zero": ("verified", "OBL_EMBEDDING_VALID", True),
}


def test_registry_has_all_required_injections():
    assert set(EXPECTED) | {"adversarial_high_similarity"} <= set(REGISTRY)


@pytest.mark.parametrize("name", sorted(EXPECTED))
def test_injection_produces_expected_decision(name, make_ctx, dataset, query, target):
    ctx = make_ctx(verify=0.5, suggest=0.1)
    emb = text_emb_for(ctx.cache, target)
    clean = _clean(ctx, query, target, emb)
    assert clean["decision"] == "verified"  # precondition: a clean verified pair
    before = {oid: (sha256_file(r.image_path), sha256_file(r.metadata_path)) for oid, r in dataset.records.items()}
    other = dataset.object_ids[1]
    res = run_injection(name, ctx, query, emb, target, clean, other_oid=other)
    exp_decision, exp_obl, exp_repair = EXPECTED[name]
    assert res.actual_decision == exp_decision, res
    assert res.detected and exp_obl in res.detected_by
    if exp_repair is not None:
        assert res.repair_attempted and res.repair_succeeded is exp_repair
    assert res.passed
    assert res.actual_decision != "verified" or all(v["status"] == "pass" for v in res.record["obligations"].values())
    # the frozen dataset is never modified
    after = {oid: (sha256_file(r.image_path), sha256_file(r.metadata_path)) for oid, r in dataset.records.items()}
    assert before == after


def test_adversarial_high_similarity_is_not_verified(make_ctx, dataset, target):
    ctx = make_ctx(verify=0.5, suggest=0.1)
    emb = text_emb_for(ctx.cache, target)  # visually a perfect match (score 1.0)
    year = int(dataset.load_metadata(target)["objectBeginDate"])
    adv = {"query_id": "adv-t", "text": "x", "split": "test", "adversarial": True,
           "required_criteria": {"date_after": year + 500}}  # contradicts the record
    clean = _clean(ctx, adv, target, emb)
    res = run_injection("adversarial_high_similarity", ctx, adv, emb, target, clean)
    assert res.score == 1.0 and res.score_high
    assert res.actual_decision == "unverified" and "OBL_CRITERIA" in res.detected_by and res.passed


def test_repair_succeeds_when_local_source_exists(make_ctx, query, target):
    ctx = make_ctx(verify=0.5, suggest=0.1)
    emb = text_emb_for(ctx.cache, target)
    ctx.cache.delete(target)
    rec = evaluate_result(ctx, query, emb, target, 1, None)
    assert rec["repair"]["attempted"] and rec["repair"]["succeeded"] is True
    assert any("recompute_embedding: ok" in a for a in rec["repair"]["actions"])
    assert rec["decision"] == "verified" and rec["score"] == pytest.approx(1.0, abs=1e-5)


def test_repair_defers_when_local_source_missing(make_ctx, dataset, query, target, tmp_path):
    ds = dataset.derive("t", image_paths={target: tmp_path / "gone.jpg"})
    ctx = make_ctx(verify=0.5, suggest=0.1, ds=ds)
    emb = text_emb_for(ctx.cache, target)
    ctx.cache.delete(target)
    rec = evaluate_result(ctx, query, emb, target, 1, None)
    assert rec["repair"]["attempted"] and rec["repair"]["succeeded"] is False
    assert rec["decision"] == "defer"


def test_repair_defers_without_local_encoder(make_ctx, query, target):
    ctx = make_ctx(verify=0.5, suggest=0.1, enc=None)
    emb = np.ones(16, np.float32) / 4.0
    ctx.cache.delete(target)
    rec = evaluate_result(ctx, query, emb, target, 1, None)
    assert rec["repair"]["attempted"] and not rec["repair"]["succeeded"] and rec["decision"] == "defer"


def test_repair_reports_image_restore_failure(make_ctx, dataset, target, tmp_path):
    from src.failures import garbage_bytes

    p = tmp_path / "bad.jpg"
    p.write_bytes(garbage_bytes("z"))
    ctx = make_ctx(ds=dataset.derive("t", image_paths={target: p}))
    checks = ctx.checker.check({"query_id": "x"}, target, 0.9)
    out = attempt_repair(target, ctx.dataset, ctx.cache, ctx.encoder, checks)
    assert out["attempted"] and not out["succeeded"] and "no network" in out["reason"]


def test_plain_swap_is_caught_by_both_checkers(make_ctx, dataset, query, target):
    ctx = make_ctx(verify=0.5, suggest=0.1)
    emb = text_emb_for(ctx.cache, target)
    res = run_injection("mismatched_image_metadata", ctx, query, emb, target, _clean(ctx, query, target, emb),
                        other_oid=dataset.object_ids[1])
    assert {"OBL_IMAGE_AVAILABLE", "OBL_PAIRING"} <= set(res.detected_by)


def test_tampered_record_swap_is_caught_only_by_the_consistency_checker(make_ctx, dataset, query, target):
    ctx = make_ctx(verify=0.5, suggest=0.1)
    emb = text_emb_for(ctx.cache, target)
    res = run_injection("tampered_record_swap", ctx, query, emb, target, _clean(ctx, query, target, emb),
                        other_oid=dataset.object_ids[1])
    obls = res.record["obligations"]
    assert res.detected_by == ["OBL_PAIRING"]
    assert all(v["status"] == "pass" for o, v in obls.items() if o != "OBL_PAIRING")  # evidence checker sees nothing
    assert res.actual_decision == "defer" and res.passed
    assert any("verify_pairing: failed" in a for a in res.record["repair"]["actions"])
