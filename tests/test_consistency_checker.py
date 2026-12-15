"""The second checker establishes whose image and metadata a result carries, independently of the evidence checker."""
from __future__ import annotations

import json
from dataclasses import replace

from src import gate
from src.checkers import consistency_checker, evidence_checker
from src.checkers.consistency_checker import ConsistencyChecker
from src.failures import garbage_bytes


def _pairing(ds, oid):
    return ConsistencyChecker(ds).check({"query_id": "t"}, oid)["OBL_PAIRING"]


def test_checkers_are_separate_and_cover_all_required_obligations():
    assert evidence_checker.CHECKER_ID != consistency_checker.CHECKER_ID
    assert not set(evidence_checker.OBLIGATIONS) & set(consistency_checker.OBLIGATIONS)
    assert gate.REQUIRED_OBLIGATIONS == evidence_checker.OBLIGATIONS + consistency_checker.OBLIGATIONS
    assert "OBL_PAIRING" in gate.CORE_OBLIGATIONS


def test_clean_objects_pass(dataset):
    ck = ConsistencyChecker(dataset)
    for oid in dataset.object_ids:
        res = ck.check({"query_id": "t"}, oid)
        assert list(res) == ["OBL_PAIRING"] and res["OBL_PAIRING"]["status"] == "pass", (oid, res)


def test_swapped_image_fails_and_names_the_real_owner(dataset, target):
    other = dataset.object_ids[1]
    res = _pairing(dataset.derive("t", image_paths={target: dataset.record(other).image_path}), target)
    assert res["status"] == "fail" and f"belongs to object {other}" in res["reason"]


def test_swap_with_rewritten_expected_hash_still_fails(make_ctx, dataset, query, target):
    """The evidence checker trusts the claimed record's expected hash; the consistency checker does not."""
    other = dataset.object_ids[1]
    ds = dataset.derive("t", image_paths={target: dataset.record(other).image_path})
    ds.records[target] = replace(ds.records[target], image_sha256=dataset.record(other).image_sha256)
    ctx = make_ctx(ds=ds)
    assert ctx.checker.check(query, target, 0.9)["OBL_IMAGE_AVAILABLE"]["status"] == "pass"
    assert _pairing(ds, target)["status"] == "fail"
    merged = ctx.check(query, target, 0.9)
    assert list(merged) == gate.REQUIRED_OBLIGATIONS and merged["OBL_PAIRING"]["status"] == "fail"
    assert gate.decide(merged, 0.9, 0.1)["decision"] == "defer"


def test_unknown_when_ownership_cannot_be_established(dataset, target, tmp_path):
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(garbage_bytes("p"))
    for img in (bad, tmp_path / "missing.jpg"):
        assert _pairing(dataset.derive("t", image_paths={target: img}), target)["status"] == "unknown", img
    assert _pairing(dataset.derive("t", metadata_paths={target: tmp_path / "missing.json"}), target)["status"] == "unknown"
    junk = tmp_path / "junk.json"
    junk.write_bytes(b"{not json")
    assert _pairing(dataset.derive("t", metadata_paths={target: junk}), target)["status"] == "unknown"


def test_metadata_of_another_object_fails(dataset, target, tmp_path):
    other = dataset.object_ids[1]
    res = _pairing(dataset.derive("t", metadata_paths={target: dataset.record(other).metadata_path}), target)
    assert res["status"] == "fail" and f"object {other}" in res["reason"]


def test_edited_metadata_for_the_same_object_still_pairs(dataset, target, tmp_path):
    meta = json.loads(dataset.record(target).metadata_path.read_text(encoding="utf-8"))
    meta["artistDisplayName"] = ""  # content integrity is OBL_META_FIELDS' job, not the pairing check's
    p = tmp_path / f"{target}.json"
    p.write_text(json.dumps(meta), encoding="utf-8")
    assert _pairing(dataset.derive("t", metadata_paths={target: p}), target)["status"] == "pass"


def test_exception_and_timeout_are_fail_closed(dataset, target, monkeypatch):
    ck = ConsistencyChecker(dataset)

    def boom(oid):
        raise RuntimeError("disk on fire")
    monkeypatch.setattr(ck.dataset, "record", boom)
    res = ck.check({"query_id": "t"}, target)["OBL_PAIRING"]
    assert res["status"] == "fail" and "exception" in res["reason"]
    monkeypatch.undo()
    slow = ConsistencyChecker(dataset, timeout_s=-1.0)
    res = slow.check({"query_id": "t"}, target)["OBL_PAIRING"]
    assert res["status"] == "fail" and "timeout" in res["reason"]
