"""Determinism (same config twice -> identical rankings/decisions/receipt) and trace replay."""
from __future__ import annotations

import json

import pytest

from conftest import MODEL_PRESENT, clone, model_free_cfg, requires_model
from src.pipeline import replay_trace
from src.run import replay_main, run_pipeline
from src.runtime import read_jsonl

VOLATILE = {"timestamp", "runtime_seconds", "peak_memory_mb", "peak_memory_mb_by_process", "git", "git_commit", "git_dirty"}


def _strip(receipt: dict) -> dict:
    """Drop the fields allowed to differ between two runs: timestamp, runtime, memory (+ compute.json hash)."""
    r = {k: v for k, v in receipt.items() if k not in VOLATILE}
    r["artifacts"] = {k: v for k, v in r["artifacts"].items() if not k.endswith("compute.json")}
    r["embedding_cache"] = {k: v for k, v in r["embedding_cache"].items() if k not in ("reused", "reason")}
    return r


def _decisions(path):
    return [(t["query_id"], t["rank"], t["object_id"], t["score"], t["decision"]) for t in read_jsonl(path)]


def test_model_free_pipeline_is_deterministic(tmp_path, encoder):
    import shutil

    cfg = model_free_cfg(tmp_path)
    run_dir = tmp_path / "run"
    snaps = []
    for i in range(2):  # same config, same paths, twice
        rec = run_pipeline(clone(cfg), "cpu", encoder=encoder, copy_receipt=False, log=lambda *a: None)
        snap = tmp_path / f"snap{i}"
        shutil.copytree(run_dir, snap)
        shutil.rmtree(run_dir)
        snaps.append((rec, snap))
    (r0, d0), (r1, d1) = snaps
    assert _decisions(d0 / "trace.jsonl") == _decisions(d1 / "trace.jsonl")
    for f in ("trace.jsonl", "bm25_run.jsonl", "injections.json"):
        assert (d0 / f).read_bytes() == (d1 / f).read_bytes(), f
    assert _strip(r0) == _strip(r1)
    assert r0["unwarranted_claim_count"] == 0
    assert r0["n_failure_injections"] >= 1 and all(i["passed"] for i in r0["failure_injections"])


def test_replay_matches_and_detects_tampering(tmp_path, encoder):
    cfg = model_free_cfg(tmp_path)
    run_pipeline(cfg, "cpu", encoder=encoder, copy_receipt=False, log=lambda *a: None)
    trace = read_jsonl(tmp_path / "run" / "trace.jsonl")
    assert replay_trace(trace)["n_mismatches"] == 0
    assert replay_main(cfg, log=lambda *a: None) == 0
    tampered = [dict(t) for t in trace]
    flip = {"verified": "defer", "unverified": "verified", "defer": "verified"}
    tampered[0]["decision"] = flip[tampered[0]["decision"]]
    assert replay_trace(tampered)["n_mismatches"] == 1


@requires_model
def test_smoke_config_twice_gives_identical_rankings_and_decisions(tmp_path):
    from src.config import load_config

    results = []
    for i in range(2):
        cfg = load_config("config/smoke.yaml")
        cfg["output"] = {"run_dir": str(tmp_path / f"s{i}"), "receipt_copy": None}
        cfg.pop("cpu_affinity_cores", None)
        rec = run_pipeline(cfg, "cpu", copy_receipt=False, log=lambda *a: None)
        results.append((rec, _decisions(tmp_path / f"s{i}" / "trace.jsonl")))
    assert results[0][1] == results[1][1]
    assert results[0][0]["decision_counts"] == results[1][0]["decision_counts"]
    assert [i["actual_decision"] for i in results[0][0]["failure_injections"]] == \
           [i["actual_decision"] for i in results[1][0]["failure_injections"]]


def test_device_other_than_cpu_falls_back(tmp_path, encoder):
    from src.runtime import resolve_device

    with pytest.warns(UserWarning):
        assert resolve_device("cuda") == "cpu"


def test_network_is_blocked_in_run_path():
    import socket

    from src.runtime import NetworkBlockedError, enforce_offline

    enforce_offline()
    with pytest.raises(NetworkBlockedError):
        socket.create_connection(("collectionapi.metmuseum.org", 443), timeout=1)


def test_model_presence_flag_is_boolean():
    assert isinstance(MODEL_PRESENT, bool)
