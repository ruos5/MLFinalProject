"""Machine-readable receipt + compute record."""
from __future__ import annotations

import platform
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

from src.gate import CHECKER_OBLIGATIONS, CORE_OBLIGATIONS, DECISIONS, is_unwarranted
from src.gate import REQUIRED_OBLIGATIONS as OBLIGATIONS
from src.runtime import REPO_ROOT, rel, resolve, sha256_file, write_json

PACKAGES = ["torch", "transformers", "numpy", "pillow", "pyyaml", "psutil", "jsonschema", "rank-bm25", "safetensors",
            "tokenizers", "huggingface-hub"]
DIRTY_EXCLUDES = ["experiments/", "artifacts/"]

A1_INTERFACE = {
    "assignment": "A1 (representation learning / contrastive embeddings)",
    "consumed": [
        "L2-normalised embeddings + cosine similarity retrieval (A1 normalisation and Recall@k diagnostics)",
        "Recall@k / MRR retrieval metrics",
    ],
    "extended": [
        "Precomputed CLIP ViT-B/32 image-embedding cache with a provenance sidecar (model hash, dataset hash, "
        "preprocessing, per-object status) used as representation evidence by OBL_EMBEDDING_VALID",
    ],
    "artifact": "artifacts/embeddings/{model_tag}/{dataset}/cache_meta.json",
}
A2_INTERFACE = {
    "assignment": "A2 (calibration / selective decision thresholds)",
    "consumed": ["Choose operating thresholds on a validation split only and hold them fixed for test"],
    "extended": ["Two thresholds (verify, suggest) chosen by a deterministic grid rule targeting a maximum "
                 "false-admission rate; used by the fail-closed action gate"],
    "artifact": "artifacts/calibration/thresholds.json",
}
A3_INTERFACE = {
    "assignment": "A3 (typed claims / evidence obligations)",
    "consumed": ["Typed-claim format: claim_id, claim_type, statement, evidence with provenance, risk tier, "
                 "obligations, checker results, status"],
    "extended": ["Four claim types (metadata, visual_match, search_result, evidence_completeness) checked by two "
                 "independent executable deterministic checkers and enforced by the action gate"],
    "causal": "not_applicable",
    "causal_reason": "The system ranks artworks by similarity to a text query; it estimates no interventions or "
                     "causal effects, so no causal claims are made or invented.",
}


def git_info() -> dict:
    def run(*args):
        return subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=30)

    try:
        commit = run("rev-parse", "HEAD").stdout.strip() or "unknown"
        status = run("status", "--porcelain").stdout.splitlines()
        changed = [l[3:].strip().strip('"') for l in status]
        code_changes = [c for c in changed if not any(c.startswith(x) for x in DIRTY_EXCLUDES)]
        return {"commit": commit, "dirty": bool(code_changes), "dirty_files": sorted(code_changes)[:50],
                "dirty_rule": f"uncommitted changes outside {DIRTY_EXCLUDES} (run outputs) at run start"}
    except Exception as e:
        return {"commit": "unknown", "dirty": True, "dirty_files": [], "dirty_rule": f"git unavailable: {e}"}


def package_versions() -> dict:
    out = {}
    for p in PACKAGES:
        try:
            out[p] = importlib_metadata.version(p)
        except importlib_metadata.PackageNotFoundError:
            out[p] = "not installed"
    return out


def decision_counts(records: list[dict]) -> dict:
    c = Counter(r["decision"] for r in records)
    return {d: int(c.get(d, 0)) for d in DECISIONS}


def obligation_counts(records: list[dict]) -> dict:
    out = {o: {"pass": 0, "fail": 0, "unknown": 0} for o in OBLIGATIONS}
    for r in records:
        for o in OBLIGATIONS:
            s = (r["obligations"].get(o) or {}).get("status", "unknown")
            out[o][s if s in ("pass", "fail", "unknown") else "fail"] += 1
    return out


def unwarranted(records: list[dict]) -> list[dict]:
    return [{"condition": r.get("condition"), "query_id": r["query_id"], "object_id": r["object_id"],
             "failed_obligations": [o for o in OBLIGATIONS if (r["obligations"].get(o) or {}).get("status") != "pass"]}
            for r in records if is_unwarranted(r)]


def artifact_hashes(paths: list[str | Path]) -> dict:
    return {rel(p): sha256_file(resolve(p)) for p in sorted({rel(p) for p in paths}) if resolve(p).exists()}


def build_compute(machine: dict, threads: int, affinity: list[int] | None, stages: dict, total_s: float,
                  peak_mb: float, device: str) -> dict:
    return {
        "machine": machine,
        "cpu_model": machine["cpu_model"],
        "core_count": {"physical": machine["physical_cores"], "logical": machine["logical_cores"]},
        "ram_gb": machine["ram_gb"],
        "device": device,
        "threads_used": threads,
        "cpu_affinity": affinity,
        "wall_clock_seconds": {"stages": stages, "total": total_s},
        "peak_rss_mb": peak_mb,
        "peak_rss_method": "psutil RSS sampled every 20 ms in a background thread (max with OS peak working set on Windows)",
        "timing_method": "time.perf_counter per stage",
        "gpu_used": False,
        "api_calls": 0,
        "network_used_in_run": False,
        "network_guard": "socket.connect/create_connection replaced with a raising stub; HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1",
        "optional_scale_up": {},
    }


def build_receipt(*, cfg_public: dict, cfg_hash: str, cfg_path: str, run_id: str, device: str, num_threads: int,
                  dataset, model_identity: dict, cache, cache_info: dict, thresholds: dict, labels_status: str,
                  labels_path: str, n_queries: int, clean_trace: list[dict], all_records: list[dict],
                  injections: list[dict], conditions: dict, stages: dict, total_s: float, peak_mb: float,
                  artifacts: dict, git: dict, replay: dict, compute: dict) -> dict:
    unw = unwarranted(all_records)
    rep_attempts = sum(1 for r in all_records if r["repair"]["attempted"])
    rep_success = sum(1 for r in all_records if r["repair"]["attempted"] and r["repair"]["succeeded"])
    return {
        "schema_version": "1.0",
        "project": "Multimodal Agentic Learning for Sensing Systems - text-based artwork search with a fail-closed action gate",
        "run_id": run_id,
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": git["commit"],
        "git_dirty": git["dirty"],
        "git": git,
        "config_path": cfg_path,
        "config": cfg_public,
        "config_hash": cfg_hash,
        "device": device,
        "num_threads": num_threads,
        "python_version": platform.python_version(),
        "package_versions": package_versions(),
        "dataset": {
            "manifest": rel(dataset.manifest_path),
            "dataset_hash": dataset.dataset_hash,
            "object_count": len(dataset),
        },
        "model": {
            "name": model_identity["model_name"],
            "tag": model_identity["model_tag"],
            "revision": model_identity["revision"],
            "weight_sha256": model_identity["weight_sha256"],
            "fine_tuned": False,
        },
        "embedding_cache": {
            "dir": rel(cache.dir),
            "embeds_sha256": cache.sidecar.get("embeds_sha256"),
            "index_sha256": cache.sidecar.get("index_sha256"),
            "reused": cache_info.get("reused"),
            "reason": cache_info.get("reason"),
            "n_failed_objects": cache.sidecar.get("n_failed"),
        },
        "thresholds": thresholds,
        "labels_status": labels_status,
        "labels_path": labels_path,
        "n_queries": n_queries,
        "n_results": len(clean_trace),
        "decision_counts": decision_counts(clean_trace),
        "obligation_counts": obligation_counts(clean_trace),
        "checkers": list(CHECKER_OBLIGATIONS),
        "checker_obligations": CHECKER_OBLIGATIONS,
        "core_obligations": list(CORE_OBLIGATIONS),
        "conditions": conditions,
        "failure_injections": injections,
        "n_failure_injections": len(injections),
        "n_failure_injections_passed": sum(1 for i in injections if i["passed"]),
        "unwarranted_claim_count": len(unw),
        "unwarranted_claims": unw,
        "unwarranted_scope": "clean trace + every condition trace + every failure-injection record",
        "repair": {"attempts": rep_attempts, "successes": rep_success},
        "replay": replay,
        "metrics": None,
        "runtime_seconds": {"stages": stages, "total": total_s},
        "peak_memory_mb": peak_mb,
        "compute": {k: compute[k] for k in ("gpu_used", "api_calls", "network_used_in_run", "threads_used", "cpu_model")},
        "artifacts": artifacts,
        "a1_interface": A1_INTERFACE,
        "a2_interface": A2_INTERFACE,
        "a3_interface": A3_INTERFACE,
    }


def write_receipt(receipt: dict, run_dir: Path, copy_to: str | Path | None) -> None:
    write_json(run_dir / "receipt.json", receipt)
    if copy_to:
        dst = resolve(copy_to)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run_dir / "receipt.json", dst)
