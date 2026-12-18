"""End-to-end CPU run: data -> embeddings -> CLIP + BM25 retrieval -> claims -> checker -> gate
-> conditions -> failure injections -> trace / receipt / compute.

    python -m src.run --config config/smoke.yaml --device cpu
    python -m src.run --config config/smoke.yaml --device cpu --replay   # re-derive decisions from trace, no model
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from src.runtime import (enforce_offline, read_jsonl, rel, resolve, resolve_device, set_determinism, sha256_bytes,
                         sha256_file, write_json, write_jsonl)


def _set_affinity(n: int | None) -> list[int] | None:
    """Pin the process to `n` CPUs so measured runtime reflects the 4-core budget."""
    if not n:
        return None
    try:
        import psutil

        p = psutil.Process()
        avail = sorted(p.cpu_affinity())
        p.cpu_affinity(avail[: int(n)])
        return sorted(p.cpu_affinity())
    except Exception:
        return None


def _labels_detail(src: dict, queries: list[dict]) -> dict:
    """Label source per split, for the receipt (paths made repo-relative)."""
    by_split: dict[str, dict[str, int]] = {}
    manual_q = set(src["manual_queries"])
    for q in queries:
        d = by_split.setdefault(q.get("split") or "none", {"manual": 0, "draft": 0})
        d["manual" if q["query_id"] in manual_q else "draft"] += 1
    return {"labels_status": src["labels_status"],
            "rule": "a query with any manual label uses only its manual labels; other queries use the draft pool",
            "manual_path": rel(src["manual_path"]) if src["manual_path"] else "",
            "draft_path": rel(src["draft_path"]) if src["draft_path"] else "",
            "n_manual_pairs": src["n_manual_pairs"], "n_draft_pairs_used": src["n_draft_pairs_used"],
            "queries_by_split_and_source": dict(sorted(by_split.items()))}


def _score_spec(center, n_objects: int) -> dict:
    """What the thresholded score is. The center vector is stored with the thresholds it belongs to."""
    if center is None:
        return {"mode": "cosine", "definition": "cosine(image embedding, text embedding)"}
    vals = [float(x) for x in center]
    return {"mode": "centered",
            "definition": "cosine(image, text) - dot(center, text); center = mean image embedding of the "
                          "calibration collection, so the score is the margin over that query's average image",
            "center_n_objects": int(n_objects), "center_dim": len(vals),
            "center_sha256": sha256_bytes(np.asarray(center, dtype="<f4").tobytes()), "center": vals}


def _qmap(queries):
    return {q["query_id"]: q for q in queries}


def run_pipeline(cfg: dict, device: str = "cpu", encoder=None, copy_receipt: bool = True, log=print) -> dict:
    """Run the full pipeline for one config. `encoder` may be injected (tests); otherwise CLIP is loaded locally."""
    enforce_offline()
    from src.baseline import BM25Baseline
    from src.calibrate import calibrate
    from src.conditions import run_condition
    from src.config import config_hash, public_config
    from src.data import Dataset
    from src.embed import ClipEncoder, build_or_load_cache
    from src.failures import run_injections
    from src.pipeline import Context, replay_trace, retrieve_clip, run_queries
    from src.retrieve import collection_center
    from src.rewording import TEMPLATES as REWORD_TEMPLATES
    from src.rewording import calibrate_tolerance, embed_rewordings, reworded_scores
    from src.profiling import PeakRSSSampler, StageTimer, machine_info
    from src.queries import label_sources, load_qrels, load_queries
    from src.receipt import artifact_hashes, build_compute, build_receipt, git_info, write_receipt

    device = resolve_device(device)
    threads = int(cfg.get("num_threads", 4))
    set_determinism(int(cfg["seed"]), threads)
    affinity = _set_affinity(cfg.get("cpu_affinity_cores"))
    sampler = PeakRSSSampler().start()
    timer = StageTimer()
    git = git_info()
    run_dir = resolve(cfg["output"]["run_dir"])
    run_dir.mkdir(parents=True, exist_ok=True)
    cfg_hash = config_hash(cfg)
    run_id = f"{cfg['run_id']}-{cfg_hash[:8]}"
    log(f"[run] {run_id} device={device} threads={threads} affinity={affinity}")

    with timer.stage("load_data"):
        dataset = Dataset(cfg["data"]["manifest"])
        if not dataset.all_metadata_files_present() or not dataset.all_images_present():
            raise FileNotFoundError(
                f"local data for {cfg['data']['manifest']} is incomplete. The smoke fixture is committed; "
                "the full set must be fetched once with: python scripts/fetch_data.py")
        queries = load_queries(cfg["queries"]["path"], cfg["queries"].get("query_ids"), cfg["queries"].get("splits"))
        object_type_info = {"enabled": False}
        if cfg["queries"].get("auto_object_type", False):
            from src.object_type import add_object_type_criteria
            queries, object_type_info = add_object_type_criteria(queries, dataset)
        qrels, labels_status, labels_path = load_qrels(cfg.get("labels", {}))
        labels_detail = label_sources(cfg.get("labels", {}))
    log(f"[run] dataset {len(dataset)} objects ({dataset.dataset_hash[:12]}), {len(queries)} queries, labels={labels_status}")

    with timer.stage("load_model"):
        mcfg = cfg["model"]
        if encoder is None:
            encoder = ClipEncoder(mcfg["local_path"], mcfg["name"], mcfg.get("revision"), mcfg.get("batch_size", 16),
                                  mcfg.get("weight_sha256"), mcfg.get("tag", "clip-vit-b32"))
        identity = encoder.identity

    with timer.stage("embed_images"):
        cache, cache_info = build_or_load_cache(mcfg["embedding_cache"], dataset, encoder)
    log(f"[run] embedding cache {'reused' if cache_info['reused'] else 'built'}: {cache_info['reason']}")

    with timer.stage("embed_queries"):
        vecs = encoder.encode_texts([q["text"] for q in queries])
        text_embs = {q["query_id"]: v for q, v in zip(queries, vecs)}

    with timer.stage("bm25_index"):
        bcfg = cfg.get("baseline", {})
        bm25_kwargs = {"k1": bcfg.get("k1", 1.5), "b": bcfg.get("b", 0.75), "fields": bcfg.get("fields")}
        bm25 = BM25Baseline(dataset, **bm25_kwargs)

    pol = cfg["policy"]
    tcfg = pol["thresholds"]
    search = cfg["search"]
    common = dict(required_fields=cfg["data"]["required_fields"], top_k=int(search["top_k"]),
                  decimals=int(search.get("score_decimals", 6)), repair_enabled=bool(pol.get("repair", {}).get("enabled", True)),
                  repair_max_attempts=int(pol.get("repair", {}).get("max_attempts", 2)),
                  norm_tol=float(pol.get("embedding_norm_tolerance", 1e-3)), check_timeout_s=float(pol.get("check_timeout_s", 10)),
                  cache_hash=cache.sidecar.get("embeds_sha256"))

    rcfg = pol.get("rewording") or {}
    reword_memo: dict = {}
    with timer.stage("calibrate"):
        mode = tcfg["mode"]
        center = None
        reword_tol = None
        if mode == "calibrate":
            if tcfg.get("score_centering", False):
                center = collection_center(cache, dataset.object_ids)
            probe = Context(dataset, cache, encoder, identity, verify_threshold=1.0, suggest_threshold=1.0,
                            score_center=center, **common)
            val = [q for q in queries if q.get("split") == tcfg.get("split", "val")]
            val_results = [(q["query_id"], oid, s) for q in val for oid, s in retrieve_clip(probe, text_embs[q["query_id"]])]
            th = calibrate(val_results, qrels, tcfg, labels_status)
            th["dataset_hash"] = dataset.dataset_hash
            th["model_weight_sha256"] = identity["weight_sha256"]
            th["score"] = _score_spec(center, len(dataset))
            if rcfg.get("enabled", False):
                rows = []
                for qid, oid, s in val_results:
                    low = None
                    if s is not None and s >= th["verify_threshold"]:     # only admitted results are needed
                        alt = reworded_scores(encoder, cache, center, common["decimals"], reword_memo,
                                              _qmap(queries)[qid]["text"], oid)
                        low = None if any(a is None for a in alt) else min(alt)
                    rows.append((s, int(qrels.get(qid, {}).get(oid, 0)), low))
                th["rewording"] = calibrate_tolerance(rows, th["verify_threshold"], float(rcfg.get("tolerance_step", 0.005)),
                                                      float(rcfg.get("tolerance_max", 0.05)))
                reword_tol = float(th["rewording"]["tolerance"])
            write_json(tcfg["file"], th)
        elif mode == "file":
            p = resolve(tcfg["file"])
            if not p.exists():
                raise FileNotFoundError(f"threshold file {tcfg['file']} not found (produced by the cpu.yaml calibration run)")
            th = json.loads(p.read_text(encoding="utf-8"))
            if (th.get("score") or {}).get("mode") == "centered":   # thresholds only hold for the scores they were set on
                center = np.asarray(th["score"]["center"], dtype=np.float32)
            rw = th.get("rewording") or {}
            if rw.get("enabled", False):                            # the check travels with the thresholds it was set for
                if list(rw.get("templates") or []) != list(REWORD_TEMPLATES):
                    raise ValueError(f"{tcfg['file']} was calibrated with different rewording templates; "
                                     "re-run the calibration config")
                reword_tol = float(rw["tolerance"])
        elif mode == "fixed":
            th = {"verify_threshold": float(tcfg["verify"]), "suggest_threshold": float(tcfg["suggest"]),
                  "rule": {"description": "fixed in config"}}
            if tcfg.get("rewording_tolerance") is not None:
                reword_tol = float(tcfg["rewording_tolerance"])
                th["rewording"] = {"enabled": True, "tolerance": reword_tol, "templates": list(REWORD_TEMPLATES),
                                   "rule": "fixed in config"}
        else:
            raise ValueError(f"unknown thresholds.mode {mode}")
        verify_t, suggest_t = float(th["verify_threshold"]), float(th["suggest_threshold"])
        if suggest_t > verify_t:
            raise ValueError("suggest_threshold must be <= verify_threshold")
    log(f"[run] thresholds ({mode}): verify={verify_t} suggest={suggest_t}")
    ctx = Context(dataset, cache, encoder, identity, verify_threshold=verify_t, suggest_threshold=suggest_t,
                  score_center=center, rewording_tolerance=reword_tol, reword_memo=reword_memo, **common)

    if reword_tol is not None:
        log(f"[run] rewording check: {len(REWORD_TEMPLATES)} rewordings, tolerance={reword_tol} "
            f"(floor={round(verify_t - reword_tol, 6)})")
        with timer.stage("embed_rewordings"):
            for q in queries:
                embed_rewordings(encoder, q["text"], reword_memo)

    with timer.stage("retrieve_and_gate"):
        trace, bm25_runs = run_queries(ctx, queries, text_embs, bm25, condition="clean")

    ecfg = cfg.get("evaluation", {})
    cond_out: dict = {}
    cond_traces: list[dict] = []
    with timer.stage("conditions"):
        eval_split = ecfg.get("split", "test")
        eval_queries = [q for q in queries if q.get("split") == eval_split] or queries
        for name in ecfg.get("conditions", []):
            ct, cb, info = run_condition(name, ctx, eval_queries, text_embs, encoder, bm25_kwargs,
                                         int(cfg["seed"]), float(ecfg.get("condition_fraction", 0.2)))
            d = run_dir / "conditions" / name
            write_jsonl(d / "trace.jsonl", ct)
            write_jsonl(d / "bm25_run.jsonl", cb)
            write_json(d / "info.json", info)
            cond_traces.extend(ct)
            cond_out[name] = {"n_results": len(ct), "trace": rel(d / "trace.jsonl"), "bm25_run": rel(d / "bm25_run.jsonl"),
                              "info": rel(d / "info.json")}
            log(f"[run] condition {name}: {len(ct)} results")

    with timer.stage("failure_injection"):
        fcfg = cfg.get("failure_injection", {})
        inj = run_injections(fcfg.get("injections", []), ctx, _qmap(queries), text_embs, trace) if fcfg.get("enabled", True) else []
        inj_rows = [i.to_dict() for i in inj]
        inj_records = [i.record for i in inj]
        write_json(run_dir / "injections.json", {"injections": [i.to_dict(with_record=True) for i in inj]})
    for i in inj:
        log(f"[run] injection {i.failure_id:30s} target={i.target_object_id} expected={i.expected_decision:10s} "
            f"actual={i.actual_decision:10s} detected_by={i.detected_by} repair={i.repair_attempted}/{i.repair_succeeded} "
            f"passed={i.passed}")

    with timer.stage("write_and_replay"):
        write_jsonl(run_dir / "trace.jsonl", trace)
        write_jsonl(run_dir / "bm25_run.jsonl", bm25_runs)
        all_records = trace + cond_traces + inj_records
        replay = replay_trace(all_records)
        replay["scope"] = "clean trace + condition traces + injection records"
        if replay["n_mismatches"]:
            raise AssertionError(f"replay mismatch: {replay['mismatches'][:3]}")

    peak = sampler.stop()
    total = timer.total()
    compute = build_compute(__import__("src.profiling", fromlist=["x"]).machine_info(), threads, affinity,
                            timer.stages, total, peak, device)
    write_json(run_dir / "compute.json", compute)

    art = [cfg["data"]["manifest"], cfg["queries"]["path"], run_dir / "trace.jsonl", run_dir / "bm25_run.jsonl",
           run_dir / "injections.json", run_dir / "compute.json", cache.dir / "image_embeds.npy",
           cache.dir / "image_index.json", cache.dir / "cache_meta.json"]
    art += [p for p in (labels_detail["manual_path"], labels_detail["draft_path"]) if p]
    if mode in ("calibrate", "file"):
        art.append(tcfg["file"])
    for c in cond_out.values():
        art += [c["trace"], c["bm25_run"], c["info"]]
    thresholds = {"mode": mode, "verify_threshold": verify_t, "suggest_threshold": suggest_t,
                  "source": tcfg.get("file") if mode != "fixed" else "config",
                  "calibration_split": th.get("split"), "rule": (th.get("rule") or {}).get("description"),
                  "score": {k: v for k, v in (th.get("score") or {"mode": "cosine"}).items() if k != "center"},
                  "rewording": ({k: v for k, v in th["rewording"].items() if k != "grid_table"}
                                if reword_tol is not None else {"enabled": False})}
    receipt = build_receipt(
        cfg_public=public_config(cfg), cfg_hash=cfg_hash, cfg_path=cfg.get("_config_path", ""), run_id=run_id,
        device=device, num_threads=threads, dataset=dataset, model_identity=identity, cache=cache, cache_info=cache_info,
        thresholds=thresholds, labels_status=labels_status, labels_path=rel(labels_path) if labels_path else "",
        n_queries=len(queries), clean_trace=trace, all_records=all_records, injections=inj_rows, conditions=cond_out,
        stages=timer.stages, total_s=total, peak_mb=peak, artifacts=artifact_hashes(art), git=git, replay=replay,
        compute=compute)
    receipt["run_dir"] = rel(run_dir)
    receipt["labels_detail"] = _labels_detail(labels_detail, queries)
    receipt["object_type_conditions"] = object_type_info
    receipt["peak_memory_mb_by_process"] = {"run": peak}
    receipt["evaluation"] = {"ran": False}
    receipt["compute_path"] = rel(run_dir / "compute.json")
    write_receipt(receipt, run_dir, cfg["output"].get("receipt_copy") if copy_receipt else None)
    log(f"[run] decisions {receipt['decision_counts']}  injections passed "
        f"{receipt['n_failure_injections_passed']}/{receipt['n_failure_injections']}  "
        f"unwarranted={receipt['unwarranted_claim_count']}  runtime={total:.1f}s  peak_rss={peak:.0f}MB")
    log(f"[run] wrote {rel(run_dir / 'receipt.json')}" + (f" and {cfg['output'].get('receipt_copy')}" if copy_receipt else ""))
    return receipt


def replay_main(cfg: dict, log=print) -> int:
    """Recompute gate decisions from the recorded trace (no model, no data files) and compare."""
    from src.pipeline import replay_trace

    run_dir = resolve(cfg["output"]["run_dir"])
    receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
    problems = []
    for key, h in receipt.get("artifacts", {}).items():
        if key.startswith(rel(run_dir)) and key.endswith(".jsonl") and resolve(key).exists():
            if sha256_file(resolve(key)) != h:
                problems.append(f"{key}: hash differs from receipt")
    records = read_jsonl(run_dir / "trace.jsonl")
    for name in sorted(receipt.get("conditions", {})):
        records += read_jsonl(resolve(receipt["conditions"][name]["trace"]))
    inj_path = run_dir / "injections.json"
    if inj_path.exists():
        records += [i["record"] for i in json.loads(inj_path.read_text(encoding="utf-8"))["injections"] if i.get("record")]
    res = replay_trace(records)
    log(f"[replay] {res['n_records']} records re-gated from {rel(run_dir / 'trace.jsonl')} (+conditions, injections): "
        f"{res['n_mismatches']} mismatches; trace hash problems: {problems or 'none'}")
    assert res["n_mismatches"] == 0 and not problems, f"replay failed: {res['mismatches'][:5]} {problems}"
    log("[replay] OK: replayed decisions match the original run")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cpu", help="cpu only (other values warn and fall back to cpu)")
    ap.add_argument("--replay", action="store_true", help="recompute decisions from the trace and assert they match")
    args = ap.parse_args(argv)
    from src.config import load_config

    enforce_offline()
    cfg = load_config(args.config)
    if args.replay:
        return replay_main(cfg)
    run_pipeline(cfg, args.device)
    return 0


if __name__ == "__main__":
    sys.exit(main())
