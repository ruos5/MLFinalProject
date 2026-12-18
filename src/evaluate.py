"""Evaluation: task performance and policy behaviour, reported separately, per condition.

    python -m src.evaluate --config config/cpu.yaml --device cpu [--rerun]

Reuses the run outputs in the config's run_dir if they belong to this exact config (config hash
match and trace hashes match the receipt); otherwise runs the pipeline first. Evaluation itself
needs no model and no data files: it reads only the trace / BM25 runs / injections + labels.

Task metrics (test split): Recall@k and MRR for CLIP and the BM25 baseline.
Policy metrics: false admission rate, false rejection rate, unnecessary deferral rate, checker
coverage, failure-detection rate, repair success rate, unwarranted-claim count.
Unjudged results (outside the label pool) count as non-relevant.
Threshold sensitivity: how admissions, false admission and false rejection on the evaluation split
change with the verify threshold. It is reported for analysis only. The operating thresholds are
chosen on the validation split and are never tuned on this table.
"""
from __future__ import annotations

import argparse
import json
import sys

from src.runtime import (enforce_offline, read_jsonl, rel, resolve, resolve_device, set_determinism, sha256_file,
                         write_json)

TASK_SYSTEMS = ("clip", "bm25")


def _ratio(num: int, den: int):
    return round(num / den, 4) if den else None


def task_metrics(rankings: dict[str, list[int]], qrels: dict[str, dict[int, int]], k_values: list[int]) -> dict:
    """rankings: query_id -> ranked object ids. Queries without any relevant label are skipped."""
    per_q = {}
    for qid, ranked in sorted(rankings.items()):
        rel_set = {o for o, r in qrels.get(qid, {}).items() if r > 0}
        if not rel_set:
            continue
        rr = next((1.0 / (i + 1) for i, o in enumerate(ranked) if o in rel_set), 0.0)
        per_q[qid] = {"mrr": rr, **{f"recall_at_{k}": len(rel_set & set(ranked[:k])) / len(rel_set) for k in k_values}}
    n = len(per_q)
    out = {"n_queries_evaluated": n, "n_queries_skipped_no_relevant": len(rankings) - n}
    for key in ["mrr"] + [f"recall_at_{k}" for k in k_values]:
        out[key] = round(sum(v[key] for v in per_q.values()) / n, 4) if n else None
    out["per_query"] = {q: {k: round(v, 4) for k, v in d.items()} for q, d in per_q.items()}
    return out


def policy_metrics(trace: list[dict], qrels: dict[str, dict[int, int]]) -> dict:
    from src.gate import REQUIRED_OBLIGATIONS as OBLIGATIONS
    from src.gate import is_unwarranted

    n = len(trace)
    dec = {d: sum(1 for r in trace if r["decision"] == d) for d in ("verified", "unverified", "defer")}
    rel = [r for r in trace if qrels.get(r["query_id"], {}).get(r["object_id"], 0) > 0]
    verified = [r for r in trace if r["decision"] == "verified"]
    false_adm = [r for r in verified if qrels.get(r["query_id"], {}).get(r["object_id"], 0) <= 0]
    evals = [(r["obligations"].get(o) or {}).get("status", "unknown") for r in trace for o in OBLIGATIONS]
    claims = [c for r in trace for c in r.get("claims", [])]
    claims_checked = [c for c in claims if any((c["checker_results"].get(o) or {}).get("status") in ("pass", "fail")
                                               for o in c["obligations"])]
    rep = [r for r in trace if r["repair"]["attempted"]]
    return {
        "n_results": n,
        "decision_counts": dec,
        "n_relevant_results": len(rel),
        "false_admission_rate": _ratio(len(false_adm), len(verified)),
        "false_admission_rate_definition": "verified results that are not relevant / verified results",
        "false_rejection_rate": _ratio(sum(1 for r in rel if r["decision"] != "verified"), len(rel)),
        "false_rejection_rate_definition": "relevant results not verified / relevant results",
        "unnecessary_deferral_rate": _ratio(sum(1 for r in rel if r["decision"] == "defer"), len(rel)),
        "unnecessary_deferral_rate_definition": "relevant results deferred / relevant results",
        "checker_coverage": _ratio(sum(1 for s in evals if s in ("pass", "fail")), len(evals)),
        "checker_coverage_definition": "obligation evaluations with a definite pass/fail (not unknown) / all evaluations",
        "claim_coverage": _ratio(len(claims_checked), len(claims)),
        "claim_coverage_definition": "claims with at least one obligation definitively checked / all claims",
        "repair_attempts": len(rep),
        "repair_successes": sum(1 for r in rep if r["repair"]["succeeded"]),
        "repair_success_rate": _ratio(sum(1 for r in rep if r["repair"]["succeeded"]), len(rep)),
        "unwarranted_claim_count": sum(1 for r in trace if is_unwarranted(r)),
    }


def threshold_sensitivity(trace: list[dict], qrels: dict[str, dict[int, int]], grid: list[float], verify: float,
                          suggest: float) -> dict:
    """Re-gate the recorded results at every grid value of the verify threshold (counts, not just rates).

    A result is admitted at threshold t when every obligation other than OBL_THRESHOLD passed and
    its score is >= t. Values of t below the suggest threshold are skipped, because the gate defers
    any result that scores below the suggest threshold.
    """
    def is_rel(r):
        return qrels.get(r["query_id"], {}).get(r["object_id"], 0) > 0

    def others_pass(r):
        return all((v or {}).get("status") == "pass" for o, v in r["obligations"].items() if o != "OBL_THRESHOLD")

    n_rel = sum(1 for r in trace if is_rel(r))
    rows = []
    for t in grid:
        if t < suggest:
            continue
        adm = [r for r in trace if r["score"] is not None and r["score"] >= t and others_pass(r)]
        rel_adm = sum(1 for r in adm if is_rel(r))
        rows.append({"verify_threshold": t, "admitted": len(adm), "relevant_admitted": rel_adm,
                     "false_admissions": len(adm) - rel_adm,
                     "false_admission_rate": _ratio(len(adm) - rel_adm, len(adm)),
                     "relevant_not_admitted": n_rel - rel_adm,
                     "false_rejection_rate": _ratio(n_rel - rel_adm, n_rel),
                     "is_operating_point": abs(t - verify) < 1e-9})
    return {"n_results": len(trace), "n_relevant_results": n_rel, "operating_verify_threshold": verify,
            "suggest_threshold": suggest,
            "note": "analysis only: the operating thresholds are chosen on the validation split, never on this table",
            "rows": rows}


def clip_rankings(trace: list[dict]) -> dict[str, list[int]]:
    out: dict[str, list[tuple[int, int]]] = {}
    for r in trace:
        out.setdefault(r["query_id"], []).append((r["rank"], r["object_id"]))
    return {q: [o for _, o in sorted(v)] for q, v in out.items()}


def bm25_rankings(runs: list[dict]) -> dict[str, list[int]]:
    return {r["query_id"]: [int(o) for o, _ in r["ranking"]] for r in runs}


def compute_metrics(run_dir, receipt: dict, qrels: dict, labels_status: str, k_values: list[int], split: str,
                    grid: list[float] | None = None) -> dict:
    trace = read_jsonl(run_dir / "trace.jsonl")
    bm25 = read_jsonl(run_dir / "bm25_run.jsonl")
    cond_data = {"clean": ([r for r in trace if r.get("split") == split], [r for r in bm25 if r.get("split") == split])}
    for name in sorted(receipt.get("conditions", {})):
        c = receipt["conditions"][name]
        cond_data[name] = (read_jsonl(resolve(c["trace"])), read_jsonl(resolve(c["bm25_run"])))
    conditions = {}
    for name, (t, b) in cond_data.items():
        conditions[name] = {
            "task": {"clip": task_metrics(clip_rankings(t), qrels, k_values),
                     "bm25": task_metrics(bm25_rankings(b), qrels, k_values)},
            "policy": policy_metrics(t, qrels),
        }
    inj = receipt.get("failure_injections", [])
    n_inj = len(inj)
    rep = [i for i in inj if i["repair_attempted"]]
    injection_summary = {
        "n_injections": n_inj,
        "n_passed": sum(1 for i in inj if i["passed"]),
        "failure_detection_rate": _ratio(sum(1 for i in inj if i["detected"]), n_inj),
        "repair_attempts": len(rep),
        "repair_successes": sum(1 for i in rep if i["repair_succeeded"]),
        "repair_success_rate": _ratio(sum(1 for i in rep if i["repair_succeeded"]), len(rep)),
        "repair_success_rate_note": "includes injections designed to be unrepairable (corrupt_image, mismatched_image_metadata, tampered_record_swap)",
        "unwarranted_claim_count": sum(1 for i in inj if i["actual_decision"] == "verified" and
                                       any(s != "pass" for s in [v["status"] for v in (i.get("record") or {}).get("obligations", {}).values()])),
    }
    return {
        "split": split,
        "labels_status": labels_status,
        "labels_note": {
            "draft": "DRAFT labels (source=draft_auto, pooled from CLIP and BM25 top-10): metrics are provisional "
                     "and biased toward the two systems",
            "mixed": "MIXED labels: queries with manual labels use only those; the remaining queries use DRAFT "
                     "labels (source=draft_auto). See labels_detail in the receipt for the per-split counts",
            "manual": "manual labels",
        }.get(labels_status, "no labels"),
        "unjudged_policy": "unjudged results count as non-relevant",
        "k_values": k_values,
        "conditions": conditions,
        "failure_injection": injection_summary,
        "unwarranted_claim_count_total": receipt.get("unwarranted_claim_count"),
        "threshold_sensitivity": threshold_sensitivity(
            cond_data["clean"][0], qrels, grid or [], float(receipt["thresholds"]["verify_threshold"]),
            float(receipt["thresholds"]["suggest_threshold"])),
    }


def _rewording_line(receipt: dict) -> str:
    rw = receipt["thresholds"].get("rewording") or {}
    if not rw.get("enabled"):
        return "Rewording check: off."
    return (f"Rewording check: each of {len(rw.get('templates') or [])} fixed rewordings of the query must score at least "
            f"verify - {rw['tolerance']} = {rw.get('floor', round(receipt['thresholds']['verify_threshold'] - rw['tolerance'], 6))} "
            f"(tolerance chosen on val).")


def summary_markdown(metrics: dict, receipt: dict) -> str:
    ks = metrics["k_values"]
    L = [f"# Evaluation summary: `{receipt['run_id']}`", "",
         f"Split: **{metrics['split']}**. Labels: **{metrics['labels_status']}**. {metrics['labels_note']}. "
         f"{metrics['unjudged_policy'].capitalize()}.",
         f"Thresholds (calibrated on val, fixed for test): verify = {receipt['thresholds']['verify_threshold']}, "
         f"suggest = {receipt['thresholds']['suggest_threshold']}.",
         f"Thresholded score ({(receipt['thresholds'].get('score') or {}).get('mode', 'cosine')}): "
         f"{(receipt['thresholds'].get('score') or {}).get('definition', 'cosine(image embedding, text embedding)')}.",
         _rewording_line(receipt), "",
         "## Task performance (retrieval)", "",
         "| Condition | System | " + " | ".join(f"Recall@{k}" for k in ks) + " | MRR | Queries |",
         "|---|---|" + "---|" * (len(ks) + 2)]
    for name, c in metrics["conditions"].items():
        for sysname in TASK_SYSTEMS:
            t = c["task"][sysname]
            fmt = lambda v: "n/a" if v is None else f"{v:.3f}"
            L.append(f"| {name} | {sysname.upper() if sysname == 'bm25' else 'CLIP'} | "
                     + " | ".join(fmt(t[f'recall_at_{k}']) for k in ks) + f" | {fmt(t['mrr'])} | {t['n_queries_evaluated']} |")
    L += ["", "## Policy behaviour (action gate, CLIP top-k results)", "",
          "| Condition | Results | Verified | Unverified | Defer | False admission | False rejection | Unnecessary deferral | Checker coverage | Repairs (ok/attempted) | Unwarranted |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, c in metrics["conditions"].items():
        p = c["policy"]
        f = lambda v: "n/a" if v is None else f"{v:.3f}"
        d = p["decision_counts"]
        L.append(f"| {name} | {p['n_results']} | {d['verified']} | {d['unverified']} | {d['defer']} | {f(p['false_admission_rate'])} | "
                 f"{f(p['false_rejection_rate'])} | {f(p['unnecessary_deferral_rate'])} | {f(p['checker_coverage'])} | "
                 f"{p['repair_successes']}/{p['repair_attempts']} | {p['unwarranted_claim_count']} |")
    fi = metrics["failure_injection"]
    L += ["", "## Failure injections", "",
          f"Detection rate {fi['failure_detection_rate']}, passed {fi['n_passed']}/{fi['n_injections']}, "
          f"repair success {fi['repair_successes']}/{fi['repair_attempts']} ({fi['repair_success_rate_note']}).", "",
          "| Injection | Query | Target | Expected | Actual | Detected by | Repair attempted / succeeded | Score | Passed |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i in receipt.get("failure_injections", []):
        L.append(f"| {i['failure_id']} | {i['query_id']} | {i['target_object_id']} | {i['expected_decision']} | {i['actual_decision']} | "
                 f"{', '.join(i['detected_by']) or '-'} | {i['repair_attempted']} / {i['repair_succeeded']} | {i['score']} | {i['passed']} |")
    L += ["", f"Unwarranted claims (verified while any obligation failed), all traces + injections: "
              f"**{receipt.get('unwarranted_claim_count')}**.", ""]
    ts = metrics.get("threshold_sensitivity") or {}
    if ts.get("rows"):
        L += [f"## Threshold sensitivity ({metrics['split']} split, clean)", "",
              f"{ts['n_relevant_results']} of {ts['n_results']} results are relevant. Each row re-gates the recorded "
              "results at one verify threshold, with every other check (including the rewording floor) as recorded. This table is for analysis only: the operating point (marked) was chosen "
              "on the validation split.", "",
              "| Verify threshold | Admitted | Relevant admitted | False admissions | False admission rate | Relevant not admitted | False rejection rate |",
              "|---|---|---|---|---|---|---|"]
        f = lambda v: "n/a" if v is None else f"{v:.3f}"
        shown = [r for i, r in enumerate(ts["rows"]) if r["is_operating_point"] or i % 4 == 0]
        for r in shown:
            mark = " (operating point)" if r["is_operating_point"] else ""
            L.append(f"| {r['verify_threshold']:.4f}{mark} | {r['admitted']} | {r['relevant_admitted']} | {r['false_admissions']} | "
                     f"{f(r['false_admission_rate'])} | {r['relevant_not_admitted']} | {f(r['false_rejection_rate'])} |")
        L.append("")
    return "\n".join(L)


def _outputs_current(cfg: dict, run_dir) -> tuple[bool, str]:
    from src.config import config_hash

    rp = run_dir / "receipt.json"
    if not rp.exists():
        return False, "no receipt in run_dir"
    receipt = json.loads(rp.read_text(encoding="utf-8"))
    if receipt.get("config_hash") != config_hash(cfg):
        return False, "config changed since the last run"
    for key, h in receipt.get("artifacts", {}).items():
        if key.endswith(".jsonl") and key.startswith(rel(run_dir)):
            p = resolve(key)
            if not p.exists() or sha256_file(p) != h:
                return False, f"{key} missing or differs from receipt"
    return True, "run outputs match this config"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--rerun", action="store_true", help="always re-run the pipeline before evaluating")
    args = ap.parse_args(argv)
    enforce_offline()
    from src.config import load_config
    from src.profiling import PeakRSSSampler, StageTimer
    from src.queries import load_qrels
    from src.receipt import artifact_hashes, write_receipt
    from src.run import _set_affinity, run_pipeline

    device = resolve_device(args.device)
    cfg = load_config(args.config)
    set_determinism(int(cfg["seed"]), int(cfg.get("num_threads", 4)))
    _set_affinity(cfg.get("cpu_affinity_cores"))
    run_dir = resolve(cfg["output"]["run_dir"])
    current, why = _outputs_current(cfg, run_dir)
    if args.rerun or not current:
        print(f"[evaluate] running pipeline first ({'--rerun' if args.rerun else why})")
        run_pipeline(cfg, device, copy_receipt=False)
    else:
        print(f"[evaluate] reusing {rel(run_dir)}: {why}")

    sampler = PeakRSSSampler().start()
    timer = StageTimer()
    with timer.stage("evaluate"):
        receipt = json.loads((run_dir / "receipt.json").read_text(encoding="utf-8"))
        qrels, labels_status, labels_path = load_qrels(cfg.get("labels", {}))
        ecfg = cfg.get("evaluation", {})
        inj_full = json.loads((run_dir / "injections.json").read_text(encoding="utf-8"))["injections"]
        receipt_for_metrics = dict(receipt, failure_injections=inj_full)
        from src.calibrate import _grid

        tcfg = cfg.get("policy", {}).get("thresholds", {})
        grid = _grid(float(tcfg.get("grid_start", 0.15)), float(tcfg.get("grid_stop", 0.40)), float(tcfg.get("grid_step", 0.0025)))
        metrics = compute_metrics(run_dir, receipt_for_metrics, qrels, labels_status,
                                  [int(k) for k in ecfg.get("k_values", [1, 5, 10])], ecfg.get("split", "test"), grid)
        write_json(run_dir / "metrics.json", metrics)
        (run_dir / "summary.md").write_bytes(summary_markdown(metrics, receipt).encode("utf-8"))
    peak = sampler.stop()

    # merge into receipt + compute.json
    compute = json.loads((run_dir / "compute.json").read_text(encoding="utf-8"))
    stages = dict(receipt["runtime_seconds"]["stages"])
    stages["evaluate"] = timer.stages["evaluate"]
    run_total = float(receipt["runtime_seconds"].get("run_total", receipt["runtime_seconds"]["total"]))
    receipt["runtime_seconds"] = {"stages": stages, "run_total": run_total,
                                  "evaluate_total": timer.total(), "total": round(run_total + timer.total(), 4)}
    by_proc = dict(receipt.get("peak_memory_mb_by_process") or {"run": float(receipt["peak_memory_mb"])})
    by_proc["evaluate"] = peak
    receipt["peak_memory_mb_by_process"] = by_proc
    receipt["peak_memory_mb"] = max(by_proc.values())
    compute["wall_clock_seconds"] = receipt["runtime_seconds"]
    compute["peak_rss_mb"] = receipt["peak_memory_mb"]
    compute["peak_rss_mb_by_process"] = by_proc
    write_json(run_dir / "compute.json", compute)
    from datetime import datetime, timezone

    receipt["timestamp"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    receipt["metrics"] = metrics
    receipt["labels_status"] = labels_status
    from src.receipt import git_info

    receipt["evaluation"] = {"ran": True, "metrics_path": rel(run_dir / "metrics.json"), "summary_path": rel(run_dir / "summary.md"),
                             "evaluated_at_git_commit": git_info()["commit"], "reused_run_outputs": bool(current and not args.rerun)}
    arts = dict(receipt["artifacts"])
    arts.update(artifact_hashes([run_dir / "metrics.json", run_dir / "summary.md", run_dir / "compute.json"]))
    receipt["artifacts"] = dict(sorted(arts.items()))
    write_receipt(receipt, run_dir, cfg["output"].get("receipt_copy"))

    clean = metrics["conditions"]["clean"]
    ks = metrics["k_values"]
    for sysname in TASK_SYSTEMS:
        t = clean["task"][sysname]
        print(f"[evaluate] clean/{metrics['split']} {sysname:4s}: " + "  ".join(f"R@{k}={t[f'recall_at_{k}']}" for k in ks)
              + f"  MRR={t['mrr']}  (n={t['n_queries_evaluated']})")
    p = clean["policy"]
    print(f"[evaluate] policy: decisions={p['decision_counts']} FAR={p['false_admission_rate']} "
          f"FRR={p['false_rejection_rate']} unnecessary_deferral={p['unnecessary_deferral_rate']} "
          f"coverage={p['checker_coverage']}")
    fi = metrics["failure_injection"]
    print(f"[evaluate] injections: detection_rate={fi['failure_detection_rate']} passed={fi['n_passed']}/{fi['n_injections']} "
          f"repair={fi['repair_successes']}/{fi['repair_attempts']}  unwarranted_total={receipt['unwarranted_claim_count']}")
    print(f"[evaluate] labels={labels_status}; wrote {rel(run_dir / 'metrics.json')}, {rel(run_dir / 'summary.md')}; "
          f"receipt -> {cfg['output'].get('receipt_copy')}  (evaluate {timer.total():.2f}s, peak {peak:.0f}MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
