"""Validate a run receipt.

    python -m utilities.verification.validate --strict experiments/receipt.json

Always: JSON Schema validation against utilities/verification/receipt_schema.json (jsonschema).
With --strict, additionally:
  * every schema-required field is non-null;
  * every artifact hash in the receipt matches the file on disk;
  * gpu_used is false and api_calls is 0 (and network_used_in_run is false);
  * at least one failure injection ran;
  * the unwarranted-claim count is present (and equals the length of the listed claims);
  * runtime and peak memory are > 0.
Exit code 0 on pass; nonzero with a list of problems on failure.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SCHEMA_PATH = Path(__file__).with_name("receipt_schema.json")


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _repo_root(receipt_path: Path) -> Path:
    """Artifact paths are repo-relative. Prefer the cwd; fall back to the receipt's repo."""
    for cand in [Path.cwd(), *receipt_path.resolve().parents]:
        if (cand / "utilities" / "verification").is_dir() or (cand / ".git").exists():
            return cand
    return Path.cwd()


def validate(receipt_path: str | Path, strict: bool = False) -> list[str]:
    import jsonschema

    receipt_path = Path(receipt_path)
    problems: list[str] = []
    if not receipt_path.exists():
        return [f"receipt not found: {receipt_path}"]
    try:
        receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        return [f"receipt is not valid JSON: {e}"]
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    validator = jsonschema.Draft202012Validator(schema)
    for err in sorted(validator.iter_errors(receipt), key=lambda e: list(e.absolute_path)):
        loc = "/".join(str(p) for p in err.absolute_path) or "(root)"
        problems.append(f"schema: {loc}: {err.message}")
    if not strict:
        return problems

    for key in schema["required"]:
        if key in receipt and receipt[key] is None:
            problems.append(f"strict: required field '{key}' is null")
    for sect in ("dataset", "model", "embedding_cache", "thresholds", "compute", "runtime_seconds"):
        for k in (schema["properties"].get(sect, {}).get("required") or []):
            if isinstance(receipt.get(sect), dict) and receipt[sect].get(k) is None:
                problems.append(f"strict: required field '{sect}.{k}' is null")

    root = _repo_root(receipt_path)
    arts = receipt.get("artifacts") or {}
    if not arts:
        problems.append("strict: no artifact hashes recorded")
    for rel_path, h in sorted(arts.items()):
        p = root / rel_path
        if not p.exists():
            problems.append(f"strict: artifact missing on disk: {rel_path}")
        elif _sha256(p) != h:
            problems.append(f"strict: artifact hash mismatch: {rel_path} (receipt {str(h)[:12]}, disk {_sha256(p)[:12]})")

    comp = receipt.get("compute") or {}
    if comp.get("gpu_used") is not False:
        problems.append(f"strict: gpu_used must be false (got {comp.get('gpu_used')!r})")
    if comp.get("api_calls") != 0:
        problems.append(f"strict: api_calls must be 0 (got {comp.get('api_calls')!r})")
    if comp.get("network_used_in_run") is not False:
        problems.append(f"strict: network_used_in_run must be false (got {comp.get('network_used_in_run')!r})")
    if receipt.get("device") != "cpu":
        problems.append(f"strict: device must be cpu (got {receipt.get('device')!r})")

    inj = receipt.get("failure_injections") or []
    if len(inj) < 1:
        problems.append("strict: at least one failure injection must have run")
    if receipt.get("n_failure_injections") != len(inj):
        problems.append("strict: n_failure_injections does not match the injection table")
    if "unwarranted_claim_count" not in receipt or receipt.get("unwarranted_claim_count") is None:
        problems.append("strict: unwarranted_claim_count missing")
    elif receipt["unwarranted_claim_count"] != len(receipt.get("unwarranted_claims") or []):
        problems.append("strict: unwarranted_claim_count does not match the listed unwarranted claims")

    rt = (receipt.get("runtime_seconds") or {}).get("total")
    if not isinstance(rt, (int, float)) or rt <= 0:
        problems.append(f"strict: runtime_seconds.total must be > 0 (got {rt!r})")
    mem = receipt.get("peak_memory_mb")
    if not isinstance(mem, (int, float)) or mem <= 0:
        problems.append(f"strict: peak_memory_mb must be > 0 (got {mem!r})")
    rep = receipt.get("replay") or {}
    if rep.get("n_mismatches") not in (0, None):
        problems.append(f"strict: replay reported {rep.get('n_mismatches')} decision mismatches")
    dc = receipt.get("decision_counts") or {}
    if isinstance(dc, dict) and sum(v for v in dc.values() if isinstance(v, int)) != receipt.get("n_results"):
        problems.append("strict: decision counts do not sum to n_results")
    return problems


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("receipt")
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args(argv)
    problems = validate(args.receipt, args.strict)
    mode = "strict" if args.strict else "schema"
    if problems:
        print(f"FAIL ({mode}): {args.receipt}: {len(problems)} problem(s)")
        for p in problems:
            print(f"  - {p}")
        return 1
    r = json.loads(Path(args.receipt).read_text(encoding="utf-8"))
    print(f"PASS ({mode}): {args.receipt}  run_id={r['run_id']}  results={r['n_results']}  "
          f"decisions={r['decision_counts']}  injections={r['n_failure_injections']}  "
          f"unwarranted={r['unwarranted_claim_count']}  artifacts_verified={len(r['artifacts'])}  "
          f"runtime={r['runtime_seconds']['total']}s  peak_mem={r['peak_memory_mb']}MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
