"""Print each query with its pooled candidates so relevance can be confirmed by hand (offline, no model).

Reads the pool from data/queries/qrels_draft.jsonl (written by scripts/make_draft_qrels.py) and
shows title / artist / date / classification / image path for each candidate, plus the draft label.

Interactive mode writes MANUAL labels to data/queries/qrels.jsonl (source = "manual"):
    python scripts/label_helper.py                 # print everything
    python scripts/label_helper.py --query q03     # one query
    python scripts/label_helper.py --interactive   # y/n/enter(=keep draft)/s(kip query)/q(uit); saves progress
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest/dataset.json")
    ap.add_argument("--queries", default="data/queries/queries.jsonl")
    ap.add_argument("--pool", default="data/queries/qrels_draft.jsonl")
    ap.add_argument("--out", default="data/queries/qrels.jsonl")
    ap.add_argument("--query", help="only this query_id")
    ap.add_argument("--interactive", action="store_true")
    args = ap.parse_args(argv)

    manifest = json.loads((ROOT / args.manifest).read_text(encoding="utf-8"))
    objs = {o["object_id"]: o for o in manifest["objects"]}
    queries = {q["query_id"]: q for q in load_jsonl(ROOT / args.queries)}
    pool = load_jsonl(ROOT / args.pool)
    out_path = ROOT / args.out
    manual = {(r["query_id"], r["object_id"]): r for r in load_jsonl(out_path)}

    by_q: dict[str, list[dict]] = {}
    for r in pool:
        by_q.setdefault(r["query_id"], []).append(r)

    def save():
        rows = sorted(manual.values(), key=lambda r: (r["query_id"], r["object_id"]))
        out_path.write_bytes("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows).encode("utf-8"))

    for qid in sorted(by_q):
        if args.query and qid != args.query:
            continue
        q = queries.get(qid, {})
        print("=" * 100)
        print(f"{qid} [{q.get('split')}]{' ADVERSARIAL' if q.get('adversarial') else ''}: {q.get('text')}")
        if q.get("required_criteria"):
            print(f"   required_criteria: {json.dumps(q['required_criteria'])}")
        cands = sorted(by_q[qid], key=lambda r: (min(r.get("clip_rank") or 99, r.get("bm25_rank") or 99), r["object_id"]))
        for r in cands:
            oid = r["object_id"]
            o = objs.get(oid, {})
            meta = {}
            if o and (ROOT / o["metadata_path"]).exists():
                meta = json.loads((ROOT / o["metadata_path"]).read_text(encoding="utf-8"))
            prev = manual.get((qid, oid))
            label = f"manual={prev['relevance']}" if prev else f"draft={r['relevance']}"
            print(f"  [{label}] {oid:>7}  clip#{r.get('clip_rank') or '-':<3} bm25#{r.get('bm25_rank') or '-':<3} "
                  f"{meta.get('title', '?')[:60]!r} | {meta.get('artistDisplayName', '?')[:30]} | "
                  f"{meta.get('objectDate', '?')} | {meta.get('classification') or meta.get('objectName', '?')}")
            print(f"           image: {o.get('image_path', '?')}")
            if args.interactive:
                ans = input("    relevant? [y/n/Enter=keep draft/s=skip query/q=quit] ").strip().lower()
                if ans == "q":
                    save()
                    return 0
                if ans == "s":
                    break
                rel = 1 if ans == "y" else 0 if ans == "n" else (prev["relevance"] if prev else r["relevance"])
                manual[(qid, oid)] = {"query_id": qid, "object_id": oid, "relevance": rel, "source": "manual"}
        if args.interactive:
            save()
    if args.interactive:
        print(f"saved {len(manual)} manual labels to {out_path.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
