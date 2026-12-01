"""Generate DRAFT relevance labels by pooling (offline). These are NOT manual labels.

Pool per query = CLIP top-POOL_K  U  BM25 top-POOL_K over the full frozen set (config/cpu.yaml).
Draft relevance rule (source = "draft_auto"):
    relevance = 1  iff  the object satisfies every required_criteria of the query (unknown -> 0)
                        AND (it is in BOTH systems' top-POOL_K, OR it is rank 1 in either system)
    relevance = 0  otherwise
Known bias: drafts are derived from the two systems being evaluated, so they favour them;
they exist only so the pipeline can run end to end until the hand labels in
data/queries/qrels.jsonl replace them (labels_status switches to "manual" automatically).

Every pooled candidate is written (with its ranks) so scripts/label_helper.py can show the
full pool for manual confirmation.

    python scripts/make_draft_qrels.py [--config config/cpu.yaml] [--pool-k 10]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/cpu.yaml")
    ap.add_argument("--pool-k", type=int, default=10)
    args = ap.parse_args(argv)

    from src.runtime import enforce_offline, set_determinism, write_jsonl

    enforce_offline()
    from src.baseline import BM25Baseline
    from src.checkers.evidence_checker import check_criterion
    from src.config import load_config
    from src.data import Dataset
    from src.embed import ClipEncoder, build_or_load_cache
    from src.queries import load_queries
    from src.retrieve import rank, score_all

    cfg = load_config(args.config)
    set_determinism(int(cfg["seed"]), int(cfg.get("num_threads", 4)))
    ds = Dataset(cfg["data"]["manifest"])
    m = cfg["model"]
    enc = ClipEncoder(m["local_path"], m["name"], m.get("revision"), m.get("batch_size", 16), model_tag=m.get("tag"))
    cache, info = build_or_load_cache(m["embedding_cache"], ds, enc)
    print(f"[draft] cache {'reused' if info['reused'] else 'built'}")
    queries = load_queries(cfg["queries"]["path"])
    bm25 = BM25Baseline(ds, cfg.get("baseline", {}).get("k1", 1.5), cfg.get("baseline", {}).get("b", 0.75))
    embs = enc.encode_texts([q["text"] for q in queries])
    k = args.pool_k
    rows, n_rel = [], 0
    for q, e in zip(queries, embs):
        clip = [o for o, _ in rank(score_all(e, cache, ds.object_ids), k)]
        bm = [o for o, _ in bm25.rank(q["text"], k)]
        crank = {o: i + 1 for i, o in enumerate(clip)}
        brank = {o: i + 1 for i, o in enumerate(bm)}
        for oid in sorted(set(clip) | set(bm)):
            meta = ds.load_metadata(oid) or {}
            crit = q.get("required_criteria") or {}
            crit_ok = all(check_criterion(key, v, meta)[0] == "pass" for key, v in crit.items())
            both = oid in crank and oid in brank
            top1 = crank.get(oid) == 1 or brank.get(oid) == 1
            rel = int(crit_ok and (both or top1))
            n_rel += rel
            rows.append({"query_id": q["query_id"], "object_id": oid, "relevance": rel, "source": "draft_auto",
                         "clip_rank": crank.get(oid), "bm25_rank": brank.get(oid), "criteria_ok": crit_ok,
                         "rule": f"criteria_ok AND (in both top-{k} OR rank 1 in either)"})
    rows.sort(key=lambda r: (r["query_id"], r["object_id"]))
    out = ROOT / "data" / "queries" / "qrels_draft.jsonl"
    write_jsonl(out, rows)
    print(f"[draft] wrote {out.relative_to(ROOT)}: {len(rows)} pooled (query, object) pairs, {n_rel} draft-relevant, "
          f"{len(queries)} queries")
    return 0


if __name__ == "__main__":
    sys.exit(main())
