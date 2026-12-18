"""Build an offline HTML page for labeling the pooled candidates by hand (no model, no network).

    python scripts/make_label_sheet.py            # writes labeling/label_sheet.html
    python scripts/make_label_sheet.py --top 5    # only candidates ranked in the top 5 by CLIP or BM25

Open the page in a browser. Each query shows its text, its required criteria and its candidates
(image, title, artist, date, classification, medium). Candidates are shown in a seeded shuffled
order WITHOUT the draft label or either system's rank, so the judgment is not anchored on the
systems being evaluated. Click Relevant or Not relevant (or press Y / N for the highlighted card).
Progress is kept in the browser. "Download qrels.jsonl" saves the judged pairs with
source = "manual"; move that file to data/queries/qrels.jsonl. "Clear all labels" asks for
confirmation, then deletes the progress kept in the browser.

Test-split queries come first, so a partial session covers the evaluation split before validation.
Existing labels in data/queries/qrels.jsonl are loaded so a session can be resumed.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIELDS = ["title", "artistDisplayName", "objectDate", "classification", "objectName", "medium", "culture", "department"]


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>Relevance labeling</title>
<style>
  body { font: 15px/1.4 system-ui, sans-serif; margin: 0; background: #f4f4f2; color: #1c1c1c; }
  header { position: sticky; top: 0; background: #fff; border-bottom: 1px solid #ccc; padding: 10px 18px; z-index: 2;
           display: flex; gap: 14px; align-items: center; flex-wrap: wrap; }
  header button, header select { font: inherit; padding: 6px 12px; }
  main { padding: 18px; max-width: 1500px; margin: auto; }
  h2 { margin: 6px 0 2px; font-size: 20px; }
  .crit { color: #7a3b00; margin-bottom: 12px; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(250px, 1fr)); gap: 12px; }
  .card { background: #fff; border: 2px solid #ddd; border-radius: 8px; padding: 8px; }
  .card.focus { outline: 3px solid #1a5fb4; }
  .card.rel { border-color: #26a269; background: #eefaf2; }
  .card.non { border-color: #c01c28; background: #fdf0f0; }
  .card img { width: 100%; height: 240px; object-fit: contain; background: #eee; cursor: zoom-in; }
  .meta { font-size: 13px; margin: 6px 0; }
  .meta b { display: block; font-size: 14px; }
  .btns { display: flex; gap: 6px; }
  .btns button { flex: 1; font: inherit; padding: 6px; cursor: pointer; }
  #zoom { position: fixed; inset: 0; background: rgba(0,0,0,.85); display: none; z-index: 5; cursor: zoom-out; }
  #zoom img { width: 100%; height: 100%; object-fit: contain; }
</style></head><body>
<header>
  <button id="prev">Previous query</button>
  <select id="pick"></select>
  <button id="next">Next query</button>
  <span id="progress"></span>
  <button id="save">Download qrels.jsonl</button>
  <button id="clear">Clear all labels</button>
  <span>Keys: Y relevant, N not relevant, arrows move, Enter next query</span>
</header>
<main><h2 id="qtext"></h2><div class="crit" id="qcrit"></div><div class="grid" id="grid"></div></main>
<div id="zoom"><img alt=""></div>
<script>
const DATA = __DATA__;
const KEY = "qrels:" + DATA.dataset_hash;
const labels = Object.assign({}, DATA.existing, JSON.parse(localStorage.getItem(KEY) || "{}"));
let qi = 0, ci = 0;
const $ = id => document.getElementById(id);
const pid = (q, o) => q + ":" + o;
function persist() { localStorage.setItem(KEY, JSON.stringify(labels)); }
function total() { return DATA.queries.reduce((n, q) => n + q.candidates.length, 0); }
function done(q) { return q.candidates.filter(c => pid(q.query_id, c.object_id) in labels).length; }
function setLabel(q, c, v) { labels[pid(q.query_id, c.object_id)] = v; persist(); render(); }
function render() {
  const q = DATA.queries[qi];
  $("qtext").textContent = q.query_id + " [" + q.split + (q.adversarial ? ", adversarial" : "") + "]: " + q.text;
  $("qcrit").textContent = q.required_criteria ? "Must also satisfy: " + JSON.stringify(q.required_criteria) : "No required criteria.";
  const grid = $("grid"); grid.textContent = "";
  q.candidates.forEach((c, i) => {
    const v = labels[pid(q.query_id, c.object_id)];
    const card = document.createElement("div");
    card.className = "card" + (v === 1 ? " rel" : v === 0 ? " non" : "") + (i === ci ? " focus" : "");
    const img = document.createElement("img"); img.src = c.image; img.alt = "object " + c.object_id;
    img.onclick = () => { $("zoom").firstChild.src = c.image; $("zoom").style.display = "block"; };
    const meta = document.createElement("div"); meta.className = "meta";
    const t = document.createElement("b"); t.textContent = c.title || "(untitled)"; meta.appendChild(t);
    [c.artistDisplayName, c.objectDate, c.classification || c.objectName, c.medium, c.culture, "object " + c.object_id]
      .filter(Boolean).forEach(x => { const d = document.createElement("div"); d.textContent = x; meta.appendChild(d); });
    const btns = document.createElement("div"); btns.className = "btns";
    [["Relevant", 1], ["Not relevant", 0]].forEach(([name, val]) => {
      const b = document.createElement("button"); b.textContent = name; b.onclick = () => { ci = i; setLabel(q, c, val); };
      btns.appendChild(b);
    });
    card.append(img, meta, btns); grid.appendChild(card);
  });
  $("pick").value = qi;
  [...$("pick").options].forEach((o, i) => { const d = DATA.queries[i];
    o.textContent = d.query_id + " (" + d.split + ") " + done(d) + "/" + d.candidates.length; });
  $("progress").textContent = Object.keys(labels).length + " of " + total() + " pairs labeled";
  const f = grid.children[ci]; if (f) f.scrollIntoView({block: "nearest"});
}
function go(d) { qi = Math.max(0, Math.min(DATA.queries.length - 1, qi + d)); ci = 0; render(); window.scrollTo(0, 0); }
DATA.queries.forEach((q, i) => { const o = document.createElement("option"); o.value = i; $("pick").appendChild(o); });
$("pick").onchange = e => { qi = +e.target.value; ci = 0; render(); };
$("prev").onclick = () => go(-1); $("next").onclick = () => go(1);
$("zoom").onclick = () => { $("zoom").style.display = "none"; };
$("save").onclick = () => {
  const rows = [];
  DATA.queries.forEach(q => q.candidates.forEach(c => { const v = labels[pid(q.query_id, c.object_id)];
    if (v === 0 || v === 1) rows.push({object_id: c.object_id, query_id: q.query_id, relevance: v, source: "manual"}); }));
  rows.sort((a, b) => a.query_id < b.query_id ? -1 : a.query_id > b.query_id ? 1 : a.object_id - b.object_id);
  const blob = new Blob([rows.map(r => JSON.stringify(r)).join("\\n") + "\\n"], {type: "application/json"});
  const a = document.createElement("a"); a.href = URL.createObjectURL(blob); a.download = "qrels.jsonl"; a.click();
};
$("clear").onclick = () => {
  const n = Object.keys(labels).length;
  if (confirm("Delete all " + n + " labels saved in this browser and start over? This cannot be undone.")) {
    localStorage.removeItem(KEY); location.reload();
  }
};
document.onkeydown = e => {
  const q = DATA.queries[qi], n = q.candidates.length, k = e.key.toLowerCase();
  if (k === "y" || k === "n") { setLabel(q, q.candidates[ci], k === "y" ? 1 : 0); if (ci < n - 1) { ci++; render(); } }
  else if (k === "arrowright") { ci = Math.min(n - 1, ci + 1); render(); }
  else if (k === "arrowleft") { ci = Math.max(0, ci - 1); render(); }
  else if (k === "enter") go(1);
  else if (k === "escape") $("zoom").style.display = "none";
};
render();
</script></body></html>
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default="data/manifest/dataset.json")
    ap.add_argument("--queries", default="data/queries/queries.jsonl")
    ap.add_argument("--pool", default="data/queries/qrels_draft.jsonl")
    ap.add_argument("--existing", default="data/queries/qrels.jsonl")
    ap.add_argument("--out", default="labeling/label_sheet.html")
    ap.add_argument("--top", type=int, default=0, help="keep only candidates ranked in the top N by CLIP or BM25 (0 = whole pool)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    manifest = json.loads((ROOT / args.manifest).read_text(encoding="utf-8"))
    objs = {int(o["object_id"]): o for o in manifest["objects"]}
    queries = {q["query_id"]: q for q in load_jsonl(ROOT / args.queries)}
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pool: dict[str, list[int]] = {}
    for r in load_jsonl(ROOT / args.pool):
        best = min(r.get("clip_rank") or 10**6, r.get("bm25_rank") or 10**6)
        if args.top and best > args.top:
            continue
        pool.setdefault(r["query_id"], []).append(int(r["object_id"]))

    def rel_to_page(p: str) -> str:
        import os

        return Path(os.path.relpath(ROOT / p, out_path.parent)).as_posix()

    page_queries = []
    order = sorted(pool, key=lambda q: (0 if queries[q].get("split") == "test" else 1, q))  # test split first
    for qid in order:
        q = queries[qid]
        oids = sorted(set(pool[qid]))
        random.Random(f"{args.seed}:{qid}").shuffle(oids)  # no rank order, no draft label shown
        cands = []
        for oid in oids:
            o = objs[oid]
            mp = ROOT / o["metadata_path"]
            meta = json.loads(mp.read_text(encoding="utf-8")) if mp.exists() else {}
            cands.append({"object_id": oid, "image": rel_to_page(o["image_path"]), **{f: meta.get(f) or "" for f in FIELDS}})
        page_queries.append({"query_id": qid, "text": q["text"], "split": q.get("split"),
                             "adversarial": bool(q.get("adversarial")), "required_criteria": q.get("required_criteria"),
                             "candidates": cands})
    existing = {f"{r['query_id']}:{r['object_id']}": int(r["relevance"]) for r in load_jsonl(ROOT / args.existing)}
    data = {"dataset_hash": manifest["dataset_hash"], "queries": page_queries, "existing": existing}
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    out_path.write_bytes(PAGE.replace("__DATA__", blob).encode("utf-8"))
    n = sum(len(q["candidates"]) for q in page_queries)
    print(f"wrote {out_path.relative_to(ROOT).as_posix()}: {len(page_queries)} queries, {n} pairs "
          f"({len(existing)} already labeled). Open it in a browser, then save the download as {args.existing}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
