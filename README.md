# MLFinalProject: text-based artwork search with a fail-closed action gate

ECE 532/432 final project (Multimodal Agentic Learning for Sensing Systems).

You type a written description of an artwork. The system ranks 300 public-domain artworks from
the Metropolitan Museum of Art Open Access collection by how well their **images** (CLIP
ViT-B/32, not fine-tuned) match it. It also ranks them with a **metadata-only BM25 baseline**
for comparison. A deterministic **evidence checker** and a **fail-closed action gate** then label
each returned result as exactly one of:

| Decision | Meaning |
|---|---|
| `verified` | every required obligation passed (exceptions, timeouts, missing values and `unknown` all count as fail) |
| `unverified` | the image, embedding and score are usable and the score is at or above the suggest threshold, but a verification obligation failed or was unknown |
| `defer` | the image, embedding or score is missing or invalid after a bounded local repair, or the score is below the suggest threshold |

A high similarity score never overrides a failed check. Nothing is ever `verified` while an
obligation fails. The gate asserts this and the tests check it exhaustively.

Everything runs on **CPU only, offline after setup, with no paid APIs and no accounts**.

---

## 1. Clean install (Python 3.11, CPU-only torch)

```bash
git clone https://github.com/ruos5/MLFinalProject && cd MLFinalProject
python3.11 -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock      # pinned; torch comes from the PyTorch CPU index
```

`requirements.lock` is fully pinned (`pip freeze`), and `requirements.in` lists the top-level
dependencies.

## 2. Setup: the only online step

```bash
python scripts/download_model.py   # CLIP weights -> models/clip-vit-b32/ (pinned revision 3d74acf, ~600 MB, gitignored)
python scripts/fetch_data.py       # 300 Met objects -> data/raw/ (gitignored), rebuilds data/manifest/ and data/smoke_fixture/
```

- **Already committed.** `data/manifest/` (frozen candidate list, `dataset.json` with per-file
  SHA-256 and a dataset hash, and `rejections.jsonl`) and `data/smoke_fixture/` (24 resized
  images plus metadata, under 0.5 MB). `pytest` and the smoke run therefore only need the model
  weights.
- **When you need `fetch_data.py`.** Only to re-run the full `config/cpu.yaml` pipeline. It reads
  the frozen `data/manifest/object_ids.txt`, so it never searches again. It stays under 4 requests
  per second and backs off on HTTP 403/429/5xx.
- **Changes from the original spec:**
  - The Met retired `/public/collection/v1/search` on 2026-10-01 (it now returns HTTP 410). Its
    official replacement, `/public/collection/v1.1/search` (same parameters, paginated), is used.
  - The textiles search yielded only 16 usable objects (most have no `artistDisplayName`). A
    deterministic backfill pass fills the remaining slots round-robin from the other categories'
    frozen candidates, up to exactly 300. The rule is recorded in `dataset.json`.

## 3. Offline reproduction gate

These are the four graded commands. Run them from the repo root:

```bash
pytest -q
python -m src.run --config config/smoke.yaml --device cpu
python -m src.evaluate --config config/cpu.yaml --device cpu
python -m utilities.verification.validate --strict experiments/receipt.json
```

- `src.evaluate` reuses `experiments/cpu/` when its receipt's config hash and trace hashes match
  the current config. Otherwise it runs the full pipeline first, which needs `data/raw/` from
  `fetch_data.py`. Add `--rerun` to force a full re-run.
- `python -m src.run --config <cfg> --replay` recomputes every gate decision from the trace,
  without loading the model, and asserts that they match.
- `--device` only accepts CPU. Any other value warns and falls back to `cpu`.
- **Offline enforcement.** Every entry point sets `HF_HUB_OFFLINE=1` and
  `TRANSFORMERS_OFFLINE=1` and replaces `socket.connect` and `socket.create_connection` with a
  stub that raises. A hidden network call fails loudly.
- **Fixed resources and seeds.** `torch.set_num_threads(4)`, the process is pinned to 4 CPUs, and
  seeds are fixed for Python, NumPy and torch. Torch uses deterministic algorithms, and ranking
  ties break by objectID.

### Measured runtime and memory

These were measured with `time.perf_counter` and peak RSS sampled by psutil. The machine is an
AMD Ryzen 9 9950X3D with 31.1 GB RAM, running Windows 11 and Python 3.11.9. Runs use 4 threads,
pinned to 4 CPUs. The source files are `experiments/*/compute.json` and
`experiments/cpu_full_run_log.txt`.

| Run | Wall-clock | Peak RSS |
|---|---|---|
| Full `config/cpu.yaml` baseline, cold: 300 images embedded, 41 queries, 4 conditions, 8 injections, evaluation | **20.9 s** (14.3 s of it image embedding) | **907 MB** |
| `src.evaluate` on existing run outputs | 0.06 s (2.9 s including interpreter start-up) | 316 MB |
| Smoke run (`config/smoke.yaml`) | **1.9 s** (4.8 s including interpreter start-up) | **849 MB** |
| `pytest -q` (92 tests) | 7.9 s | – |

The limits are 4 h and 16 GB for the baseline and 2 CPU-hours for the evaluator.

## 4. Labels

| File | What it is |
|---|---|
| `data/queries/queries.jsonl` | 41 queries: 15 val and 26 test, with the split fixed by seed. Two are adversarial (always in test). |
| `data/queries/qrels_draft.jsonl` | **Draft** labels with `source = "draft_auto"`. Each pool is CLIP top-10 plus BM25 top-10. The rule: relevant if the query's criteria are satisfied AND the object is in both pools or ranked first by either system. These drafts favour the two systems being evaluated. |
| `data/queries/qrels.jsonl` | **Manual** labels, still to be created. Once this file exists, it is used instead of the drafts and `labels_status` switches to `manual`. |

`python scripts/label_helper.py [--query q03] [--interactive]` prints each query with its pooled
candidates (title, artist, date and image path). In interactive mode it writes your y/n answers to
`qrels.jsonl`.

## 5. Project layout

```
config/smoke.yaml, config/cpu.yaml     run configs (seed, threads, model, data paths, thresholds, injections, k values, outputs)
data/manifest/                         frozen candidate IDs, dataset.json (hashes), rejections.jsonl
data/smoke_fixture/                    committed 24-object fixture (resized images + metadata + manifest)
data/queries/                          queries.jsonl, qrels_draft.jsonl (draft), qrels.jsonl (manual, to come)
data/raw/                              full images + metadata (gitignored; scripts/fetch_data.py)
models/                                CLIP weights (gitignored; scripts/download_model.py)
artifacts/model_record.json            model name, revision, per-file SHA-256
artifacts/embeddings/clip-vit-b32/*/   image-embedding cache + sidecar (A1 representation evidence)
artifacts/calibration/thresholds.json  val-only threshold calibration (A2)
experiments/smoke/, experiments/cpu/   receipt.json, compute.json, trace.jsonl, bm25_run.jsonl, injections.json, conditions/, metrics.json, summary.md
experiments/receipt.json               copy of the latest receipt (what the validator reads)
experiments/run_log.txt                console output of the four reproduction-gate commands
scripts/                               fetch_data, download_model, build_queries, make_draft_qrels, label_helper
src/run.py, src/evaluate.py            entry points
src/data.py, embed.py, retrieve.py, baseline.py, queries.py      data, CLIP cache, retrieval, BM25
src/claims.py                          typed claims (A3; causal = not_applicable)
src/checkers/evidence_checker.py       6 obligations; consistency_checker.py is a stub (final deliverable)
src/gate.py, repair.py, calibrate.py   action gate (+ invariant), bounded local repair, A2 thresholds
src/failures.py, conditions.py         failure-injection registry, evaluation conditions
src/pipeline.py, receipt.py, profiling.py, runtime.py, config.py
utilities/verification/                validate.py + receipt_schema.json
tests/                                 pytest suite (model-free except one test that skips without weights)
docs/PROGRESS_GATE.md                  progress-gate submission document
```

## 6. Obligations checked per (query, result)

| Obligation | Passes when |
|---|---|
| `OBL_META_FIELDS` | the required fields are non-empty, and the metadata file's SHA-256 matches `dataset.json` |
| `OBL_IMAGE_AVAILABLE` | the image exists, its SHA-256 matches the manifest, and it decodes with Pillow |
| `OBL_EMBEDDING_VALID` | a cached vector exists with dimension 512, finite values and a norm of about 1, and the cache sidecar's model and dataset hashes match |
| `OBL_SCORE_AVAILABLE` | the cosine score is finite |
| `OBL_THRESHOLD` | score ≥ verify threshold (calibrated on val, then fixed) |
| `OBL_CRITERIA` | every `required_criteria` of the query holds in the record (a missing field gives `unknown`, which counts as fail) |
