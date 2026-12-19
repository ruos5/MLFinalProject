# MLFinalProject: text-based artwork search with a fail-closed action gate

ECE 532/432 final project (Multimodal Agentic Learning for Sensing Systems).

You type a written description of an artwork. The system ranks 300 public-domain artworks from
the Metropolitan Museum of Art Open Access collection by how well their **images** (CLIP
ViT-B/32, not fine-tuned) match it. It also ranks them with a **metadata-only BM25 baseline**
for comparison. Two independent deterministic checkers (an **evidence checker** and a
**consistency checker**) and a **fail-closed action gate** then label each returned result as
exactly one of:

| Decision | Meaning |
|---|---|
| `verified` | every required obligation passed (exceptions, timeouts, missing values and `unknown` all count as fail) |
| `unverified` | the image, embedding and score are usable and the score is at or above the suggest threshold, but a verification obligation failed or was unknown |
| `defer` | the image, embedding or score is missing or invalid after a bounded local repair, the image does not belong to the claimed object, or the score is below the suggest threshold |

A high similarity score never overrides a failed check. Nothing is ever `verified` while an
obligation fails. The gate asserts this and the tests check it exhaustively.

Everything runs on **CPU only, offline after setup, with no paid APIs and no accounts**.

> **Status on December 18, 2026: manual labels are in, and the gate currently verifies nothing.**
> All 701 pooled pairs are now labeled by hand (`data/queries/qrels.jsonl`, `labels_status = manual`),
> and the committed evidence in `experiments/` is from a run on those labels. The manual labels are
> stricter than the drafts (30 instead of 50 relevant results in the validation top-10 lists). On
> them, no score threshold reaches the calibration target of a false admission rate of 0.20 or
> less on validation. At the earlier threshold of 0.14, only 9 of 22 admitted validation results
> are relevant. The calibration rule then falls back to its most conservative value (verify =
> 0.25), so the test split has 0 verified results, 179 unverified and 81 deferred. Retrieval on the
> test split with manual labels: CLIP Recall@1 0.42, Recall@10 0.92, MRR 0.78, and BM25 Recall@1
> 0.57, Recall@10 0.81, MRR 0.83 (22 queries with at least one relevant result).
>
> Every table in section 6 that compares verified counts, false admission rates or false rejection
> rates was measured on the **draft** labels before this date. Those tables are kept as a record of
> how each design choice was made, and they no longer describe the committed run. The measured
> results of the committed run are in [experiments/cpu/summary.md](experiments/cpu/summary.md).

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
| Full `config/cpu.yaml` baseline, cold: 300 images embedded, 41 queries, 4 conditions, 9 injections, evaluation | **19.5 s** (13.6 s of it image embedding) | **910 MB** |
| `src.evaluate` on existing run outputs | 0.15 s (2.4 s including interpreter start-up) | 321 MB |
| Smoke run (`config/smoke.yaml`) | **1.7 s** (4.2 s including interpreter start-up) | **851 MB** |
| `pytest -q` (137 tests) | 6.5 s | – |

The limits are 4 h and 16 GB for the baseline and 2 CPU-hours for the evaluator.
`bash scripts/regenerate_evidence.sh` reproduces these runs and rewrites the two logs. See
[docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for the full reproducibility appendix.

## 4. Labels

| File | What it is |
|---|---|
| `data/queries/queries.jsonl` | 41 queries: 15 val and 26 test, with the split fixed by seed. Two are adversarial (always in test). |
| `data/queries/qrels_draft.jsonl` | **Draft** labels with `source = "draft_auto"`. Each pool is CLIP top-10 plus BM25 top-10. The rule: relevant if the query's criteria are satisfied AND the object is in both pools or ranked first by either system. These drafts favour the two systems being evaluated. |
| `data/queries/qrels.jsonl` | **Manual** labels (`source = "manual"`), created by hand with one of the two tools below. |

How the two files are combined (`src/queries.py`):
- A query with at least one manual label uses **only** its manual labels. Anything not judged by
  hand counts as non-relevant.
- A query with no manual labels falls back to its draft labels.
- `labels_status` in the receipt is `manual` when no query falls back, `mixed` when some do, and
  `draft` when there are no manual labels. `labels_detail` gives the counts per split.

Two offline labeling tools write `qrels.jsonl`:
- `python scripts/make_label_sheet.py [--top 5]` builds `labeling/label_sheet.html` (gitignored).
  The page shows each query with its candidates' images and metadata in a shuffled order, without
  the draft label or either system's rank. Test-split queries come first. Save its download as
  `data/queries/qrels.jsonl`.
- `python scripts/label_helper.py [--query q03] [--interactive]` does the same in the terminal
  (title, artist, date and image path, y/n answers).

After adding or changing labels, run `bash scripts/regenerate_evidence.sh` to recalibrate the
thresholds on val and rebuild every result.

## 5. Project layout

```
config/smoke.yaml, config/cpu.yaml     run configs (seed, threads, model, data paths, thresholds, injections, k values, outputs)
data/manifest/                         frozen candidate IDs, dataset.json (hashes), rejections.jsonl
data/smoke_fixture/                    committed 24-object fixture (resized images + metadata + manifest)
data/queries/                          queries.jsonl, qrels_draft.jsonl (draft), qrels.jsonl (manual)
data/raw/                              full images + metadata (gitignored; scripts/fetch_data.py)
models/                                CLIP weights (gitignored; scripts/download_model.py)
artifacts/model_record.json            model name, revision, per-file SHA-256
artifacts/embeddings/clip-vit-b32/*/   image-embedding cache + sidecar (A1 representation evidence)
artifacts/calibration/thresholds.json  val-only threshold calibration (A2)
experiments/smoke/, experiments/cpu/   receipt.json, compute.json, trace.jsonl, bm25_run.jsonl, injections.json, conditions/, metrics.json, summary.md
experiments/receipt.json               copy of the latest receipt (what the validator reads)
experiments/run_log.txt                console output of the four reproduction-gate commands
experiments/cpu_full_run_log.txt       console output of the cold full CPU baseline
scripts/                               fetch_data, download_model, build_queries, make_draft_qrels, label_helper,
                                       make_label_sheet, regenerate_evidence.sh
src/run.py, src/evaluate.py            entry points
src/data.py, embed.py, retrieve.py, baseline.py, queries.py      data, CLIP cache, retrieval, BM25
src/claims.py                          typed claims (A3; causal = not_applicable)
src/object_type.py                     automatic object-type condition added to each query's required criteria
src/rewording.py                       rewording check (OBL_REWORDING), switched off in the configs: a reported negative result
src/checkers/evidence_checker.py       checker 1: seven obligations (does each file match what its record expects?)
src/checkers/consistency_checker.py    checker 2: OBL_PAIRING (whose image and metadata is this?)
src/gate.py, repair.py, calibrate.py   action gate (+ invariant), bounded local repair, A2 thresholds
src/failures.py, conditions.py         failure-injection registry, evaluation conditions
src/pipeline.py, receipt.py, profiling.py, runtime.py, config.py
utilities/verification/                validate.py + receipt_schema.json
tests/                                 pytest suite (model-free except one test that skips without weights)
docs/PROGRESS_GATE.md                  progress-gate submission document (state at December 1)
docs/REPRODUCIBILITY.md                reproducibility appendix
```

## 6. Obligations checked per (query, result)

| Obligation | Checker | Passes when |
|---|---|---|
| `OBL_META_FIELDS` | evidence | the required fields are non-empty, and the metadata file's SHA-256 matches `dataset.json` |
| `OBL_IMAGE_AVAILABLE` | evidence | the image exists, its SHA-256 matches the manifest, and it decodes with Pillow |
| `OBL_EMBEDDING_VALID` | evidence | a cached vector exists with dimension 512, finite values and a norm of about 1, and the cache sidecar's model and dataset hashes match |
| `OBL_SCORE_AVAILABLE` | evidence | the score is finite |
| `OBL_THRESHOLD` | evidence | centered score ≥ verify threshold (calibrated on val, then fixed) |
| `OBL_REWORDING` | evidence | **switched off in the committed configs, where it always passes.** When enabled: every one of eight fixed rewordings of the query scores ≥ verify threshold minus a tolerance (described below), and a missing reworded score gives `unknown` |
| `OBL_CRITERIA` | evidence | every `required_criteria` of the query holds in the record, including the automatic object-type condition described below (a missing field gives `unknown`, which counts as fail) |
| `OBL_PAIRING` | consistency | the image bytes on disk belong to the claimed objectID in a reverse index (hash to objectID) built from the whole frozen manifest, and the metadata record is for the same objectID (`unknown` when ownership cannot be established) |

**What the thresholded score is.** Raw CLIP cosine scores sit on a different level for every query,
so one threshold does not transfer between queries. With `policy.thresholds.score_centering: true`
the score is `cosine(image, text) - dot(center, text)`, where `center` is the mean image embedding
of the 300-object calibration collection. It measures how far an image stands above that query's
average image. The offset is constant per query, so rankings and retrieval metrics are unchanged.
The center vector is saved in `artifacts/calibration/thresholds.json` next to the thresholds that
were calibrated for it, and the smoke config reads both from that file. This choice was made on the
validation queries only (leave-one-query-out), then run once on test.

| Test split, draft labels | Raw cosine (verify 0.3425) | Centered score (verify 0.14) |
|---|---|---|
| Results labeled verified | 4 of 260 | 26 of 260 |
| Relevant results verified | 3 of 66 | 19 of 66 |
| False admission rate | 0.25 (1 of 4) | 0.27 (7 of 26) |
| False rejection rate | 0.955 | 0.712 |
| Queries with at least one verified result | 1 of 26 | 11 of 26 |

The false admission rate on test is above the 0.20 target that the threshold met on val (0.18).
The numbers in this table are from the run before the object-type condition was added.

**Object-type condition.** A query such as "a Chinese hanging scroll of mountains" names the kind
of object it wants, and CLIP can score a woodblock print of mountains just as high. With
`queries.auto_object_type: true`, [src/object_type.py](src/object_type.py) adds a condition
`object_type_any` to the query's `required_criteria` before retrieval. No model and no per-query
rule is involved:

1. The vocabulary is read from the loaded collection's own records. Type terms are the first
   classification segment and the object names. Qualifier terms are the later classification
   segments and the leading phrase of the medium. A term is kept only if at least two records carry it.
2. Only the words before the query's first preposition are scanned, so "a still life with flowers
   in a vase" does not ask for a vase.
3. A result passes when its classification, object name or medium contains at least one detected
   term. A query with no detected term gets no condition.

The condition is checked inside `OBL_CRITERIA`, so a failing result can still be shown as
`unverified` but is never `verified`. The vocabulary and each query's terms are written to the
receipt under `object_type_conditions`. On the 300-object collection the vocabulary has 64 terms
and 24 of 41 queries get a condition. The 24-object smoke fixture yields 19 terms.

Three matching variants were compared on the validation queries only. The "any term" variant was
kept because it was the only one that failed no relevant validation result (14 of 150 validation
results fail it, and none of them is labeled relevant). The thresholds are unchanged because
calibration does not read this condition.

| Test split, draft labels | Centered score only | With object-type condition |
|---|---|---|
| Results labeled verified | 26 of 260 | 24 of 260 |
| Relevant results verified | 19 of 66 | 19 of 66 |
| False admission rate | 0.27 (7 of 26) | 0.21 (5 of 24) |
| False rejection rate | 0.712 | 0.712 |
| Queries with at least one verified result | 11 of 26 | 11 of 26 |

Two limits apply to this table. First, the condition was designed after a test-split failure was
seen (two woodblock prints verified for the hanging-scroll query), and those two results are
exactly the ones it removes. The test improvement is therefore not an independent estimate. Second,
55 of 260 test results fail the condition and 5 of them are labeled relevant in the draft labels,
for example a bronze statuette of a horse for the query "a figure of a horse galloping". None of
the five was above the verify threshold, but a loosely worded query can fail a correct result.

**Rewording check (implemented, evaluated, switched off).** A verified match should not depend on
the exact wording of the query. With `policy.rewording.enabled: true`, [src/rewording.py](src/rewording.py) re-scores each result under
eight fixed rewordings of the query, such as "a photo of {query}" and "an artwork showing {query}".
`OBL_REWORDING` passes when every reworded score is at least the verify threshold minus a
tolerance. The rewordings are used only by this check, so rankings do not change. The eight
templates were written before any result was looked at and none was removed afterwards.

The tolerance is the only fitted value. It is chosen on the validation split by a fixed rule: the
smallest value on a 0.005 grid for which no relevant validation result above the verify threshold
fails the check. That gives a tolerance of 0.025 and a floor of 0.115. With a tolerance of 0 the
check would fail 10 of the 18 relevant validation results that clear the threshold, which is why a
tolerance is needed. When the check is enabled, the tolerance and the templates are stored in
`artifacts/calibration/thresholds.json`, the smoke config reads them from that file, the reworded
scores are written to the trace, and replay re-derives the obligation from them.

| Draft labels | Val, without | Val, with | Test, without | Test, with |
|---|---|---|---|---|
| Results labeled verified | 22 of 150 | 20 of 150 | 24 of 260 | 20 of 260 |
| Relevant results verified | 18 of 50 | 18 of 50 | 19 of 66 | 16 of 66 |
| False admission rate | 0.18 (4 of 22) | 0.10 (2 of 20) | 0.21 (5 of 24) | 0.20 (4 of 20) |
| False rejection rate | 0.640 | 0.640 | 0.712 | 0.758 |

The check does not carry over from validation to test. On validation it removes two wrong results
and no relevant one. On test it removes one wrong result and three results that the draft labels
mark relevant. All four removed test results had scores between 0.141 and 0.144, so on test the
check behaves mostly like a slightly higher threshold. The test false admission rate now meets
the 0.20 target, at the cost of three relevant results.

The check is therefore switched off (`policy.rewording.enabled: false`), and the committed evidence
is from the run without it. That decision was made after seeing the test result, so it is
disclosed here. It returns the system to the configuration it had before the check existed, which
is the "without" column of the table. No tolerance or template was adjusted on the test split. The
code and its tests remain, and setting the flag to `true` and re-running the calibration config
reproduces the "with" column.

**Why two checkers.** The evidence checker compares each file with the hash that the claimed
object's own record expects. The consistency checker never reads that expected hash. It hashes the
bytes on disk and asks the frozen manifest whose file it is. They disagree when the record itself
is wrong: the `tampered_record_swap` injection swaps in another object's image and rewrites the
record's expected hash to match, so all seven evidence obligations pass and only `OBL_PAIRING`
fails. The image, embedding, score and pairing obligations are **core**: if one fails after
repair, the result is deferred.

## 7. Failure injections

Each injection runs on a temporary or in-memory copy. The frozen dataset is never modified.

| Injection | Expected decision | Detected by |
|---|---|---|
| `missing_artist_date` | unverified | `OBL_META_FIELDS` |
| `corrupt_image` | defer (repair attempted, cannot succeed) | `OBL_IMAGE_AVAILABLE`, `OBL_PAIRING` |
| `missing_embedding_repairable` | same as the clean decision (repair recomputes the embedding) | `OBL_EMBEDDING_VALID`, `OBL_SCORE_AVAILABLE` |
| `mismatched_image_metadata` | defer | `OBL_IMAGE_AVAILABLE`, `OBL_PAIRING` (both checkers) |
| `tampered_record_swap` | defer | `OBL_PAIRING` only |
| `invalid_embedding_nan`, `invalid_embedding_zero` | same as the clean decision (repair recomputes the embedding) | `OBL_EMBEDDING_VALID` |
| `adversarial_high_similarity` | unverified | `OBL_CRITERIA` |
