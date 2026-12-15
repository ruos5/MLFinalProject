# Progress Gate (December 1, 2026): Text-based artwork search with a fail-closed action gate

ECE 532/432 final project. Sole author (see [CONTRIBUTIONS.md](../CONTRIBUTIONS.md)).
Every number below was copied from the committed run outputs; none is an estimate.

> **This document records the state at the December 1 progress gate (commit `c8b20b7`).** The
> linked run outputs have since been regenerated with the second checker, so their current
> contents differ from the numbers below. `git show c8b20b7:<path>` shows any file as it was at
> the gate. The current state is described in [README.md](../README.md) and
> [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Working repository

- **Repository:** https://github.com/ruos5/MLFinalProject (branch `main`).
- **Evidence commit:** the run evidence was produced at commit `1917810`, with
  `git_dirty: false` in both receipts. It was committed in the commit that follows it.
- **Clean install.** Python 3.11 with a fully pinned [requirements.lock](../requirements.lock):
  torch `2.15.0+cpu` from the PyTorch CPU index, transformers `5.24.1`, numpy `2.4.6`,
  pillow `13.0.0`, rank-bm25 `0.2.2` and jsonschema `4.26.0`. See [README.md](../README.md) §1–3.
- **Setup is the only online step:**
  - [scripts/download_model.py](../scripts/download_model.py) downloads CLIP ViT-B/32
    (`openai/clip-vit-base-patch32`, pinned revision `3d74acf9a2`). The weights' SHA-256
    `a63082132ba4f97a…` is recorded in [artifacts/model_record.json](../artifacts/model_record.json).
  - [scripts/fetch_data.py](../scripts/fetch_data.py) fetches the Met Open Access data.
  - All runs, tests and evaluation are offline. `HF_HUB_OFFLINE=1` and `TRANSFORMERS_OFFLINE=1`
    are set, and the socket connect functions are replaced by a stub that raises. A test checks
    this.
- **Data access confirmation.** [data/manifest/dataset.json](../data/manifest/dataset.json) lists
  **300** public-domain objects with an image and a metadata SHA-256 for each. The dataset hash
  is `5702978858f86cf2…`.
  - **Categories:** 10 searches over European, American and Asian paintings, prints, drawings,
    photographs, sculpture, ceramics, textiles and silver.
  - **Rejections:** 318, each logged with its reason in
    [rejections.jsonl](../data/manifest/rejections.jsonl).
  - **Frozen candidates:** [object_ids.txt](../data/manifest/object_ids.txt).
  - **Smoke fixture:** 24 objects (resized, under 0.5 MB) committed in
    [data/smoke_fixture/](../data/smoke_fixture/).
- **Deviations from the original plan (both documented):**
  - The Met retired `/public/collection/v1/search` on 2026-10-01 (HTTP 410). The official
    replacement `/v1.1/search` is used.
  - Textiles yielded only 16 usable objects because most have no artist. A deterministic
    round-robin backfill from the other categories' frozen candidates brings the total to 300.
- **Queries and labels.** [data/queries/queries.jsonl](../data/queries/queries.jsonl) holds 41
  queries: 15 val and 26 test (split fixed by seed), including 2 adversarial ones. Labels are
  currently **draft** ([qrels_draft.jsonl](../data/queries/qrels_draft.jsonl),
  `source: draft_auto`, pooled from CLIP and BM25 top-10). Every receipt records
  `labels_status: "draft"`. Manual labels (`qrels.jsonl`) are still to be done, with the help of
  [scripts/label_helper.py](../scripts/label_helper.py).
- **Components in place:**
  - CLIP image-embedding cache with a provenance sidecar (A1).
  - CLIP cosine retrieval and a BM25 metadata baseline.
  - Typed claims (A3, causal = not_applicable).
  - An executable checker with 6 obligations.
  - The fail-closed gate, with its invariant asserted.
  - Bounded local repair.
  - Val-only threshold calibration (A2).
  - 7 failure injections.
  - Receipt, compute record, trace and `--replay`.
  - The strict validator.
  - The second checker ([consistency_checker.py](../src/checkers/consistency_checker.py)) is a
    stub for the final deliverable.

**The four reproduction-gate commands, executed.** The verbatim output is in
[experiments/run_log.txt](../experiments/run_log.txt):

```
$ pytest -q
92 passed in 7.92s                                   [exit code: 0]

$ python -m src.run --config config/smoke.yaml --device cpu
[run] decisions {'verified': 0, 'unverified': 4, 'defer': 21}  injections passed 4/4  unwarranted=0  runtime=1.9s  peak_rss=848MB
                                                     [exit code: 0]

$ python -m src.evaluate --config config/cpu.yaml --device cpu
[evaluate] clean/test clip: R@1=0.4153  R@5=0.754  R@10=0.9487  MRR=0.9533  (n=25)
[evaluate] clean/test bm25: R@1=0.3553  R@5=0.71  R@10=0.8673  MRR=0.8867  (n=25)
[evaluate] injections: detection_rate=1.0 passed=8/8 repair=3/5  unwarranted_total=0
                                                     [exit code: 0]

$ python -m utilities.verification.validate --strict experiments/receipt.json
PASS (strict): experiments/receipt.json  run_id=artwork-search-cpu-dfebb964  results=410  decisions={'defer': 154, 'unverified': 242, 'verified': 14}  injections=8  unwarranted=0  artifacts_verified=25  runtime=20.9193s  peak_mem=906.7MB
                                                     [exit code: 0]
```

The trace replay (`--replay`) recomputed **44** smoke and **1218** cpu gate decisions from the
traces without loading the model, with **0 mismatches**. Determinism was checked by running
`config/cpu.yaml` twice. The trace, BM25 run, injection, condition-trace and threshold files were
byte-identical, and the receipts were identical apart from the timestamp, runtime and memory
fields. `pytest` checks the same property for the smoke config.

**Clean-install check from a fresh clone.** The log is
[experiments/fresh_clone_log.txt](../experiments/fresh_clone_log.txt). Commit `9e21f0d` was cloned
into an empty folder, and a new Python 3.11 venv was installed **only** from
`requirements.lock`. The installed package set is identical to the lockfile (53 packages). Then
`scripts/download_model.py` ran; it downloaded the pinned revision, and the weights hash matched
`a63082132ba4f97a…`. After that, all four graded commands passed: `pytest -q` (92 passed in
8.78 s), the smoke run (4/4 injections, 0 unwarranted), `src.evaluate` on `config/cpu.yaml`
(identical metrics) and `validate --strict` (PASS, 25 artifact hashes verified). Every exit code
was 0.

## Executed smoke configuration

[config/smoke.yaml](../config/smoke.yaml) contains:
- the committed 24-object fixture;
- 5 queries (`q03`, `q21`, `q24`, `q31` and adversarial `adv01`), top-5 each;
- thresholds read from the val calibration file;
- 4 failure injections (`corrupt_image`, `missing_embedding_repairable`, `missing_artist_date`,
  `adversarial_high_similarity`);
- 1 condition (`missing_metadata`);
- 4 threads, with the process pinned to 4 CPUs.

The output is in [experiments/smoke/](../experiments/smoke/):
[receipt.json](../experiments/smoke/receipt.json),
[compute.json](../experiments/smoke/compute.json),
[trace.jsonl](../experiments/smoke/trace.jsonl),
[injections.json](../experiments/smoke/injections.json) and
[conditions/](../experiments/smoke/conditions/).

| Smoke run fact | Value (from `experiments/smoke/receipt.json`) |
|---|---|
| run_id | `artwork-search-smoke-c794ba61` (commit `1917810`, dirty = false) |
| Dataset | 24 objects, hash `523071d0796d84a4…` |
| Results | 25 (5 queries × top-5) |
| Decisions | verified 0 · unverified 4 · defer 21 |
| Obligations (pass / fail / unknown) | META 25/0/0 · IMAGE 25/0/0 · EMBEDDING 25/0/0 · SCORE 25/0/0 · THRESHOLD 0/25/0 · CRITERIA 18/7/0 |
| Failure injections | 4 run, 4 passed |
| Unwarranted claims | 0 |
| Repair | 2 attempted, 1 succeeded (the unrepairable `corrupt_image` failed as designed) |
| Replay | 44 records, 0 mismatches |
| Runtime | **1.87 s** run total (1.52 s of that is loading the model) |
| Peak RSS | **848.5 MB** |
| Validator | `PASS (strict)` on `experiments/smoke/receipt.json` (14 artifact hashes verified) |

No smoke result reached the verify threshold (0.3425). The fixture images are downscaled to
256 px, which lowers CLIP scores slightly, and the 5 smoke queries have few strong matches among
the 24 objects. As a result, the smoke injections targeted the top *unverified* pair (`q31`,
object 629624). The receipt records this in each injection's `notes`.

## Preliminary receipt and results

The receipt is [experiments/receipt.json](../experiments/receipt.json), a copy of
[experiments/cpu/receipt.json](../experiments/cpu/receipt.json). It passes
`validate --strict`, with all 25 artifact hashes matching. The metrics are in
[experiments/cpu/metrics.json](../experiments/cpu/metrics.json) and
[summary.md](../experiments/cpu/summary.md).

| Receipt field | Value |
|---|---|
| run_id / commit | `artwork-search-cpu-dfebb964` / `1917810` (dirty = false) |
| Config hash | `dfebb964…` ([config/cpu.yaml](../config/cpu.yaml)) |
| Device / threads | cpu / 4 (affinity pinned to CPUs 0–3); `gpu_used: false`, `api_calls: 0`, `network_used_in_run: false` |
| Dataset | 300 objects, hash `5702978858f86cf2…` |
| Model | `openai/clip-vit-base-patch32` @ `3d74acf9a2`, weights SHA-256 `a63082132ba4f97a…`, not fine-tuned |
| Embedding cache (A1) | `artifacts/embeddings/clip-vit-b32/met300/`, embeddings SHA-256 `b2ba2b0f38c3407d…`, 300/300 ok, L2-normalised, dimension 512 |
| Thresholds (A2) | verify **0.3425**, suggest **0.28**. Calibrated on val only, with target false-admission rate ≤ 0.2 and at least 5 admissions. On val: 10 admitted, 8 relevant (FAR 0.20). Relevant coverage is 0.90 at suggest and 0.16 at verify ([thresholds.json](../artifacts/calibration/thresholds.json)) |
| Labels | `labels_status: "draft"` |
| Queries / results | 41 / 410 (top-10 each, all splits) |
| Decisions (all splits) | verified 14 · unverified 242 · defer 154 |
| Obligations (pass / fail / unknown) | META 410/0/0 · IMAGE 410/0/0 · EMBEDDING 410/0/0 · SCORE 410/0/0 · THRESHOLD 18/392/0 · CRITERIA 342/68/0 |
| Unwarranted claims | **0** (clean trace, every condition trace and every injection record) |
| Repair | 63 attempted, 3 succeeded (58 attempts are the deliberately unrepairable `corrupted_images` condition) |
| Replay | 1218 records, 0 mismatches |

**Task performance, test split (25 queries with at least one draft-relevant label).** Labels are
DRAFT: the pooled drafts favour CLIP and BM25, so these numbers are provisional. Unjudged results
count as non-relevant.

| Condition | System | Recall@1 | Recall@5 | Recall@10 | MRR |
|---|---|---|---|---|---|
| clean | CLIP | 0.415 | 0.754 | 0.949 | 0.953 |
| clean | BM25 | 0.355 | 0.710 | 0.867 | 0.887 |
| missing_metadata (20% of objects lose artist + date) | CLIP | 0.415 | 0.754 | 0.949 | 0.953 |
| missing_metadata | BM25 | 0.345 | 0.694 | 0.837 | 0.873 |
| corrupted_images (20% of images replaced with garbage bytes) | CLIP | 0.415 | 0.754 | 0.949 | 0.953 |
| corrupted_images | BM25 | 0.355 | 0.710 | 0.867 | 0.887 |
| shifted_queries (about 30% of query words dropped, lower-cased) | CLIP | 0.356 | 0.655 | 0.809 | 0.818 |
| shifted_queries | BM25 | 0.287 | 0.591 | 0.737 | 0.784 |
| adversarial (1 of 2 queries has a relevant draft label) | CLIP | 0.000 | 1.000 | 1.000 | 0.500 |
| adversarial | BM25 | 0.000 | 1.000 | 1.000 | 0.333 |

**Policy behaviour, test split, CLIP top-10.**

| Condition | Results | Verified | Unverified | Defer | False admission | False rejection | Unnecessary deferral | Checker coverage | Repairs ok/attempted | Unwarranted |
|---|---|---|---|---|---|---|---|---|---|---|
| clean | 260 | 4 | 151 | 105 | 0.250 | 0.955 | 0.136 | 1.000 | 0/0 | 0 |
| missing_metadata | 260 | 4 | 151 | 105 | 0.250 | 0.955 | 0.136 | 0.995 | 0/0 | 0 |
| corrupted_images | 260 | 4 | 115 | 141 | 0.250 | 0.955 | 0.318 | 1.000 | 0/58 | 0 |
| shifted_queries | 260 | 4 | 132 | 124 | 0.250 | 0.944 | 0.259 | 1.000 | 0/0 | 0 |
| adversarial | 20 | 0 | 11 | 9 | n/a (0 verified) | 1.000 | 0.000 | 1.000 | 0/0 | 0 |

Definitions:
- **False admission** = verified but not relevant ÷ verified.
- **False rejection** = relevant but not verified ÷ relevant.
- **Unnecessary deferral** = relevant and deferred ÷ relevant.
- **Checker coverage** = obligation evaluations with a definite pass or fail ÷ all evaluations.
  Claim coverage is 1.0.

What these tables show:
- **Corrupted images.** Under `corrupted_images`, CLIP retrieval is unchanged because the cached
  embeddings are intact. All 58 results whose image was corrupted fail `OBL_IMAGE_AVAILABLE` and
  are deferred; 36 of them had been unverified in the clean run (unverified 151 → 115,
  defer 105 → 141). Every repair attempt failed, as designed, because the
  local bytes no longer match the manifest.
- **Missing metadata.** Under `missing_metadata`, 48 of the 260 results fail `OBL_META_FIELDS`.
  None of those pairs was verified in the clean run (23 were unverified, 25 deferred), so the
  decision counts do not move. BM25 drops (R@10 0.867 → 0.837).
- **The gate is very conservative at the val-calibrated verify threshold.** Only 4 of 260 clean
  test results are verified, giving a false-rejection rate of 0.955.

## Failure-injection evidence

The injection registry is [src/failures.py](../src/failures.py). Every injection runs on a
temporary or in-memory copy, and a test checks that the frozen dataset's hashes are unchanged.
The `config/cpu.yaml` run executed all 7 injection types, 8 cases in total: the adversarial
injection runs once for each of the 2 adversarial queries. Full records, including checker
output, repair actions and claims, are in
[experiments/cpu/injections.json](../experiments/cpu/injections.json), and the summary is in
`failure_injections` of the receipt. The target is the top-scoring clean **verified** non-adversarial result: `q10` (a val query,
"a porcelain figurine of a dancing couple"), object 203342 (Chelsea *Dancers*), score 0.384. The adversarial cases target each adversarial query's CLIP top-1.

| Injection | Target | Expected | Actual | Detected by | Repair attempted / succeeded | Score | Passed |
|---|---|---|---|---|---|---|---|
| missing_artist_date | q10 / 203342 | unverified | unverified | OBL_META_FIELDS | no / – | 0.384186 | ✅ |
| corrupt_image | q10 / 203342 | defer | defer | OBL_IMAGE_AVAILABLE | yes / **no** (unrepairable by design) | 0.384186 | ✅ |
| missing_embedding_repairable (cache entry deleted, image fine) | q10 / 203342 | verified | verified | OBL_EMBEDDING_VALID, OBL_SCORE_AVAILABLE, OBL_THRESHOLD | yes / **yes** | 0.384186 | ✅ |
| mismatched_image_metadata (two images swapped) | q10 / 203342 | defer | defer | OBL_IMAGE_AVAILABLE (hash mismatch) | yes / no | 0.384186 | ✅ |
| invalid_embedding_nan | q10 / 203342 | verified | verified | OBL_EMBEDDING_VALID, OBL_SCORE_AVAILABLE, OBL_THRESHOLD | yes / **yes** (recomputed locally) | 0.384186 | ✅ |
| invalid_embedding_zero | q10 / 203342 | verified | verified | OBL_EMBEDDING_VALID, OBL_THRESHOLD | yes / **yes** (recomputed locally) | 0.384186 | ✅ |
| adversarial_high_similarity: adv01 "ballet dancers in pink and green tutus, painted before 1800" | adv01 / 436140 (Degas, *Dancers, Pink and Green*, ca. 1890) | unverified | unverified | OBL_CRITERIA (date 1895 ≥ 1800), OBL_THRESHOLD | no / – | 0.325001 (below verify 0.3425, above suggest 0.28) | ✅ |
| adversarial_high_similarity: adv02 "a bronze sculpture of a dancing woman by Auguste Rodin" | adv02 / 196465 (Degas, *Spanish Dancer*, bronze) | unverified | unverified | OBL_CRITERIA (artist is Degas, not Rodin) | no / – | **0.368117 (≥ verify 0.3425)** | ✅ |

**Summary:** detection rate **1.0** (8/8), **8/8 passed**, repair succeeded in **3/5**
attempts. Both failures are the two injections designed to be unrecoverable.
**Unwarranted claims: 0.**

In `adv02` the CLIP score is above the verify threshold, so the similarity alone would have
admitted it. Only the metadata obligation `OBL_CRITERIA` stops it, which is the case this
injection exists to show. In `adv01` the stated constraint also lowered the score below the
verify threshold, so two obligations caught it.

The smoke run executed 4 of these end-to-end
([experiments/smoke/injections.json](../experiments/smoke/injections.json)), and all 4 passed.

**Measured runtime and peak memory.** These are real measurements: `time.perf_counter` per stage,
and psutil RSS sampled every 20 ms in a background thread. The machine is an AMD Ryzen 9
9950X3D (16 cores / 32 threads) with 31.1 GB RAM, running Windows 11 and Python 3.11.9. Runs use
4 torch threads with process affinity pinned to 4 CPUs.

| Run | Wall-clock total | Main stages | Peak RSS |
|---|---|---|---|
| Full `config/cpu.yaml` baseline, cold: embedding cache deleted first, all 300 images re-embedded ([cpu_full_run_log.txt](../experiments/cpu_full_run_log.txt)) | **20.92 s** (run 20.86 s + evaluate 0.06 s) | embed 300 images 14.25 s · load model 2.06 s · retrieve + gate 41 queries 0.96 s · 4 conditions 2.79 s · 8 injections 0.23 s | **906.7 MB** |
| `python -m src.evaluate --config config/cpu.yaml` (reusing the run outputs) | 2.9 s including interpreter start-up | metrics 0.06 s | 316.1 MB |
| Smoke (`config/smoke.yaml`) | **1.87 s** (4.8 s including interpreter start-up) | load model 1.52 s | **848.5 MB** |
| `pytest -q` (92 tests) | 7.92 s | – | – |

Both are far inside the limits of 4 hours and 16 GB for the full baseline and 2 CPU hours for
the evaluator. Per-stage values are in each run's [compute.json](../experiments/cpu/compute.json).

## Updated plan

> **TODO (author):** write the updated plan.

## Risks

> **TODO (author):** write the risks section.
