# Reproducibility appendix

Everything graded runs on CPU, offline after a one-time setup, with fixed seeds. This appendix
lists what is pinned, what is committed, the commands to reproduce the results, and what may
legitimately differ between two runs.

## 1. Environment

| Item | Value |
|---|---|
| Python | 3.11.9 (3.10 or 3.11 supported) |
| Lockfile | [requirements.lock](../requirements.lock): 53 packages, fully pinned (`pip freeze`), torch from the PyTorch CPU index |
| Key packages | torch 2.15.0+cpu, transformers 5.24.1, numpy 2.4.6, pillow 13.0.0, rank-bm25 0.2.2, jsonschema 4.26.0, psutil 7.2.2, pytest 9.2.0 |
| Hardware used for the measurements | AMD Ryzen 9 9950X3D (16 cores, 32 threads), 31.1 GB RAM, Windows 11 |
| Resources used by a run | 4 torch threads, process pinned to 4 CPUs, no GPU, no API calls |

```bash
git clone https://github.com/ruos5/MLFinalProject && cd MLFinalProject
python3.11 -m venv .venv            # Windows: .venv\Scripts\activate   Linux/macOS: source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.lock
```

## 2. One-time setup (the only online step)

```bash
python scripts/download_model.py    # CLIP weights -> models/clip-vit-b32/ (gitignored, about 600 MB)
python scripts/fetch_data.py        # only needed to re-run config/cpu.yaml from scratch -> data/raw/ (gitignored)
```

| Pinned input | Identity |
|---|---|
| Model | `openai/clip-vit-base-patch32`, revision `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268`, not fine-tuned |
| Model weights SHA-256 | `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f` (also in [artifacts/model_record.json](../artifacts/model_record.json)) |
| Full dataset | 300 objects, dataset hash `5702978858f86cf269aa16936dba3cb52396d79baf140c93a45eb031910b85cb` |
| Smoke fixture | 24 objects, dataset hash `523071d0796d84a42652ddea084b15bc0f744bfbb68fed78a68a0404e9720907` |
| Image embeddings (300 objects) | `image_embeds.npy` SHA-256 `b2ba2b0f38c3407dbadad6a9628f8c9cc53ff9f6ce9ae72c5f8da1c8d86e0188` |

- `download_model.py` downloads the pinned revision, records every file's SHA-256, and confirms the
  model loads offline.
- `fetch_data.py` reads the frozen list [data/manifest/object_ids.txt](../data/manifest/object_ids.txt),
  so it never searches again. It verifies each image decodes and the required fields are present.
- [data/manifest/dataset.json](../data/manifest/dataset.json) holds a SHA-256 for every image and
  metadata file. A file that differs from the manifest fails its obligation at run time, so drift
  in the source data is detected, not silently used.

## 3. What is committed and what is not

| Committed | Not committed (recreated by setup) |
|---|---|
| Code, configs, tests, lockfile | `models/` (CLIP weights) |
| `data/manifest/` (object list, hashes, rejections) | `data/raw/` (300 full-size images and metadata) |
| `data/smoke_fixture/` (24 resized images and metadata, under 0.5 MB) | `.venv/` |
| `data/queries/` (queries and labels) | `labeling/` (local labeling page) |
| `artifacts/embeddings/` (cached image embeddings and sidecars) | |
| `artifacts/calibration/thresholds.json` | |
| `experiments/` (receipts, compute records, traces, metrics, logs) | |

With only the committed files and the model weights, `pytest`, the smoke run, `src.evaluate` and the
validator all work. `src.evaluate` reuses the committed `experiments/cpu/` outputs when their
config hash and trace hashes match. Re-running the full `config/cpu.yaml` pipeline (`--rerun`)
additionally needs `data/raw/`.

## 4. Reproduction gate

Run from the repo root, with the virtual environment active:

```bash
pytest -q
python -m src.run --config config/smoke.yaml --device cpu
python -m src.evaluate --config config/cpu.yaml --device cpu
python -m utilities.verification.validate --strict experiments/receipt.json
```

- The verbatim console output of these commands is in [experiments/run_log.txt](../experiments/run_log.txt).
- The cold full baseline (embedding cache deleted first) is in
  [experiments/cpu_full_run_log.txt](../experiments/cpu_full_run_log.txt).
- `bash scripts/regenerate_evidence.sh` reruns both and rewrites the two logs.
- `--device` accepts only `cpu`. Any other value prints a warning and falls back to `cpu`.

Results to expect are in [experiments/cpu/summary.md](../experiments/cpu/summary.md) (metrics,
policy behaviour, failure injections, threshold sensitivity) and
[experiments/receipt.json](../experiments/receipt.json).

## 5. Offline enforcement

Every entry point (`src.run`, `src.evaluate`, the tests) sets `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1` and replaces `socket.socket.connect`, `connect_ex` and
`socket.create_connection` with a stub that raises `NetworkBlockedError`. A hidden network call
fails loudly instead of succeeding quietly. `compute.json` records `gpu_used: false`,
`api_calls: 0` and `network_used_in_run: false`, and the strict validator rejects a receipt where
any of these differs.

## 6. Determinism

| Source of variation | How it is fixed |
|---|---|
| Random seeds | `seed: 42` for Python, NumPy and torch |
| Torch | `torch.use_deterministic_algorithms(True, warn_only=True)`, 4 threads |
| Iteration order | Queries and objects are processed in sorted order |
| Ranking ties | Scores are rounded to 6 decimals and ties break by objectID |
| Data splits | The val/test split of the queries is fixed by seed in `queries.jsonl` |
| Thresholds | Chosen by a fixed grid rule on val only, then held fixed for test |
| Score centering | The center vector is the mean of the 300 cached image embeddings. It is stored with the thresholds in `artifacts/calibration/thresholds.json` (SHA-256 recorded in the receipt) |
| Object-type condition | Derived at the start of each run from the query text and the loaded collection's metadata by `src/object_type.py`. No random numbers, no model and no network. The vocabulary and every query's terms are recorded in the receipt under `object_type_conditions` |
| Rewording check (switched off in the committed configs) | When enabled: the eight templates are fixed in `src/rewording.py`. Each query's rewordings are embedded as one batch, once per query text, so the scores do not depend on which other queries are in the run. The tolerance is calibrated on val and stored with the thresholds in `artifacts/calibration/thresholds.json`. The reworded scores are recorded in every trace line |
| Failure injections and conditions | Targets and affected objects are chosen by seeded, sorted rules |

Two runs of the same config produce byte-identical traces, BM25 runs, injection records,
condition traces and thresholds. The receipts are identical except for these fields: `timestamp`,
`runtime_seconds`, `peak_memory_mb` (and the per-process copies), the embedding sidecar's creation
time, and the hashes of the files that contain those values. `pytest` checks this property on the
smoke fixture (`tests/test_pipeline_determinism_replay.py`).

## 7. Trace and replay

```bash
python -m src.run --config config/smoke.yaml --device cpu --replay
python -m src.run --config config/cpu.yaml --device cpu --replay
```

`trace.jsonl` has one line per (query, result) with the rank, score, typed claims, every
obligation's status and reason, the repair record and the decision. Replay recomputes every gate
decision from the trace alone, without the model or the data files, and asserts that it matches the
recorded decision. It also checks the trace files against the hashes in the receipt.

## 8. Receipt and validation

`receipt.json` records the run ID, commit and dirty flag, resolved config and its hash, package
versions, dataset and model identity, thresholds, label source per split, decision counts,
per-obligation counts for both checkers, the failure-injection table, the unwarranted-claim count
and list, repair attempts, metrics, runtime per stage, peak memory and a SHA-256 for each key
artifact. `validate --strict` checks the receipt against
[receipt_schema.json](../utilities/verification/receipt_schema.json) and additionally checks that
every required field is non-null, every artifact hash matches the file on disk, no GPU or API was
used, at least one failure injection ran, and runtime and memory are greater than zero.

## 9. Measured compute

Measured with `time.perf_counter` per stage and psutil RSS sampled every 20 ms in a background
thread. Sources: `experiments/*/compute.json` and the two logs.

| Run | Wall-clock | Peak RSS |
|---|---|---|
| Full `config/cpu.yaml` baseline, cold (300 images embedded, 41 queries, 4 conditions, 9 injections, evaluation) | 20.5 s, of which 14.4 s is image embedding | 924 MB |
| `src.evaluate` on existing run outputs | 0.13 s (2.4 s with interpreter start-up) | 320 MB |
| Smoke run | 1.8 s (4.2 s with interpreter start-up) | 849 MB |
| `pytest -q` (137 tests) | 7.5 s | not measured |

The limits are 4 hours on 4 CPU cores with 16 GB RAM for the baseline and 2 CPU hours for the
evaluator.

## 10. Known limits of reproducibility

- **Source data.** The full-size images are fetched from the Met, not stored in the repository.
  If the Met edits or removes an object, `fetch_data.py` reports it and the manifest hash check
  fails for that object. The committed embeddings, traces and receipts remain valid evidence of the
  original run.
- **Met API.** The Met retired `/public/collection/v1/search` on 2026-10-01. Candidate selection
  used its replacement `/v1.1/search`. The frozen object list means no search is needed again.
- **Platform.** The measurements were taken on Windows 11. The clean-install check
  ([experiments/fresh_clone_log.txt](../experiments/fresh_clone_log.txt)) used a fresh clone and a
  new virtual environment built only from the lockfile, on the same machine. It was run at the
  December 1 commit `9e21f0d`, before the second checker was added. Floating-point results
  on another CPU or operating system could differ in the last decimals. Rounding scores to
  6 decimals makes rankings robust to that, but it is not guaranteed.
- **Labels.** `labels_status` and `labels_detail` in the receipt state whether each split was
  evaluated on manual or draft labels. Draft labels are generated from the two systems' own top-10
  lists and favour both systems.
