"""Download CLIP ViT-B/32 weights once to a local folder (ONLINE setup step).

One of only two scripts allowed to use the network (the other is scripts/fetch_data.py).
All runs, tests and evaluations load the model from the local folder with
HF_HUB_OFFLINE=1 / TRANSFORMERS_OFFLINE=1.

Writes:
  models/clip-vit-b32/                (gitignored) the model files at a pinned revision
  models/clip-vit-b32/model_record.json   model name, revision, per-file SHA-256, weight hash
  artifacts/model_record.json         committed copy of the record (for receipts / reviewers)

Usage:
    python scripts/download_model.py [--revision <commit sha>] [--out models/clip-vit-b32]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

MODEL_NAME = "openai/clip-vit-base-patch32"
PINNED_REVISION = "3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268"
WEIGHT_FILE = "pytorch_model.bin"
FILES = [
    "config.json",
    "preprocessor_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    WEIGHT_FILE,
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--revision", default=PINNED_REVISION)
    ap.add_argument("--out", default="models/clip-vit-b32")
    args = ap.parse_args(argv)

    from huggingface_hub import hf_hub_download

    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    for fn in FILES:
        if (out / fn).exists():
            print(f"[model] {fn}: already present")
            continue
        print(f"[model] downloading {fn} @ {args.revision[:10]} ...")
        p = hf_hub_download(MODEL_NAME, fn, revision=args.revision)
        shutil.copyfile(p, out / fn)

    files = {fn: sha256_file(out / fn) for fn in FILES}
    record = {
        "model_name": MODEL_NAME,
        "model_tag": "clip-vit-b32",
        "revision": args.revision,
        "library": "transformers (CLIPModel / CLIPProcessor)",
        "weight_file": WEIGHT_FILE,
        "weight_sha256": files[WEIGHT_FILE],
        "files_sha256": files,
        "local_path": Path(args.out).as_posix(),
    }
    text = json.dumps(record, indent=2, sort_keys=True) + "\n"
    (out / "model_record.json").write_bytes(text.encode("utf-8"))
    (ROOT / "artifacts").mkdir(exist_ok=True)
    (ROOT / "artifacts" / "model_record.json").write_bytes(text.encode("utf-8"))

    # Verify the model loads from the local folder with networking disabled.
    import os

    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from transformers import CLIPModel, CLIPProcessor

    m = CLIPModel.from_pretrained(str(out), local_files_only=True)
    CLIPProcessor.from_pretrained(str(out), local_files_only=True)
    n = sum(p.numel() for p in m.parameters())
    print(f"[model] OK: {MODEL_NAME}@{args.revision[:10]} loaded offline ({n/1e6:.1f}M params); "
          f"weight sha256 {files[WEIGHT_FILE][:16]}...")
    return 0


if __name__ == "__main__":
    sys.exit(main())
