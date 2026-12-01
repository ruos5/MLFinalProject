"""Image/text encoders and the precomputed image-embedding cache (A1 representation-evidence interface).

Cache layout (one folder per model tag and dataset):
    {cache_dir}/image_embeds.npy   float32 [N, D], L2-normalised rows (zero row = failed object)
    {cache_dir}/image_index.json   row -> objectID
    {cache_dir}/cache_meta.json    sidecar: model name/revision/weight hash, preprocessing, dim,
                                   normalisation, dataset hash, creation time, per-object status,
                                   and the SHA-256 of the .npy / index files
The cache is reused only if the model weight hash and dataset hash match; otherwise it is rebuilt.
"""
from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from src.runtime import rel, resolve, sha256_file, write_json

NORM_TOL_DEFAULT = 1e-3


class ModelNotAvailable(RuntimeError):
    pass


def load_image(path: str | Path):
    """Decode an image fully with Pillow (raises on failure)."""
    from PIL import Image

    with Image.open(path) as im:
        im.load()
        return im.convert("RGB")


def l2_normalize(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    n[n == 0] = 1.0
    return (x / n).astype(np.float32)


def model_weights_present(local_path: str | Path) -> bool:
    p = resolve(local_path)
    return (p / "config.json").exists() and ((p / "pytorch_model.bin").exists() or (p / "model.safetensors").exists())


class ClipEncoder:
    """CLIP ViT-B/32 (Hugging Face transformers), loaded from a local folder only. Not fine-tuned."""

    def __init__(self, local_path: str | Path, model_name: str, revision: str | None = None,
                 batch_size: int = 16, expected_weight_sha256: str | None = None, model_tag: str = "clip-vit-b32"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        path = resolve(local_path)
        if not model_weights_present(path):
            raise ModelNotAvailable(f"CLIP weights not found in {path}. Run: python scripts/download_model.py")
        weight_file = path / "pytorch_model.bin" if (path / "pytorch_model.bin").exists() else path / "model.safetensors"
        self.weight_sha256 = sha256_file(weight_file)
        if expected_weight_sha256 and expected_weight_sha256 != self.weight_sha256:
            raise ModelNotAvailable(f"weight hash mismatch for {weight_file}: {self.weight_sha256} != expected {expected_weight_sha256}")
        record = path / "model_record.json"
        rec = json.loads(record.read_text(encoding="utf-8")) if record.exists() else {}
        self.model_name = model_name
        self.revision = revision or rec.get("revision", "unknown")
        self.model_tag = model_tag
        self.batch_size = int(batch_size)
        self._torch = torch
        self.model = CLIPModel.from_pretrained(str(path), local_files_only=True).eval()
        self.processor = CLIPProcessor.from_pretrained(str(path), local_files_only=True)
        ip = self.processor.image_processor

        def _get(d, k):
            try:
                return int(d[k])
            except Exception:
                v = getattr(d, k, None)
                return int(v) if v is not None else None

        self.preprocessing = {
            "processor": type(ip).__name__,
            "resize_shortest_edge": _get(ip.size, "shortest_edge"),
            "center_crop": [_get(ip.crop_size, "height"), _get(ip.crop_size, "width")] if getattr(ip, "do_center_crop", False) else None,
            "resample": "bicubic" if int(getattr(ip, "resample", 3)) == 3 else str(ip.resample),
            "rescale_factor": float(ip.rescale_factor),
            "image_mean": [float(v) for v in ip.image_mean],
            "image_std": [float(v) for v in ip.image_std],
            "convert_rgb": True,
            "text_max_length": 77,
            "text_truncation": True,
        }
        self.dim = int(self.model.config.projection_dim)

    @property
    def identity(self) -> dict:
        return {"model_name": self.model_name, "model_tag": self.model_tag, "revision": self.revision,
                "weight_sha256": self.weight_sha256, "preprocessing": self.preprocessing, "dim": self.dim}

    @staticmethod
    def _pooled(out):
        if hasattr(out, "pooler_output"):
            return out.pooler_output
        return out

    def encode_images(self, images: list) -> np.ndarray:
        torch = self._torch
        outs = []
        with torch.inference_mode():
            for i in range(0, len(images), self.batch_size):
                batch = self.processor(images=images[i:i + self.batch_size], return_tensors="pt")
                feats = self._pooled(self.model.get_image_features(pixel_values=batch["pixel_values"]))
                outs.append(feats.float().cpu().numpy())
        x = np.concatenate(outs, axis=0) if outs else np.zeros((0, self.dim), np.float32)
        assert x.shape[1] == self.dim, f"unexpected embedding dim {x.shape}"
        return l2_normalize(x)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        torch = self._torch
        with torch.inference_mode():
            batch = self.processor(text=list(texts), return_tensors="pt", padding=True, truncation=True, max_length=77)
            feats = self._pooled(self.model.get_text_features(input_ids=batch["input_ids"],
                                                              attention_mask=batch["attention_mask"]))
        x = feats.float().cpu().numpy()
        assert x.shape[1] == self.dim
        return l2_normalize(x)


class HashEncoder:
    """Deterministic stand-in encoder for model-free tests (NOT used in graded runs).

    Image vectors depend on the decoded pixels, text vectors on the text, so corrupting an
    image or recomputing an embedding behaves like the real encoder.
    """

    def __init__(self, dim: int = 16):
        self.dim = dim
        self.weight_sha256 = "hash-encoder-v1"
        self.model_name = "test/hash-encoder"
        self.model_tag = "hash-encoder"
        self.revision = "v1"
        self.preprocessing = {"processor": "resize 8x8 RGB bytes -> sha256 -> gaussian"}
        self.batch_size = 8

    @property
    def identity(self) -> dict:
        return {"model_name": self.model_name, "model_tag": self.model_tag, "revision": self.revision,
                "weight_sha256": self.weight_sha256, "preprocessing": self.preprocessing, "dim": self.dim}

    def _vec(self, key: bytes) -> np.ndarray:
        seed = int.from_bytes(hashlib.sha256(key).digest()[:8], "little")
        return np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32)

    def encode_images(self, images: list) -> np.ndarray:
        rows = [self._vec(im.convert("RGB").resize((8, 8)).tobytes()) for im in images]
        return l2_normalize(np.stack(rows)) if rows else np.zeros((0, self.dim), np.float32)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return l2_normalize(np.stack([self._vec(t.encode("utf-8")) for t in texts]))


class EmbeddingCache:
    """In-memory view of the cache. `copy()` gives an independent copy for failure injections."""

    def __init__(self, cache_dir: Path, embeds: np.ndarray, ids: list[int], sidecar: dict):
        self.dir = Path(cache_dir)
        self.embeds = embeds
        self.ids = [int(i) for i in ids]
        self.row = {oid: r for r, oid in enumerate(self.ids)}
        self.sidecar = sidecar
        self.dim = int(sidecar["embedding_dim"])

    def copy(self) -> "EmbeddingCache":
        c = EmbeddingCache(self.dir, self.embeds.copy(), list(self.ids), copy.deepcopy(self.sidecar))
        c.row = dict(self.row)
        return c

    def vector(self, oid: int) -> np.ndarray | None:
        r = self.row.get(int(oid))
        return None if r is None else self.embeds[r]

    def object_status(self, oid: int) -> str:
        return self.sidecar.get("per_object_status", {}).get(str(int(oid)), "missing")

    def delete(self, oid: int) -> None:
        """Remove an object's cache entry (in memory only)."""
        self.row.pop(int(oid), None)
        self.sidecar.setdefault("per_object_status", {})[str(int(oid))] = "missing"

    def set_vector(self, oid: int, vec: np.ndarray, status: str = "ok") -> None:
        oid = int(oid)
        if oid in self.row:
            self.embeds[self.row[oid]] = vec
        else:
            self.embeds = np.vstack([self.embeds, vec[None, :].astype(np.float32)])
            self.ids.append(oid)
            self.row[oid] = len(self.ids) - 1
        self.sidecar.setdefault("per_object_status", {})[str(oid)] = status

    def matches(self, identity: dict, dataset_hash: str) -> tuple[bool, list[str]]:
        problems = []
        if self.sidecar.get("weight_sha256") != identity["weight_sha256"]:
            problems.append("model weight hash differs from cache sidecar")
        if self.sidecar.get("dataset_hash") != dataset_hash:
            problems.append("dataset hash differs from cache sidecar")
        if int(self.sidecar.get("embedding_dim", -1)) != int(identity["dim"]):
            problems.append("embedding dim differs from model")
        return (not problems), problems

    def file_hashes(self) -> dict:
        return {"image_embeds.npy": sha256_file(self.dir / "image_embeds.npy"),
                "image_index.json": sha256_file(self.dir / "image_index.json"),
                "cache_meta.json": sha256_file(self.dir / "cache_meta.json")}


def _try_load(cache_dir: Path) -> EmbeddingCache | None:
    npy, idx, meta = cache_dir / "image_embeds.npy", cache_dir / "image_index.json", cache_dir / "cache_meta.json"
    if not (npy.exists() and idx.exists() and meta.exists()):
        return None
    sidecar = json.loads(meta.read_text(encoding="utf-8"))
    if sidecar.get("embeds_sha256") != sha256_file(npy) or sidecar.get("index_sha256") != sha256_file(idx):
        return None
    ids = json.loads(idx.read_text(encoding="utf-8"))
    return EmbeddingCache(cache_dir, np.load(npy), ids, sidecar)


def load_cache(cache_dir: str | Path) -> EmbeddingCache | None:
    return _try_load(resolve(cache_dir))


def build_or_load_cache(cache_dir: str | Path, dataset, encoder) -> tuple[EmbeddingCache, dict]:
    """Reuse the cache only if model hash and dataset hash match; otherwise rebuild."""
    cache_dir = resolve(cache_dir)
    existing = _try_load(cache_dir)
    if existing is not None:
        ok, problems = existing.matches(encoder.identity, dataset.dataset_hash)
        if ok and sorted(existing.ids) == sorted(dataset.object_ids):
            return existing, {"reused": True, "reason": "model and dataset hashes match", "cache_dir": rel(cache_dir)}
        reason = "; ".join(problems) or "object set differs"
    else:
        reason = "no valid cache on disk"

    ids = dataset.object_ids
    status: dict[str, str] = {}
    embeds = np.zeros((len(ids), encoder.dim), dtype=np.float32)
    pos = {oid: r for r, oid in enumerate(ids)}
    chunk = max(1, int(getattr(encoder, "batch_size", 16)))
    for start in range(0, len(ids), chunk):  # stream images in chunks to bound memory
        images, ok_ids = [], []
        for oid in ids[start:start + chunk]:
            try:
                images.append(load_image(dataset.record(oid).image_path))
                ok_ids.append(oid)
                status[str(oid)] = "ok"
            except Exception as e:
                status[str(oid)] = f"failed: {type(e).__name__}"
        if images:
            for v, oid in zip(encoder.encode_images(images), ok_ids):
                embeds[pos[oid]] = v
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_dir / "image_embeds.npy", embeds)
    (cache_dir / "image_index.json").write_bytes((json.dumps(ids) + "\n").encode("utf-8"))
    ident = encoder.identity
    sidecar = {
        "model_name": ident["model_name"], "model_tag": ident["model_tag"], "revision": ident["revision"],
        "weight_sha256": ident["weight_sha256"], "preprocessing": ident["preprocessing"],
        "embedding_dim": int(encoder.dim), "normalization": "l2", "dtype": "float32",
        "dataset_hash": dataset.dataset_hash, "dataset_manifest": rel(dataset.manifest_path),
        "object_count": len(ids), "n_failed": sum(1 for s in status.values() if s != "ok"),
        "per_object_status": status,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "embeds_sha256": sha256_file(cache_dir / "image_embeds.npy"),
        "index_sha256": sha256_file(cache_dir / "image_index.json"),
        "batch_size": int(getattr(encoder, "batch_size", 0)),
    }
    write_json(cache_dir / "cache_meta.json", sidecar)
    return EmbeddingCache(cache_dir, embeds, ids, sidecar), {"reused": False, "reason": reason, "cache_dir": rel(cache_dir)}
