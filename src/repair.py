"""Bounded LOCAL repair, attempted before deferring on missing/corrupt core evidence.

Allowed actions (never the network):
  1. re-read the image from local storage (up to `max_attempts` times) and re-verify its
     manifest hash and decoding;
  2. if the image is good but the cached embedding is missing/invalid, recompute that single
     embedding with the local model and write it into the *working copy* of the cache.
A pairing failure (the image belongs to a different object) has no local repair: there is no
trusted local copy to restore from, so the result is deferred.
The caller re-runs the checkers afterwards; repair 'succeeded' means the core obligations pass.
"""
from __future__ import annotations

import hashlib
import io

import numpy as np


def _reread_image(record, max_attempts: int) -> tuple[bool, str, bytes | None]:
    from PIL import Image

    last = "not attempted"
    for _ in range(max(1, int(max_attempts))):
        try:
            if not record.image_path.exists():
                last = "image file missing on local storage"
                continue
            raw = record.image_path.read_bytes()
            if hashlib.sha256(raw).hexdigest() != record.image_sha256:
                last = "local image bytes do not match manifest hash"
                continue
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
            return True, "image re-read from local storage and verified", raw
        except Exception as e:
            last = f"re-read failed: {type(e).__name__}"
    return False, last, None


def attempt_repair(oid: int, dataset, cache, encoder, checks: dict[str, dict], max_attempts: int = 2,
                   norm_tol: float = 1e-3) -> dict:
    """Try to restore core evidence for one object. Mutates only the working-copy `cache`."""
    from src.embed import load_image

    record = dataset.record(oid)
    out = {"attempted": True, "succeeded": False, "actions": [], "reason": ""}
    img_status = (checks.get("OBL_IMAGE_AVAILABLE") or {}).get("status")
    emb_status = (checks.get("OBL_EMBEDDING_VALID") or {}).get("status")
    score_status = (checks.get("OBL_SCORE_AVAILABLE") or {}).get("status")
    pairing = checks.get("OBL_PAIRING") or {"status": "pass"}

    if img_status != "pass":
        ok, msg, _ = _reread_image(record, max_attempts)
        out["actions"].append(f"reread_image: {'ok' if ok else 'failed'} ({msg})")
        if not ok:
            out["reason"] = f"image cannot be restored locally: {msg}; no network fallback"
            return out

    if img_status == "pass" and pairing.get("status") != "pass":
        out["actions"].append(f"verify_pairing: failed ({pairing.get('reason', '')})")
        out["reason"] = "image is not paired with the claimed object; no trusted local copy to restore from"
        return out

    if emb_status != "pass" or score_status != "pass":
        if encoder is None:
            out["actions"].append("recompute_embedding: skipped (no local encoder loaded)")
            out["reason"] = "embedding invalid and no local encoder available"
            return out
        try:
            vec = encoder.encode_images([load_image(record.image_path)])[0].astype(np.float32)
        except Exception as e:
            out["actions"].append(f"recompute_embedding: failed ({type(e).__name__})")
            out["reason"] = "embedding recompute failed"
            return out
        n = float(np.linalg.norm(vec))
        if not np.all(np.isfinite(vec)) or abs(n - 1.0) > norm_tol:
            out["actions"].append(f"recompute_embedding: invalid result (norm {n:.4f})")
            out["reason"] = "recomputed embedding invalid"
            return out
        cache.set_vector(oid, vec, status="ok")
        out["actions"].append("recompute_embedding: ok (single object, local model, working copy of cache)")
    out["reason"] = "local repair actions completed; core obligations re-checked by caller"
    return out
