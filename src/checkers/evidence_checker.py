"""Deterministic evidence checker.

For each (query, object) pair it returns, per obligation, {"status": pass|fail|unknown, "reason": ...}:

  OBL_META_FIELDS      required metadata fields present and non-empty; metadata file hash matches dataset.json
  OBL_IMAGE_AVAILABLE  image file exists, matches its manifest hash, and decodes
  OBL_EMBEDDING_VALID  cached embedding exists, has the right dim, is finite with norm ~1, and the
                       cache sidecar's model/dataset hashes match the current config
  OBL_SCORE_AVAILABLE  a finite similarity score was computed
  OBL_THRESHOLD        score >= verify threshold
  OBL_REWORDING        every fixed rewording of the query scores >= verify threshold - tolerance
                       (src/rewording.py; passes when the check is not enabled for the run)
  OBL_CRITERIA         every required_criteria field of the query is satisfied by the metadata record
                       (missing field -> unknown, which counts as a fail for verification)

Any exception or timeout inside an obligation is reported as a fail (fail-closed).
"""
from __future__ import annotations

import hashlib
import io
import math
import time

import numpy as np

OBLIGATIONS = ["OBL_META_FIELDS", "OBL_IMAGE_AVAILABLE", "OBL_EMBEDDING_VALID",
               "OBL_SCORE_AVAILABLE", "OBL_THRESHOLD", "OBL_REWORDING", "OBL_CRITERIA"]
OBJECT_LEVEL = ["OBL_META_FIELDS", "OBL_IMAGE_AVAILABLE", "OBL_EMBEDDING_VALID"]
CHECKER_ID = "evidence_checker/v1"


def _r(status: str, reason: str) -> dict:
    return {"status": status, "reason": reason}


def _present(v) -> bool:
    return v is not None and str(v).strip() != ""


def _as_int(v):
    try:
        if isinstance(v, bool):
            return None
        return int(v)
    except (TypeError, ValueError):
        return None


class EvidenceChecker:
    def __init__(self, dataset, cache, model_identity: dict, required_fields: list[str], verify_threshold: float,
                 norm_tol: float = 1e-3, timeout_s: float = 10.0, rewording_tolerance: float | None = None):
        self.dataset = dataset
        self.cache = cache
        self.identity = model_identity
        self.required_fields = list(required_fields)
        self.verify_threshold = float(verify_threshold)
        self.norm_tol = float(norm_tol)
        self.timeout_s = float(timeout_s)
        self.rewording_tolerance = None if rewording_tolerance is None else float(rewording_tolerance)
        self._memo: dict[int, dict[str, dict]] = {}

    # ------------------------------------------------------------------ public
    def invalidate(self, oid: int) -> None:
        self._memo.pop(int(oid), None)
        self.dataset._meta_cache.pop(int(oid), None)

    def check_object(self, oid: int) -> dict[str, dict]:
        oid = int(oid)
        if oid not in self._memo:
            self._memo[oid] = {
                "OBL_META_FIELDS": self._guard(self._meta_fields, oid),
                "OBL_IMAGE_AVAILABLE": self._guard(self._image_available, oid),
                "OBL_EMBEDDING_VALID": self._guard(self._embedding_valid, oid),
            }
        return dict(self._memo[oid])

    def check(self, query: dict, oid: int, score: float | None, reworded: list | None = None) -> dict[str, dict]:
        out = self.check_object(oid)
        out["OBL_SCORE_AVAILABLE"] = self._guard(self._score_available, score)
        out["OBL_THRESHOLD"] = self._guard(self._threshold, score)
        out["OBL_REWORDING"] = self._guard(self._rewording, reworded)
        out["OBL_CRITERIA"] = self._guard(self._criteria, query, oid)
        return {k: out[k] for k in OBLIGATIONS}

    # ------------------------------------------------------------------ guard
    def _guard(self, fn, *args) -> dict:
        t0 = time.perf_counter()
        try:
            res = fn(*args)
        except Exception as e:  # fail closed
            return _r("fail", f"checker exception: {type(e).__name__}: {e}")
        if time.perf_counter() - t0 > self.timeout_s:
            return _r("fail", f"checker timeout (> {self.timeout_s}s)")
        if res.get("status") not in ("pass", "fail", "unknown"):
            return _r("fail", f"invalid checker status {res.get('status')!r}")
        return res

    # ------------------------------------------------------------------ obligations
    def _meta_fields(self, oid: int) -> dict:
        rec = self.dataset.record(oid)
        if not rec.metadata_path.exists():
            return _r("fail", "metadata file missing")
        raw = rec.metadata_path.read_bytes()
        try:
            import json

            meta = json.loads(raw.decode("utf-8"))
        except Exception as e:
            return _r("fail", f"metadata does not parse: {type(e).__name__}")
        missing = []
        for f in self.required_fields:
            if "|" in f:
                if not any(_present(meta.get(alt)) for alt in f.split("|")):
                    missing.append(f)
            elif not _present(meta.get(f)):
                missing.append(f)
        if str(meta.get("objectID")) != str(oid):
            return _r("fail", f"metadata objectID {meta.get('objectID')} != {oid}")
        digest = hashlib.sha256(raw).hexdigest()
        problems = []
        if missing:
            problems.append("missing/empty fields: " + ",".join(missing))
        if digest != rec.metadata_sha256:
            problems.append(f"metadata hash mismatch (manifest {rec.metadata_sha256[:12]}, file {digest[:12]})")
        return _r("fail", "; ".join(problems)) if problems else _r("pass", "all required fields present; hash matches manifest")

    def _image_available(self, oid: int) -> dict:
        from PIL import Image

        rec = self.dataset.record(oid)
        if not rec.image_path.exists():
            return _r("fail", "image file missing")
        raw = rec.image_path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if digest != rec.image_sha256:
            return _r("fail", f"image hash mismatch (manifest {rec.image_sha256[:12]}, file {digest[:12]})")
        try:
            with Image.open(io.BytesIO(raw)) as im:
                im.load()
        except Exception as e:
            return _r("fail", f"image does not decode: {type(e).__name__}")
        return _r("pass", "image exists, hash matches manifest, decodes")

    def _embedding_valid(self, oid: int) -> dict:
        ok, problems = self.cache.matches(self.identity, self.dataset.dataset_hash)
        if not ok:
            return _r("fail", "cache sidecar mismatch: " + "; ".join(problems))
        v = self.cache.vector(oid)
        if v is None:
            return _r("fail", "no cached embedding for object")
        status = self.cache.object_status(oid)
        if status != "ok":
            return _r("fail", f"cache status for object is '{status}'")
        if v.shape != (int(self.identity["dim"]),):
            return _r("fail", f"embedding dim {v.shape} != {self.identity['dim']}")
        if not np.all(np.isfinite(v)):
            return _r("fail", "embedding contains non-finite values")
        n = float(np.linalg.norm(v))
        if abs(n - 1.0) > self.norm_tol:
            return _r("fail", f"embedding norm {n:.4f} not within {self.norm_tol} of 1")
        return _r("pass", f"dim {v.shape[0]}, finite, norm {n:.4f}; sidecar hashes match")

    @staticmethod
    def _score_available(score) -> dict:
        if score is None:
            return _r("fail", "no score computed")
        if not math.isfinite(float(score)):
            return _r("fail", f"score not finite ({score})")
        return _r("pass", f"score {float(score):.6f}")

    def _threshold(self, score) -> dict:
        if score is None or not math.isfinite(float(score)):
            return _r("unknown", "no finite score to compare")
        if float(score) >= self.verify_threshold:
            return _r("pass", f"score {float(score):.6f} >= verify threshold {self.verify_threshold:.4f}")
        return _r("fail", f"score {float(score):.6f} < verify threshold {self.verify_threshold:.4f}")

    def _rewording(self, reworded) -> dict:
        from src.rewording import status
        return _r(*status(reworded, self.verify_threshold, self.rewording_tolerance))

    def _criteria(self, query: dict, oid: int) -> dict:
        crit = query.get("required_criteria") or {}
        if not crit:
            return _r("pass", "query has no required criteria")
        meta = self.dataset.load_metadata(oid)
        if meta is None:
            return _r("unknown", "metadata record unavailable")
        results = [check_criterion(k, v, meta) for k, v in sorted(crit.items())]
        if any(s == "fail" for s, _ in results):
            return _r("fail", "; ".join(m for s, m in results if s == "fail"))
        if any(s == "unknown" for s, _ in results):
            return _r("unknown", "; ".join(m for s, m in results if s == "unknown"))
        return _r("pass", "; ".join(m for _, m in results))


def check_criterion(key: str, want, meta: dict) -> tuple[str, str]:
    """Evaluate one required criterion against a metadata record -> (status, message)."""
    def substr(field_names, label):
        vals = [str(meta.get(f) or "").strip() for f in field_names]
        vals = [v for v in vals if v]
        if not vals:
            return "unknown", f"{label}: field missing"
        hit = any(str(want).lower() in v.lower() for v in vals)
        return ("pass" if hit else "fail"), f"{label}: want '{want}' in {vals}"

    if key == "classification":
        return substr(["classification", "objectName"], "classification")
    if key == "artist_contains":
        return substr(["artistDisplayName"], "artist")
    if key == "culture_contains":
        return substr(["culture"], "culture")
    if key == "medium_contains":
        return substr(["medium"], "medium")
    if key == "department":
        return substr(["department"], "department")
    if key == "object_type_any":      # derived from the query text by src/object_type.py
        from src.object_type import record_matches
        return record_matches(meta, list(want) if isinstance(want, (list, tuple)) else [str(want)])
    if key in ("date_before", "date_after"):
        if not _present(meta.get("objectDate")):
            return "unknown", f"{key}: objectDate missing"
        field = "objectEndDate" if key == "date_before" else "objectBeginDate"
        year = _as_int(meta.get(field))
        if year is None:
            return "unknown", f"{key}: {field} missing"
        ok = year < int(want) if key == "date_before" else year >= int(want)
        return ("pass" if ok else "fail"), f"{key} {want}: {field}={year}"
    return "unknown", f"unsupported criterion '{key}'"
