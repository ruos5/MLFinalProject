"""Second, independent checker: image-to-object and image-to-metadata pairing.

The evidence checker asks "does this file match the hash that the claimed object's own record
expects?". This checker never reads the claimed object's expected hashes. It asks "whose file is
this?": it hashes the bytes that are actually on disk and looks that hash up in a reverse index
(hash -> objectID) built from the whole frozen manifest, then compares the owner with the claimed
objectID. The two checkers therefore disagree exactly when the claimed object's record is itself
wrong or tampered with (an image swapped together with its expected hash), which the evidence
checker cannot see.

  OBL_PAIRING  pass     the image bytes belong to the claimed objectID in the frozen manifest index,
                        and the metadata record is for the same objectID
               fail     the image, or the metadata record, belongs to a different object
               unknown  ownership cannot be established (file missing, bytes match no object in the
                        manifest, metadata unreadable). Unknown counts as fail in the gate.

Deterministic and fail-closed: any exception or timeout inside the check is reported as fail.
"""
from __future__ import annotations

import hashlib
import json
import time

CHECKER_ID = "consistency_checker/v1"
OBLIGATIONS: list[str] = ["OBL_PAIRING"]


def _r(status: str, reason: str) -> dict:
    return {"status": status, "reason": reason}


class ConsistencyChecker:
    def __init__(self, dataset, timeout_s: float = 10.0):
        self.dataset = dataset
        self.timeout_s = float(timeout_s)
        # Reverse indexes over the frozen manifest (not over the per-object records in use).
        self._image_owners: dict[str, list[int]] = {}
        self._metadata_owners: dict[str, list[int]] = {}
        for o in dataset.manifest["objects"]:
            oid = int(o["object_id"])
            self._image_owners.setdefault(o["image_sha256"], []).append(oid)
            self._metadata_owners.setdefault(o["metadata_sha256"], []).append(oid)
        self._memo: dict[int, dict[str, dict]] = {}

    # ------------------------------------------------------------------ public
    def invalidate(self, oid: int) -> None:
        self._memo.pop(int(oid), None)

    def check_object(self, oid: int) -> dict[str, dict]:
        oid = int(oid)
        if oid not in self._memo:
            self._memo[oid] = {"OBL_PAIRING": self._guard(self._pairing, oid)}
        return dict(self._memo[oid])

    def check(self, query: dict, oid: int, score: float | None = None) -> dict[str, dict]:
        """Same call shape as EvidenceChecker.check; pairing does not depend on the query or score."""
        out = self.check_object(oid)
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

    # ------------------------------------------------------------------ obligation
    def _image_owner(self, oid: int, path) -> tuple[str, str]:
        if not path.exists():
            return "unknown", "image file missing, so its owner cannot be established"
        owners = self._image_owners.get(hashlib.sha256(path.read_bytes()).hexdigest())
        if not owners:
            return "unknown", "image bytes match no object in the frozen manifest"
        if oid not in owners:
            return "fail", f"image belongs to object {owners[0]}, not the claimed object {oid}"
        return "pass", f"image bytes belong to object {oid} in the manifest index"

    def _metadata_owner(self, oid: int, path) -> tuple[str, str]:
        if not path.exists():
            return "unknown", "metadata file missing, so its owner cannot be established"
        raw = path.read_bytes()
        try:
            meta = json.loads(raw.decode("utf-8"))
        except Exception as e:
            return "unknown", f"metadata does not parse ({type(e).__name__})"
        stated = meta.get("objectID") if isinstance(meta, dict) else None
        if str(stated) != str(oid):
            return "fail", f"metadata record is for object {stated}, not the claimed object {oid}"
        # An edited copy has a hash the manifest does not know; then only the stated objectID is used.
        owners = self._metadata_owners.get(hashlib.sha256(raw).hexdigest())
        if owners and oid not in owners:
            return "fail", f"metadata bytes belong to object {owners[0]}, not the claimed object {oid}"
        return "pass", f"metadata record is for object {oid}"

    def _pairing(self, oid: int) -> dict:
        rec = self.dataset.record(oid)  # used for the file locations only, never for the expected hashes
        results = [self._image_owner(oid, rec.image_path), self._metadata_owner(oid, rec.metadata_path)]
        for status in ("fail", "unknown"):
            msgs = [m for s, m in results if s == status]
            if msgs:
                return _r(status, "; ".join(msgs))
        return _r("pass", "; ".join(m for _, m in results))
