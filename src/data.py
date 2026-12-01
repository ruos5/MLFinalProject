"""Frozen dataset access (manifest + local files). No network.

A `Dataset` is a read-only view of the manifest written by scripts/fetch_data.py. Failure
injections create *derived views* (`Dataset.derive`) whose file paths point at temporary
copies; the expected hashes always come from the frozen manifest, so tampering is detectable.
"""
from __future__ import annotations

import copy
import hashlib
import json
from dataclasses import dataclass, replace
from pathlib import Path

from src.runtime import resolve

BM25_FIELDS = ["title", "artistDisplayName", "objectDate", "culture", "medium", "classification",
               "objectName", "department", "tags"]


@dataclass(frozen=True)
class ObjectRecord:
    object_id: int
    category: str
    image_path: Path
    metadata_path: Path
    image_sha256: str      # expected (frozen manifest)
    metadata_sha256: str   # expected (frozen manifest)


def compute_dataset_hash(objects: list[dict]) -> str:
    lines = sorted(f"{o['object_id']}:{o['image_sha256']}:{o['metadata_sha256']}" for o in objects)
    return hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()


class Dataset:
    def __init__(self, manifest_path: str | Path, _records=None, _manifest=None, label: str = "frozen"):
        self.manifest_path = resolve(manifest_path)
        if _manifest is None:
            _manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            recomputed = compute_dataset_hash(_manifest["objects"])
            if recomputed != _manifest["dataset_hash"]:
                raise ValueError(f"manifest {manifest_path} dataset_hash mismatch: "
                                 f"{_manifest['dataset_hash']} != recomputed {recomputed}")
        self.manifest = _manifest
        self.dataset_hash: str = _manifest["dataset_hash"]
        self.label = label
        if _records is None:
            _records = {}
            for o in _manifest["objects"]:
                oid = int(o["object_id"])
                _records[oid] = ObjectRecord(oid, o["category"], resolve(o["image_path"]), resolve(o["metadata_path"]),
                                             o["image_sha256"], o["metadata_sha256"])
        self.records: dict[int, ObjectRecord] = dict(sorted(_records.items()))
        self._meta_cache: dict[int, dict | None] = {}

    # ------------------------------------------------------------------ access
    @property
    def object_ids(self) -> list[int]:
        return list(self.records.keys())

    def __len__(self) -> int:
        return len(self.records)

    def record(self, oid: int) -> ObjectRecord:
        return self.records[int(oid)]

    def load_metadata(self, oid: int) -> dict | None:
        """Parsed metadata from the (possibly derived) local file; None if unreadable."""
        oid = int(oid)
        if oid not in self._meta_cache:
            try:
                self._meta_cache[oid] = json.loads(self.records[oid].metadata_path.read_text(encoding="utf-8"))
            except Exception:
                self._meta_cache[oid] = None
        return self._meta_cache[oid]

    def all_metadata_files_present(self) -> bool:
        return all(r.metadata_path.exists() for r in self.records.values())

    def all_images_present(self) -> bool:
        return all(r.image_path.exists() for r in self.records.values())

    # ------------------------------------------------------------------ derived views
    def derive(self, label: str, image_paths: dict[int, Path] | None = None,
               metadata_paths: dict[int, Path] | None = None) -> "Dataset":
        """A view with some files redirected (e.g. to tampered temp copies). Expected hashes unchanged."""
        recs = dict(self.records)
        for oid, p in (image_paths or {}).items():
            recs[int(oid)] = replace(recs[int(oid)], image_path=Path(p))
        for oid, p in (metadata_paths or {}).items():
            recs[int(oid)] = replace(recs[int(oid)], metadata_path=Path(p))
        return Dataset(self.manifest_path, _records=recs, _manifest=self.manifest, label=label)


def metadata_text(meta: dict | None, fields=BM25_FIELDS) -> str:
    """Concatenated metadata text for the BM25 baseline."""
    if not meta:
        return ""
    parts = []
    for f in fields:
        v = meta.get(f)
        if f == "tags":
            for t in v or []:
                if isinstance(t, dict) and t.get("term"):
                    parts.append(str(t["term"]))
        elif v not in (None, ""):
            parts.append(str(v))
    return " ".join(parts)


def blank_fields(meta: dict, fields: list[str]) -> dict:
    m = copy.deepcopy(meta)
    for f in fields:
        if f in m:
            m[f] = ""
    return m
