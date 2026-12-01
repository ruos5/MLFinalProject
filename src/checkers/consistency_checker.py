"""Second, independent checker (STUB - not required for the progress gate).

TODO(final deliverable): implement an image-to-metadata consistency checker that is independent of
evidence_checker.py:
  * OBL_PAIRING: the image hash belongs to the claimed objectID (look the hash up in a
    hash -> objectID index built from data/manifest/dataset.json, and fail if it maps to a
    different object, which catches swapped/mismatched images even if the manifest entry for
    the claimed object were also tampered with).
  * OBL_PAIRING_VISUAL: optional cross-check that the image embedding is closer to its own
    metadata text embedding than to other objects' metadata (CLIP image<->metadata agreement).
It must be deterministic, fail closed (exception/timeout -> fail) and return the same
{"status": pass|fail|unknown, "reason": ...} structure as EvidenceChecker.
"""
from __future__ import annotations

CHECKER_ID = "consistency_checker/v0-stub"
OBLIGATIONS: list[str] = []  # TODO: ["OBL_PAIRING", "OBL_PAIRING_VISUAL"]


class ConsistencyChecker:
    def __init__(self, *args, **kwargs):
        pass

    def check(self, query: dict, oid: int) -> dict[str, dict]:
        raise NotImplementedError("consistency_checker is a stub for the final deliverable (see module TODO)")
