"""Typed claims (A3 interface). This project makes NO causal claims.

Every returned (query, object) result carries four typed claims. Each claim lists the
obligations that must pass for it to be supported, the evidence it rests on (with
provenance and hashes), and the checker results for those obligations.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

CAUSAL_NOT_APPLICABLE = "not_applicable"
CAUSAL_REASON = ("Retrieval ranks artworks by similarity to a text query; no intervention or causal "
                 "relationship is estimated or claimed.")

# claim_type -> (risk tier, obligations that must pass for the claim to be 'supported')
CLAIM_TYPES: dict[str, tuple[str, list[str]]] = {
    "metadata": ("low", ["OBL_META_FIELDS"]),
    "visual_match": ("high", ["OBL_IMAGE_AVAILABLE", "OBL_EMBEDDING_VALID", "OBL_SCORE_AVAILABLE", "OBL_THRESHOLD",
                              "OBL_REWORDING", "OBL_PAIRING"]),
    "search_result": ("medium", ["OBL_META_FIELDS", "OBL_IMAGE_AVAILABLE", "OBL_EMBEDDING_VALID",
                                 "OBL_SCORE_AVAILABLE", "OBL_THRESHOLD", "OBL_REWORDING", "OBL_CRITERIA",
                                 "OBL_PAIRING"]),
    "evidence_completeness": ("low", ["OBL_META_FIELDS", "OBL_IMAGE_AVAILABLE", "OBL_EMBEDDING_VALID", "OBL_PAIRING"]),
}
RISK_TIERS = ("low", "medium", "high")
STATUSES = ("supported", "unsupported", "unknown")


@dataclass
class Evidence:
    source_type: str          # museum_record | image_file | embedding_cache | model_score | query
    source: str               # file path or model tag
    field: str
    value: object
    hash: str | None = None


@dataclass
class Claim:
    claim_id: str
    query_id: str
    object_id: int
    claim_type: str
    statement: str
    evidence: list[Evidence]
    risk_tier: str
    obligations: list[str]
    checker_results: dict = field(default_factory=dict)
    status: str = "unknown"
    score: float | None = None
    causal: str = CAUSAL_NOT_APPLICABLE
    causal_reason: str = CAUSAL_REASON

    def __post_init__(self):
        if self.claim_type not in CLAIM_TYPES:
            raise ValueError(f"unknown claim_type {self.claim_type}")
        if self.risk_tier not in RISK_TIERS:
            raise ValueError(f"bad risk tier {self.risk_tier}")
        if self.causal != CAUSAL_NOT_APPLICABLE:
            raise ValueError("this project makes no causal claims; causal must be 'not_applicable'")

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), sort_keys=True)

    @classmethod
    def from_dict(cls, d: dict) -> "Claim":
        d = dict(d)
        d["evidence"] = [Evidence(**e) for e in d.get("evidence", [])]
        return cls(**d)


def claim_status(obligations: list[str], checks: dict[str, dict]) -> str:
    sts = [checks.get(o, {}).get("status", "unknown") for o in obligations]
    if any(s == "fail" for s in sts):
        return "unsupported"
    if all(s == "pass" for s in sts):
        return "supported"
    return "unknown"


def build_claims(query: dict, object_id: int, score: float | None, meta: dict | None, record, checks: dict[str, dict],
                 model_tag: str, cache_hash: str | None) -> list[Claim]:
    """Build the four typed claims for one result."""
    meta = meta or {}
    qid = query["query_id"]
    meta_src = record.metadata_path.as_posix() if record is not None else ""
    img_src = record.image_path.as_posix() if record is not None else ""
    meta_hash = record.metadata_sha256 if record is not None else None
    img_hash = record.image_sha256 if record is not None else None

    def meta_ev(f):
        return Evidence("museum_record", _short(meta_src), f, meta.get(f), meta_hash)

    claims: list[Claim] = []

    def add(ctype: str, statement: str, evidence: list[Evidence], with_score: bool):
        risk, obls = CLAIM_TYPES[ctype]
        claims.append(Claim(
            claim_id=f"{qid}:{object_id}:{ctype}", query_id=qid, object_id=int(object_id), claim_type=ctype,
            statement=statement, evidence=evidence, risk_tier=risk, obligations=list(obls),
            checker_results={o: checks.get(o, {"status": "unknown", "reason": "not evaluated"}) for o in obls},
            status=claim_status(obls, checks), score=score if with_score else None))

    add("metadata",
        f"Object {object_id} is '{meta.get('title', '')}' by {meta.get('artistDisplayName', '') or '[unknown]'}, "
        f"dated {meta.get('objectDate', '') or '[unknown]'}, per the museum record.",
        [meta_ev(f) for f in ("title", "artistDisplayName", "objectDate", "classification", "department", "medium")],
        with_score=False)
    add("visual_match",
        f"The image of object {object_id} appears relevant to query {qid} (CLIP cosine similarity). "
        "A high similarity score does not prove any specific subject, object or colour is depicted.",
        [Evidence("image_file", _short(img_src), "image", None, img_hash),
         Evidence("embedding_cache", model_tag, "image_embedding", None, cache_hash),
         Evidence("model_score", model_tag, "cosine_similarity", score, None),
         Evidence("query", qid, "text", query.get("text"), None)],
        with_score=True)
    crit = query.get("required_criteria") or {}
    add("search_result",
        f"Object {object_id} satisfies the required criteria of query {qid} ({json.dumps(crit, sort_keys=True)}) "
        "and is visually relevant.",
        [Evidence("query", qid, "required_criteria", crit, None)]
        + [meta_ev(f) for f in ("classification", "objectName", "objectBeginDate", "objectEndDate",
                                "artistDisplayName", "culture", "department", "medium")]
        + [Evidence("model_score", model_tag, "cosine_similarity", score, None)],
        with_score=True)
    add("evidence_completeness",
        f"Required metadata fields and a usable image and embedding are present for object {object_id}.",
        [Evidence("museum_record", _short(meta_src), "metadata_file", None, meta_hash),
         Evidence("image_file", _short(img_src), "image_file", None, img_hash),
         Evidence("embedding_cache", model_tag, "image_embedding", None, cache_hash)],
        with_score=False)
    return claims


def _short(path: str) -> str:
    """Repo-relative path for traces; temporary injected copies are labelled (keeps traces deterministic)."""
    from pathlib import Path

    from src.runtime import REPO_ROOT

    if not path:
        return ""
    p = Path(path).resolve()
    try:
        return p.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return f"<injected-copy>/{p.name}"
