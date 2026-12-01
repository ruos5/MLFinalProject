"""Config loading and hashing."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from src.runtime import canonical_json, resolve, sha256_bytes

DEFAULT_REQUIRED_FIELDS = ["objectID", "title", "artistDisplayName", "objectDate", "department", "medium",
                           "classification|objectName"]


def load_config(path: str | Path) -> dict:
    p = resolve(path)
    with open(p, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if not isinstance(cfg, dict):
        raise ValueError(f"config {path} is not a mapping")
    for key in ("run_id", "seed", "data", "model", "search", "policy", "output"):
        if key not in cfg:
            raise ValueError(f"config {path} is missing required key '{key}'")
    cfg.setdefault("num_threads", 4)
    cfg["data"].setdefault("required_fields", list(DEFAULT_REQUIRED_FIELDS))
    cfg["_config_path"] = Path(path).as_posix()
    return cfg


def config_hash(cfg: dict) -> str:
    """SHA-256 of the canonical JSON of the resolved config (private '_' keys excluded)."""
    clean = {k: v for k, v in cfg.items() if not k.startswith("_")}
    return sha256_bytes(canonical_json(clean).encode("utf-8"))


def public_config(cfg: dict) -> dict:
    return copy.deepcopy({k: v for k, v in cfg.items() if not k.startswith("_")})
