"""Shared fixtures. Model-free tests use the committed smoke fixture + a deterministic HashEncoder."""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest

from src.runtime import REPO_ROOT, enforce_offline

enforce_offline()  # every test runs with networking disabled

from src.data import Dataset  # noqa: E402
from src.embed import HashEncoder, build_or_load_cache, model_weights_present  # noqa: E402
from src.pipeline import Context  # noqa: E402

SMOKE_MANIFEST = "data/smoke_fixture/dataset.json"
REQUIRED = ["objectID", "title", "artistDisplayName", "objectDate", "department", "medium", "classification|objectName"]
MODEL_PRESENT = model_weights_present(REPO_ROOT / "models" / "clip-vit-b32")
requires_model = pytest.mark.skipif(not MODEL_PRESENT, reason="CLIP weights not found in models/clip-vit-b32 "
                                    "(run: python scripts/download_model.py); model-dependent test skipped")


@pytest.fixture(scope="session")
def encoder():
    return HashEncoder(dim=16)


@pytest.fixture(scope="session")
def dataset():
    return Dataset(SMOKE_MANIFEST)


@pytest.fixture(scope="session")
def base_cache(tmp_path_factory, dataset, encoder):
    cache, _ = build_or_load_cache(tmp_path_factory.mktemp("cache"), dataset, encoder)
    return cache


@pytest.fixture
def make_ctx(dataset, base_cache, encoder):
    def _make(verify=0.5, suggest=0.0, ds=None, cache=None, enc="default", repair=True):
        return Context(ds or dataset, cache or base_cache.copy(), encoder if enc == "default" else enc,
                       encoder.identity, REQUIRED, verify, suggest, top_k=5, repair_enabled=repair)
    return _make


@pytest.fixture
def target(dataset):
    return dataset.object_ids[0]


@pytest.fixture
def query():
    return {"query_id": "t01", "text": "test query", "split": "test"}


def text_emb_for(cache, oid) -> np.ndarray:
    """A 'text' embedding identical to the object's image embedding -> cosine score 1.0."""
    return cache.vector(oid).copy()


def model_free_cfg(tmp_path: Path, injections=None, conditions=None) -> dict:
    """A run config that needs no CLIP weights (encoder is injected by the test)."""
    return {
        "run_id": "test-run", "seed": 42, "num_threads": 1,
        "data": {"manifest": SMOKE_MANIFEST, "required_fields": list(REQUIRED)},
        "queries": {"path": "data/queries/queries.jsonl", "query_ids": ["q03", "q21", "q24", "q31"]},
        "labels": {"manual": str(tmp_path / "none.jsonl"), "draft": "data/queries/qrels_draft.jsonl"},
        "model": {"name": "test/hash-encoder", "tag": "hash-encoder", "local_path": "unused",
                  "embedding_cache": str(tmp_path / "cache")},
        "search": {"top_k": 5, "score_decimals": 6},
        "baseline": {"type": "bm25"},
        "policy": {"thresholds": {"mode": "fixed", "verify": 0.25, "suggest": 0.0}, "repair": {"enabled": True}},
        "failure_injection": {"enabled": True, "injections": injections if injections is not None else
                              ["missing_artist_date", "corrupt_image", "missing_embedding_repairable",
                               "mismatched_image_metadata", "tampered_record_swap", "invalid_embedding_nan",
                               "invalid_embedding_zero"]},
        "evaluation": {"split": "test", "k_values": [1, 5], "conditions": conditions if conditions is not None else
                       ["missing_metadata", "corrupted_images"], "condition_fraction": 0.2},
        "output": {"run_dir": str(tmp_path / "run"), "receipt_copy": None},
    }


def clone(cfg):
    return copy.deepcopy(cfg)
