"""Score centering: the thresholded score is the margin over the query's average image."""
import json

import numpy as np

from src.pipeline import _score_one, retrieve_clip
from src.retrieve import center_offset, collection_center
from src.run import _score_spec


def _text(cache, dataset):
    """A deterministic 'query' embedding that is not identical to any single image."""
    v = sum(cache.vector(o) for o in dataset.object_ids[:3])
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_center_is_mean_of_valid_embeddings(dataset, base_cache):
    cache = base_cache.copy()
    ids = dataset.object_ids
    expected = np.mean(np.stack([cache.vector(o) for o in ids]), axis=0)
    assert np.allclose(collection_center(cache, ids), expected, atol=1e-6)

    bad = cache.vector(ids[0]).copy()
    bad[0] = np.nan
    cache.set_vector(ids[0], bad)
    cache.delete(ids[1])
    expected = np.mean(np.stack([cache.vector(o) for o in ids[2:]]), axis=0)
    assert np.allclose(collection_center(cache, ids), expected, atol=1e-6)   # invalid and missing vectors are skipped


def test_centering_subtracts_a_per_query_constant(make_ctx, dataset, base_cache):
    t = _text(base_cache, dataset)
    center = collection_center(base_cache, dataset.object_ids)
    off = center_offset(t, center)
    assert center_offset(t, None) == 0.0 and off != 0.0

    raw_ctx, ctx = make_ctx(), make_ctx()
    ctx.score_center = center
    for oid in dataset.object_ids:
        assert abs(_score_one(ctx, t, oid) - (_score_one(raw_ctx, t, oid) - off)) < 2e-6


def test_centering_keeps_the_ranking(make_ctx, dataset, base_cache):
    t = _text(base_cache, dataset)
    raw_ctx, ctx = make_ctx(), make_ctx()
    ctx.score_center = collection_center(base_cache, dataset.object_ids)
    n = len(dataset.object_ids)
    raw, centered = retrieve_clip(raw_ctx, t, n), retrieve_clip(ctx, t, n)
    assert [o for o, _ in raw] == [o for o, _ in centered]
    assert all(c < r for (_, r), (_, c) in zip(raw, centered)) or all(c > r for (_, r), (_, c) in zip(raw, centered))


def test_derived_contexts_keep_the_same_center(make_ctx, dataset, base_cache):
    ctx = make_ctx()
    ctx.score_center = collection_center(base_cache, dataset.object_ids)
    derived = ctx.derive(cache=base_cache.copy())
    assert derived.score_center is ctx.score_center     # a damaged copy must not shift the scores of the others


def test_score_spec_round_trips_through_json(dataset, base_cache):
    center = collection_center(base_cache, dataset.object_ids)
    spec = json.loads(json.dumps(_score_spec(center, len(dataset))))
    assert spec["mode"] == "centered" and spec["center_n_objects"] == len(dataset)
    assert np.array_equal(np.asarray(spec["center"], dtype=np.float32), center)
    assert _score_spec(None, 0)["mode"] == "cosine"
