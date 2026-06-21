import numpy as np

from abstraction.postflop_bucket import (
    bucket_postflop,
    build_postflop_bucket_model,
    load_postflop_cache,
    save_postflop_cache,
)


def test_save_and_reload_cache_preserves_lookups(tmp_path):
    rng = np.random.default_rng(3)
    model = build_postflop_bucket_model(
        street=1, n_samples=20, n_rollouts=50, n_kmeans_iters=10, rng=rng
    )

    cache_path = tmp_path / "postflop_buckets_1.pkl"
    save_postflop_cache(model, str(cache_path))
    reloaded = load_postflop_cache(str(cache_path))

    assert reloaded["lookup"] == model["lookup"]
    assert np.array_equal(reloaded["centroids"], model["centroids"])

    fallback_rng = np.random.default_rng(99)
    for (hole, board), expected_bucket in model["lookup"].items():
        looked_up = bucket_postflop(list(hole), list(board), reloaded, 50, fallback_rng)
        assert looked_up == expected_bucket
