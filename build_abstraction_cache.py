"""Build the k-means postflop bucket models (flop/turn/river) and cache each
to cache/postflop_buckets_{street}.pkl.
"""
from pathlib import Path

import numpy as np

from abstraction.postflop_bucket import build_postflop_bucket_model, save_postflop_cache
from config import (
    KMEANS_ITERS,
    POSTFLOP_ABSTRACTION_ROLLOUTS,
    POSTFLOP_ABSTRACTION_SAMPLES,
    RANDOM_SEED,
)

STREETS = {1: "flop", 2: "turn", 3: "river"}


def main():
    rng = np.random.default_rng(RANDOM_SEED)
    cache_dir = Path("cache")
    cache_dir.mkdir(exist_ok=True)

    for street, name in STREETS.items():
        model = build_postflop_bucket_model(
            street,
            POSTFLOP_ABSTRACTION_SAMPLES,
            POSTFLOP_ABSTRACTION_ROLLOUTS,
            KMEANS_ITERS,
            rng,
        )
        out_path = cache_dir / f"postflop_buckets_{street}.pkl"
        save_postflop_cache(model, str(out_path))
        print(f"street {street} ({name}): {len(model['lookup'])} cached hands -> {out_path}")


if __name__ == "__main__":
    main()
