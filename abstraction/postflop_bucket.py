import pickle

import numpy as np

from abstraction.card_abstraction import hand_strength_features
from abstraction.kmeans import kmeans
from config import NUM_POSTFLOP_BUCKETS

_STREET_BOARD_SIZE = {1: 3, 2: 4, 3: 5}


def sample_postflop_dataset(
    street: int, n_samples: int, rng: np.random.Generator
) -> list[tuple[list[int], list[int]]]:
    """Draw `n_samples` random (hole, board) pairs for a postflop `street`
    (1=flop, 2=turn, 3=river)."""
    board_size = _STREET_BOARD_SIZE[street]
    samples = []
    for _ in range(n_samples):
        cards = rng.choice(52, size=2 + board_size, replace=False).tolist()
        samples.append((cards[:2], cards[2:]))
    return samples


def build_postflop_bucket_model(
    street: int,
    n_samples: int,
    n_rollouts: int,
    n_kmeans_iters: int,
    rng: np.random.Generator,
) -> dict:
    """Build a k-means bucket model for one postflop street: samples random
    (hole, board) pairs, computes hand_strength_features for each, clusters
    into NUM_POSTFLOP_BUCKETS groups, and returns the exact-lookup table plus
    cluster centroids (for bucketing hands outside the sampled set)."""
    samples = sample_postflop_dataset(street, n_samples, rng)
    features = np.array(
        [hand_strength_features(hole, board, n_rollouts, rng) for hole, board in samples]
    )
    labels = kmeans(features, NUM_POSTFLOP_BUCKETS, n_kmeans_iters, rng)

    centroids = np.zeros((NUM_POSTFLOP_BUCKETS, features.shape[1]))
    for cluster in range(NUM_POSTFLOP_BUCKETS):
        mask = labels == cluster
        centroids[cluster] = features[mask].mean(axis=0) if mask.any() else features.mean(axis=0)

    lookup = {
        (tuple(sorted(hole)), tuple(sorted(board))): int(label)
        for (hole, board), label in zip(samples, labels)
    }
    return {"lookup": lookup, "centroids": centroids}


def save_postflop_cache(model: dict, path: str) -> None:
    with open(path, "wb") as f:
        pickle.dump(model, f)


def load_postflop_cache(path: str) -> dict:
    with open(path, "rb") as f:
        return pickle.load(f)


def bucket_postflop(
    hole: list[int],
    board: list[int],
    model: dict,
    n_rollouts: int,
    rng: np.random.Generator,
) -> int:
    """Bucket a (hole, board) pair using a built model: an exact cache hit
    if this pair was sampled, otherwise the nearest centroid to freshly
    computed hand_strength_features. Live computations are memoized back
    into `model["lookup"]` in place, since the same (hole, board) pair is
    revisited many times across a single hand's betting tree."""
    key = (tuple(sorted(hole)), tuple(sorted(board)))
    if key in model["lookup"]:
        return model["lookup"][key]
    features = np.array(hand_strength_features(hole, board, n_rollouts, rng))
    distances = np.linalg.norm(model["centroids"] - features, axis=1)
    bucket = int(np.argmin(distances))
    model["lookup"][key] = bucket
    return bucket
