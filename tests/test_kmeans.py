import numpy as np

from abstraction.kmeans import kmeans


def test_recovers_two_well_separated_clusters():
    rng = np.random.default_rng(0)
    cluster_a = rng.normal(loc=[0, 0], scale=0.2, size=(50, 2))
    cluster_b = rng.normal(loc=[10, 10], scale=0.2, size=(50, 2))
    features = np.vstack([cluster_a, cluster_b])

    labels = kmeans(features, k=2, n_iters=50, rng=rng)

    # Same true cluster -> same label; different true cluster -> different label.
    assert len(set(labels[:50])) == 1
    assert len(set(labels[50:])) == 1
    assert labels[0] != labels[50]
