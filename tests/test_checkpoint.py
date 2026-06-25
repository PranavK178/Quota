import pickle

import numpy as np

from abstraction.abstraction import Abstraction
from config import CFR_LIVE_ROLLOUTS
from solver.training import checkpoint_path, run_cfr_training


def test_checkpoint_file_exists_and_loads_back(tmp_path):
    rng = np.random.default_rng(0)
    abstraction = Abstraction.load(rng, n_rollouts=CFR_LIVE_ROLLOUTS)

    run_cfr_training(
        iterations=10,
        abstraction=abstraction,
        rng=rng,
        checkpoint_every=5,
        checkpoint_dir=str(tmp_path),
    )

    path = checkpoint_path(5, str(tmp_path))
    assert path.exists()
    with open(path, "rb") as f:
        loaded = pickle.load(f)
    assert len(loaded) > 0
