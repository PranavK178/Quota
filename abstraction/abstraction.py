import pickle
from pathlib import Path

import numpy as np

from abstraction.card_abstraction import bucket_preflop
from abstraction.postflop_bucket import bucket_postflop
from config import POSTFLOP_ABSTRACTION_ROLLOUTS
from game.game_tree import GameState


class Abstraction:
    """Combines the preflop equity table and postflop k-means bucket models
    into a single `bucket_for(state, player)` lookup used by the CFR solver
    and agents."""

    def __init__(
        self,
        preflop_equity_table: dict[str, float],
        postflop_models: dict[int, dict],
        rng: np.random.Generator,
        n_rollouts: int = POSTFLOP_ABSTRACTION_ROLLOUTS,
    ):
        self.preflop_equity_table = preflop_equity_table
        self.postflop_models = postflop_models
        self.rng = rng
        self.n_rollouts = n_rollouts

    def bucket_for(self, state: GameState, player: int) -> int:
        hole = state.hole_cards[player]
        street = state.betting.street
        if street == 0:
            return bucket_preflop(hole, self.preflop_equity_table)
        return bucket_postflop(
            hole, state.board, self.postflop_models[street], self.n_rollouts, self.rng
        )

    @classmethod
    def load(
        cls,
        rng: np.random.Generator,
        cache_dir: str = "cache",
        n_rollouts: int = POSTFLOP_ABSTRACTION_ROLLOUTS,
    ) -> "Abstraction":
        """Load a previously built Abstraction from the cache/ directory
        produced by build_preflop_equity.py and build_abstraction_cache.py."""
        cache_path = Path(cache_dir)
        with open(cache_path / "preflop_equity.pkl", "rb") as f:
            preflop_equity_table = pickle.load(f)

        postflop_models = {}
        for street in (1, 2, 3):
            with open(cache_path / f"postflop_buckets_{street}.pkl", "rb") as f:
                postflop_models[street] = pickle.load(f)

        return cls(preflop_equity_table, postflop_models, rng, n_rollouts=n_rollouts)
