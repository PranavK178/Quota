import numpy as np

from game.game_tree import GameState


class RandomAgent:
    """Picks uniformly among legal actions."""

    def act(self, state: GameState, rng: np.random.Generator) -> str:
        return rng.choice(state.legal_actions())
