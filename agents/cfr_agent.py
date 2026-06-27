import logging

import numpy as np

from abstraction.abstraction import Abstraction
from game.game_tree import GameState
from solver.cfr import get_info_set_key
from solver.strategy import load_strategy

logger = logging.getLogger(__name__)


class CFRAgent:
    """Plays according to a trained CFR average strategy."""

    def __init__(self, strategy_path: str, abstraction: Abstraction):
        self.info_sets = load_strategy(strategy_path)
        self.abstraction = abstraction

    def act(self, state: GameState, rng: np.random.Generator) -> str:
        key = get_info_set_key(state, state.to_act, self.abstraction)
        if key not in self.info_sets:
            logger.info("CFRAgent fallback: missing info set key %r", key)
            return rng.choice(state.legal_actions())
        probs = self.info_sets[key].average_strategy()
        return rng.choice(state.legal_actions(), p=probs)
