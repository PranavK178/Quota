import numpy as np
import pytest

from abstraction.abstraction import Abstraction
from agents.cfr_agent import CFRAgent
from config import CFR_LIVE_ROLLOUTS
from game.betting import BettingState
from game.game_tree import GameState
from solver.strategy import save_strategy


def test_missing_key_logs_once_and_returns_legal_action(tmp_path, caplog):
    rng = np.random.default_rng(0)
    abstraction = Abstraction.load(rng, n_rollouts=CFR_LIVE_ROLLOUTS)

    strategy_path = str(tmp_path / "empty_strategy.pkl")
    save_strategy({}, strategy_path)  # guarantees every lookup is a miss

    agent = CFRAgent(strategy_path, abstraction)
    state = GameState(BettingState.initial(), [], [[0, 4], [8, 12]], "")

    with caplog.at_level("INFO"):
        action = agent.act(state, rng)

    assert action in state.legal_actions()
    fallback_logs = [r for r in caplog.records if "fallback" in r.message]
    assert len(fallback_logs) == 1
