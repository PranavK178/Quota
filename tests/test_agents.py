import numpy as np

from agents.call_station_agent import CallStationAgent
from agents.heuristic_agent import HeuristicAgent
from agents.random_agent import RandomAgent
from game.betting import BettingState
from game.game_tree import GameState


def card(rank: int, suit: int) -> int:
    return rank * 4 + suit


def new_state(hole, board=None, history=""):
    betting = BettingState.initial()
    return GameState(betting, board or [], hole, history)


# ---------- RandomAgent: 5 scripted legal-action sets ----------

RANDOM_AGENT_CASES = [
    ["fold", "call", "raise"],
    ["call", "raise"],
    ["fold", "call"],
    ["call"],
    ["fold", "call", "raise"],
]


def test_random_agent_matches_seeded_choice():
    agent = RandomAgent()
    for seed, actions in enumerate(RANDOM_AGENT_CASES):
        state = new_state([[0, 4], [8, 12]])
        state.betting.legal_actions = lambda actions=actions: actions

        expected = np.random.default_rng(seed).choice(actions)
        actual = agent.act(state, np.random.default_rng(seed))
        assert actual == expected


# ---------- CallStationAgent: 5 scripted states ----------


def test_call_station_agent_five_states():
    rng = np.random.default_rng(0)

    # 1. Facing a bet preflop -> call.
    s1 = new_state([[0, 4], [8, 12]])
    assert CallStationAgent().act(s1, rng) == "call"

    # 2. No bet outstanding (already called, BB to act) -> call (check).
    s2 = new_state([[0, 4], [8, 12]]).apply_action("call")
    assert CallStationAgent().act(s2, rng) == "call"

    # 3. Facing a raise -> call.
    s3 = new_state([[0, 4], [8, 12]]).apply_action("raise")
    assert CallStationAgent().act(s3, rng) == "call"

    # 4. At the raise cap, facing a bet -> call (fold is legal too, but station calls).
    s4 = new_state([[0, 4], [8, 12]])
    for _ in range(4):
        s4 = s4.apply_action("raise")
    assert CallStationAgent().act(s4, rng) == "call"

    # 5. Postflop, no bet outstanding -> call (check).
    s5 = new_state([[0, 4], [8, 12]]).apply_action("call").apply_action("call")
    s5 = s5.deal_cards([card(2, 0), card(5, 1), card(9, 2)])
    assert CallStationAgent().act(s5, rng) == "call"


# ---------- HeuristicAgent: 5 scripted states ----------


def test_heuristic_agent_five_states():
    rng = np.random.default_rng(0)

    aa_hole = [card(12, 0), card(12, 1)]
    weak_hole = [card(5, 0), card(0, 1)]  # 72o
    medium_hole = [card(6, 0), card(6, 1)]  # 88
    equity_table = {"AA": 0.85, "72o": 0.30, "88": 0.50}
    agent = HeuristicAgent(equity_table, n_rollouts=300)

    # 1. Preflop AA, facing the big blind -> raise (equity >= 0.60).
    s1 = new_state([aa_hole, [8, 9]])
    assert agent.act(s1, rng) == "raise"

    # 2. Preflop 72o facing a raise -> fold (equity < 0.45).
    s2 = new_state([[8, 9], weak_hole]).apply_action("raise")
    assert agent.act(s2, rng) == "fold"

    # 3. Preflop 88, facing the big blind -> call (0.45 <= equity < 0.60).
    s3 = new_state([medium_hole, [8, 9]])
    assert agent.act(s3, rng) == "call"

    # 4. River quads, no bet outstanding -> raise (E[HS] >= 0.65).
    quad_hole = [card(3, 0), card(3, 1)]
    board = [card(3, 2), card(3, 3), card(0, 0), card(5, 1), card(9, 2)]
    s4 = new_state([quad_hole, [10, 11]], board=board).apply_action("call").apply_action("call")
    assert agent.act(s4, rng) == "raise"

    # 5. River worst possible hand, facing a pot-sized bet -> fold.
    bad_hole = [card(5, 3), card(0, 2)]
    board5 = [card(11, 0), card(11, 1), card(10, 0), card(9, 1), card(8, 0)]
    s5 = new_state([bad_hole, [10, 11]], board=board5)
    s5 = s5.apply_action("call").apply_action("call").apply_action("raise")
    assert agent.act(s5, rng) == "fold"
