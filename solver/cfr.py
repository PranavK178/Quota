import math
from itertools import combinations

import numpy as np

from abstraction.abstraction import Abstraction
from config import CFR_CHANCE_ENUMERATE_THRESHOLD
from game.game_tree import GameState
from solver.info_set import InfoSet


def get_info_set_key(state: GameState, player: int, abstraction: Abstraction) -> str:
    """The information-set key for `player` at `state`: their abstracted
    bucket plus the public betting history."""
    bucket = abstraction.bucket_for(state, player)
    return f"{bucket}|{state.history}"


def _remaining_deck(state: GameState) -> list[int]:
    used = set(state.hole_cards[0]) | set(state.hole_cards[1]) | set(state.board)
    return [c for c in range(52) if c not in used]


def _handle_chance_node(
    state: GameState,
    reach: list[float],
    abstraction: Abstraction,
    info_sets: dict[str, InfoSet],
    chance_cache: dict[int, list[int]],
    showdown_cache: dict,
    iteration: int,
) -> np.ndarray:
    """Enumerate every possible card deal (weighted by its probability) if
    there are few enough, otherwise sample one realization -- full
    enumeration of every street would make full-tree CFR combinatorially
    intractable (e.g. C(48,3) flops), so this falls back to chance sampling
    exactly as the vanilla-CFR literature does.

    A sampled draw is memoized per street in `chance_cache` for the
    lifetime of this top-level cfr() call: many different betting-history
    branches reach the same street's chance node in one CFR pass, and since
    the real cards dealt don't depend on the betting history, they must all
    see the same draw -- both for correctness and because re-sampling (and
    re-bucketing) independently per branch is combinatorially wasteful.
    """
    street = state.betting.street
    if street in chance_cache:
        next_state = state.deal_cards(chance_cache[street])
        return cfr(
            next_state, reach, abstraction, info_sets, chance_cache, showdown_cache, iteration
        )

    remaining = _remaining_deck(state)
    k = state.cards_needed_for_chance()
    total_combos = math.comb(len(remaining), k)

    if total_combos <= CFR_CHANCE_ENUMERATE_THRESHOLD:
        weight = 1.0 / total_combos
        result = np.zeros(2)
        for combo in combinations(remaining, k):
            next_state = state.deal_cards(list(combo))
            result += weight * cfr(
                next_state,
                reach,
                abstraction,
                info_sets,
                chance_cache,
                showdown_cache,
                iteration,
            )
        return result

    sampled = abstraction.rng.choice(remaining, size=k, replace=False).tolist()
    chance_cache[street] = sampled
    next_state = state.deal_cards(sampled)
    return cfr(
        next_state, reach, abstraction, info_sets, chance_cache, showdown_cache, iteration
    )


def cfr(
    state: GameState,
    reach: list[float],
    abstraction: Abstraction,
    info_sets: dict[str, InfoSet],
    chance_cache: dict[int, list[int]] | None = None,
    showdown_cache: dict | None = None,
    iteration: int = 1,
) -> np.ndarray:
    """CFR+ over the abstracted HULHE game tree. Returns the expected utility
    vector [u0, u1] for this subtree, given each player's reach probability
    to this node.

    `iteration` (1-indexed) drives the three CFR+ refinements over vanilla
    CFR: (1) regret_sum is floored at zero after every update (negative
    regret is discarded immediately), (2) only one player's regrets are
    updated per iteration, alternating by iteration parity, and (3)
    strategy_sum accumulates weighted linearly by `iteration` rather than
    uniformly, so later (more converged) iterations count for more.

    `chance_cache` and `showdown_cache` are internal (see
    `_handle_chance_node` / `GameState.utility`) and should be left as None
    by callers -- fresh ones are created per top-level call, i.e. per
    training iteration.
    """
    if chance_cache is None:
        chance_cache = {}
    if showdown_cache is None:
        showdown_cache = {}

    if state.is_terminal():
        return np.array(
            [state.utility(0, showdown_cache), state.utility(1, showdown_cache)]
        )

    if state.is_chance_node():
        return _handle_chance_node(
            state, reach, abstraction, info_sets, chance_cache, showdown_cache, iteration
        )

    player = state.to_act
    key = get_info_set_key(state, player, abstraction)
    legal_actions = state.legal_actions()
    info_set = info_sets.setdefault(key, InfoSet(len(legal_actions)))
    strategy = info_set.current_strategy()

    action_utils = np.zeros((len(legal_actions), 2))
    for i, action in enumerate(legal_actions):
        next_reach = reach.copy()
        next_reach[player] *= strategy[i]
        action_utils[i] = cfr(
            state.apply_action(action),
            next_reach,
            abstraction,
            info_sets,
            chance_cache,
            showdown_cache,
            iteration,
        )

    node_util = (strategy[:, None] * action_utils).sum(axis=0)

    update_player = iteration % 2
    if player == update_player:
        cf_reach = reach[1 - player]
        for i in range(len(legal_actions)):
            regret = action_utils[i][player] - node_util[player]
            info_set.regret_sum[i] += cf_reach * regret
        info_set.regret_sum = np.maximum(info_set.regret_sum, 0)

    info_set.strategy_sum += iteration * reach[player] * strategy

    return node_util
