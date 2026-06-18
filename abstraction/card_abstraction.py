import numpy as np

from game.evaluator import evaluate

_RANK_LABELS = "23456789TJQKA"


def canonical_preflop(hole: list[int]) -> str:
    """Map two hole cards to one of the 169 canonical preflop classes, e.g.
    "AKs" (suited), "72o" (offsuit), "TT" (pocket pair)."""
    rank_a, suit_a = hole[0] // 4, hole[0] % 4
    rank_b, suit_b = hole[1] // 4, hole[1] % 4

    if rank_a == rank_b:
        return _RANK_LABELS[rank_a] * 2

    hi, lo = max(rank_a, rank_b), min(rank_a, rank_b)
    suited = suit_a == suit_b
    return f"{_RANK_LABELS[hi]}{_RANK_LABELS[lo]}{'s' if suited else 'o'}"


def _representative_hole(hand_class: str) -> list[int]:
    """Pick one concrete pair of hole cards for a canonical class -- any
    representative works, since evaluate() only cares about ranks/suits
    relative to each other and the (randomly drawn) board and villain."""
    if len(hand_class) == 2:
        rank = _RANK_LABELS.index(hand_class[0])
        return [rank * 4 + 0, rank * 4 + 1]

    hi_rank = _RANK_LABELS.index(hand_class[0])
    lo_rank = _RANK_LABELS.index(hand_class[1])
    suited = hand_class[2] == "s"
    hi_card = hi_rank * 4 + 0
    lo_card = lo_rank * 4 + (0 if suited else 1)
    return [hi_card, lo_card]


def preflop_equity(hand_class: str, n_rollouts: int, rng: np.random.Generator) -> float:
    """Monte Carlo preflop equity for `hand_class` against a random opponent
    hand on a random 5-card board: win_rate + 0.5 * tie_rate."""
    hole = _representative_hole(hand_class)
    remaining = [c for c in range(52) if c not in hole]

    wins = 0.0
    ties = 0.0
    for _ in range(n_rollouts):
        draw = rng.choice(remaining, size=7, replace=False)
        opponent = draw[:2].tolist()
        board = draw[2:].tolist()
        my_hand = evaluate(hole + board)
        opp_hand = evaluate(opponent + board)
        if my_hand > opp_hand:
            wins += 1
        elif my_hand == opp_hand:
            ties += 1
    return (wins + 0.5 * ties) / n_rollouts
