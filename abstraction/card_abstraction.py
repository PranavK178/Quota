import numpy as np

from config import NUM_PREFLOP_BUCKETS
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


def all_preflop_classes() -> list[str]:
    """All 169 canonical preflop class strings."""
    classes = [label * 2 for label in _RANK_LABELS]
    for hi in range(13):
        for lo in range(hi):
            classes.append(f"{_RANK_LABELS[hi]}{_RANK_LABELS[lo]}s")
            classes.append(f"{_RANK_LABELS[hi]}{_RANK_LABELS[lo]}o")
    return classes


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


def bucket_preflop(hole: list[int], equity_table: dict[str, float]) -> int:
    """Bucket a hole-card pair into one of NUM_PREFLOP_BUCKETS equity-sorted
    groups (0 = weakest, NUM_PREFLOP_BUCKETS - 1 = strongest)."""
    hand_class = canonical_preflop(hole)
    classes_by_equity = sorted(equity_table, key=lambda c: equity_table[c])
    rank = classes_by_equity.index(hand_class)
    bucket = rank * NUM_PREFLOP_BUCKETS // len(classes_by_equity)
    return min(bucket, NUM_PREFLOP_BUCKETS - 1)


def hand_strength_features(
    hole: list[int], board: list[int], n_rollouts: int, rng: np.random.Generator
) -> tuple[float, float]:
    """Monte Carlo (E[HS], E[HS^2]) for a hole+board combo: average win
    probability (1.0 win, 0.5 tie, 0.0 loss) over random completions of the
    remaining board and a random opponent hand, and the average of that
    outcome squared -- a larger gap between E[HS] and E[HS^2] signals a
    higher-variance (drawing) hand relative to its current strength."""
    used = set(hole) | set(board)
    remaining = [c for c in range(52) if c not in used]
    cards_needed = 2 + (5 - len(board))

    outcomes = np.empty(n_rollouts)
    for i in range(n_rollouts):
        draw = rng.choice(remaining, size=cards_needed, replace=False)
        opponent = draw[:2].tolist()
        full_board = board + draw[2:].tolist()
        my_hand = evaluate(hole + full_board)
        opp_hand = evaluate(opponent + full_board)
        if my_hand > opp_hand:
            outcomes[i] = 1.0
        elif my_hand == opp_hand:
            outcomes[i] = 0.5
        else:
            outcomes[i] = 0.0

    return float(outcomes.mean()), float((outcomes**2).mean())
