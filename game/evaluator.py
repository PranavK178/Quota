from itertools import combinations


def _straight_high(distinct_ranks: list[int]) -> int | None:
    if 12 in distinct_ranks:
        distinct_ranks = [-1] + distinct_ranks
    best = None
    for i in range(len(distinct_ranks) - 4):
        window = distinct_ranks[i : i + 5]
        if window[-1] - window[0] == 4:
            best = window[-1]
    return best


def _score_5(cards: list[int]) -> tuple:
    ranks = [c // 4 for c in cards]
    suits = [c % 4 for c in cards]

    is_flush = suits[0] == suits[1] == suits[2] == suits[3] == suits[4]

    count_by_rank = [0] * 13
    for r in ranks:
        count_by_rank[r] += 1
    distinct_ranks = sorted(r for r in range(13) if count_by_rank[r])
    straight_high = _straight_high(distinct_ranks) if len(distinct_ranks) >= 5 else None

    groups = sorted(
        ((count_by_rank[r], r) for r in distinct_ranks), key=lambda g: (-g[0], -g[1])
    )
    counts = [count for count, _ in groups]
    ordered_ranks = [rank for _, rank in groups]

    if straight_high is not None and is_flush:
        return (8, straight_high)
    if counts[0] == 4:
        return (7, ordered_ranks[0], ordered_ranks[1])
    if counts[0] == 3 and counts[1] == 2:
        return (6, ordered_ranks[0], ordered_ranks[1])
    if is_flush:
        return (5,) + tuple(sorted(ranks, reverse=True))
    if straight_high is not None:
        return (4, straight_high)
    if counts[0] == 3:
        return (3, ordered_ranks[0]) + tuple(sorted(ordered_ranks[1:], reverse=True))
    if counts[0] == 2 and counts[1] == 2:
        high_pair, low_pair = ordered_ranks[0], ordered_ranks[1]
        return (2, high_pair, low_pair, ordered_ranks[2])
    if counts[0] == 2:
        return (1, ordered_ranks[0]) + tuple(sorted(ordered_ranks[1:], reverse=True))
    return (0,) + tuple(sorted(ranks, reverse=True))


def evaluate(cards: list[int]) -> tuple:
    """cards: 5-7 ints. Returns (category, tiebreakers...) directly comparable
    with > (higher tuple = stronger hand).

    category: 8=straight flush, 7=four of a kind, 6=full house, 5=flush,
    4=straight, 3=three of a kind, 2=two pair, 1=pair, 0=high card.
    """
    if not (5 <= len(cards) <= 7):
        raise ValueError("evaluate requires 5-7 cards")
    if len(cards) == 5:
        return _score_5(cards)
    return max(_score_5(list(combo)) for combo in combinations(cards, 5))
