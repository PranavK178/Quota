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
