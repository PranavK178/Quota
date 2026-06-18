import numpy as np


class Deck:
    """A 52-card deck (integers 0-51; rank = card // 4, suit = card % 4)."""

    def __init__(self, rng: np.random.Generator):
        """Create an unshuffled deck of all 52 cards, backed by `rng`."""
        self.rng = rng
        self.cards: list[int] = list(range(52))

    def shuffle(self) -> None:
        """Shuffle the remaining cards in place, using the injected RNG."""
        self.rng.shuffle(self.cards)

    def deal(self, n: int) -> list[int]:
        """Pop and return `n` cards from the deck. Raises ValueError if
        fewer than `n` cards remain."""
        if n > len(self.cards):
            raise ValueError(
                f"cannot deal {n} cards, only {len(self.cards)} remaining"
            )
        dealt = self.cards[-n:]
        del self.cards[-n:]
        return dealt
