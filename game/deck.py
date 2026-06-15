import numpy as np


class Deck:
    def __init__(self, rng: np.random.Generator):
        self.rng = rng
        self.cards: list[int] = list(range(52))

    def shuffle(self) -> None:
        self.rng.shuffle(self.cards)

    def deal(self, n: int) -> list[int]:
        if n > len(self.cards):
            raise ValueError(
                f"cannot deal {n} cards, only {len(self.cards)} remaining"
            )
        dealt = self.cards[-n:]
        del self.cards[-n:]
        return dealt
