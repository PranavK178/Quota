import numpy as np
import pytest

from game.deck import Deck


def test_deal_all_52_no_duplicates():
    rng = np.random.default_rng(0)
    deck = Deck(rng)
    deck.shuffle()
    dealt = deck.deal(52)
    assert len(dealt) == 52
    assert len(set(dealt)) == 52


def test_deal_53rd_raises():
    rng = np.random.default_rng(0)
    deck = Deck(rng)
    deck.deal(52)
    with pytest.raises(ValueError):
        deck.deal(1)


def test_shuffle_different_seeds_differ():
    deck_a = Deck(np.random.default_rng(1))
    deck_a.shuffle()
    order_a = deck_a.deal(52)

    deck_b = Deck(np.random.default_rng(2))
    deck_b.shuffle()
    order_b = deck_b.deal(52)

    assert order_a != order_b
