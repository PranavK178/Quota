import numpy as np

from toy.kuhn_cfr import train_kuhn_cfr


def test_kuhn_equilibrium_bet_frequencies():
    rng = np.random.default_rng(0)
    info_sets, _ = train_kuhn_cfr(20000, rng)

    jack_bet_freq = info_sets["0"].average_strategy()[1]
    queen_bet_freq = info_sets["1"].average_strategy()[1]
    king_bet_freq = info_sets["2"].average_strategy()[1]

    assert 0.0 <= jack_bet_freq <= 0.34
    assert king_bet_freq > queen_bet_freq
