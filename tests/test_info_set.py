import numpy as np

from solver.info_set import InfoSet


def test_current_strategy_sums_to_one_with_positive_regret():
    info_set = InfoSet(3)
    info_set.regret_sum = np.array([2.0, 5.0, 0.0])
    strategy = info_set.current_strategy()
    assert abs(strategy.sum() - 1.0) < 1e-9


def test_current_strategy_uniform_fallback_with_all_negative_regret():
    info_set = InfoSet(4)
    info_set.regret_sum = np.array([-1.0, -2.0, -3.0, -0.5])
    strategy = info_set.current_strategy()
    assert abs(strategy.sum() - 1.0) < 1e-9
    assert np.allclose(strategy, 0.25)
