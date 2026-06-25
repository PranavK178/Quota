import numpy as np

from solver.info_set import InfoSet
from solver.strategy import export_average_strategy, load_strategy, save_strategy


def test_round_trip_preserves_keys_and_average_strategies(tmp_path):
    info_sets = {}
    a = InfoSet(2)
    a.strategy_sum = np.array([3.0, 1.0])
    info_sets["0|"] = a

    b = InfoSet(3)
    b.strategy_sum = np.array([0.0, 0.0, 0.0])
    info_sets["1|rc"] = b

    path = str(tmp_path / "strategy.pkl")
    save_strategy(info_sets, path)
    loaded = load_strategy(path)

    assert set(loaded.keys()) == set(info_sets.keys())
    for key in info_sets:
        assert np.array_equal(
            loaded[key].average_strategy(), info_sets[key].average_strategy()
        )

    exported = export_average_strategy(loaded)
    assert set(exported.keys()) == set(info_sets.keys())
    assert np.array_equal(exported["0|"], np.array([0.75, 0.25]))
    assert np.array_equal(exported["1|rc"], np.array([1 / 3, 1 / 3, 1 / 3]))
