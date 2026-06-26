from pathlib import Path

import numpy as np

from toy.kuhn_cfr import cfr, exact_game_value

TRUE_GAME_VALUE = -1 / 18
N_SEEDS = 10
MAX_ITERATIONS = 30000
CHECK_EVERY = 100
TOLERANCE = 0.01


def _iterations_to_stable_convergence(cfr_plus: bool, seed: int) -> int:
    """First checkpoint (a multiple of CHECK_EVERY) after which the
    *current*-strategy game value stays within TOLERANCE of Kuhn's known
    equilibrium value for the rest of the run. Vanilla CFR's current
    strategy is not guaranteed to converge at all (it can cycle forever);
    CFR+'s is -- so this directly exercises CFR+'s advertised advantage.
    Returns MAX_ITERATIONS if it never stabilizes within budget.
    """
    rng = np.random.default_rng(seed)
    info_sets = {}
    cards = [0, 1, 2]
    checks = []
    for t in range(1, MAX_ITERATIONS + 1):
        rng.shuffle(cards)
        cfr(cards, "", 1.0, 1.0, info_sets, cfr_plus, t)
        if t % CHECK_EVERY == 0:
            value = exact_game_value(info_sets, use_current=True)
            checks.append((t, abs(value - TRUE_GAME_VALUE) < TOLERANCE))

    for i in range(len(checks)):
        if all(ok for _, ok in checks[i:]):
            return checks[i][0]
    return MAX_ITERATIONS


def test_cfr_plus_converges_no_slower_than_vanilla():
    vanilla_iters = [_iterations_to_stable_convergence(False, seed) for seed in range(N_SEEDS)]
    cfr_plus_iters = [_iterations_to_stable_convergence(True, seed) for seed in range(N_SEEDS)]

    vanilla_mean = sum(vanilla_iters) / N_SEEDS
    cfr_plus_mean = sum(cfr_plus_iters) / N_SEEDS

    report = (
        f"Kuhn poker: iterations for the *current* strategy's game value to "
        f"settle within {TOLERANCE} of the true value ({TRUE_GAME_VALUE:.4f}), "
        f"averaged over {N_SEEDS} seeds (checked every {CHECK_EVERY}, "
        f"budget {MAX_ITERATIONS}):\n"
        f"  vanilla CFR: {vanilla_mean:.1f}  {vanilla_iters}\n"
        f"  CFR+:        {cfr_plus_mean:.1f}  {cfr_plus_iters}\n"
    )
    print(report)

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)
    (results_dir / "cfr_plus_vs_vanilla.txt").write_text(report)

    assert cfr_plus_mean <= vanilla_mean
