import pickle
from pathlib import Path

import numpy as np

from abstraction.abstraction import Abstraction
from game.betting import BettingState
from game.deck import Deck
from game.game_tree import GameState
from solver.cfr import cfr
from solver.info_set import InfoSet


def checkpoint_path(iteration: int, checkpoint_dir: str = "checkpoints") -> Path:
    return Path(checkpoint_dir) / f"strategy_{iteration}.pkl"


def save_checkpoint(
    info_sets: dict[str, InfoSet], iteration: int, checkpoint_dir: str = "checkpoints"
) -> Path:
    """Pickle-dump `info_sets` to checkpoints/strategy_{iteration}.pkl."""
    Path(checkpoint_dir).mkdir(parents=True, exist_ok=True)
    path = checkpoint_path(iteration, checkpoint_dir)
    with open(path, "wb") as f:
        pickle.dump(info_sets, f)
    return path


def run_cfr_training(
    iterations: int,
    abstraction: Abstraction,
    rng: np.random.Generator,
    checkpoint_every: int | None = None,
    checkpoint_dir: str = "checkpoints",
    info_sets: dict[str, InfoSet] | None = None,
    start_iteration: int = 1,
) -> dict[str, InfoSet]:
    """Run `iterations` CFR training hands, dealing a fresh random hand each
    time, checkpointing every `checkpoint_every` iterations (if given) so a
    long run survives interruption.

    Pass `info_sets` (e.g. loaded from a checkpoint) and `start_iteration`
    to resume an interrupted run rather than starting from scratch --
    `start_iteration` keeps CFR+'s iteration-weighted averaging consistent
    across the resumption.
    """
    if info_sets is None:
        info_sets = {}
    for i in range(start_iteration, start_iteration + iterations):
        deck = Deck(rng)
        deck.shuffle()
        hole_cards = [deck.deal(2), deck.deal(2)]
        state = GameState(BettingState.initial(), [], hole_cards, "")
        cfr(state, [1.0, 1.0], abstraction, info_sets, iteration=i)

        if checkpoint_every and i % checkpoint_every == 0:
            save_checkpoint(info_sets, i, checkpoint_dir)

    return info_sets
