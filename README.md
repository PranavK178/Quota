# Quota

Quota is a heads-up limit hold'em (HULHE) poker agent trained via Counterfactual Regret Minimization (CFR), built with Python 3.11+ and NumPy, using original from-scratch implementations of the game engine, hand evaluator, card abstraction, and CFR solver.

Status: in progress

## Game Engine

The game engine lives in `game/`: `deck.py` (card representation and shuffling),
`evaluator.py` (7-card hand evaluation), `betting.py` (single-street betting
rules), and `game_tree.py` (`GameState`, which ties a street's betting to the
board and hole cards).

Cards are integers 0-51, with `rank = card // 4` (0=2 ... 12=Ace) and
`suit = card % 4`.

### `history` string format

`GameState.history` is a stable, machine-parseable record of every action
taken in a hand. It is a contract later phases (abstraction, CFR, agents)
rely on:

- One character per betting action: `f` = fold, `c` = call or check,
  `r` = raise.
- Streets are separated by `/`. A `/` is appended immediately when an
  action closes betting on the current street (i.e. it marks the
  transition, not a separate action).
- There is no character for a chance node (community cards being dealt) --
  only betting actions appear in the string. `GameState.is_chance_node()`
  tells you when the engine is waiting on `deal_cards(...)` before the next
  betting action can be applied.

Example: `"rc/crc/cc/cc"` reads as preflop raise-call (button raises, big
blind calls, closing preflop and moving to the flop), then on the flop the
big blind bets and the button calls (closing the flop), then check-check on
the turn, then check-check on the river, ending in a showdown.

Because heads-up hold'em has a betting-order quirk, `first_to_act(street)`
is the single source of truth for who acts first: the button (player 0)
preflop, and the big blind (player 1) on every subsequent street.

## Abstraction

`abstraction/` reduces the game to a tractable size: `card_abstraction.py`
buckets preflop hands into `NUM_PREFLOP_BUCKETS` equity-sorted groups and
computes `hand_strength_features` (E[HS], E[HS^2]) for postflop hands;
`kmeans.py` is a from-scratch Lloyd's-algorithm clustering implementation;
`postflop_bucket.py` clusters sampled (hole, board) pairs into
`NUM_POSTFLOP_BUCKETS` groups per street and caches the result.

Running `info_set_count.py` exhaustively enumerates every distinct betting
history reachable under `MAX_RAISES_PER_STREET`, giving:

```
distinct betting histories: 8200
NUM_PREFLOP_BUCKETS=8 * NUM_POSTFLOP_BUCKETS^3=8000 * 8200 histories = 524,800,000
```

That is the abstracted game's information-set count: **~5.25 x 10^8**. The
unabstracted game (real hole cards and boards, no bucketing) has on the
order of **~3.16 x 10^17** information sets -- the abstraction shrinks the
state space by roughly nine orders of magnitude, which is what makes
tabular CFR tractable here.

## Training

`train.py` runs CFR+ (`solver/cfr.py`) for `CFR_ITERATIONS = 100,000`
hands, checkpointing every `CHECKPOINT_EVERY = 5,000` iterations to
`checkpoints/strategy_{iter}.pkl`, and saves the converged average strategy
to `checkpoints/final_strategy.pkl`.

The actual training run for this project's checkpoints hit a background
process interruption partway through (once, at iteration 20,000, from an
infrastructure time limit -- not a training bug: `info_sets` had already
plateaued at its final size by then, so no progress was lost) and was
resumed from its last checkpoint in four further chunks. Summing the
measured wall-clock time of every chunk (using each chunk's own timed run,
and the interval to the first checkpoint for the initial segment):

```
0      -> 20,000   ~1,800.0s  (to first checkpoint before the interruption)
20,000 -> 40,000   1,986.8s
40,000 -> 60,000   3,849.2s
60,000 -> 80,000   1,798.3s
80,000 -> 100,000  1,787.8s
-----------------------------
total              11,222.1s  (~3.1 hours) for 100,000 CFR+ iterations
```

The final trained strategy has **163,880** populated information sets (out
of the abstracted game's theoretical ~5.25 x 10^8 -- only the region of
bucket/history space actually reached by 100,000 sampled hands gets
populated) and loads back correctly via `solver.strategy.load_strategy`.
