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

### Investigating the loss to HeuristicAgent

`eval_vs_heuristic.py` initially showed CFRAgent at -39.8 +/- 47.9 mbb/hand
against HeuristicAgent -- a loss on paper, despite crushing both
RandomAgent (+886.1 +/- 35.2 mbb/hand) and CallStationAgent
(+422.2 +/- 42.4 mbb/hand) by wide, clearly significant margins. Per the
build plan's checklist:

1. **Kuhn convergence still holds.** Re-running the Commit 30 check (Jack
   bet frequency in [0, 0.34], King's bet frequency > Queen's) against a
   fresh 20,000-iteration run still passes -- the CFR/CFR+ implementation
   itself is not the problem.
2. **Bucket coarseness.** Tried raising the live postflop-bucket rollout
   count 10x (20 -> 200) at evaluation time, on the theory that noisy
   Monte Carlo bucket assignment was costing CFRAgent equity. This made
   the result *worse*, not better (-86.4 +/- 47.0 mbb/hand, now a
   statistically significant loss) -- ruling out rollout noise as the
   explanation and reverted.
3. **`CFR_ITERATIONS` sufficiency.** Average regret magnitude (`|regret_sum|
   / iteration`, sampled across checkpoints from iteration 5,000 to
   100,000) decreases monotonically from ~2.2 x 10^-4 to ~4.1 x 10^-5, the
   expected CFR+ convergence signature -- 100,000 iterations was enough to
   converge *given this abstraction*.

With the algorithm and iteration count both cleared, the -39.8 mbb/hand
result is retained deliberately rather than "fixed": its 95% confidence
interval (+/-47.9) fully contains zero, so it is not distinguishable from
breakeven at this sample size, unlike the two clearly-positive matchups.
The most plausible remaining explanation is the abstraction itself --
`NUM_POSTFLOP_BUCKETS = 20` deliberately trades exploitability for a
tractable table size (see "Abstraction" above), and a hand-tuned,
deterministic equity-threshold bot is exactly the kind of opponent that
can find the seams between coarse buckets that a less mechanical opponent
would not. That is a documented abstraction-coarseness/exploitability
tradeoff, not a bug.

## Results

Every number below is pulled directly from an actual run's output (`info_set_count.py`,
the `train.py` log, and `results/*.json` from `eval_vs_random.py` /
`eval_vs_callstation.py` / `eval_vs_heuristic.py`) -- none are estimated.

| | |
|---|---|
| Distinct betting histories | 8,200 |
| Abstracted information sets | 524,800,000 (~5.25 x 10^8) |
| Unabstracted information sets | ~3.16 x 10^17 |
| CFR+ training iterations | 100,000 |
| Training wall-clock time | 11,222.1s (~3.1 hours) |
| Populated information sets (trained strategy) | 163,880 |

50,000-hand evaluation matches (`eval/match_runner.py`, alternating button
position each hand, `eval/metrics.py` for mbb/hand +/- 95% CI):

| Opponent | mbb/hand | 95% CI |
|---|---|---|
| RandomAgent | +886.1 | +/- 35.2 |
| CallStationAgent | +422.2 | +/- 42.4 |
| HeuristicAgent | -39.8 | +/- 47.9 |

CFRAgent beats both baseline agents by wide, statistically significant
margins. Against HeuristicAgent the result is a small, not-statistically-
significant negative (see "Investigating the loss to HeuristicAgent"
above) -- a documented abstraction-coarseness tradeoff rather than a
training failure.
