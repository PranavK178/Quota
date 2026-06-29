# Quota

Quota is a from-scratch implementation of a heads-up limit hold'em poker
agent, trained with Counterfactual Regret Minimization (CFR). It's a
solo project built to actually understand how game-theoretic poker
solvers work, rather than to build a state-of-the-art player: the game
engine, hand evaluator, hand abstraction, and CFR solver are all
original code (Python 3.11+ and NumPy only — no poker libraries, no
scikit-learn).

Status: complete — trained, evaluated, and playable from the command line.

## Why this exists

Heads-up limit hold'em is the smallest full variant of poker that's still
genuinely hard to solve, which makes it a good target for learning CFR:
the rules are simple enough to implement in an afternoon, but the game
tree is still far too large to solve exactly (see "The size problem"
below), so you have to deal with the same abstraction and approximation
tradeoffs that real poker solvers face. Kuhn poker — a tiny 3-card
toy version — is used along the way to check that the CFR implementation
itself is correct before pointing it at the much bigger real game.

## How it works, briefly

If you don't know poker or CFR, here's the short version:

- **The game engine** (`game/`) plays out hands: shuffling, dealing,
  betting (fold/call/raise), and scoring the best 5-card hand out of a
  player's 7 available cards (2 hole cards + 5 community cards).
- **The size problem**: a real hand of hold'em has an astronomical
  number of distinct situations a player could be in (roughly 3.16×10¹⁷),
  because there are so many combinations of hole cards, board cards, and
  betting sequences. No table-based algorithm can hold that many entries
  in memory, so the game first gets simplified.
- **Abstraction** (`abstraction/`) does that simplification: instead of
  treating every exact hand as unique, similar hands get grouped into
  a small number of buckets. Preflop, hands are sorted by their raw
  equity (win probability) into 8 buckets — pocket aces and pocket kings
  land in the same top bucket, for example. Postflop, hands are
  described by two features — expected win rate and its square, which
  captures how "risky" a hand is — and grouped into 20 buckets per street
  using k-means clustering, implemented from scratch. This shrinks the
  problem from ~3.16×10¹⁷ situations down to about 5.25×10⁸, which is
  small enough to actually train against.
- **CFR / CFR+** (`solver/`) is the learning algorithm. It works by
  having the agent play itself over and over, and after every hand,
  asking: "for each decision I could have made, how much better or worse
  would that have gone?" Actions that would have done better accumulate
  positive *regret*, and future strategies shift toward whatever has the
  least regret. Repeated enough times, this provably converges toward a
  Nash equilibrium — a strategy that can't be exploited by any single
  fixed counter-strategy. CFR+ is a refinement (regret floored at zero,
  alternating updates between players, more weight on later iterations)
  that converges faster in practice.
- **Agents and evaluation** (`agents/`, `eval/`) wrap the trained
  strategy into something that can actually play, and pit it against
  simple baseline opponents (a random player, a player that never folds,
  and a hand-coded equity-threshold player) over thousands of hands to
  see if the training actually produced something good.

## Quickstart

```bash
git clone <this-repo-url>
cd Quota
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt

pytest -q                          # optional: confirm everything passes

# cache/ and checkpoints/ are gitignored (regenerated, not shipped), so a
# fresh clone needs to build them once:
python3 build_preflop_equity.py     # -> cache/preflop_equity.pkl
python3 build_abstraction_cache.py  # -> cache/postflop_buckets_{1,2,3}.pkl
python3 train.py                    # trains CFR_ITERATIONS hands (config.py);
                                     # takes hours -- writes
                                     # checkpoints/final_strategy.pkl

python3 play.py                     # play one hand against the trained agent
```

`play.py` deals you two hole cards, prompts you for `fold`/`call`/`raise`
at each of your decision points, prints the board as it's revealed and
the CFR agent's actions, and reports the hand's result at showdown or
fold.

## Project layout

```
game/            engine: deck, 7-card evaluator, betting rules, GameState
abstraction/     preflop equity buckets, postflop hand-strength features,
                 from-scratch k-means, bucket caching
solver/          InfoSet, regret matching, CFR/CFR+, checkpointing,
                 strategy save/load
toy/             isolated Kuhn poker CFR (used to validate the algorithm)
agents/          CFRAgent, RandomAgent, CallStationAgent, HeuristicAgent
eval/            match runner + mbb/hand win-rate metrics
tests/           one test module per source module, pytest

train.py                     run full CFR+ training
play.py                      human-vs-CFRAgent CLI
build_preflop_equity.py      precompute preflop equity table
build_abstraction_cache.py   precompute postflop bucket models
info_set_count.py            print the abstracted game's information-set count
eval_vs_*.py                 50k-hand evaluation matches against each baseline
config.py                    all the numeric knobs (bucket counts, bet sizes,
                              CFR iterations, random seed, ...)
```

`cache/`, `checkpoints/`, and `results/` are gitignored — they hold
generated artifacts (precomputed tables, training checkpoints, and match
results), not source.

## Results

The trained agent was evaluated over 50,000 hands against each baseline
(alternating who's on the button each hand, to cancel out positional
bias), reported in mbb/hand — thousandths of a big blind per hand, the
standard poker win-rate unit — with a 95% confidence interval:

| Opponent | mbb/hand |
|---|---|
| Random actions | +886 ± 35 |
| Never folds | +422 ± 42 |
| Equity-threshold heuristic | −40 ± 48 |

Against the two simple baselines, the trained agent wins decisively and
by a wide enough margin that it's clearly not noise. Against the
hand-coded heuristic, the result is a small negative that isn't actually
distinguishable from breakeven — the confidence interval comfortably
includes zero.

That third result got investigated rather than dismissed: Kuhn poker's
known equilibrium was re-checked (still holds, so the core CFR/CFR+ code
is fine), the average regret across training was confirmed to be
decreasing the way it's supposed to (so 100,000 iterations was enough
to converge), and increasing the accuracy of the live hand-strength
estimate used during evaluation was tried as a fix — which made the
result *worse*, ruling out noise as the explanation. The most plausible
remaining cause is the abstraction itself: bucketing every postflop hand
into just 20 groups per street necessarily blurs together hands that
play differently, and a deterministic, mechanical opponent is exactly
the kind of player that can find those seams. That's a real limitation
of a fairly coarse abstraction, not a training bug — and the honest
result is more useful here than a cherry-picked one.

One other thing worth mentioning: the actual training run for these
numbers (100,000 CFR+ iterations, about 3.1 hours of compute) got killed
partway through by a background-process time limit and had to be resumed
from its last checkpoint — which is exactly what the checkpointing was
built for.

## The `history` string format

`GameState.history` records every action taken in a hand as a short
string, and it's the contract the abstraction, CFR solver, and agents
all rely on to key their lookups:

- One character per betting action: `f` = fold, `c` = call or check,
  `r` = raise.
- Streets are separated by `/`, appended the moment an action closes
  betting on the current street.
- Chance events (community cards being dealt) don't get a character —
  only betting actions appear in the string.

For example, `"rc/crc/cc/cc"` reads as: preflop raise-call (closing
preflop), a flop bet-call (closing the flop), then check-check on both
the turn and the river, ending in a showdown.
