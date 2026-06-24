NUM_PREFLOP_BUCKETS = 8
NUM_POSTFLOP_BUCKETS = 20
MAX_RAISES_PER_STREET = 4
SMALL_BET = 2
BIG_BET = 4
SMALL_BLIND = 1
BIG_BLIND = 2
CFR_ITERATIONS = 100_000
CHECKPOINT_EVERY = 5_000
RANDOM_SEED = 42

# Postflop abstraction: how many random (hole, board) samples to draw per
# street when building the k-means bucket model, how many Monte Carlo
# rollouts to spend per sample's hand_strength_features, and how many
# Lloyd's-algorithm iterations to run.
POSTFLOP_ABSTRACTION_SAMPLES = 500
POSTFLOP_ABSTRACTION_ROLLOUTS = 200
KMEANS_ITERS = 50

# CFR chance nodes: enumerate every possible card deal (weighted by its
# probability) only when there are at most this many; otherwise sample one
# realization. Full-tree enumeration of e.g. C(48,3) flops is intractable,
# so in practice every street samples.
CFR_CHANCE_ENUMERATE_THRESHOLD = 5

# Rollouts spent on a *live* (cache-miss) postflop bucket lookup during CFR
# training itself. Kept much smaller than POSTFLOP_ABSTRACTION_ROLLOUTS
# (used once, offline, to build the reference cache) because vanilla CFR's
# full action-tree recursion calls this on the hot path many times per
# training iteration; a coarser live estimate is an acceptable tradeoff.
CFR_LIVE_ROLLOUTS = 20
