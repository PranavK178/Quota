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
