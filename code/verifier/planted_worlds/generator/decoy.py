"""The site decoy of a world: a grouping of the visible rows into N_LEVELS sites with no effect, drawn from the
world's own stream. The readings use it as a control grouping (groupings.WorldTables, worlds.visible_site_labels).
"""

from __future__ import annotations

import hashlib

N_LEVELS = 6        # the site levels, as many as the observed batches (WorldParams.n_observed_batches)
JITTER = 0.2        # level weights 1 +- 0.2, as the batch sizes (WorldParams.batch_size_jitter)
# The name of the decoy's stream, and with "aw1-pw" the material of its seed: the published numbers depend on both.
STREAM = "expD-disguise"


def disguise_stream(seed: int, world: str):
    """make_world.stream(seed, STREAM, world), written out."""
    import numpy as np

    material = "|".join(["aw1-pw", str(int(seed)), STREAM, str(world)]).encode()
    return np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(material).digest()[:8], "big")))


def hamilton(total: int, weights) -> list[int]:
    """mechanisms.hamilton, written out: the largest-remainder allocation of total over the weights (ties to the
    earlier index); sums to total."""
    import numpy as np

    w = np.asarray(weights, dtype=float)
    if total < 0 or w.size == 0 or np.any(w <= 0):
        raise ValueError("hamilton needs a non-negative total and positive weights")
    quotas = total * w / w.sum()
    base = np.floor(quotas).astype(int)
    rem = total - int(base.sum())
    order = sorted(range(len(w)), key=lambda i: (-(quotas[i] - base[i]), i))
    for i in order[:rem]:
        base[i] += 1
    return [int(x) for x in base]


def site_draw(seed: int, world: str, n: int) -> dict:
    """{"weights", "counts", "labels"} of the decoy for n visible rows (labels in the file's row order)."""
    rng = disguise_stream(seed, world)
    weights = [1.0 + JITTER * (2.0 * float(rng.random()) - 1.0) for _ in range(N_LEVELS)]
    counts = hamilton(int(n), weights)
    pool = [f"s{k + 1}" for k in range(N_LEVELS) for _ in range(counts[k])]
    perm = rng.permutation(int(n))
    return {"weights": weights, "counts": counts, "labels": [pool[int(j)] for j in perm.tolist()]}
