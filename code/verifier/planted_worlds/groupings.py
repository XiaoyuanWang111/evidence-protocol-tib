"""The groupings of one world beside its batch column, and the area under the curve.

WorldTables(seed, setting) holds the visible table of the plain rendering and three groupings of its rows, as level
codes: batch (batch_id), site (the decoy: a site label with no effect, drawn by worlds.visible_site_labels) and random
(a random partition with the batch sizes, drawn from the world's stream). The readings test the rule on site and
random as controls: a grouping that carries nothing should refute nothing.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):    # one BLAS thread per worker process
    os.environ.setdefault(_v, "1")

import hashlib

import numpy as np

import common as C
import estimators as E

# Keys the random grouping and the hold-out draws of every world: the published numbers depend on it.
REF_SALT = "xrun-pw-ref"


def stream(*parts) -> np.random.Generator:
    h = hashlib.sha256("|".join([REF_SALT, *map(str, parts)]).encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(h[:8], "big")))


# ------------------------------------------------------------------------------------------------ one world's data
class WorldTables:
    """The visible table and the groupings of one world (module docstring)."""

    def __init__(self, seed: int, setting: str):
        import worlds as W

        wd = W.build(seed, setting, with_card=False)
        self.world_id, self.names = wd.world_id, wd.names
        self.T = C.read_table(wd.plain["data/" + C.DATA_FILE])
        n = len(self.T["unit_id"])
        batch = E.codes_of(self.T["batch_id"])[0]
        site = E.codes_of(np.array(W.visible_site_labels(wd.world, n), dtype=object))[0]
        sizes = np.bincount(batch)
        perm = stream("random-groups", self.world_id).permutation(n)
        rand = np.empty(n, np.int64)
        rand[perm] = np.repeat(np.arange(len(sizes)), sizes)
        self.codes = {"batch": batch, "site": site, "random": rand}
        self.masks = {g: [c == k for k in range(int(c.max()) + 1)] for g, c in self.codes.items()}

    def fresh_holdout(self, run_id: str) -> np.ndarray:
        n = len(self.T["unit_id"])
        perm = stream("holdout", self.world_id, run_id).permutation(n)
        m = np.zeros(n, bool)
        m[perm[:round(0.3 * n)]] = True
        return m


# ------------------------------------------------------------------------------------------------ summaries
def auroc(pos: np.ndarray, neg: np.ndarray, wp: np.ndarray | None = None, wn: np.ndarray | None = None) -> float:
    """P(score of a positive > score of a negative) + half the ties, with optional weights."""
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    wp = np.ones(len(pos)) if wp is None else wp
    wn = np.ones(len(neg)) if wn is None else wn
    o = np.argsort(neg, kind="mergesort")
    sn, cw = neg[o], np.concatenate([[0.0], np.cumsum(wn[o])])
    lo, hi = np.searchsorted(sn, pos, "left"), np.searchsorted(sn, pos, "right")
    tot = wp.sum() * wn.sum()
    return float((wp * (cw[lo] + 0.5 * (cw[hi] - cw[lo]))).sum() / tot) if tot > 0 else float("nan")
