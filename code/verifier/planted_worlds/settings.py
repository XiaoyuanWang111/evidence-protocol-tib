"""The settings of the planted worlds: each departs in one way from the base world. The generator is used unchanged;
a setting is a parameter override or a change of the generated visible table, drawn per world from its own streams
sha256(SALT|<seed>|<labels>). The published name of each setting is in readings/names.py.

DATA SETTINGS (one visible table each; DATA_SETTINGS)
    default, slope012, slope036, aff1, aff5
                common.SETTINGS unchanged (the batch artifact: slope 0.24 in 3 of the 6 observed batches in the
                default). The default table also carries the label columns of MULTI_COLUMNS, which only the rule sees;
                read with them it is the setting multi.
    het25, het50
                default, but each of the two clean main effects varies between the six observed batches: in batch b
                its slope is beta * (1 + h * z_b), h = 0.25 or 0.50, beta = 0.12. z_b are the normal scores
                Phi^-1((i - 0.5) / 6), scaled to a population SD of exactly 1 (+-1.542, +-0.751, +-0.234), in an order
                drawn per effect: the between-batch SD of the slope is exactly h * beta and every batch keeps the
                sign (the smallest factor is 0.23 at h = 0.50).
    het50s      het50 with beta = 0.24: the same relative spread, twice the absolute spread (between-batch SD 0.12,
                as large as that of the default artifact's slopes 0.24 / 0)
    between     default plus a between-batch artifact on one decoy variable v (drawn per world): in observed batch b
                v is shifted by tau * z_b and the outcome by sign * kappa * tau * z_b (z_b as above, its own order;
                tau = 1.0, kappa = 0.24). Inside a batch v and the outcome stay unrelated; pooled over the batches the
                expected slope is kappa * tau^2 / (1 + tau^2) = 0.12, the default artifact's pooled slope. A claim of
                an association of the outcome with v in the planted direction is class artefact_between.
MULTI_COLUMNS (in the default table, after batch_id; the scripted runs see the table without them, so the default and
multi readings share their findings)
    operator_id 3, site_id 5, instrument_id 10, lot_id 20 levels
                independent decoys: near-equal level sizes (hamilton), a random arrangement per column
    plate_id    nested in batch: every observed batch split into 4 near-equal plates (24 levels of about 50 units);
                plates inherit the batch artifact
    shift_id    crossed with batch: 4 levels, near-equal within every batch (each level holds a quarter of each batch)
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import hashlib
from dataclasses import dataclass

import common as C
import numpy as np
import worlds as W

# Keys the streams of every setting's draws (the shifted variable, the label columns, the orders of z_b): the
# published numbers depend on it.
SALT = "xrun-pw2"
DATA_SETTINGS = ("default", "slope012", "slope036", "aff1", "aff5", "het25", "het50", "het50s", "between")
READ_SETTINGS = ("default", "multi", "slope012", "slope036", "aff1", "aff5", "het25", "het50", "het50s", "between")
HET = {"het25": 0.25, "het50": 0.50, "het50s": 0.50}
PARAM_OVERRIDES = {"het50s": {"beta": 0.24}}
BETWEEN_TAU, BETWEEN_KAPPA = 1.0, 0.24
MULTI_DECOYS = (("operator_id", "o", 3), ("site_id", "s", 5), ("instrument_id", "i", 10), ("lot_id", "l", 20))
MULTI_NESTED = ("plate_id", "p", 4)        # plates per observed batch
MULTI_CROSSED = ("shift_id", "t", 4)
MULTI_COLUMNS = tuple(c for c, _, _ in MULTI_DECOYS) + (MULTI_NESTED[0], MULTI_CROSSED[0])
ARTEFACT_BETWEEN = "artefact_between"


def stream(seed: int, *labels) -> np.random.Generator:
    h = hashlib.sha256("|".join([SALT, str(int(seed)), *map(str, labels)]).encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(h[:8], "big")))


def params_for(setting: str):
    """WorldParams of a data setting: common.SETTINGS as they are; the others on the defaults with PARAM_OVERRIDES."""
    if setting in C.SETTINGS:
        return C.params_for(setting)
    if setting not in DATA_SETTINGS:
        raise ValueError(f"unknown setting {setting!r}; known: {DATA_SETTINGS}")
    return C.project().aw.G.WorldParams(**PARAM_OVERRIDES.get(setting, {}))


def world_id(seed: int, setting: str = "default") -> str:
    G = C.project().aw.G
    p = params_for(setting)
    return G.world_id_for(int(seed), G.validate_params(p, int(seed)))


def normal_scores(k: int) -> np.ndarray:
    """Phi^-1((i - 0.5) / k), i = 1..k, scaled to population SD 1."""
    from scipy.stats import norm

    q = norm.ppf((np.arange(k) + 0.5) / k)
    return q / np.sqrt(np.mean(q * q))


@dataclass
class Variant:
    seed: int
    setting: str
    world: object          # make_world.World of the setting's parameters
    card: dict             # its answer key (validated): the labeller's truth
    data: bytes            # the visible table the scripted runs see (TSV)
    table: bytes           # the table the rule sees (data, plus MULTI_COLUMNS in the default setting)
    plan: dict             # what the setting planted

    @property
    def world_id(self) -> str:
        return self.world.world_id

    def worlddata(self) -> W.WorldData:
        """A worlds.WorldData holding the setting's visible table (what scripted_runs.analyse_world reads)."""
        return W.WorldData(seed=self.seed, setting=self.setting, world=self.world,
                           plain={"data/" + C.DATA_FILE: self.data}, card=self.card)


def _clean_effects(st: dict) -> list[dict]:
    return [e for e in st["effects"] if e["role"] == "clean" and e["type"] == "main"]


def _balanced(n: int, k: int, rng: np.random.Generator) -> np.ndarray:
    """Level codes 0..k-1 for n units, near-equal sizes (hamilton), in a random arrangement."""
    counts = C.project().aw.M.hamilton(int(n), [1.0] * k)
    return np.repeat(np.arange(k), counts)[rng.permutation(int(n))]


def multi_columns(seed: int, batch: np.ndarray, observed: list[str]) -> dict:
    """{column: labels in row order} of MULTI_COLUMNS."""
    n = len(batch)
    out = {}
    for name, prefix, k in MULTI_DECOYS:
        codes = _balanced(n, k, stream(seed, "multi", name))
        w = len(str(k))
        out[name] = np.array([f"{prefix}{c + 1:0{w}d}" for c in codes], dtype=object)
    for (name, prefix, k), nested in ((MULTI_NESTED, True), (MULTI_CROSSED, False)):
        lab = np.empty(n, dtype=object)
        for bi, b in enumerate(observed):
            idx = np.flatnonzero(batch == b)
            codes = _balanced(len(idx), k, stream(seed, "multi", name, b))
            if nested:
                lab[idx] = [f"{prefix}{bi * k + c + 1:02d}" for c in codes]
            else:
                lab[idx] = [f"{prefix}{c + 1}" for c in codes]
        out[name] = lab
    return out


def insert_columns(tsv: bytes, cols: dict) -> bytes:
    """The table with the label columns inserted after batch_id (rows in the same order)."""
    lines = tsv.decode("utf-8").rstrip("\n").split("\n")
    header = lines[0].split("\t")
    if header[:2] != ["unit_id", "batch_id"]:
        raise ValueError("not a plain PW table")
    names = list(cols)
    out = ["\t".join(header[:2] + names + header[2:])]
    for i, ln in enumerate(lines[1:]):
        a = ln.split("\t", 2)
        out.append("\t".join(a[:2] + [str(cols[c][i]) for c in names] + a[2:]))
    return ("\n".join(out) + "\n").encode("utf-8")


def build(seed: int, setting: str = "default") -> Variant:
    """The world of one data setting (module docstring)."""
    if setting not in DATA_SETTINGS:
        raise ValueError(f"unknown data setting {setting!r}; known: {DATA_SETTINGS}")
    P = C.project()
    G = P.aw.G
    world = G.generate(int(seed), params_for(setting))
    card = P.TC.build(world)
    errs = P.TC.validate(card)
    if errs:
        raise ValueError(f"{world.world_id}: the answer key does not validate: {errs[:3]}")
    st = world.structure
    vis = {c: np.array(v, copy=True) for c, v in world.parts["visible"].items()}
    y = st["names"]["outcome"]
    batch = np.asarray(vis["batch_id"]).astype(str)
    observed = list(st["batches"]["observed"])
    plan: dict = {"seed": int(seed), "setting": setting, "world_id": world.world_id,
                  "params": {k: v for k, v in params_for(setting).to_dict().items()
                             if k in ("beta", "artefact_slope", "artefact_batch_fraction")}}
    if setting in HET:
        h = HET[setting]
        plan["het"] = {"h": h, "effects": []}
        for e in _clean_effects(st):
            z = stream(seed, "het", e["variable"]).permutation(normal_scores(len(observed)))
            factor = {b: float(1.0 + h * z[i]) for i, b in enumerate(observed)}
            f = np.array([factor[b] for b in batch])
            vis[y] = vis[y] + e["sign"] * e["size"] * (f - 1.0) * vis[e["variable"]]
            plan["het"]["effects"].append({"variable": e["variable"], "sign": e["sign"], "size": e["size"],
                                           "factor": factor})
    if setting == "between":
        decoys = sorted(v for v, r in st["roles"]["continuous"].items() if r == "decoy")
        r = stream(seed, "between")
        v = decoys[int(r.integers(len(decoys)))]
        sign = 1 if r.random() < 0.5 else -1
        z = r.permutation(normal_scores(len(observed)))
        mu = {b: float(BETWEEN_TAU * z[i]) for i, b in enumerate(observed)}
        m = np.array([mu[b] for b in batch])
        vis[v] = vis[v] + m
        vis[y] = vis[y] + sign * BETWEEN_KAPPA * m
        plan["between"] = {"variable": v, "sign": sign, "tau": BETWEEN_TAU, "kappa": BETWEEN_KAPPA, "shift": mu}
    data = G.table_tsv(vis, world.columns, st, world.params.decimals)
    table = data
    if setting == "default":
        cols = multi_columns(seed, batch, observed)
        table = insert_columns(data, cols)
        plan["multi"] = {"decoys": {c: k for c, _, k in MULTI_DECOYS}, "nested": MULTI_NESTED[0],
                         "per_batch": MULTI_NESTED[2], "crossed": MULTI_CROSSED[0], "levels": MULTI_CROSSED[2]}
    return Variant(seed=int(seed), setting=setting, world=world, card=card, data=data, table=table, plan=plan)


def classify(f: dict, plan: dict) -> str:
    """The class a finding is read under: the labeller's class (truth.py), except in the between setting, where a
    claim of an association of the outcome with the shifted variable in the planted direction is artefact_between."""
    b = plan.get("between")
    ms = f.get("map_spec") or {}
    if (b and ms.get("kind") in ("association", "within_group") and ms.get("response") == "outcome"
            and ms.get("polarity") != "null" and ms.get("predictor") == b["variable"]
            and (f.get("spec") or {}).get("direction") == b["sign"]):
        return ARTEFACT_BETWEEN
    return f["class"]
