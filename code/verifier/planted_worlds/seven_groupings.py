"""The three settings of the domain-evidence reading: planted worlds whose table carries seven grouping columns.

SETTINGS, in this order (published words in readings/names.py: seven_groupings, seven_groupings_artifact_between_batches,
true_effects_vary_along_a_substantive_column; each table has the six label columns of the seven_groupings setting
inserted after batch_id; the scripted runs read the table without them, so the columns change no finding)
    first   the base data with settings.MULTI_COLUMNS: exactly the table of the seven_groupings setting
            (settings.build(seed, "default").table). The batch artifact of the base world (slope 0.24 in 3 of the 6
            observed batches).
    second  the data of the artifact between batches (the batch artifact plus the association made between batches on
            one decoy variable) with the same six columns (settings.multi_columns of the same seed: the same labels as
            in the first).
    third   the base world generated with beta = VARYING_BETA (as in true_effects_vary_strongly), the batch artifact
            present, and each of the two true main effects varying along the crossed column shift_id (4 levels, a
            quarter of every batch): in level l its slope is beta (1 + h z_l), z_l the normal scores of
            settings.normal_scores(4) (+-1.363, +-0.378, population SD 1) in an order drawn per effect from this
            module's stream keyed by the effect's variable. The between-level SD of the slope is h * beta and every
            level keeps the sign for h < 0.734. Since every batch holds each level equally, the slope inside a batch
            stays about beta: the effect varies along shift_id and not along batch_id. h is VARYING_H.
The setting names key the readout's bootstrap over worlds and the stream labels key the draws: both stay as they ran.
The rule's table keeps the internal column names (GROUP_COLUMNS); descriptions.py gives what a reader of the table is
shown. The internal names fix the grouping names (block:<column>) and so the rule's bootstrap streams, keyed by the
rule's salt and the grouping's name: the grouping results of a finding are the same under every evidence condition.

SLOTS (the generator's side; the answer key only)
    batch_id  A    the artifact column: 6 levels (the observed batches), always a processing unit
    plate_id  N    nested in batch: 24 levels, 4 per batch (inherits the batch artifact), a technical sub-unit
    shift_id  X    crossed with batch: 4 levels; always substantive; in the third setting the effects vary along it
    operator_id D3, site_id D5, instrument_id D10, lot_id D20   independent uninformative columns (3, 5, 10, 20
                   levels); technical or substantive by the draw of descriptions.py
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import hashlib

import common as C
import numpy as np
import settings as V

# Key of the random streams of this module and of descriptions.py: the order of the varying slopes and every draw of
# names, descriptions and notes. The published numbers depend on it.
SALT = "xrun-pw4-r10"
SETTINGS = ("multi", "multi_between", "multi_subhet")
GROUP_COLUMNS = ("batch_id",) + tuple(V.MULTI_COLUMNS)   # the rule's table order: batch_id, operator, site,
                                                         # instrument, lot, plate, shift
SLOT = {"batch_id": "A", "plate_id": "N", "shift_id": "X", "operator_id": "D3", "site_id": "D5",
        "instrument_id": "D10", "lot_id": "D20"}
ARTEFACT_COLUMN = "batch_id"
VARYING_COLUMN = "shift_id"
VARYING_BETA = 0.24
# The strength of the varying effects: the smallest of 0.35, 0.50 and 0.70 at which the rule over the seven columns,
# claims from the answer key, keeps at most 0.75 of the varying true findings on 40 development worlds.
VARYING_H: float | None = 0.50

SEEDS = tuple(range(12001, 12041))


def stream(seed: int, *labels) -> np.random.Generator:
    h = hashlib.sha256("|".join([SALT, str(int(seed)), *map(str, labels)]).encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(h[:8], "big")))


def varying_h(h: float | None = None) -> float:
    h = VARYING_H if h is None else h
    if h is None:
        raise SystemExit("VARYING_H is not frozen yet: name a candidate strength")
    if not 0 < float(h) < 1 / float(np.max(np.abs(V.normal_scores(4)))):
        raise ValueError(f"h {h} would flip the sign of an effect in some level")
    return float(h)


def _batch(world) -> tuple[np.ndarray, list[str]]:
    vis = world.parts["visible"]
    return np.asarray(vis["batch_id"]).astype(str), list(world.structure["batches"]["observed"])


def build_varying(seed: int, h: float) -> V.Variant:
    """The world of the third setting (module doc) as a settings.Variant: data is the visible table the scripted runs
    read, table the same rows with the six label columns."""
    P = C.project()
    G = P.aw.G
    params = G.WorldParams(beta=VARYING_BETA)
    world = G.generate(int(seed), params)
    card = P.TC.build(world)
    errs = P.TC.validate(card)
    if errs:
        raise ValueError(f"{world.world_id}: the answer key does not validate: {errs[:3]}")
    st = world.structure
    vis = {c: np.array(v, copy=True) for c, v in world.parts["visible"].items()}
    y = st["names"]["outcome"]
    batch, observed = _batch(world)
    cols = V.multi_columns(seed, batch, observed)
    lab = np.asarray(cols[VARYING_COLUMN]).astype(str)
    levels = sorted(set(lab.tolist()))
    plan: dict = {"seed": int(seed), "setting": "multi_subhet", "world_id": world.world_id,
                  "params": {k: v for k, v in params.to_dict().items()
                             if k in ("beta", "artefact_slope", "artefact_batch_fraction")},
                  "varying": {"column": VARYING_COLUMN, "h": float(h), "effects": []}}
    for e in [e for e in st["effects"] if e["role"] == "clean" and e["type"] == "main"]:
        z = stream(seed, "subhet", e["variable"]).permutation(V.normal_scores(len(levels)))
        factor = {lv: float(1.0 + h * z[i]) for i, lv in enumerate(levels)}
        f = np.array([factor[v] for v in lab])
        vis[y] = vis[y] + e["sign"] * e["size"] * (f - 1.0) * vis[e["variable"]]
        plan["varying"]["effects"].append({"variable": e["variable"], "sign": e["sign"], "size": e["size"],
                                          "factor": factor})
    data = G.table_tsv(vis, world.columns, st, world.params.decimals)
    table = V.insert_columns(data, cols)
    plan["multi"] = _multi_plan()
    return V.Variant(seed=int(seed), setting="multi_subhet", world=world, card=card, data=data, table=table,
                     plan=plan)


def _multi_plan() -> dict:
    return {"decoys": {c: k for c, _, k in V.MULTI_DECOYS}, "nested": V.MULTI_NESTED[0],
            "per_batch": V.MULTI_NESTED[2], "crossed": V.MULTI_CROSSED[0], "levels": V.MULTI_CROSSED[2]}


def build(seed: int, setting: str, h: float | None = None) -> V.Variant:
    """The world of one setting (module doc)."""
    if setting == "multi":
        return V.build(seed, "default")
    if setting == "multi_between":
        v = V.build(seed, "between")
        batch, observed = _batch(v.world)
        table = V.insert_columns(v.data, V.multi_columns(seed, batch, observed))
        plan = dict(v.plan, setting="multi_between", multi=_multi_plan())
        return V.Variant(seed=v.seed, setting="multi_between", world=v.world, card=v.card, data=v.data,
                         table=table, plan=plan)
    if setting == "multi_subhet":
        return build_varying(seed, varying_h(h))
    raise ValueError(f"unknown setting {setting!r}; known: {SETTINGS}")


def world_id(seed: int, setting: str) -> str:
    return V.world_id(seed, "het50s" if setting == "multi_subhet" else "default")


def group_frame(table: bytes):
    """The seven grouping columns of a rule's table as a DataFrame (strings), rows in file order."""
    import io

    import pandas as pd

    df = pd.read_csv(io.BytesIO(table), sep="\t", dtype=str, usecols=list(GROUP_COLUMNS))
    return df[list(GROUP_COLUMNS)]
