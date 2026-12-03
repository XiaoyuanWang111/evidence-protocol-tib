"""The rule on fresh planted worlds with claims from the answer key: one job per world and setting.

Per setting and seed the world is generated (worlds.build), its six scripted runs written
(scripted_runs.analyse_world) and, for every finding with a testable claim, the rule run on the effect built from the
answer key (refute_rule.key_effect) over the groupings the data offer, the site decoy and random pseudo-levels with
the batch sizes. Writes OUT/fresh_worlds/<setting>/<world>/{runs,key,rows}.json; a world with rows.json is not run
again. fresh_worlds_readout.py reads the rows out; reproduce.py runs both.
"""

from __future__ import annotations

import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "planted_worlds", HERE.parent / "rule"):
    if str(_p) not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import common as C

DEFAULT_RUN_OUT = C.DEFAULT_OUT


# ------------------------------------------------------------------------------------------------ one world
def _world_job(args) -> dict:
    seed, setting, out = args
    import io

    import pandas as pd

    import scripted_runs as A
    import findings as BU
    import estimators as E
    import groupings as RT
    import refute_rule as RR
    import worlds as W

    wd = W.build(seed, setting)
    wdir = Path(out) / "fresh_worlds" / setting / wd.world_id
    if (wdir / "rows.json").is_file():
        return {"world": wd.world_id, "setting": setting, "skipped": True}
    runs_doc, key_doc = A.analyse_world(seed, setting, wd=wd)
    wr = BU.from_scripted(runs_doc, key_doc)
    wt = RT.WorldTables(seed, setting)
    df = pd.read_csv(io.BytesIO(wd.plain["data/" + C.DATA_FILE]), sep="\t")
    blocks = [(f"block:{c}", lab, c) for c, lab in RR.block_structures(df)]
    extra = [("site", wt.codes["site"].astype(str), None), ("random", wt.codes["random"].astype(str), None)]
    rows = []
    for rid, fs in wr.runs:
        for f in fs:
            ms = f.map_spec
            row = {"world_id": wr.world_id, "seed": seed, "setting": setting, "run_id": rid, "finding": f.finding,
                   "kind": ms.get("kind") if ms else None}
            if ms is None or not E.testable(ms, wt.T):
                row["status"] = "untestable"
                rows.append(row)
                continue
            full = E.estimate(wt.T, ms, wt.names)
            d = int(f.direction) if f.direction in (1, -1) else (1 if full.theta >= 0 else -1)
            effect, factors, cols = RR.key_effect(ms, wt.names, d)
            narrow = df[sorted(set(cols) | {"batch_id"})]
            g = RR.gate(effect, narrow)
            row.update(direction=d, claim_factors=factors, gate=g["reason"])
            if not g["ok"]:
                row["status"] = "gate_fail"
                rows.append(row)
                continue
            t0 = time.perf_counter()
            res = RR.evaluate(narrow, effect, blocks + extra, factors)
            row["seconds"] = round(time.perf_counter() - t0, 3)
            row["structures"] = {r["name"]: {k: r.get(k) for k in ("status", "p_q", "q", "q_df", "min_loo_z",
                                                                    "n_usable")} for r in res}
            row["status"] = "evaluated"
            rows.append(row)
    C.write_json(wdir / "runs.json", runs_doc)
    C.write_json(wdir / "key.json", key_doc)
    C.write_json(wdir / "rows.json", rows)
    return {"world": wd.world_id, "setting": setting, "findings": len(rows)}


def run_fresh_worlds(seeds, settings, out: Path, workers: int = 3) -> dict:
    jobs = [(s, st, str(out)) for st in settings for s in seeds]
    with Pool(workers) as pool:
        res = pool.map(_world_job, jobs, chunksize=1)
    return {"settings": settings, "worlds": len(seeds), "jobs": len(res),
            "skipped": sum(1 for r in res if r.get("skipped"))}


# ------------------------------------------------------------------------------------------------ summary
def summary(out: Path) -> dict:
    """Counts of findings by status per setting."""
    out = Path(out)
    doc: dict = {}
    for p in sorted((out / "fresh_worlds").glob("*/*/rows.json")):
        st = p.parent.parent.name
        d = doc.setdefault("fresh_worlds", {}).setdefault(st, {"worlds": 0, "status": {}})
        d["worlds"] += 1
        for r in C.read_json(p):
            d["status"][r["status"]] = d["status"].get(r["status"], 0) + 1
    return doc
