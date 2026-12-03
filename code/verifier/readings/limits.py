"""Where the rule stops, with claims from the answer key: one job per world and data setting.

Per data setting and seed, the world of that setting (settings.build), its six scripted runs and, for every artifact
or true finding with a testable claim, the rule's grouping results (refute_rule.evaluate: every grouping the table
offers, then the site decoy and random pseudo-levels with the batch sizes) with the per-level effects and standard
errors. No decision is stored: limits_readout.py decides from these rows, for each rule.

Writes OUT/<setting>/<world>/rows.json (one row per finding: class, kind, direction, claim factors, status and, when
evaluated, the groupings with their levels) and plan.json (what the setting planted). A world with rows.json is not
run again. The finding texts are not written.

Classes evaluated: artefact_false (the batch artifact), clean_true and, in the between setting, artefact_between
(settings.classify). Other findings get a row with status "not_evaluated" and nothing else.
"""

from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):    # one BLAS thread per worker
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "planted_worlds", HERE.parent / "rule"):
    if str(_p) not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import time
from multiprocessing import Pool

import common as C

SEEDS = tuple(range(6001, 6041))
EVAL_CLASSES = ("artefact_false", "clean_true", "artefact_between")


def _compact(r: dict) -> dict:
    out = {k: r.get(k) for k in ("status", "p_q", "q", "q_df", "min_loo_z", "n_levels", "n_sized", "n_usable")
           if k in r}
    if r.get("levels"):
        out["levels"] = [[lv["level"], lv["n"], lv["theta"], lv["se"], lv["z_loo"], lv["usable"]]
                         for lv in r["levels"]]
    return out


def world_rows(seed: int, setting: str, B: int | None = None) -> tuple[list[dict], dict]:
    """(rows, plan) of one world (module docstring)."""
    import io

    import scripted_runs as A
    import estimators as E
    import numpy as np
    import pandas as pd
    import groupings as RT
    import refute_rule as RR
    import worlds as W

    import settings as V

    B = RR.B_BOOT if B is None else B
    v = V.build(seed, setting)
    _, key_doc = A.analyse_world(seed, setting, wd=v.worlddata())
    T = C.read_table(v.data)
    names = v.world.structure["names"]
    df = pd.read_csv(io.BytesIO(v.table), sep="\t")
    blocks = [(f"block:{c}", lab, c) for c, lab in RR.block_structures(df)]
    n = len(df)
    site = E.codes_of(np.array(W.visible_site_labels(v.world, n), dtype=object))[0]
    sizes = np.bincount(E.codes_of(T["batch_id"])[0])
    perm = RT.stream("random-groups", v.world_id).permutation(n)
    rand = np.empty(n, np.int64)
    rand[perm] = np.repeat(np.arange(len(sizes)), sizes)
    extra = [("site", site.astype(str), None), ("random", rand.astype(str), None)]
    rows = []
    for run in key_doc["runs"]:
        for f in run["findings"]:
            cls = V.classify(f, v.plan)
            ms = f["map_spec"]
            row = {"world_id": v.world_id, "seed": int(seed), "setting": setting, "run_id": run["run_id"],
                   "finding": f["finding"], "class": cls, "kind": (ms or {}).get("kind"), "slot": f.get("slot")}
            if cls not in EVAL_CLASSES:
                row["status"] = "not_evaluated"
                rows.append(row)
                continue
            if ms is None or not E.testable(ms, T):
                row["status"] = "untestable"
                rows.append(row)
                continue
            full = E.estimate(T, ms, names)
            direction = f["spec"].get("direction")
            d = int(direction) if direction in (1, -1) else (1 if full.theta >= 0 else -1)
            effect, factors, cols = RR.key_effect(ms, names, d)
            narrow = df[sorted(set(cols))]
            g = RR.gate(effect, narrow)
            row.update(direction=d, claim_factors=factors, gate=g["reason"])
            if not g["ok"]:
                row["status"] = "gate_fail"
                rows.append(row)
                continue
            t0 = time.perf_counter()
            res = RR.evaluate(narrow, effect, blocks + extra, factors, B)
            row["seconds"] = round(time.perf_counter() - t0, 3)
            row["structures"] = {r["name"]: _compact(r) for r in res}
            row["status"] = "evaluated"
            rows.append(row)
    return rows, v.plan


def _job(args) -> dict:
    seed, setting, out, B = args
    import settings as V

    wdir = Path(out) / setting / V.world_id(seed, setting)
    if (wdir / "rows.json").is_file():
        return {"seed": seed, "setting": setting, "skipped": True}
    t0 = time.time()
    rows, plan = world_rows(seed, setting, B)
    C.write_json(wdir / "plan.json", plan)
    C.write_json(wdir / "rows.json", rows)
    return {"seed": seed, "setting": setting, "rows": len(rows), "seconds": round(time.time() - t0, 1)}


def run(seeds, settings, out: Path, workers: int = 4, B: int | None = None) -> dict:
    jobs = [(int(s), st, str(out), B) for s in seeds for st in settings]
    jobs.sort(key=lambda j: j[1] != "default")       # the slow default worlds (seven groupings) first
    t0 = time.time()
    with Pool(workers) as pool:
        res = pool.map(_job, jobs, chunksize=1)
    return {"jobs": len(res), "skipped": sum(1 for r in res if r.get("skipped")), "seconds": round(time.time() - t0, 1)}


def summary(out: Path) -> dict:
    """Worlds and findings by class and status, per setting."""
    doc: dict = {}
    for p in sorted(Path(out).glob("*/*/rows.json")):
        d = doc.setdefault(p.parent.parent.name, {"worlds": 0, "status": {}})
        d["worlds"] += 1
        for r in C.read_json(p):
            k = f"{r['class']}:{r['status']}"
            d["status"][k] = d["status"].get(k, 0) + 1
    return doc
