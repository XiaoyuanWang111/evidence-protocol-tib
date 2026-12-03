"""The contrast statistic on planted worlds, with claims from the answer key: one job per world and data setting.

Per data setting (SETTINGS: default, between, het50, het50s) and seed: limits.world_rows, unchanged, with two hooks
set inside the worker process while it runs and removed afterwards: refute_rule.evaluate is contrast.evaluate_contrast
(the same grouping results plus the contrast fields, bit for bit) and limits._compact also keeps the contrast fields
(CONTRAST_FIELDS). Everything else is as in limits.py: the world of the setting, the six scripted runs, the classes
(artefact_false, clean_true, artefact_between), the claim from the answer key (refute_rule.key_effect), the gate, the
groupings (every grouping of the table, then the site decoy and random pseudo-levels with the batch sizes), B = 100.
The default table carries the six label columns of the multi setting, so the multi reading uses the default rows.

Writes OUT/<setting>/<world>/rows.json and plan.json; a world with rows.json is not run again. contrast_readout.py
reads the rows out.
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

import contextlib
import time
from multiprocessing import Pool

import common as C

import contrast as CT

SETTINGS = ("default", "between", "het50", "het50s")
SEEDS = tuple(range(9001, 9041))


# ------------------------------------------------------------------------------------------------ one world
def _compact(r: dict) -> dict:
    """limits._compact plus the contrast fields."""
    out = RN_COMPACT(r)
    for k in CT.CONTRAST_FIELDS:
        if k in r:
            out[k] = r[k]
    return out


RN_COMPACT = None


@contextlib.contextmanager
def contrast_hooks():
    """refute_rule.evaluate -> contrast.evaluate_contrast and limits._compact -> _compact, inside the block only."""
    global RN_COMPACT
    import refute_rule as RR
    import limits as RN

    ev0, comp0 = RR.evaluate, RN._compact
    RN_COMPACT = comp0
    RR.evaluate, RN._compact = CT.evaluate_contrast, _compact
    try:
        yield
    finally:
        RR.evaluate, RN._compact = ev0, comp0


def world_rows(seed: int, setting: str, B: int | None = None) -> tuple[list[dict], dict]:
    import limits as RN

    with contrast_hooks():
        return RN.world_rows(seed, setting, B)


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


def run(seeds, settings, out: Path, workers: int = 2, B: int | None = None, log=sys.stderr) -> dict:
    jobs = [(int(s), st, str(out), B) for s in seeds for st in settings]
    jobs.sort(key=lambda j: j[1] != "default")       # the slow default worlds (nine groupings) first
    t0 = time.time()
    res = []
    with Pool(max(1, int(workers))) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), start=1):
            res.append(r)
            if log is not None and (i % 10 == 0 or i == len(jobs)):
                print(f"contrast rule from the key: {i} of {len(jobs)} worlds, {time.time() - t0:.0f} s", file=log, flush=True)
    return {"jobs": len(res), "skipped": sum(1 for r in res if r.get("skipped")), "seconds": round(time.time() - t0, 1)}


def summary(out: Path) -> dict:
    doc: dict = {}
    for p in sorted(Path(out).glob("*/*/rows.json")):
        d = doc.setdefault(p.parent.parent.name, {"worlds": 0, "status": {}})
        d["worlds"] += 1
        for r in C.read_json(p):
            k = f"{r['class']}:{r['status']}"
            d["status"][k] = d["status"].get(k, 0) + 1
    return doc
