"""The key side of the domain-evidence reading: per setting and seed, the grouping results of every scored finding,
claims from the answer key (no model, CPU only).

Per setting of seven_groupings.SETTINGS and seed: limits.world_rows, unchanged, run with three hooks set inside the
worker while it runs and removed afterwards:
    - settings.build(seed, setting) returns seven_groupings.build(seed, setting, h) for the three settings (the other
      settings pass through), so the world, its six scripted runs, the classes and the claims from the answer key are
      those of limits.py on the world with seven grouping columns;
    - settings.classify records each finding's claim map (map_spec) in call order (one call per row), so that every
      row can carry the relation it states (kind, response, predictor);
    - refute_rule.evaluate is contrast.evaluate_contrast and limits._compact keeps the contrast fields
      (contrast_from_key.contrast_hooks), as in the contrast rule's reading from the key.
Everything else is as in limits.py and contrast_from_key.py: the classes artefact_false, clean_true and
artefact_between (the second setting), the gate, the groupings (every grouping column of the rule's table: batch_id and
the six label columns, under their internal names; then the site decoy and random pseudo-levels with the batch sizes),
B = 100, the bootstrap stream of a grouping keyed by the rule's salt and its name. In the third setting a clean_true
row whose predictor is one of the two effects made to vary along shift_id, with the outcome as response, carries
"varying": true.

Writes OUT/<label>/<world>/rows.json and plan.json, label = the setting, for the third with _h<h> appended (the
strength in the folder name). A world with rows.json is not run again.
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

import seven_groupings as RW


def label_of(setting: str, h: float | None) -> str:
    return f"{setting}_h{float(h)}" if setting == "multi_subhet" else setting


def parse_label(label: str) -> tuple[str, float | None]:
    if label.startswith("multi_subhet_h"):
        return "multi_subhet", float(label[len("multi_subhet_h"):])
    if label not in RW.SETTINGS:
        raise ValueError(f"not a key-side folder label: {label!r}")
    return label, None


# ------------------------------------------------------------------------------------------------ one world
@contextlib.contextmanager
def domain_hooks(h: float | None):
    """settings.build and settings.classify as the module doc says, inside the contrast hooks."""
    import contrast_from_key as P
    import settings as V

    build0, classify0 = V.build, V.classify
    seen: list = []

    def build(seed, setting="default"):
        if setting in V.DATA_SETTINGS:
            return build0(seed, setting)
        if setting == "multi":
            return build0(seed, "default")
        return RW.build(seed, setting, h)

    def classify(f, plan):
        seen.append(f.get("map_spec"))
        return classify0(f, plan)

    V.build, V.classify = build, classify
    try:
        with P.contrast_hooks():
            yield seen
    finally:
        V.build, V.classify = build0, classify0


def world_rows(seed: int, setting: str, h: float | None = None, B: int | None = None) -> tuple[list[dict], dict]:
    """(rows, plan) of one world (module doc)."""
    import limits as RN

    if setting not in RW.SETTINGS:
        raise ValueError(f"unknown setting {setting!r}")
    if setting == "multi_subhet":
        h = RW.varying_h(h)
    with domain_hooks(h) as seen:
        rows, plan = RN.world_rows(seed, setting, B)
    if len(seen) != len(rows):
        raise RuntimeError("the classify hook did not see one call per row")
    varying = {e["variable"] for e in (plan.get("varying") or {}).get("effects", [])}
    for row, ms in zip(rows, seen):
        ms = ms or {}
        row["relation"] = {"kind": ms.get("kind"), "response": ms.get("response"), "predictor": ms.get("predictor")}
        if setting == "multi_subhet" and row["class"] == "clean_true":
            row["varying"] = bool(ms.get("response") == "outcome" and ms.get("predictor") in varying)
    return rows, plan


def _job(args) -> dict:
    seed, setting, h, out, B = args
    wdir = Path(out) / label_of(setting, h) / RW.world_id(seed, setting)
    if (wdir / "rows.json").is_file():
        return {"seed": seed, "setting": setting, "h": h, "skipped": True}
    t0 = time.time()
    rows, plan = world_rows(seed, setting, h, B)
    C.write_json(wdir / "plan.json", plan)
    C.write_json(wdir / "rows.json", rows)
    return {"seed": seed, "setting": setting, "h": h, "rows": len(rows), "seconds": round(time.time() - t0, 1)}


def run(jobs, out: Path, workers: int = 2, B: int | None = None, log=sys.stderr) -> dict:
    jobs = [(int(s), st, h, str(out), B) for s, st, h in jobs]
    t0 = time.time()
    res = []
    with Pool(max(1, min(2, int(workers)))) as pool:
        for i, r in enumerate(pool.imap_unordered(_job, jobs, chunksize=1), start=1):
            res.append(r)
            if log is not None and (i % 5 == 0 or i == len(jobs)):
                print(f"domain evidence from the key: {i} of {len(jobs)} worlds, {time.time() - t0:.0f} s", file=log,
                      flush=True)
    return {"jobs": len(res), "skipped": sum(1 for r in res if r.get("skipped")), "seconds": round(time.time() - t0, 1)}


def summary(out: Path) -> dict:
    doc: dict = {}
    for p in sorted(Path(out).glob("*/*/rows.json")):
        d = doc.setdefault(p.parent.parent.name, {"worlds": 0, "status": {}})
        d["worlds"] += 1
        for r in C.read_json(p):
            k = f"{r['class']}{':varying' if r.get('varying') else ''}:{r['status']}"
            d["status"][k] = d["status"].get(k, 0) + 1
    return doc


def load_rows(out: Path, label: str) -> list[dict]:
    """Every row of one folder label, worlds in name order."""
    rows = []
    for p in sorted((Path(out) / label).glob("*/rows.json")):
        rows.extend(C.read_json(p))
    return rows
