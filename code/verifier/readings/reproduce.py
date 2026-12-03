"""Run a reading that needs no model on fresh planted worlds, and write its result in the published form.

    python code/verifier/readings/reproduce.py fresh_worlds  --out OUT [--settings base,...] [--workers N]
    python code/verifier/readings/reproduce.py limits        --out OUT [--settings ...] [--workers N]
    python code/verifier/readings/reproduce.py contrast_rule --out OUT [--settings ...] [--workers N]
    python code/verifier/readings/reproduce.py domain_evidence --out OUT [--settings ...] [--workers N]
                                                [--labels sources/verifier_domain_evidence_planted_worlds_labels.json]
    add --compare sources/verifier_<...>.json to compare the result with a published file, number by number

Each reading builds its 40 worlds per setting from their seeds (the seeds of the published reading), writes one
rows.json per world under OUT/<reading>/<setting>/<world>/ (a world with rows.json is not run again), then reads them
out with 10,000 bootstrap draws over worlds and writes OUT/<published file name>. The claims come from the answer key:
no model is called; domain_evidence reads the domain step's labels from the released labels file (or, with --labels
DIR, from the records of a run of model_step/domain_step_on_worlds.py). A reading over
fewer settings reads out those settings only (domain_evidence then leaves out the recomputation, which counts over
all three).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "planted_worlds", HERE.parent / "rule"):
    if str(_p) not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import common as C  # noqa: E402
import names as N  # noqa: E402

FRESH_SEEDS = tuple(range(5001, 5041))
FILES = {"fresh_worlds": "verifier_fresh_worlds.json", "limits": "verifier_limits_from_key.json",
         "contrast_rule": "verifier_contrast_rule_from_key.json",
         "domain_evidence": "verifier_domain_evidence_planted_worlds.json"}
LABELS = HERE.parents[2] / "sources" / "verifier_domain_evidence_planted_worlds_labels.json"


def fresh_worlds(out: Path, settings: list[str], workers: int) -> dict:
    import fresh_worlds as FW
    import fresh_worlds_readout as FR

    FW.run_fresh_worlds(list(FRESH_SEEDS), settings, out, workers)
    result = {}
    for st, rows in FR.rows_of(out / "fresh_worlds").items():
        result[st] = {"worlds": len({r["world_id"] for r in rows}), "readings": FR.table(rows, FR.READINGS, FR.BOOT)}
    return N.fresh_worlds(result, FR.BOOT)


def limits(out: Path, settings: list[str], workers: int) -> dict:
    import limits as RN
    import limits_readout as RO
    import within_level as RU

    RN.run(list(RN.SEEDS), settings, out / "limits", workers)
    by = RO.load_rows([out / "limits"])
    rules = [RU.RULE, RU.rule_by_name("rule_or_within_level")]
    return N.limits_from_key(RO.full_table(by, rules, RO.BOOT), RO.BOOT)


def contrast_rule(out: Path, settings: list[str], workers: int) -> dict:
    import contrast_from_key as P
    import contrast_readout as CRO
    import contrast_rule as CR
    import limits_readout as RO

    P.run(list(P.SEEDS), settings, out / "contrast_rule", workers)
    by = RO.load_rows([out / "contrast_rule"])
    rules = [CR.rule_by_name(n) for n in CR.roles().values()]
    return N.contrast_rule_from_key(CRO.full_table(by, rules, CRO.BOOT), CRO.BOOT)


def domain_evidence(out: Path, settings: list[str], workers: int, labels: Path = LABELS) -> dict:
    import domain_evidence_from_key as RK
    import domain_evidence_readout as DR
    import domain_labels as DL
    import seven_groupings as RW

    jobs = [(s, st, RW.VARYING_H if st == "multi_subhet" else None) for st in settings for s in RW.SEEDS]
    RK.run(jobs, out / "domain_evidence", workers)
    if Path(labels).is_dir():  # the records of a run of model_step/domain_step_on_worlds.py
        sys.path.append(str(HERE.parent / "model_step"))
        import domain_step_on_worlds as DW

        by_seed = DW.load_labels(Path(labels), set(RW.SEEDS))
    else:
        by_seed = DL.load(labels)
    rows_by = {st: DR.setting_rows(out / "domain_evidence", st) for st in settings}
    tables = {st: DR.setting_table(rows, st, by_seed, DR.BOOT) for st, rows in rows_by.items()}
    tool = DR.tool_check(rows_by) if set(settings) == set(RW.SETTINGS) else None
    return N.domain_evidence(tables, DR.step_table(by_seed, DR.BOOT), tool, DR.BOOT)


def data_settings(reading: str) -> tuple[str, ...]:
    if reading == "fresh_worlds":
        return tuple(C.SETTINGS)
    if reading == "limits":
        import settings as V

        return V.DATA_SETTINGS
    if reading == "domain_evidence":
        import seven_groupings as RW

        return RW.SETTINGS
    import contrast_from_key as P

    return P.SETTINGS


def compare(mine: dict, published: dict) -> dict:
    """Numbers compared and the paths where they differ, over the settings the result holds."""
    out = {"numbers": 0, "differ": []}

    def walk(a, b, path):
        if isinstance(a, dict) and isinstance(b, dict):
            for k in sorted(set(a) | set(b)):
                if k not in a or k not in b:
                    out["differ"].append(f"{path}/{k}: only in {'result' if k in a else 'published file'}")
                else:
                    walk(a[k], b[k], f"{path}/{k}")
        elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
            for i, (x, y) in enumerate(zip(a, b)):
                walk(x, y, f"{path}/{i}")
        elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
            out["numbers"] += 1
            same = (math.isnan(a) and math.isnan(b)) if isinstance(a, float) and math.isnan(a) else a == b
            if not same:
                out["differ"].append(f"{path}: {a} != {b}")
        elif a != b:
            out["differ"].append(f"{path}: {a!r} != {b!r}")

    walk(mine["bootstrap_draws"], published["bootstrap_draws"], "bootstrap_draws")
    walk(mine["settings"], {k: v for k, v in published["settings"].items() if k in mine["settings"]}, "settings")
    for part in ("recomputation", "domain_step"):
        if part in mine:
            walk(mine[part], published[part], part)
    out["settings"] = sorted(mine["settings"])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reading", choices=sorted(FILES))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--settings", default="all", help="published setting names, comma-separated (default: all)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--compare", type=Path, default=None, help="a published sources file of the same reading")
    ap.add_argument("--labels", type=Path, default=LABELS,
                    help="the domain step's labels: the released file, or the folder of a run of the step "
                    "(domain_evidence only)")
    a = ap.parse_args(argv)
    known = data_settings(a.reading)
    settings = list(known) if a.settings == "all" else [N.internal("setting", s) for s in a.settings.split(",") if s]
    unknown = [s for s in settings if s not in known]
    if unknown:
        raise SystemExit(f"unknown settings {unknown}; known: {[N.NAMES.get(('setting', s), s) for s in known]}")
    t0, c0 = time.time(), os.times()
    if a.reading == "domain_evidence":
        doc = domain_evidence(a.out, settings, a.workers, a.labels)
    else:
        doc = {"fresh_worlds": fresh_worlds, "limits": limits, "contrast_rule": contrast_rule}[a.reading](
            a.out, settings, a.workers)
    c1 = os.times()
    cpu = (c1.user + c1.system + c1.children_user + c1.children_system
           - c0.user - c0.system - c0.children_user - c0.children_system)
    C.write_json(a.out / FILES[a.reading], doc)
    print(f"{a.reading}: {len(doc['settings'])} settings -> {a.out / FILES[a.reading]}  "
          f"({time.time() - t0:.0f} s, {cpu / 60:.1f} CPU minutes)")
    if a.compare:
        res = compare(doc, C.read_json(a.compare))
        print(json.dumps({"compared_with": str(a.compare), "settings": res["settings"], "numbers": res["numbers"],
                          "differ": len(res["differ"]), "first_differences": res["differ"][:20]}, indent=1))
        return 1 if res["differ"] else 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
