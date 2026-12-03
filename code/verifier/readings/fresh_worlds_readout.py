"""The readout of the fresh worlds: the share of artifact findings refuted, of true findings kept, and the area under
the curve of the rule's score, with 95% intervals from a bootstrap over worlds.

Readings (the same findings, the same rule): main, the rule over every candidate grouping of the table; site, the rule
on the decoy grouping alone; random, the rule on a random grouping with the batch sizes. Every artifact finding and
every true finding counts: one that is untestable, fails the gate or is inconclusive counts as not refuted and scores
+inf (kept). The world bootstrap of a reading draws worlds with replacement BOOT times from a stream seeded by
sha256("<SEED>|<reading>").
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "planted_worlds", HERE.parent / "rule"):
    if str(_p) not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import common as C

BOOT = 10_000
SEED = 20261122      # with the reading's name, the key of its bootstrap stream: the published intervals depend on it
READINGS = ("main", "site", "random")


def table(rows: list[dict], readings, boot: int = BOOT, seed: int = SEED) -> dict:
    """rows: {world_id, cls ("artefact" | "clean"), readings: {name: (refuted, score)}}.
    {reading: {artefact_refuted, clean_kept, auc: [estimate, low, high], n_artefact, n_clean, worlds}}."""
    import groupings as RT

    worlds = sorted({r["world_id"] for r in rows})
    wix = {w: i for i, w in enumerate(worlds)}
    w = np.array([wix[r["world_id"]] for r in rows], dtype=np.int64)
    art = np.array([r["cls"] == "artefact" for r in rows])
    cln = np.array([r["cls"] == "clean" for r in rows])
    out = {}
    for name in readings:
        have = np.array([name in r["readings"] for r in rows])
        if not have.any():
            continue
        ref = np.array([bool(r["readings"].get(name, (False, None))[0]) for r in rows])
        sc = np.array([np.inf if r["readings"].get(name, (False, None))[1] is None else
                       float(r["readings"][name][1]) for r in rows])
        a, c = art & have, cln & have

        def stats(wt, a=a, c=c, ref=ref, sc=sc):
            wa, wc = wt[a], wt[c]
            return (float((wa * ref[a]).sum() / wa.sum()) if wa.sum() else float("nan"),
                    float((wc * ~ref[c]).sum() / wc.sum()) if wc.sum() else float("nan"),
                    RT.auroc(sc[c], sc[a], wc, wa))

        point = stats(np.ones(len(rows)))
        rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{name}".encode()).hexdigest()[:15], 16))
        draws = np.empty((boot, 3))
        for b in range(boot):
            m = np.bincount(rng.integers(0, len(worlds), len(worlds)), minlength=len(worlds)).astype(float)
            draws[b] = stats(m[w])
        cis = np.nanquantile(draws, [0.025, 0.975], axis=0)
        out[name] = {k: [round(point[i], 4), round(float(cis[0, i]), 4), round(float(cis[1, i]), 4)]
                     for i, k in enumerate(("artefact_refuted", "clean_kept", "auc"))}
        out[name].update(n_artefact=int(a.sum()), n_clean=int(c.sum()), worlds=len({x for x, h in zip(w, have) if h}))
    return out


def _rules(rule2: dict | None) -> list[tuple[str, dict]]:
    """[(reading suffix, rule)]: the rule, then a second rule when one is given."""
    import refute_rule as RR

    return [("", RR.RULE)] + ([("_2", rule2)] if rule2 else [])


def _rule_reading(v):
    verdict, score = v
    return (verdict == "refuted", score)


def world_dirs(run_dir: Path) -> list[Path]:
    return sorted(p.parent for p in Path(run_dir).glob("*/*/rows.json"))


A_CLASSES = {"artefact_false": "artefact", "clean_true": "clean"}


def _row(r: dict, cls: str, rule2: dict | None = None) -> dict:
    """One readout row from a runner row: the rule decided over the stored grouping results of each reading."""
    import refute_rule as RR

    rd = {}
    for sfx, rule in _rules(rule2):
        if r["status"] == "evaluated":
            st = r["structures"]
            rd["main" + sfx] = _rule_reading(RR.decide([dict(v, name=k) for k, v in st.items()
                                                        if k.startswith("block:")], rule))
            for k in ("site", "random"):
                rd[k + sfx] = _rule_reading(RR.decide([dict(st[k], name=k)] if k in st else [], rule))
        else:
            for k in ("main", "site", "random"):
                rd[k + sfx] = (False, None)
    return {"world_id": r["world_id"], "cls": cls, "status": r["status"], "readings": rd}


def rows_of(run_dir: Path, rule2: dict | None = None) -> dict:
    """{setting: readout rows} of a runner's output folder; the class of a finding comes from the world's key."""
    by: dict = {}
    for p in [d / "rows.json" for d in world_dirs(run_dir)]:
        setting = p.parent.parent.name
        key = C.read_json(p.parent / "key.json")
        cls_of = {(r["run_id"], f["finding"]): f["class"] for r in key["runs"] for f in r["findings"]}
        for r in C.read_json(p):
            cls = A_CLASSES.get(cls_of[(r["run_id"], r["finding"])])
            if cls is not None:
                by.setdefault(setting, []).append(_row(r, cls, rule2))
    return by
