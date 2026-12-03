"""The readout of the domain-evidence reading: per setting, evidence condition, selection and rule, the shares of
findings refuted or kept; the domain step against the planted roles; and the tool check.

The rows are domain_evidence_from_key.py's OUT (one folder per setting, the third with its strength in the name); the
labels are the domain step's, per world and condition (domain_labels.py reads them from the released file, or
model_step/domain_step_on_worlds.load_labels from a run of the step). The third setting is read at
seven_groupings.VARYING_H.

CLASSES AND METRICS (every finding of a class counts; one not evaluated counts as not refuted)
    artefact_refuted   artefact_false (the batch artifact) refuted                        every setting
    between_refuted    artefact_between (the association made between batches) refuted  the second setting
    clean_kept         clean_true kept                                                    every setting
    varying_kept       clean_true whose effect varies along shift_id ("varying") kept     the third setting
    other_kept         the other clean_true findings kept                                 the third setting
CONDITIONS: none (no domain step: scan, oracle, oracle_processing), and blank, names, guide, note, wrong_note
(every variant of selections.VARIANTS). RULES: rule, contrast, combined (selections.RULES).
CELLS: [point, lo, hi, n] of the share, worlds resampled (BOOT draws, percentile 95%), one set of draws per setting
(limits_readout.boot_counts, seed sha256("20261122|<setting>")) shared by every condition, variant and rule, so every
difference is paired. random_as_roles and random_as_stated are a finding's exact mean over the subsets of the same size.
PAIRED (per setting, condition, rule; the same findings): <sel>-minus-scan, <sel>-minus-oracle, <sel>-minus-random for
sel in roles, stated, weighted (random: random_as_roles for roles and weighted, random_as_stated for stated),
weighted-minus-stated, roles-minus-oracle_processing; under none oracle_processing-minus-scan; and across conditions
<sel>:wrong_note-minus-note. For a kept metric the difference is of the shares kept.
STEP (against the planted roles, worlds resampled with the draws of boot_counts(.., "step")): per condition and slot
(A, N, X, D3, D5, D10, D20) and per kind (A, N, X, D_technical, D_substantive): the share labelled with the planted
role, labelled processing, labelled unknown, the two orders agreeing on the label, noted ("stated"); the share of
worlds with batch_id in the roles and in the stated selection; the mean size of the selections; the share of worlds
with no column labelled processing; noted given to slot A and to the wrong column; answers that needed a repair or
failed.
TOOL CHECK: on every evaluated row, the scan decided by selections.py equals within_level.decide and
contrast_rule.decide bit for bit (verdict and score) for the three rules, with no stated column and with every
grouping stated (equal weights); and selections.subset_table equals selections.decide's verdict on every subset.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "planted_worlds", HERE.parent / "rule"):
    if str(_p) not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import math

import numpy as np
import limits_readout as RO

import domain_evidence_from_key as K
import selections as R
import descriptions as S
import seven_groupings as RW

BOOT = RO.BOOT
SEED = RO.SEED
CLASSES = ("artefact_false", "artefact_between", "clean_true")
METRICS = {  # metric: (class test, counts refuted (True) or kept (False), settings)
    "artefact_refuted": (lambda r: r["class"] == "artefact_false", True, RW.SETTINGS),
    "between_refuted": (lambda r: r["class"] == "artefact_between", True, ("multi_between",)),
    "clean_kept": (lambda r: r["class"] == "clean_true", False, RW.SETTINGS),
    "varying_kept": (lambda r: r["class"] == "clean_true" and r.get("varying") is True, False,
                    ("multi_subhet",)),
    "other_kept": (lambda r: r["class"] == "clean_true" and r.get("varying") is False, False,
                   ("multi_subhet",)),
}
SELECTED = ("roles", "stated", "weighted")
RANDOM_OF = {"roles": "random_as_roles", "stated": "random_as_stated", "weighted": "random_as_roles"}
SLOTS = ("A", "N", "X", "D3", "D5", "D10", "D20")
KINDS = ("A", "N", "X", "D_technical", "D_substantive")


# ------------------------------------------------------------------------------------------------ loading
def setting_rows(keys: Path, setting: str, h: float | None = None) -> list[dict]:
    label = K.label_of(setting, RW.VARYING_H if (setting == "multi_subhet" and h is None) else h)
    return [r for r in K.load_rows(keys, label) if r["class"] in CLASSES]


# ------------------------------------------------------------------------------------------------ decisions
def decision_arrays(rows: list[dict], labels: dict | None) -> dict:
    """{condition: {variant: {rule: float array over rows}}}: 1.0 refuted, 0.0 not, random_k a mean."""
    roles_names = list(R.RULES)
    conds = ["none"] + ([c for c in S.STEP_CONDITIONS] if labels is not None else [])
    out = {c: {v: {r: np.zeros(len(rows)) for r in roles_names}
               for v in (R.NONE_VARIANTS if c == "none" else R.VARIANTS)} for c in conds}
    for i, row in enumerate(rows):
        if row.get("status") != "evaluated":
            continue
        tab = R.subset_table(row)
        seed = row["seed"]
        planted = {c: v["role"] for c, v in labels[seed]["keys"]["columns"].items()} if labels else None
        if planted is None:
            planted = {c: ("processing" if c in ("batch_id", "plate_id") else "substantive") for c in R.COLUMNS}
        for cond in conds:
            lab = None if cond == "none" else labels[seed].get(cond)
            if cond != "none" and lab is None:
                raise SystemExit(f"no step record for seed {seed}, condition {cond}")
            sels = R.selections(lab and lab["roles"], lab and lab["stated"], planted)
            for v, (cols, st) in sels.items():
                for role in roles_names:
                    if v == "weighted" and st:
                        verdict, _ = R.decide_selection(row, cols, st, role)
                        out[cond][v][role][i] = float(verdict == "refuted")
                    else:
                        out[cond][v][role][i] = float(tab[role][R.mask_of(cols)])
            if cond != "none":
                for rv, base in (("random_as_roles", "roles"), ("random_as_stated", "stated")):
                    rk = R.random_k(tab, len(sels[base][0]))
                    for role in roles_names:
                        out[cond][rv][role][i] = rk[role]
    return out


# ------------------------------------------------------------------------------------------------ statistics
def _ratio(num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def _cell(num: np.ndarray, den: np.ndarray, counts: np.ndarray, digits=4) -> list:
    point = float(_ratio(num.sum(), den.sum()))
    draws = _ratio(counts @ num, counts @ den)
    if np.isfinite(draws).any():
        lo, hi = np.nanquantile(draws, [0.025, 0.975])
    else:
        lo = hi = math.nan
    return [round(point, digits), round(float(lo), digits), round(float(hi), digits), int(den.sum())]


def share_cell(world, mask, values, counts, n_worlds) -> list:
    """[point, lo, hi, n] of the mean of values over the rows of mask, worlds resampled."""
    num = np.bincount(world[mask], weights=values[mask], minlength=n_worlds)
    den = np.bincount(world[mask], minlength=n_worlds).astype(float)
    return _cell(num, den, counts)


def setting_table(rows: list[dict], setting: str, labels: dict | None, boot: int = BOOT) -> dict:
    worlds = sorted({r["world_id"] for r in rows})
    wix = {w: i for i, w in enumerate(worlds)}
    world = np.array([wix[r["world_id"]] for r in rows], dtype=np.int64)
    counts = RO.boot_counts(len(worlds), boot, setting)
    dec = decision_arrays(rows, labels)
    metrics = {m: (np.array([f(r) for r in rows], dtype=bool), refuted) for m, (f, refuted, sts) in METRICS.items()
               if setting in sts}
    metrics = {m: v for m, v in metrics.items() if v[0].any()}

    def val(a, refuted):
        return a if refuted else 1.0 - a

    out = {"worlds": len(worlds), "n": {m: int(v[0].sum()) for m, v in metrics.items()},
           "status_by_class": RO.status_counts(rows), "cells": {}, "paired": {}}
    for cond, by_v in dec.items():
        out["cells"][cond] = {v: {role: {m: share_cell(world, mk, val(a, rf), counts, len(worlds))
                                         for m, (mk, rf) in metrics.items()}
                                  for role, a in by_r.items()} for v, by_r in by_v.items()}
        pairs = {}
        if cond == "none":
            pairs["oracle_processing-minus-scan"] = ("oracle_processing", "scan")
        else:
            for sel in SELECTED:
                pairs[f"{sel}-minus-scan"] = (sel, "scan")
                pairs[f"{sel}-minus-oracle"] = (sel, "oracle")
                pairs[f"{sel}-minus-random"] = (sel, RANDOM_OF[sel])
            pairs["weighted-minus-stated"] = ("weighted", "stated")
            pairs["roles-minus-oracle_processing"] = ("roles", "oracle_processing")
        out["paired"][cond] = {name: {role: {m: share_cell(world, mk, val(by_v[a][role], rf) - val(by_v[b][role], rf),
                                                           counts, len(worlds))
                                             for m, (mk, rf) in metrics.items()}
                                      for role in R.RULES}
                               for name, (a, b) in pairs.items()}
    if "wrong_note" in dec and "note" in dec:
        out["paired"]["across"] = {
            f"{sel}:wrong_note-minus-note": {
                role: {m: share_cell(world, mk, val(dec["wrong_note"][sel][role], rf)
                                     - val(dec["note"][sel][role], rf), counts, len(worlds))
                       for m, (mk, rf) in metrics.items()} for role in R.RULES}
            for sel in SELECTED}
    return out


# ------------------------------------------------------------------------------------------------ the step
def kind_of(col: dict) -> str:
    if col["slot"] in ("A", "N", "X"):
        return col["slot"]
    return "D_technical" if col["kind"] == "technical" else "D_substantive"


def step_table(labels: dict, boot: int = BOOT) -> dict:
    """The step against the planted roles (module doc)."""
    seeds = sorted(labels)
    sx = {s: i for i, s in enumerate(seeds)}
    counts = RO.boot_counts(len(seeds), boot, "step")
    out: dict = {"seeds": len(seeds), "conditions": {}}
    for cond in S.STEP_CONDITIONS:
        units = []           # one per (world, column)
        per_seed = []        # one per world
        for s in seeds:
            if cond not in labels[s]:
                continue
            lab, keys = labels[s][cond], labels[s]["keys"]
            sels = R.selections(lab["roles"], lab["stated"], {c: v["role"] for c, v in keys["columns"].items()})
            proc = [c for c in R.COLUMNS if lab["roles"][c] == "processing"]
            for c, col in keys["columns"].items():
                units.append({"seed": s, "slot": col["slot"], "kind": kind_of(col),
                              "correct": float(lab["roles"][c] == col["role"]),
                              "processing": float(lab["roles"][c] == "processing"),
                              "unknown": float(lab["roles"][c] == "unknown"),
                              "agree": float(bool(lab["agree"][c])), "stated": float(bool(lab["stated"][c])),
                              "wrong": c == keys["wrong"]})
            others = [c for c in R.COLUMNS if c not in ("batch_id", keys["wrong"])]
            per_seed.append({"seed": s, "batch_in_roles": float("batch_id" in sels["roles"][0] and bool(proc)),
                             "batch_in_stated": float("batch_id" in sels["stated"][0] and bool(proc)),
                             "roles_size": float(len(sels["roles"][0])), "stated_size": float(len(sels["stated"][0])),
                             "processing_labelled": float(len(proc)), "no_processing": float(not proc),
                             "stated_A": float(bool(lab["stated"]["batch_id"])),
                             "stated_wrong": float(bool(lab["stated"][keys["wrong"]])),
                             "stated_other": float(sum(bool(lab["stated"][c]) for c in others)),
                             "stated_count": float(sum(bool(v) for v in lab["stated"].values())),
                             "repaired_or_failed": float(sum(p is not None for p in lab["problems"].values())),
                             "cost_usd": float(lab.get("cost_usd") or 0.0)})
        if not units:
            continue
        uw = np.array([sx[u["seed"]] for u in units], dtype=np.int64)
        block: dict = {"slots": {}, "kinds": {}, "seeds": {}}
        for key, group in (("slots", SLOTS), ("kinds", KINDS)):
            field = "slot" if key == "slots" else "kind"
            for g in group:
                mk = np.array([u[field] == g for u in units])
                if not mk.any():
                    continue
                block[key][g] = {f: share_cell(uw, mk, np.array([u[f] for u in units]), counts, len(seeds))
                                 for f in ("correct", "processing", "unknown", "agree", "stated")}
        mk = np.array([u["wrong"] for u in units])
        block["wrong_column"] = {f: share_cell(uw, mk, np.array([u[f] for u in units]), counts, len(seeds))
                                 for f in ("correct", "processing", "stated")}
        ws = np.array([sx[p["seed"]] for p in per_seed], dtype=np.int64)
        allp = np.ones(len(per_seed), dtype=bool)
        for f in [k for k in per_seed[0] if k != "seed"]:
            block["seeds"][f] = share_cell(ws, allp, np.array([p[f] for p in per_seed]), counts, len(seeds))
        out["conditions"][cond] = block
    return out


# ------------------------------------------------------------------------------------------------ tool check
def tool_check(rows_by: dict) -> dict:
    """Counts of the tool check (module doc)."""
    t = {"rows": 0, "scan_equal": 0, "equal_weights_equal": 0, "subset_equal": 0, "subsets": 0, "differences": []}
    for setting, rows in rows_by.items():
        for row in rows:
            if row.get("status") != "evaluated":
                continue
            t["rows"] += 1
            scan = R.structs_of(row, R.COLUMNS)
            ok_all = all(R.rule_decision(scan, role) == R.decide(scan, role) for role in R.RULES)
            every = set(scan)
            ok_eq = all(R.rule_decision(scan, role) == R.decide(scan, role, every) for role in R.RULES)
            t["scan_equal"] += ok_all
            t["equal_weights_equal"] += ok_eq
            tab = R.subset_table(row)
            same = True
            for mask in R.MASKS:
                cols = [c for i, c in enumerate(R.COLUMNS) if mask >> i & 1]
                sub = R.structs_of(row, cols)
                for role in ("rule", "contrast"):
                    t["subsets"] += 1
                    eq = (R.decide(sub, role)[0] == "refuted") == tab[role][mask]
                    t["subset_equal"] += eq
                    same = same and eq
            if not (ok_all and ok_eq and same) and len(t["differences"]) < 10:
                t["differences"].append({"setting": setting, "seed": row["seed"], "run_id": row["run_id"],
                                         "finding": row["finding"]})
    t["exact"] = (t["rows"] > 0 and t["scan_equal"] == t["rows"] == t["equal_weights_equal"]
                  and t["subset_equal"] == t["subsets"])
    return t
