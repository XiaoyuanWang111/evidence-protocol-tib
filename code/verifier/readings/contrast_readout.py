"""The contrast rule on planted worlds, read out: per reading setting and rule, the shares refuted and kept and the
area under the curve, with world-clustered bootstrap intervals (full_table), from the rows of contrast_from_key.py.

READING SETTINGS (as in limits_readout.py): default (batch_id alone), multi (the default rows, the seven groupings of
the table), between, het50, het50s (the groupings of their table: batch_id). READINGS: main (the groupings above),
oracle (block:batch_id alone), site, random (the control groupings alone), and in multi the cost (oracle - main,
paired: limits_readout.cost_cell). METRICS (limits_readout.cell_stats): artefact_refuted (artefact_false),
between_refuted (artefact_between), clean_kept (clean_true), auc and auc_between (clean_true against the artifact
class, on the rule's score); every finding of a class counts, one not evaluated counts as not refuted (score +inf).
Worlds resampled, 10,000 draws, percentile 95%, one set of draws per setting (limits_readout.boot_counts), shared by
every rule, so rule differences are paired. PAIRED (per setting and reading main, site, random): <rule>_minus_rule
for rule_or_within_level and rule_or_contrast, limits_readout.cost_cell(rule, the rule): artefact_refuted and
between_refuted = refuted by the rule - refuted by the rule alone (what the added test adds), clean_kept = kept by
the rule - kept by the rule alone (what it costs; at most 0).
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
import within_level as RU

import contrast_rule as CR

BOOT = RO.BOOT
SEED = RO.SEED
READ_SETTINGS = ("default", "multi", "between", "het50", "het50s")
READINGS = ("main", "oracle", "site", "random")
PAIR_READINGS = ("main", "site", "random")


# ------------------------------------------------------------------------------------------------ the table
def decisions(rows: list[dict], setting: str, rule: dict) -> dict:
    """{reading: (refuted array, score array)} of one rule (limits_readout.decisions with contrast_rule.decide)."""
    ref = {k: [] for k in READINGS}
    sc = {k: [] for k in READINGS}
    for r in rows:
        sets = RO.structure_sets(setting, r) if r.get("status") == "evaluated" else {}
        for k in READINGS:
            v, s = CR.decide(sets[k], rule) if sets else ("not_evaluated", None)
            ref[k].append(v == "refuted")
            sc[k].append(math.inf if s is None else s)
    return {k: (np.array(ref[k], dtype=bool), np.array(sc[k], dtype=float)) for k in READINGS}


def setting_table(rows: list[dict], setting: str, rules: list[dict], boot: int = BOOT) -> dict:
    worlds = sorted({r["world_id"] for r in rows})
    wix = {w: i for i, w in enumerate(worlds)}
    world = np.array([wix[r["world_id"]] for r in rows], dtype=np.int64)
    cls = np.array([r["class"] for r in rows], dtype=object)
    counts = RO.boot_counts(len(worlds), boot, setting)
    dec = {rule["name"]: decisions(rows, setting, rule) for rule in rules}
    out = {"worlds": len(worlds), "status_by_class": RO.status_counts(rows), "rules": {}, "paired": {}}
    for rule in rules:
        d = dec[rule["name"]]
        cells = {k: RO.cell_stats(world, cls, v[0], v[1], counts, len(worlds)) for k, v in d.items()}
        if setting == "multi":
            cells[RO.COST] = RO.cost_cell(world, cls, d["oracle"][0], d["main"][0], counts, len(worlds))
        out["rules"][rule["name"]] = cells
    base = dec[RU.RULE["name"]]
    for rule in rules:
        if rule["name"] == RU.RULE["name"] or rule.get("family") == "C":
            continue
        out["paired"][f"{rule['name']}_minus_rule"] = {
            k: RO.cost_cell(world, cls, dec[rule["name"]][k][0], base[k][0], counts, len(worlds))
            for k in PAIR_READINGS}
    return out


def full_table(by: dict, rules: list[dict], boot: int = BOOT) -> dict:
    out = {}
    for setting in READ_SETTINGS:
        rows = by.get(RO.data_setting(setting))
        if rows:
            out[setting] = setting_table(rows, setting, rules, boot)
    return out


# ------------------------------------------------------------------------------------------------ text
def _f(c) -> str:
    return "-" if not isinstance(c, list) else f"{c[0]:.3f} [{c[1]:.2f}, {c[2]:.2f}]"


def planted_markdown(settings: dict, names: list[str], readings=("main", "site", "random")) -> str:
    lines = ["| setting | rule | reading | artefact refuted | between refuted | clean kept | auc | auc between |",
             "|---|---|---|---|---|---|---|---|"]
    for s, t in settings.items():
        for n in names:
            for rd in readings:
                c = t["rules"].get(n, {}).get(rd)
                if c:
                    lines.append(f"| {s} | {n} | {rd} | {_f(c.get('artefact_refuted'))} | "
                                 f"{_f(c.get('between_refuted'))} | {_f(c.get('clean_kept'))} | {_f(c.get('auc'))} | "
                                 f"{_f(c.get('auc_between'))} |")
    return "\n".join(lines)
