"""Where the rule stops, read out: per reading setting and rule, the share of artifact findings refuted, of true
findings kept and the area under the curve, with world-clustered bootstrap intervals (full_table).

READING SETTINGS (settings.READ_SETTINGS) and the groupings the rule decides over:
    default     the default data, the batch column alone (what the default table offers without the extra columns)
    multi       the same findings and grouping results, every grouping of the table (batch_id and the six columns of
                settings.MULTI_COLUMNS: m = 7)
    others      their data setting, every grouping of the table (batch_id)
READINGS (per setting and rule)
    main        the scan (above)
    oracle      block:batch_id alone; site, random: the control groupings alone
    multi only: each extra column alone (only:<column>) and the partial scans scan:batch+plate, scan:batch+shift,
                scan:batch+decoys (batch_id and the four independent decoys: m = 5); cost:batch-minus-scan, the
                paired difference oracle - main of artefact_refuted and clean_kept (what the correction costs)
METRICS
    artefact_refuted   share of artefact_false findings (the batch artifact) refuted
    between_refuted    share of artefact_between findings refuted (setting between)
    clean_kept         share of clean_true findings not refuted
    auc, auc_between   area under the curve of the rule's score, clean_true against artefact_false / artefact_between
Every finding of the class counts: untestable, gate failures and inconclusive count as not refuted (score +inf).
Intervals: worlds resampled with replacement, BOOT draws, percentile 95%; one set of draws per setting, shared by
all rules and readings (differences between rules are paired), seeded by sha256("<SEED>|<setting>").
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "planted_worlds", HERE.parent / "rule"):
    if str(_p) not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import hashlib
import math

import common as C
import numpy as np

import within_level as RU
import settings as V

BOOT = 10_000
SEED = 20261122      # with the setting's name, the key of its bootstrap stream: the published intervals depend on it
METRICS = (("artefact_refuted", "artefact_false", True), ("between_refuted", "artefact_between", True),
           ("clean_kept", "clean_true", False))
AUCS = (("auc", "artefact_false"), ("auc_between", "artefact_between"))
CLASSES = ("artefact_false", "artefact_between", "clean_true")
DECOYS = tuple(c for c, _, _ in V.MULTI_DECOYS)
MULTI_READINGS = {f"only:{c}": [f"block:{c}"] for c in V.MULTI_COLUMNS}
MULTI_READINGS.update({"scan:batch+plate": ["block:batch_id", "block:plate_id"],
                       "scan:batch+shift": ["block:batch_id", "block:shift_id"],
                       "scan:batch+decoys": ["block:batch_id"] + [f"block:{c}" for c in DECOYS]})
COST = "cost:batch-minus-scan"


# ------------------------------------------------------------------------------------------------ rows
def load_rows(run_dirs) -> dict:
    """{data setting: [row, ...]} of one or more run folders (the OUT of limits.py)."""
    by: dict = {}
    for d in run_dirs:
        for p in sorted(Path(d).glob("*/*/rows.json")):
            for r in C.read_json(p):
                if r["class"] in CLASSES:
                    by.setdefault(p.parent.parent.name, []).append(r)
    return by


def structure_sets(setting: str, row: dict) -> dict:
    """{reading: {grouping: stored result}} of one evaluated row in one reading setting (module docstring)."""
    st = row["structures"]
    blocks = {k: v for k, v in st.items() if k.startswith("block:")}
    out = {"oracle": {k: v for k, v in st.items() if k == "block:batch_id"},
           "site": {k: v for k, v in st.items() if k == "site"},
           "random": {k: v for k, v in st.items() if k == "random"}}
    if setting == "default":
        out["main"] = out["oracle"]
    else:
        out["main"] = blocks
    if setting == "multi":
        for name, members in MULTI_READINGS.items():
            out[name] = {k: v for k, v in blocks.items() if k in members}
    return out


def data_setting(read_setting: str) -> str:
    return "default" if read_setting == "multi" else read_setting


def decisions(rows: list[dict], setting: str, rule: dict) -> dict:
    """{reading: [(refuted, score) per row]}."""
    out: dict = {}
    for r in rows:
        if r.get("status") == "evaluated":
            for name, sub in structure_sets(setting, r).items():
                verdict, score = RU.decide(sub, rule)
                out.setdefault(name, []).append((verdict == "refuted", score))
        else:
            names = ["main", "oracle", "site", "random"] + (list(MULTI_READINGS) if setting == "multi" else [])
            for name in names:
                out.setdefault(name, []).append((False, None))
    return out


# ------------------------------------------------------------------------------------------------ statistics
def boot_counts(n_worlds: int, boot: int, setting: str) -> np.ndarray:
    """(boot, n_worlds) multiplicities of the world bootstrap of one setting."""
    rng = np.random.default_rng(int(hashlib.sha256(f"{SEED}|{setting}".encode()).hexdigest()[:15], 16))
    idx = rng.integers(0, n_worlds, size=(boot, n_worlds))
    out = np.zeros((boot, n_worlds))
    for j in range(n_worlds):
        out[:, j] = (idx == j).sum(axis=1)
    return out


def _ratio(num, den):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def cell_stats(world: np.ndarray, cls: np.ndarray, ref: np.ndarray, score: np.ndarray, counts: np.ndarray,
               n_worlds: int) -> dict:
    """{metric: [point, lo, hi]} and class counts of one reading (module docstring)."""
    one = np.ones(n_worlds)
    out = {}
    for metric, c, want in METRICS:
        m = cls == c
        if not m.any():
            continue
        num = np.bincount(world[m], weights=(ref[m] == want).astype(float), minlength=n_worlds)
        den = np.bincount(world[m], minlength=n_worlds).astype(float)
        point = float(_ratio(one @ num, one @ den))
        draws = _ratio(counts @ num, counts @ den)
        lo, hi = np.nanquantile(draws, [0.025, 0.975]) if np.isfinite(draws).any() else (np.nan, np.nan)
        out[metric] = [round(point, 4), round(float(lo), 4), round(float(hi), 4)]
    pos = cls == "clean_true"
    for metric, c in AUCS:
        neg = cls == c
        if not (pos.any() and neg.any()):
            continue
        sp, sn = score[pos], score[neg]
        pair = (sp[:, None] > sn[None, :]).astype(float) + 0.5 * (sp[:, None] == sn[None, :])
        wp = np.zeros((pos.sum(), n_worlds))
        wp[np.arange(pos.sum()), world[pos]] = 1
        wn = np.zeros((neg.sum(), n_worlds))
        wn[np.arange(neg.sum()), world[neg]] = 1
        A = wp.T @ pair @ wn
        N = np.outer(wp.sum(0), wn.sum(0))
        point = float(A.sum() / N.sum())
        draws = _ratio(np.einsum("bi,ij,bj->b", counts, A, counts), np.einsum("bi,ij,bj->b", counts, N, counts))
        lo, hi = np.nanquantile(draws, [0.025, 0.975])
        out[metric] = [round(point, 4), round(float(lo), 4), round(float(hi), 4)]
    for c in CLASSES:
        out[f"n_{c}"] = int((cls == c).sum())
    return out


def setting_table(rows: list[dict], setting: str, rules: list[dict], boot: int = BOOT, readings=None) -> dict:
    """{rule name: {reading: cell}} of one reading setting."""
    worlds = sorted({r["world_id"] for r in rows})
    wix = {w: i for i, w in enumerate(worlds)}
    world = np.array([wix[r["world_id"]] for r in rows], dtype=np.int64)
    cls = np.array([r["class"] for r in rows], dtype=object)
    counts = boot_counts(len(worlds), boot, setting)
    out = {}
    for rule in rules:
        dec = decisions(rows, setting, rule)
        out[rule["name"]] = {}
        for name, vals in dec.items():
            if readings is not None and name not in readings:
                continue
            ref = np.array([v[0] for v in vals])
            score = np.array([math.inf if v[1] is None else v[1] for v in vals])
            out[rule["name"]][name] = cell_stats(world, cls, ref, score, counts, len(worlds))
        if setting == "multi" and (readings is None or COST in readings):
            out[rule["name"]][COST] = cost_cell(world, cls, np.array([v[0] for v in dec["oracle"]]),
                                                np.array([v[0] for v in dec["main"]]), counts, len(worlds))
    return out


def cost_cell(world, cls, ref_one, ref_scan, counts, n_worlds: int) -> dict:
    """The paired difference (batch column alone) - (the scan over all groupings) of artefact_refuted and
    clean_kept, with the same bootstrap draws: what the correction over m groupings costs."""
    one = np.ones(n_worlds)
    out = {}
    for metric, c, want in METRICS:
        m = cls == c
        if not m.any():
            continue
        na = np.bincount(world[m], weights=(ref_one[m] == want).astype(float), minlength=n_worlds)
        nb = np.bincount(world[m], weights=(ref_scan[m] == want).astype(float), minlength=n_worlds)
        den = np.bincount(world[m], minlength=n_worlds).astype(float)
        point = float(_ratio(one @ (na - nb), one @ den))
        draws = _ratio(counts @ (na - nb), counts @ den)
        lo, hi = np.nanquantile(draws, [0.025, 0.975])
        out[metric] = [round(point, 4), round(float(lo), 4), round(float(hi), 4)]
    return out


def status_counts(rows: list[dict]) -> dict:
    out: dict = {}
    for r in rows:
        out.setdefault(r["class"], {}).setdefault(r["status"], 0)
        out[r["class"]][r["status"]] += 1
    return out


def full_table(by: dict, rules: list[dict], boot: int = BOOT, readings=None) -> dict:
    """{setting: {"worlds", "status_by_class", "rules": {rule: {reading: cell}}}} over settings.READ_SETTINGS."""
    out = {}
    for setting in V.READ_SETTINGS:
        rows = by.get(data_setting(setting))
        if not rows:
            continue
        out[setting] = {"worlds": len({r["world_id"] for r in rows}), "status_by_class": status_counts(rows),
                        "rules": setting_table(rows, setting, rules, boot, readings)}
    return out


def markdown(settings: dict, names: list[str], readings=("main",)) -> str:
    """A compact text table: per setting and rule, artefact refuted, between refuted, clean kept, auc."""
    lines = ["| setting | rule | reading | artefact refuted | between refuted | clean kept | auc |",
             "|---|---|---|---|---|---|---|"]

    def f(c):
        return "" if not c else f"{c[0]:.3f} [{c[1]:.2f}, {c[2]:.2f}]"

    for s, t in settings.items():
        for n in names:
            for rd in readings:
                cell = t["rules"].get(n, {}).get(rd)
                if cell:
                    lines.append(f"| {s} | {n} | {rd} | {f(cell.get('artefact_refuted'))} | "
                                 f"{f(cell.get('between_refuted'))} | {f(cell.get('clean_kept'))} | "
                                 f"{f(cell.get('auc'))} |")
    return "\n".join(lines)
