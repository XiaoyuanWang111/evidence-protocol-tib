"""The rule and the within-level test, decided from stored grouping results.

Every decision here is a function of what refute_rule.evaluate_structure stores per grouping: its status, the Q
p-value and, per usable level, the effect theta_k and its bootstrap standard error se_k. Nothing is run again, so the
same functions decide rows of the readings and results of the model step's driver. The groupings decided over are the
scan (every usable grouping of the data) or one grouping alone (a decoy, random pseudo-levels, one column).

Per usable grouping, over its usable levels (w_k = 1 / se_k^2):
    s_Q     Phi^-1(min(1, m * p_best)) - Phi^-1(alpha): the rule's score (m usable groupings, p_best the smallest Q
            p-value, Bonferroni); refuted when below 0 (refute_rule.decide)
    z_W     the within-level test: the fixed-effect pooled effect as a z value, sum(w theta) / sqrt(sum(w)): the
            effect within the levels of the grouping
    z_L     the same over the floor(k / 2) levels with the smallest theta (at least one)
    z_R     the random-effects mean (DerSimonian-Laird tau^2 from Q) as a z value
Rules (CANDIDATES):
    rule                    family Q, alpha 0.01: refuted when s_Q < 0
    rule_or_within_level    family QW, c_w 1.96: refuted when s_Q < 0 or the smallest z_W over the scan's groupings
                            is below c_w (the claimed direction does not hold within levels);
                            score min(s_Q, min z_W - c_w)
decide also takes the families QL and QR (refuted when s_Q < 0 and z_L, or z_R, of the grouping with the smallest p is
below c_b; score max(s_Q, z - c_b)) and QLW, QRW (either of those or the within-level test).
Refuted exactly when the score is below 0; no usable grouping: inconclusive (score None).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
sys.dont_write_bytecode = True

import math

import numpy as np
import refute_rule as RR


def _rule(family: str, alpha: float, c_b=None, c_w=None) -> dict:
    name = {"Q": "rule", "QW": "rule_or_within_level"}[family]
    return {"name": name, "family": family, "alpha": alpha, "c_b": c_b, "c_w": c_w}


def candidates() -> list[dict]:
    """The rule, then the rule or the within-level test."""
    out = [_rule("Q", 0.01)]
    out += [_rule("QW", 0.01, c_w=1.96)]
    return out


CANDIDATES = candidates()
RULE = CANDIDATES[0]
BY_NAME = {r["name"]: r for r in CANDIDATES}
assert RULE["name"] == RR.RULE["name"]


def rule_by_name(name: str) -> dict:
    if name not in BY_NAME:
        raise SystemExit(f"unknown rule {name!r}")
    return BY_NAME[name]


# ------------------------------------------------------------------------------------------------ level statistics
def usable_levels(st: dict) -> tuple[np.ndarray, np.ndarray]:
    """(theta, se) of the usable levels of one stored grouping. Levels are stored as dicts (results of the model
    step's driver) or as lists [level, n, theta, se, z_loo, usable] (rows of the readings)."""
    th, se = [], []
    for lv in st.get("levels") or []:
        if isinstance(lv, dict):
            t, s, ok = lv.get("theta"), lv.get("se"), lv.get("usable")
        else:
            t, s, ok = lv[2], lv[3], lv[5]
        if ok and t is not None and s is not None and math.isfinite(t) and math.isfinite(s) and s > 0:
            th.append(float(t))
            se.append(float(s))
    return np.array(th), np.array(se)


def z_within(th: np.ndarray, se: np.ndarray) -> float:
    if len(th) == 0:
        return float("nan")
    w = 1.0 / se ** 2
    return float((w * th).sum() / math.sqrt(w.sum()))


def z_low(th: np.ndarray, se: np.ndarray) -> float:
    if len(th) == 0:
        return float("nan")
    h = max(1, len(th) // 2)
    o = np.argsort(th, kind="stable")[:h]
    return z_within(th[o], se[o])


def z_random(th: np.ndarray, se: np.ndarray) -> float:
    if len(th) < 2:
        return z_within(th, se)
    w = 1.0 / se ** 2
    mu = (w * th).sum() / w.sum()
    q = float((w * (th - mu) ** 2).sum())
    c = float(w.sum() - (w * w).sum() / w.sum())
    tau2 = max(0.0, (q - (len(th) - 1)) / c) if c > 0 else 0.0
    ws = 1.0 / (se ** 2 + tau2)
    return float((ws * th).sum() / math.sqrt(ws.sum()))


def _ok(structs: dict) -> list[dict]:
    return [dict(v, name=k) for k, v in sorted(structs.items()) if v.get("status") == "ok"]


def decide(structs: dict, rule: dict) -> tuple[str, float | None]:
    """(verdict, score) of one finding from its stored groupings {name: stored result} (only the groupings to
    decide over: the scan, or one grouping), under one rule (module docstring)."""
    ok = _ok(structs)
    if rule["family"] == "Q":
        return RR.decide(ok, {"test": "Q", "scope": "scan", "alpha": rule["alpha"]})
    if not ok:
        return "inconclusive", None
    best = min(ok, key=lambda r: (r["p_q"], r["name"]))
    p = min(1.0, best["p_q"] * len(ok))
    score = RR._norm_inv(p) - RR._norm_inv(rule["alpha"])
    fam = rule["family"]
    if fam in ("QL", "QLW", "QR", "QRW"):
        zb = (z_low if fam in ("QL", "QLW") else z_random)(*usable_levels(best))
        score = max(score, (zb if math.isfinite(zb) else math.inf) - rule["c_b"])
    if fam in ("QW", "QLW", "QRW"):
        zw = [z_within(*usable_levels(r)) for r in ok]
        zw = [z for z in zw if math.isfinite(z)]
        if zw:
            score = min(score, min(zw) - rule["c_w"])
    return ("refuted" if score < 0 else "survived"), float(score)


def statistics(structs: dict) -> dict:
    """{grouping: {p_q, z_W, z_L, z_R, k}} of the usable groupings."""
    out = {}
    for r in _ok(structs):
        th, se = usable_levels(r)
        out[r["name"]] = {"p_q": r["p_q"], "z_W": z_within(th, se), "z_L": z_low(th, se), "z_R": z_random(th, se),
                          "k": len(th)}
    return out
