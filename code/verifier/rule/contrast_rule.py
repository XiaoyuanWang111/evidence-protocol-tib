"""The contrast rule, and the combined verdict "the rule or the contrast rule", decided from stored grouping results.

A grouping result here is what contrast.evaluate_structure_contrast stores: refute_rule's fields plus z_crude,
z_within, z_d and the rest. Nothing is run again.

THE CONTRAST RULE (alpha 0.01, c_w 1.96). Over the groupings decided together (the scan, or one grouping alone), let S
be the groupings with status ok and a finite z_d, and m = |S| (Bonferroni). A grouping s in S refutes the finding when
    (1) z_crude >= Z_CRUDE (1.96): the effect on all rows is there;
    (2) p_s = min(1, m * (1 - Phi(z_d))) <= alpha: the effect on all rows exceeds the effect within the levels
        (one-sided: an association made between the levels);
    (3) z_within < c_w: the effect within the levels is not established (c_w = None drops this condition).
The finding is refuted when some grouping of S refutes it, survives otherwise, and is inconclusive when S is empty.
Score (higher keeps): min over S of max(Phi^-1(p_s) - Phi^-1(alpha), Z_CRUDE - z_crude, z_within - c_w), a missing
z counting as +inf; refuted implies score <= 0 and score < 0 implies refuted (they differ only where a statistic
equals its threshold exactly).

THE COMBINED VERDICT rule_or_contrast: refuted when the rule (within_level.decide) or the contrast rule refutes on the
same groupings; inconclusive when both are; score the smaller of the scores that exist.

decide(structs, rule) takes {name: grouping result} (or a list of results with "name") and any rule of rule_by_name:
rule, rule_or_within_level, contrast_rule and rule_or_contrast.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
for _p in (_HERE,):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0 if _p == _HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import math

import refute_rule as RR
import within_level as RU

Z_CRUDE = 1.96
WITHIN_LEVEL_RULE = "rule_or_within_level"
# the contrast rule of every published reading
CONTRAST_RULE: str | None = "contrast_rule"


def contrast_rule(alpha: float, c_w: float | None) -> dict:
    return {"name": "contrast_rule", "family": "C", "alpha": alpha, "c_w": c_w}


def combined_rule(c: dict) -> dict:
    return {"name": "rule_or_contrast", "family": "QC", "alpha": RU.RULE["alpha"], "contrast": c}


CANDIDATES = [contrast_rule(0.01, 1.96)]
COMBINED = [combined_rule(c) for c in CANDIDATES]
BY_NAME = {r["name"]: r for r in CANDIDATES + COMBINED}


def rule_by_name(name: str) -> dict:
    if name in BY_NAME:
        return BY_NAME[name]
    return RU.rule_by_name(name)


def roles(contrast: str | None = None) -> dict:
    """{role: rule name} of the four rules read side by side."""
    c = contrast or CONTRAST_RULE
    if c is None:
        raise SystemExit("no contrast rule given")
    if c not in BY_NAME or BY_NAME[c]["family"] != "C":
        raise SystemExit(f"{c!r} is not a contrast candidate")
    return {"rule": RU.RULE["name"], "rule_or_within_level": WITHIN_LEVEL_RULE, "contrast_rule": c,
            "rule_or_contrast": "rule_or_contrast"}


# ------------------------------------------------------------------------------------------------ decisions
def _f(x) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return math.nan
    return v


def _as_dict(structs) -> dict:
    if isinstance(structs, dict):
        return structs
    return {s["name"]: s for s in structs}


def _sf(z: float) -> float:
    from scipy.stats import norm

    return float(norm.sf(z))


def structure_terms(structs, rule: dict) -> list[dict]:
    """Per grouping of S (module docstring): {name, p, refutes, score}, sorted by name."""
    st = _as_dict(structs)
    s_set = [(k, v) for k, v in sorted(st.items()) if v.get("status") == "ok" and math.isfinite(_f(v.get("z_d")))]
    m = len(s_set)
    out = []
    for name, v in s_set:
        p = min(1.0, m * _sf(_f(v["z_d"])))
        zc, zw = _f(v.get("z_crude")), _f(v.get("z_within"))
        terms = [RR._norm_inv(p) - RR._norm_inv(rule["alpha"]), Z_CRUDE - zc if math.isfinite(zc) else math.inf]
        ok_w = True
        if rule["c_w"] is not None:
            terms.append(zw - rule["c_w"] if math.isfinite(zw) else math.inf)
            ok_w = math.isfinite(zw) and zw < rule["c_w"]
        refutes = math.isfinite(zc) and zc >= Z_CRUDE and p <= rule["alpha"] and ok_w
        out.append({"name": name, "p": p, "refutes": bool(refutes), "score": float(max(terms))})
    return out


def decide_contrast(structs, rule: dict) -> tuple[str, float | None]:
    terms = structure_terms(structs, rule)
    if not terms:
        return "inconclusive", None
    refuted = any(t["refutes"] for t in terms)
    return ("refuted" if refuted else "survived"), float(min(t["score"] for t in terms))


def decide(structs, rule: dict) -> tuple[str, float | None]:
    """(verdict, score) of one finding over the groupings given (module docstring)."""
    st = _as_dict(structs)
    fam = rule.get("family")
    if fam == "C":
        return decide_contrast(st, rule)
    if fam == "QC":
        vq, sq = RU.decide(st, RU.RULE)
        vc, sc = decide_contrast(st, rule["contrast"])
        if vq == "inconclusive" and vc == "inconclusive":
            return "inconclusive", None
        score = min(s for s in (sq, sc) if s is not None)
        return ("refuted" if "refuted" in (vq, vc) else "survived"), float(score)
    return RU.decide(st, rule)
