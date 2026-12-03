"""The decisions over a selection of grouping columns, with weighted Bonferroni, from stored grouping results.

Nothing is run again: every function reads what contrast.evaluate_structure_contrast stored per grouping (the rows of
domain_evidence_from_key.py). Rules (RULES): rule (within_level.RULE), contrast = the contrast rule
(contrast_rule.py), combined = the rule or the contrast rule (rule_or_contrast).

WEIGHTED BONFERRONI. Each rule decides over its usable groupings U among those given (rule: status ok; contrast:
status ok and a finite z_d). A grouping s of U carries a multiplier c_s = 1 / w_s, its share of alpha being w_s:
    stated = None or no usable grouping of U is stated, or every one is:  c_s = |U| for all s (plain Bonferroni)
    otherwise: half of alpha shared equally by the usable stated groupings U1, half by the other usable ones U2:
               c_s = 2 |U1| on U1, 2 |U2| on U2
The rule refutes when min over U of min(1, c_s p_Q,s) < alpha (score Phi^-1(that) - Phi^-1(alpha) < 0); the contrast
rule's condition (2) becomes min(1, c_s (1 - Phi(z_d,s))) <= alpha, conditions (1) and (3) unchanged. With equal
multipliers both reduce to the decisions of within_level.decide and contrast_rule.decide bit for bit (the same floats,
since min(1, m p) is monotone in p and m p is computed as there); rule_decision and the readout's tool_check compare
them.

SELECTIONS (selections()), from the domain step's labels of one world and evidence condition (columns in internal
names; "stated" is a column the step marks noted):
    scan          the seven columns (GROUP_COLUMNS)
    roles         the columns labelled processing; none labelled: scan
    stated        the columns labelled processing and noted; none: roles
    weighted      roles' columns, with the noted ones as U1's candidates (no noted column: roles; no processing
                  column: scan)
    oracle        batch_id alone
    oracle_processing  the columns whose planted role is processing
    random_k      (random_as_roles, random_as_stated) for a selection of k columns: the mean over all C(7, k)
                  subsets of k columns of the plain Bonferroni decision (exact, no draw): subset_table(), random_k()
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "planted_worlds"):
    if str(_p) not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import itertools
import math

import refute_rule as RR
import within_level as RU

import contrast_rule as CR
import seven_groupings as RW

RULE = RU.RULE
CONTRAST = CR.rule_by_name("contrast_rule")
COMBINED = CR.rule_by_name("rule_or_contrast")
RULES = {"rule": RULE, "contrast": CONTRAST, "combined": COMBINED}
COLUMNS = tuple(RW.GROUP_COLUMNS)
STRUCT = {c: f"block:{c}" for c in COLUMNS}
VARIANTS = ("scan", "roles", "stated", "weighted", "oracle", "oracle_processing", "random_as_roles", "random_as_stated")
NONE_VARIANTS = ("scan", "oracle", "oracle_processing")


# ------------------------------------------------------------------------------------------------ multipliers
def multipliers(usable: list[str], stated=None) -> dict:
    """{grouping: c_s} over the usable groupings (module doc)."""
    m = len(usable)
    st = set(stated or ())
    u1 = [n for n in usable if n in st]
    u2 = [n for n in usable if n not in st]
    if not u1 or not u2:
        return {n: m for n in usable}
    return {**{n: 2 * len(u1) for n in u1}, **{n: 2 * len(u2) for n in u2}}


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return math.nan


# ------------------------------------------------------------------------------------------------ decisions
def decide_rule(structs: dict, stated=None, alpha: float = RULE["alpha"]) -> tuple[str, float | None]:
    """(verdict, score) of the rule over the groupings given, weighted by stated (module doc)."""
    ok = [(k, v) for k, v in sorted(structs.items()) if v.get("status") == "ok"]
    if not ok:
        return "inconclusive", None
    c = multipliers([k for k, _ in ok], stated)
    p = min(min(1.0, v["p_q"] * c[k]) for k, v in ok)
    score = RR._norm_inv(p) - RR._norm_inv(alpha)
    return ("refuted" if score < 0 else "survived"), float(score)


def contrast_terms(structs: dict, rule: dict = CONTRAST, stated=None) -> list[dict]:
    """contrast_rule.structure_terms with the multipliers of the module doc."""
    s_set = [(k, v) for k, v in sorted(structs.items()) if v.get("status") == "ok" and math.isfinite(_f(v.get("z_d")))]
    c = multipliers([k for k, _ in s_set], stated)
    out = []
    for name, v in s_set:
        p = min(1.0, c[name] * CR._sf(_f(v["z_d"])))
        zc, zw = _f(v.get("z_crude")), _f(v.get("z_within"))
        terms = [RR._norm_inv(p) - RR._norm_inv(rule["alpha"]), CR.Z_CRUDE - zc if math.isfinite(zc) else math.inf]
        ok_w = True
        if rule["c_w"] is not None:
            terms.append(zw - rule["c_w"] if math.isfinite(zw) else math.inf)
            ok_w = math.isfinite(zw) and zw < rule["c_w"]
        refutes = math.isfinite(zc) and zc >= CR.Z_CRUDE and p <= rule["alpha"] and ok_w
        out.append({"name": name, "p": p, "refutes": bool(refutes), "score": float(max(terms))})
    return out


def decide_contrast(structs: dict, rule: dict = CONTRAST, stated=None) -> tuple[str, float | None]:
    terms = contrast_terms(structs, rule, stated)
    if not terms:
        return "inconclusive", None
    return ("refuted" if any(t["refutes"] for t in terms) else "survived"), float(min(t["score"] for t in terms))


def decide(structs: dict, role: str, stated=None) -> tuple[str, float | None]:
    """(verdict, score) of one rule role (RULES) over the groupings given."""
    if role == "rule":
        return decide_rule(structs, stated)
    if role == "contrast":
        return decide_contrast(structs, CONTRAST, stated)
    if role == "combined":
        vq, sq = decide_rule(structs, stated)
        vc, sc = decide_contrast(structs, CONTRAST, stated)
        if vq == "inconclusive" and vc == "inconclusive":
            return "inconclusive", None
        return ("refuted" if "refuted" in (vq, vc) else "survived"), float(min(s for s in (sq, sc) if s is not None))
    raise ValueError(role)


def rule_decision(structs: dict, role: str) -> tuple[str, float | None]:
    """The decision of a role by within_level.decide or contrast_rule.decide, for the tool check."""
    return CR.decide(structs, RULES[role]) if role != "rule" else RU.decide(structs, RULE)


# ------------------------------------------------------------------------------------------------ selections
def structs_of(row: dict, columns) -> dict:
    st = row.get("structures") or {}
    return {STRUCT[c]: st[STRUCT[c]] for c in columns if STRUCT[c] in st}


def selections(roles: dict | None, stated: dict | None, planted: dict) -> dict:
    """{variant: (columns, stated columns or None)} of one world and condition (module doc). roles and stated are
    {internal column: label / noted} of the step (None: condition none); planted {internal column: planted role}."""
    out = {"scan": (COLUMNS, None), "oracle": (("batch_id",), None),
           "oracle_processing": (tuple(c for c in COLUMNS if planted[c] == "processing"), None)}
    if roles is None:
        return out
    proc = tuple(c for c in COLUMNS if roles.get(c) == "processing")
    st = tuple(c for c in proc if (stated or {}).get(c))
    out["roles"] = (proc or COLUMNS, None)
    out["stated"] = (st or out["roles"][0], None)
    out["weighted"] = (proc, st) if proc else (COLUMNS, None)
    return out


def decide_selection(row: dict, columns, stated_cols, role: str) -> tuple[str, float | None]:
    sel = structs_of(row, columns)
    stated = {STRUCT[c] for c in stated_cols} if stated_cols else None
    return decide(sel, role, stated)


# ------------------------------------------------------------------------------------------------ random_k
MASKS = tuple(range(1, 1 << len(COLUMNS)))


def mask_of(columns) -> int:
    return sum(1 << COLUMNS.index(c) for c in columns)


def subset_table(row: dict) -> dict:
    """{role: [refuted (bool) for mask 0..127]} of one evaluated row under plain Bonferroni (mask 0: nothing, not
    refuted). The same arithmetic as decide_rule and contrast_terms with equal multipliers."""
    st = row.get("structures") or {}
    fr, ct = [], []
    for c in COLUMNS:
        v = st.get(STRUCT[c]) or {}
        ok = v.get("status") == "ok"
        fr.append(v["p_q"] if ok else None)
        zd, zc, zw = _f(v.get("z_d")), _f(v.get("z_crude")), _f(v.get("z_within"))
        if ok and math.isfinite(zd):
            cond = math.isfinite(zc) and zc >= CR.Z_CRUDE and math.isfinite(zw) and zw < CONTRAST["c_w"]
            ct.append((CR._sf(zd), cond))
        else:
            ct.append(None)
    a_q, a_c = RULE["alpha"], CONTRAST["alpha"]
    out = {"rule": [False] * (len(MASKS) + 1), "contrast": [False] * (len(MASKS) + 1),
           "combined": [False] * (len(MASKS) + 1)}
    for mask in MASKS:
        idx = [i for i in range(len(COLUMNS)) if mask >> i & 1]
        ps = [fr[i] for i in idx if fr[i] is not None]
        q = bool(ps) and min(min(1.0, p * len(ps)) for p in ps) < a_q
        cs = [ct[i] for i in idx if ct[i] is not None]
        c = any(cond and min(1.0, len(cs) * sf) <= a_c for sf, cond in cs)
        out["rule"][mask], out["contrast"][mask], out["combined"][mask] = q, c, q or c
    return out


def random_k(table: dict, k: int) -> dict:
    """{role: mean refuted over the C(7, k) subsets of k columns} of one row's subset_table."""
    masks = [mask_of(s) for s in itertools.combinations(COLUMNS, k)]
    return {role: sum(table[role][m] for m in masks) / len(masks) for role in RULES}
