"""The rule: whether a finding's effect differs between the levels of a grouping column more than chance allows.

The rule needs numpy, pandas, scipy and estimators.py only, so the model step can run it inside its sandbox.

Input: the task's data table (a DataFrame, rows in file order), a function effect(df) -> float that is positive when
the finding's direction holds and does not grow with the number of rows (a slope, a correlation, a mean difference),
the finding's claim factors (the columns whose levels the claim itself compares) and the groupings to test (one label
per row).

Groupings from the data (block_structures): every column with 3 to 50 distinct non-missing values, at least 2 rows
per value at the median, and values that are not numbers or are whole numbers; columns that cut the rows the same way
count once (the first in header order). A grouping whose column is a claim factor is not tested.

One grouping (evaluate_structure): the levels with at least MIN_LEVEL_N rows are sized. For each sized level k the
effect on its rows (theta_k) and on all rows outside it (the leave-one-out effect), and the standard error of each
from a stratified bootstrap: B_BOOT replicates that resample rows within every level, seeded by
sha256(RULE_SALT|grouping name). A level is usable when both effects and both standard errors are finite, the standard
errors are positive and at least MIN_FINITE_SHARE of the replicates are finite. The grouping is usable when at least 3
levels are usable and at most MAX_FAIL_SHARE of the sized levels failed. Then Cochran's Q over the usable levels,
Q = sum_k w_k (theta_k - theta_w)^2 with w_k = 1 / se_k^2 and theta_w the weighted mean, against chi-square with
(levels - 1) degrees of freedom (estimators.cochran_q).

Decision (decide, with RULE): over the m usable groupings, p = min(1, m * smallest Q p-value) (Bonferroni over the
columns); the score is Phi^-1(p) - Phi^-1(alpha) with alpha 0.01, and the finding is refuted exactly when the score is
below 0 (p < alpha). No usable grouping: inconclusive. The score orders findings for the area under the curve (higher
keeps). A rule with test "QorLOO" also refutes when the smallest leave-one-out z (leave-out effect over its standard
error) is below Z_LOO; scope "single" uses the grouping with the smallest p without the correction.

Gate (gate): on all rows the effect runs twice with the same finite positive result, each call under GATE_SECONDS.
"""

from __future__ import annotations

import hashlib
import math
import time

import numpy as np

import estimators as E

# The key of the bootstrap's random stream: every published standard error, and so every verdict, depends on it.
RULE_SALT = "xrun-pw-refute"
B_BOOT = 100
MIN_LEVEL_N = 30
MAX_FAIL_SHARE = 1 / 3
MIN_FINITE_SHARE = 0.8
Z_LOO = 1.959964
GATE_SECONDS = 10.0
BLOCK_MIN_LEVELS, BLOCK_MAX_LEVELS, BLOCK_MIN_MEDIAN_ROWS = 3, 50, 2
MISSING = frozenset({"", "na", "nan", "null", "none", "n/a", "<na>"})

# The rule of every published reading: Cochran's Q over the levels of every grouping the data offers, alpha 0.01.
RULE = {"name": "rule", "test": "Q", "scope": "scan", "alpha": 0.01}


# ------------------------------------------------------------------------------------------------ structures
def _norm_inv(p: float) -> float:
    from scipy.stats import norm

    return float(norm.ppf(min(max(p, 1e-300), 1 - 1e-16)))


def block_structures(df) -> list[tuple[str, np.ndarray]]:
    """[(column, labels)] of the groupings the data offers (module docstring)."""
    out, seen = [], set()
    n = len(df)
    for col in df.columns:
        vals = np.array(["" if v is None else str(v).strip() for v in df[col].tolist()], dtype=object)
        miss = np.array([v.lower() in MISSING for v in vals])
        present = vals[~miss]
        levels, counts = np.unique(present.astype(str), return_counts=True) if len(present) else ([], [])
        if not (BLOCK_MIN_LEVELS <= len(levels) <= BLOCK_MAX_LEVELS):
            continue
        if float(np.median(counts)) < BLOCK_MIN_MEDIAN_ROWS:
            continue
        nums = []
        numeric = True
        for v in present:
            try:
                x = float(v)
            except ValueError:
                numeric = False
                break
            if not math.isfinite(x):
                numeric = False
                break
            nums.append(x)
        if numeric and not all(float(x).is_integer() for x in nums):
            continue
        labels = np.where(miss, "", vals).astype(str)
        codes = {v: i for i, v in enumerate(dict.fromkeys(labels.tolist()))}
        sig = hashlib.sha256(",".join(str(codes[v]) for v in labels.tolist()).encode()).hexdigest()
        if sig in seen or n == 0:
            continue
        seen.add(sig)
        out.append((str(col), labels))
    return out


# ------------------------------------------------------------------------------------------------ evaluation
def call_effect(effect, df) -> float:
    try:
        v = float(effect(df))
    except Exception:  # noqa: BLE001 - an effect may fail in any way; the level then fails
        return float("nan")
    return v if math.isfinite(v) else float("nan")


def _se(values: list[float], B: int) -> float:
    a = np.asarray(values, float)
    a = a[np.isfinite(a)]
    if len(a) < max(2, MIN_FINITE_SHARE * B):
        return float("nan")
    return float(a.std(ddof=1))


def evaluate_structure(df, effect, labels, name: str, B: int = B_BOOT, min_n: int = MIN_LEVEL_N) -> dict:
    """Per-level effects, leave-one-level-out effects, bootstrap standard errors, Cochran's Q (module docstring)."""
    lab = np.asarray(labels).astype(str)
    levels = sorted(v for v in set(lab.tolist()) if v.strip().lower() not in MISSING)
    idx = {lev: np.flatnonzero(lab == lev) for lev in levels}
    sized = [lev for lev in levels if len(idx[lev]) >= min_n]
    out = {"name": name, "n_levels": len(levels), "n_sized": len(sized), "status": "ok"}
    if len(sized) < 3:
        out["status"] = "too_few_levels"
        return out
    rows_all = np.concatenate([idx[lev] for lev in levels])
    theta = {lev: call_effect(effect, df.take(idx[lev])) for lev in sized}
    loo = {lev: call_effect(effect, df.take(np.setdiff1d(rows_all, idx[lev]))) for lev in sized}
    seed = int.from_bytes(hashlib.sha256(f"{RULE_SALT}|{name}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    bt = {lev: [] for lev in sized}
    bl = {lev: [] for lev in sized}
    for _ in range(B):
        res = {lev: rng.choice(idx[lev], size=len(idx[lev]), replace=True) for lev in levels}
        for lev in sized:
            bt[lev].append(call_effect(effect, df.take(res[lev])))
            bl[lev].append(call_effect(effect, df.take(np.concatenate([res[j] for j in levels if j != lev]))))
    per = []
    for lev in sized:
        se, se_l = _se(bt[lev], B), _se(bl[lev], B)
        ok = all(math.isfinite(v) for v in (theta[lev], loo[lev], se, se_l)) and se > 0 and se_l > 0
        per.append({"level": lev, "n": len(idx[lev]), "theta": theta[lev], "se": se, "theta_loo": loo[lev],
                    "se_loo": se_l, "z_loo": loo[lev] / se_l if ok else float("nan"), "usable": bool(ok)})
    usable = [p for p in per if p["usable"]]
    out["levels"] = per
    out["n_usable"] = len(usable)
    if len(usable) < 3 or (len(sized) - len(usable)) > MAX_FAIL_SHARE * len(sized):
        out["status"] = "effect_fails"
        return out
    q, qdf, p = E.cochran_q([u["theta"] for u in usable], [u["se"] for u in usable])
    out.update(q=q, q_df=qdf, p_q=p, min_loo_z=float(min(u["z_loo"] for u in usable)))
    return out


def evaluate(df, effect, structures, claim_factors=(), B: int = B_BOOT, min_n: int = MIN_LEVEL_N) -> list[dict]:
    """evaluate_structure for each (name, labels[, column]) of structures; a structure whose column is a claim
    factor is reported as excluded and not evaluated."""
    cf = {str(c) for c in (claim_factors or [])}
    out = []
    for s in structures:
        name, labels = s[0], s[1]
        column = s[2] if len(s) > 2 else name
        if column in cf:
            out.append({"name": name, "status": "excluded"})
            continue
        t0 = time.perf_counter()
        r = evaluate_structure(df, effect, labels, name, B, min_n)
        r["seconds"] = round(time.perf_counter() - t0, 4)
        out.append(r)
    return out


def decide(results: list[dict], rule: dict = RULE) -> tuple[str, float | None]:
    """(verdict, score) of a finding from its grouping results (module docstring); score None when inconclusive."""
    ok = [r for r in results if r.get("status") == "ok"]
    if not ok:
        return "inconclusive", None
    best = min(ok, key=lambda r: (r["p_q"], r["name"]))
    if rule["scope"] == "scan":
        p, loo = min(1.0, best["p_q"] * len(ok)), min(r["min_loo_z"] for r in ok)
    else:
        p, loo = best["p_q"], best["min_loo_z"]
    score = _norm_inv(p) - _norm_inv(rule["alpha"])
    if rule["test"] == "QorLOO":
        score = min(score, loo - Z_LOO)
    return ("refuted" if score < 0 else "survived"), float(score)


def gate(effect, df, max_s: float = GATE_SECONDS) -> dict:
    """The gate on all rows: the effect runs, is deterministic, finite and > 0, each call under max_s seconds."""
    vals, secs = [], []
    for _ in range(2):
        t0 = time.perf_counter()
        try:
            v = float(effect(df))
        except Exception as exc:  # noqa: BLE001
            return {"ok": False, "reason": f"error: {type(exc).__name__}: {str(exc)[:200]}", "value": None,
                    "seconds": round(time.perf_counter() - t0, 4)}
        secs.append(time.perf_counter() - t0)
        vals.append(v)
    out = {"ok": False, "value": vals[0], "seconds": round(max(secs), 4)}
    if not all(math.isfinite(v) for v in vals):
        out["reason"] = "not_finite"
    elif vals[0] != vals[1] and abs(vals[0] - vals[1]) > 1e-12 * max(1.0, abs(vals[0])):
        out["reason"] = "not_deterministic"
    elif vals[0] <= 0:
        out["reason"] = "not_positive"
    elif max(secs) >= max_s:
        out["reason"] = "too_slow"
    else:
        out.update(ok=True, reason="ok")
    return out


# ------------------------------------------------------------------------------------------------ the key's effect
def key_effect(ms: dict, names: dict, direction):
    """(effect(df), claim factors, needed columns) of a claim from the answer key: estimators.estimate of its spec,
    times the claimed direction (the caller sets the direction of a claim that states none)."""
    kind = ms["kind"]
    cols = {names["outcome"], names["secondary"]} if kind == "response_association" else {E.response_column(ms, names)}
    for k in ("predictor", "group", "second"):
        if ms.get(k):
            cols.add(ms[k])
    if kind == "within_batch":
        cols.add("batch_id")
    cols = sorted(cols)
    d = int(direction)

    def effect(df):
        T = {c: df[c].to_numpy() for c in cols}
        return d * E.estimate(T, ms, names).theta

    factors = []
    if kind in ("within_group", "modification", "group_difference") and ms.get("group"):
        factors.append(ms["group"])
    if kind == "within_batch":
        factors.append("batch_id")
    return effect, factors, cols
