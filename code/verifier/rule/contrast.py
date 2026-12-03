"""The contrast statistic: the effect on all rows against the effect within the levels of a grouping.

It needs numpy, pandas, scipy, refute_rule.py and estimators.py only, so it can run beside them in the model step's
sandbox; on the host it puts its own folder on sys.path.

    import contrast as CT
    res = CT.evaluate_contrast(df, effect, structures, claim_factors, B=100, min_n=30)
    # structures: [(name, labels) or (name, labels, column)], as refute_rule.evaluate takes them

evaluate_structure_contrast(df, effect, labels, name, B, min_n) is refute_rule.evaluate_structure step for step: the
same levels, the same seed sha256(RULE_SALT|<name>), the same random draws in the same order
(one resample per level, every level, per replicate), the same effect calls on them, the same fields. Its per-level
results, Q, p_q and min_loo_z are therefore bit-identical to those of refute_rule. From the SAME resamples, with no
further rng draw, it adds (all rows of the non-missing levels = rows_all, in level order):

    theta_crude     effect(rows_all)
    se_crude        sd over replicates of theta_crude*(b) = effect(the concatenation of every level's resample b)
    z_crude         theta_crude / se_crude
    theta_within    sum_l w_l theta_l / sum_l w_l over the usable levels, w_l = 1 / se_l^2 (the usual bootstrap se)
    z_within        sum_l w_l theta_l / sqrt(sum_l w_l)  (within_level.z_within, the same expression)
    d               theta_crude - theta_within
    se_d            sd over replicates of theta_crude*(b) - theta_within*(b), theta_within*(b) = sum_l w_l
                    theta_l*(b) / sum_l w_l with the fixed w_l; a replicate with a non-finite term is dropped
    z_d             d / se_d
    n_boot_d        the replicates kept for se_d
Standard deviations use ddof = 1 and need at least max(2, MIN_FINITE_SHARE * B) finite replicates (refute_rule._se);
otherwise the value is NaN, and so is every z built on it. The fields are added whenever the bootstrap ran (status ok
or effect_fails); a grouping with fewer than 3 sized levels returns before any effect call, as in refute_rule.
The extra cost is one effect call on all rows per replicate, plus one.
"""

from __future__ import annotations

import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
if _HERE.is_dir() and str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

import hashlib
import math
import time

import estimators as E
import numpy as np
import refute_rule as RR

CONTRAST_FIELDS = ("theta_crude", "se_crude", "z_crude", "theta_within", "z_within", "d", "se_d", "z_d", "n_boot_d")
NAN = float("nan")


def _z(num: float, den: float) -> float:
    if not (math.isfinite(num) and math.isfinite(den)) or den <= 0:
        return NAN
    return float(num / den)


def contrast_fields(crude: float, crude_b: list[float], usable: list[dict], bt: dict, B: int) -> dict:
    """The added fields (module doc) from the crude effect, its replicates, the usable levels (dicts with level,
    theta, se) and their replicates {level: [theta_l*(b)]}."""
    se_crude = RR._se(crude_b, B)
    out = {"theta_crude": crude, "se_crude": se_crude, "z_crude": _z(crude, se_crude)}
    if not usable:
        out.update(theta_within=NAN, z_within=NAN, d=NAN, se_d=NAN, z_d=NAN, n_boot_d=0)
        return out
    th = np.array([u["theta"] for u in usable], float)
    se = np.array([u["se"] for u in usable], float)
    w = 1.0 / se ** 2
    within = float((w * th).sum() / w.sum())
    z_within = float((w * th).sum() / math.sqrt(w.sum()))
    reps = np.array([bt[u["level"]] for u in usable], float)           # (levels, B)
    cb = np.asarray(crude_b, float)
    keep = np.isfinite(cb) & np.isfinite(reps).all(axis=0)
    diff = np.full(len(cb), NAN)
    diff[keep] = cb[keep] - (w @ reps[:, keep]) / w.sum()
    se_d = RR._se(diff.tolist(), B)
    d = crude - within if math.isfinite(crude) else NAN
    out.update(theta_within=within, z_within=z_within, d=d, se_d=se_d, z_d=_z(d, se_d), n_boot_d=int(keep.sum()))
    return out


def evaluate_structure_contrast(df, effect, labels, name: str, B: int = RR.B_BOOT, min_n: int = RR.MIN_LEVEL_N) -> dict:
    """refute_rule.evaluate_structure with the contrast fields (module doc)."""
    lab = np.asarray(labels).astype(str)
    levels = sorted(v for v in set(lab.tolist()) if v.strip().lower() not in RR.MISSING)
    idx = {lev: np.flatnonzero(lab == lev) for lev in levels}
    sized = [lev for lev in levels if len(idx[lev]) >= min_n]
    out = {"name": name, "n_levels": len(levels), "n_sized": len(sized), "status": "ok"}
    if len(sized) < 3:
        out["status"] = "too_few_levels"
        return out
    rows_all = np.concatenate([idx[lev] for lev in levels])
    theta = {lev: RR.call_effect(effect, df.take(idx[lev])) for lev in sized}
    loo = {lev: RR.call_effect(effect, df.take(np.setdiff1d(rows_all, idx[lev]))) for lev in sized}
    crude = RR.call_effect(effect, df.take(rows_all))
    seed = int.from_bytes(hashlib.sha256(f"{RR.RULE_SALT}|{name}".encode()).digest()[:8], "big")
    rng = np.random.default_rng(seed)
    bt = {lev: [] for lev in sized}
    bl = {lev: [] for lev in sized}
    crude_b = []
    for _ in range(B):
        res = {lev: rng.choice(idx[lev], size=len(idx[lev]), replace=True) for lev in levels}
        for lev in sized:
            bt[lev].append(RR.call_effect(effect, df.take(res[lev])))
            bl[lev].append(RR.call_effect(effect, df.take(np.concatenate([res[j] for j in levels if j != lev]))))
        crude_b.append(RR.call_effect(effect, df.take(np.concatenate([res[j] for j in levels]))))
    per = []
    for lev in sized:
        se, se_l = RR._se(bt[lev], B), RR._se(bl[lev], B)
        ok = all(math.isfinite(v) for v in (theta[lev], loo[lev], se, se_l)) and se > 0 and se_l > 0
        per.append({"level": lev, "n": len(idx[lev]), "theta": theta[lev], "se": se, "theta_loo": loo[lev],
                    "se_loo": se_l, "z_loo": loo[lev] / se_l if ok else float("nan"), "usable": bool(ok)})
    usable = [p for p in per if p["usable"]]
    out["levels"] = per
    out["n_usable"] = len(usable)
    extra = contrast_fields(crude, crude_b, usable, bt, B)
    if len(usable) < 3 or (len(sized) - len(usable)) > RR.MAX_FAIL_SHARE * len(sized):
        out["status"] = "effect_fails"
        out.update(extra)
        return out
    q, qdf, p = E.cochran_q([u["theta"] for u in usable], [u["se"] for u in usable])
    out.update(q=q, q_df=qdf, p_q=p, min_loo_z=float(min(u["z_loo"] for u in usable)))
    out.update(extra)
    return out


def evaluate_contrast(df, effect, structures, claim_factors=(), B: int = RR.B_BOOT,
                      min_n: int = RR.MIN_LEVEL_N) -> list[dict]:
    """refute_rule.evaluate with evaluate_structure_contrast: each (name, labels[, column]) of structures in order; a
    structure whose column is one of the claim factors is reported as {"name", "status": "excluded"} and not
    evaluated (a structure given without a column is matched by its name)."""
    cf = {str(c) for c in (claim_factors or [])}
    out = []
    for s in structures:
        name, labels = s[0], s[1]
        column = s[2] if len(s) > 2 else name
        if column in cf:
            out.append({"name": name, "status": "excluded"})
            continue
        t0 = time.perf_counter()
        r = evaluate_structure_contrast(df, effect, labels, name, B, min_n)
        r["seconds"] = round(time.perf_counter() - t0, 4)
        out.append(r)
    return out
