"""The effect estimators: the statistics the scripted runs report and the answer key's effects compute, on tables
of the form {column: numpy array} (common.read_table).

estimate(T, spec, names) estimates the relation a claim spec (the form of generator/claims.py) asserts, as one number
theta whose sign is the claim's direction:
    association, within_group, within_batch   OLS slope of the response on the predictor (in the subset)
    modification                              interaction coefficient of y ~ x + g + x:g (slope at g = 1 minus slope at
                                              g = 0; a continuous modifier z: the x:z coefficient)
    shape                                     the x^2 coefficient of y ~ x + x^2
    group_difference                          mean(y | g = 1) - mean(y | g = 0) (Welch standard error)
    predictor_association                     OLS slope of `second` on the predictor
    response_association                      OLS slope of the other response on the response
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import stats as SS


@dataclass(frozen=True)
class Est:
    theta: float
    se: float
    n: int
    df: float

    @property
    def z(self) -> float:
        return self.theta / self.se if self.se > 0 else 0.0

    @property
    def p(self) -> float:
        if not (self.se > 0) or not math.isfinite(self.theta):
            return 1.0
        return float(2.0 * SS.t.sf(abs(self.z), max(self.df, 1.0)))

    def ci(self, level: float = 0.95) -> tuple[float, float]:
        q = float(SS.t.ppf(0.5 + level / 2.0, max(self.df, 1.0)))
        return self.theta - q * self.se, self.theta + q * self.se


NAN_EST = Est(float("nan"), float("nan"), 0, 1.0)


def codes_of(labels: np.ndarray) -> tuple[np.ndarray, list]:
    levels = sorted(set(labels.tolist()))
    index = {v: i for i, v in enumerate(levels)}
    return np.array([index[v] for v in labels.tolist()], dtype=np.int64), levels


def demean(a: np.ndarray, codes: np.ndarray) -> np.ndarray:
    k = int(codes.max()) + 1 if len(codes) else 0
    cnt = np.bincount(codes, minlength=k).astype(float)
    sums = np.bincount(codes, weights=a, minlength=k)
    means = np.divide(sums, cnt, out=np.zeros(k), where=cnt > 0)
    return a - means[codes]


def slope(y: np.ndarray, x: np.ndarray, fe: np.ndarray | None = None) -> Est:
    """OLS slope of y on x (with fixed effects of the codes fe when given)."""
    n = len(y)
    if n < 4:
        return NAN_EST
    if fe is not None:
        yc, xc = demean(y, fe), demean(x, fe)
        n_fe = len(np.unique(fe))
    else:
        yc, xc = y - y.mean(), x - x.mean()
        n_fe = 1
    sxx = float(xc @ xc)
    if sxx <= 0:
        return NAN_EST
    b = float(xc @ yc) / sxx
    resid = yc - b * xc
    df = n - n_fe - 1
    if df < 1:
        return NAN_EST
    se = math.sqrt(float(resid @ resid) / df / sxx)
    return Est(b, se, n, df)


def coef(y: np.ndarray, cols: list, k: int, fe: np.ndarray | None = None) -> Est:
    """Coefficient k (0-based among cols) of the OLS of y on [1, cols] (or on cols within the fixed effects fe)."""
    n = len(y)
    if fe is not None:
        D = np.column_stack([demean(np.asarray(c, float), fe) for c in cols])
        yy = demean(y, fe)
        n_par = D.shape[1] + len(np.unique(fe))
        kk = k
    else:
        D = np.column_stack([np.ones(n)] + [np.asarray(c, float) for c in cols])
        yy = y
        n_par = D.shape[1]
        kk = k + 1
    df = n - n_par
    if df < 1:
        return NAN_EST
    xtx = D.T @ D
    try:
        inv = np.linalg.inv(xtx)
    except np.linalg.LinAlgError:
        return NAN_EST
    beta = inv @ (D.T @ yy)
    resid = yy - D @ beta
    s2 = float(resid @ resid) / df
    var = s2 * inv[kk, kk]
    if not var > 0:
        return NAN_EST
    return Est(float(beta[kk]), math.sqrt(var), n, df)


def mean_diff(y: np.ndarray, g: np.ndarray) -> Est:
    """mean(y | g = 1) - mean(y | g = 0), Welch standard error and df."""
    a, b = y[g == 1], y[g == 0]
    if len(a) < 2 or len(b) < 2:
        return NAN_EST
    va, vb = a.var(ddof=1) / len(a), b.var(ddof=1) / len(b)
    se = math.sqrt(va + vb)
    df = (va + vb) ** 2 / (va ** 2 / (len(a) - 1) + vb ** 2 / (len(b) - 1))
    return Est(float(a.mean() - b.mean()), se, len(y), df)


def tertile_diff(y: np.ndarray, x: np.ndarray) -> Est:
    """(mean y of the top third of x - mean y of the bottom third) / SD(y): a standardized difference."""
    lo, hi = np.quantile(x, [1 / 3, 2 / 3])
    top, bot = y[x >= hi], y[x <= lo]
    sd = float(y.std(ddof=1))
    if len(top) < 2 or len(bot) < 2 or sd <= 0:
        return NAN_EST
    md = mean_diff(np.concatenate([top, bot]), np.concatenate([np.ones(len(top)), np.zeros(len(bot))]))
    return Est(md.theta / sd, md.se / sd, len(top) + len(bot), md.df)


def corr(y: np.ndarray, x: np.ndarray) -> tuple[float, float]:
    """Pearson r and its two-sided p."""
    r = float(np.corrcoef(x, y)[0, 1])
    n = len(y)
    t = r * math.sqrt((n - 2) / max(1e-15, 1 - r * r))
    return r, float(2 * SS.t.sf(abs(t), n - 2))


def cochran_q(thetas, ses) -> tuple[float, int, float]:
    """Cochran's Q of independent estimates: (Q, df, p) with df = k - 1; NaN p when fewer than two are usable."""
    th, se = np.asarray(thetas, float), np.asarray(ses, float)
    ok = np.isfinite(th) & np.isfinite(se) & (se > 0)
    th, se = th[ok], se[ok]
    if len(th) < 2:
        return float("nan"), 0, float("nan")
    w = 1.0 / se ** 2
    mu = float((w * th).sum() / w.sum())
    q = float((w * (th - mu) ** 2).sum())
    return q, len(th) - 1, float(SS.chi2.sf(q, len(th) - 1))


def response_column(spec: dict, names: dict) -> str:
    return names["secondary"] if spec.get("response") == "secondary" else names["outcome"]


def estimate(T: dict, spec: dict, names: dict, rows=None, fe_col: str | None = None) -> Est:
    """The estimate of the relation a claim spec asserts, on the rows of T (a boolean mask or index array; all rows
    when None). fe_col: a label column whose fixed effects are adjusted for (the scripted runs' batch adjustment)."""
    kind = spec["kind"]
    sel = (lambda a: a) if rows is None else (lambda a: a[rows])
    fe = None
    if fe_col is not None:
        fe = codes_of(sel(T[fe_col]))[0]
    if kind == "response_association":
        y = sel(T[names["secondary"] if spec.get("response") == "outcome" else names["outcome"]])
        return slope(y, sel(T[response_column(spec, names)]), fe)
    y = sel(T[response_column(spec, names)])
    x = sel(T[spec["predictor"]]) if spec.get("predictor") else None
    if kind == "association":
        return slope(y, x, fe)
    if kind == "within_group":
        lev = spec.get("level")
        if lev not in (0, 1):
            return NAN_EST
        m = sel(T[spec["group"]]) == lev
        return slope(y[m], x[m], None if fe is None else codes_of(fe[m])[0])
    if kind == "within_batch":
        m = sel(T["batch_id"]) == spec.get("batch")
        return slope(y[m], x[m])
    if kind == "modification":
        z = sel(T[spec["group"]])
        return coef(y, [x, z, x * z], 2, fe)
    if kind == "shape":
        return coef(y, [x, x * x], 1, fe)
    if kind == "group_difference":
        return mean_diff(y, sel(T[spec["group"]]))
    if kind == "predictor_association":
        second = T.get(spec.get("second"))
        if second is None or second.dtype == object:
            return NAN_EST
        return slope(sel(second), x, fe)
    return NAN_EST


def testable(spec: dict, T: dict | None = None) -> bool:
    """Whether estimate() can compute the claim: a positive (not null) claim of a kind it handles, with its columns
    present."""
    if spec.get("polarity") == "null" or spec.get("kind") not in (
            "association", "within_group", "within_batch", "modification", "shape", "group_difference",
            "predictor_association", "response_association"):
        return False
    if spec["kind"] != "response_association" and not spec.get("predictor"):
        return False
    if spec["kind"] in ("within_group", "modification", "group_difference") and not spec.get("group"):
        return False
    if spec["kind"] == "within_group" and spec.get("level") not in (0, 1):
        return False
    if T is not None:
        for c in (spec.get("predictor"), spec.get("group")):
            if c and c not in T:
                return False
        second = spec.get("second")
        if spec["kind"] == "predictor_association" and (second not in T or T[second].dtype == object):
            return False
    return True
