"""Scripted runs: RUNS independent analyses per world, each writing 4-6 findings as short free text with numbers.

Every run sees the same 1,200 visible units (the plain rendering of the world) and draws, from its own stream
sha256(ANALYST_SALT|<seed>|<run>) (the same in every setting, so settings differ only in the data):
    a random hold-out split (30% hold-out, 70% exploration; selection uses the exploration split only);
    a style (screener, subgroups, shapes, careful, fisher) that weights its finding slots;
    a menu: which continuous predictors it screens (50-100%), batch fixed effects or not, alpha 0.05 or 0.01,
    whether it validates on its hold-out (same sign and p < 0.05 there, else the next candidate), how often it
    reports the estimate from all units instead of the exploration split, its preferred association estimand (OLS
    slope, Pearson correlation, standardized top-vs-bottom-tertile difference), and its wording conventions.
Slots: assoc (the next most significant screened predictor), subgroup (best predictor x group interaction: fishing
over 8 groups), within (best predictor x group x level cell), curvature (best quadratic term), groupdiff (best group
mean difference), secondary (best predictor of the additional response), null (a clearly null predictor reported as
no association), hetero (an association whose within-batch slopes differ, Cochran Q), descriptive (means, spreads,
batch differences, group shares). A slot with no candidate passing its rule falls back to a descriptive finding.

analyse_world returns two documents (the fresh-worlds reading writes them as runs.json and key.json):
    runs    the finding texts per run (what a verifier may be shown)
    key     per finding the claim spec, its labels and class, what was estimated where, and per run the menu and
            hold-out units: never shown to a verifier
"""

from __future__ import annotations

import hashlib

import numpy as np

import common as C
import estimators as E
import truth as TR
import worlds as W

# Keys each run's stream (its split, style, menu and wording): the published numbers depend on it.
ANALYST_SALT = "xrun-pw-analyst"
HOLDOUT_FRACTION = 0.3
RUNS = 6
SLOTS = ("assoc", "subgroup", "within", "curvature", "groupdiff", "secondary", "null", "hetero", "descriptive")
STYLES = {
    "screener": (0.55, 0.07, 0.07, 0.06, 0.04, 0.05, 0.03, 0.02, 0.11),
    "subgroups": (0.40, 0.16, 0.16, 0.04, 0.05, 0.03, 0.02, 0.02, 0.12),
    "shapes": (0.45, 0.05, 0.05, 0.16, 0.03, 0.05, 0.03, 0.02, 0.16),
    "careful": (0.45, 0.05, 0.05, 0.04, 0.02, 0.05, 0.09, 0.07, 0.18),
    "fisher": (0.36, 0.14, 0.20, 0.08, 0.14, 0.02, 0.00, 0.00, 0.06),   # alpha 0.05, never validates
}
STYLE_P = {"screener": 0.30, "subgroups": 0.22, "shapes": 0.16, "careful": 0.16, "fisher": 0.16}
VALIDATED_SLOTS = ("assoc", "subgroup", "within", "curvature", "groupdiff", "secondary")
DESCRIPTIVES = ("summary", "batch_anova", "composition", "secondary_summary", "distribution", "batch_sizes", "range")
FALLBACK = ("assoc", "within", "descriptive")


def run_rng(seed: int, run: int) -> np.random.Generator:
    h = hashlib.sha256(f"{ANALYST_SALT}|{int(seed)}|{int(run)}".encode()).digest()
    return np.random.Generator(np.random.PCG64(int.from_bytes(h[:8], "big")))


# ------------------------------------------------------------------------------------------------ wording
class Writer:
    """Wording conventions of one run."""

    def __init__(self, rng: np.random.Generator, names: dict, vocabulary: dict):
        self.name_style = int(rng.integers(3))
        self.p_style = int(rng.integers(3))
        self.dec = int(rng.choice([2, 3]))
        self.ci_style = int(rng.integers(2))
        self.units = vocabulary["unit_plural"]
        self.unit = vocabulary["unit_singular"]
        self.names = names
        self.rng = rng

    def v(self, name: str) -> str:
        if self.name_style == 0:
            return f"`{name}`"
        if self.name_style == 1:
            return name
        return name.replace("_", " ")

    def num(self, x: float, dec: int | None = None) -> str:
        d = self.dec if dec is None else dec
        s = f"{x:.{d}f}"
        return "0." + "0" * d if s.startswith("-") and float(s) == 0 else s

    def p(self, p: float) -> str:
        if self.p_style == 0:
            return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"
        if self.p_style == 1:
            return f"P = {p:.1e}"
        return "p < .001" if p < 0.001 else f"p = {p:.3f}".replace("0.", ".", 1)

    def ci(self, lo: float, hi: float) -> str:
        if self.ci_style == 0:
            return f"95% CI {self.num(lo)} to {self.num(hi)}"
        return f"95% CI [{self.num(lo)}, {self.num(hi)}]"

    def pick(self, options: list[str]) -> str:
        return options[int(self.rng.integers(len(options)))]


def _dir_words(sign: int) -> dict:
    up = sign > 0
    return {"higher": "higher" if up else "lower", "rises": "rises" if up else "falls",
            "positively": "positively" if up else "negatively", "positive": "positive" if up else "negative",
            "increase": "increase" if up else "decrease", "steepens": "steepens" if up else "flattens",
            "convex": "convex" if up else "concave"}


# ------------------------------------------------------------------------------------------------ one run
class Run:
    def __init__(self, wd: W.WorldData, T: dict, seed: int, run: int):
        self.wd, self.T, self.seed, self.run = wd, T, int(seed), int(run)
        self.names = wd.names
        self.y_name, self.w_name = self.names["outcome"], self.names["secondary"]
        rng = run_rng(seed, run)
        self.rng = rng
        n = len(T["unit_id"])
        perm = rng.permutation(n)
        k = round(HOLDOUT_FRACTION * n)
        self.hold = np.zeros(n, bool)
        self.hold[perm[:k]] = True
        self.explore = ~self.hold
        self.all = np.ones(n, bool)
        styles = list(STYLE_P)
        self.style = str(rng.choice(styles, p=[STYLE_P[s] for s in styles]))
        self.n_findings = int(rng.choice([4, 5, 6]))
        cont = list(self.names["continuous"])
        frac = float(rng.choice([0.75, 1.0], p=[0.3, 0.7]))
        pick = set(rng.choice(cont, size=round(frac * len(cont)), replace=False).tolist())
        self.screened = [c for c in cont if c in pick]
        self.groups = list(self.names["groups"])
        self.batch_adjust = bool(rng.random() < 0.35)
        self.alpha = 0.05 if rng.random() < 0.6 else 0.01
        self.validate = bool(rng.random() < 0.5)
        if self.style == "fisher":
            self.alpha, self.validate = 0.05, False
        self.p_all = float(rng.choice([0.0, 0.5, 1.0]))
        self.estimand = str(rng.choice(["slope", "correlation", "std_diff"], p=[0.5, 0.3, 0.2]))
        w = np.array(STYLES[self.style])
        self.slots = ["assoc"] + [str(s) for s in rng.choice(SLOTS, size=self.n_findings - 1, p=w / w.sum())]
        voc = C.project().aw.V.vocabulary(wd.world.structure["vocabulary"])
        self.wr = Writer(rng, self.names, voc)
        self.used_keys: set = set()
        self.used_pred: set = set()
        self.used_desc: set = set()
        self._codes = E.codes_of(T["batch_id"])[0]

    # -------------------------------------------------------------------------------------- estimation helpers
    def fe(self, rows):
        return E.codes_of(self.T["batch_id"][rows])[0] if self.batch_adjust else None

    def est(self, kind: str, rows, x=None, g=None, level=None, y=None, adjust=True) -> E.Est:
        T = self.T
        yy = T[y or self.y_name][rows]
        fe = self.fe(rows) if adjust else None
        if kind == "slope":
            return E.slope(yy, T[x][rows], fe)
        if kind == "within":
            m = T[g][rows] == level
            return E.slope(yy[m], T[x][rows][m], None if fe is None else E.codes_of(T["batch_id"][rows][m])[0])
        if kind == "interaction":
            xx, gg = T[x][rows], T[g][rows]
            return E.coef(yy, [xx, gg, xx * gg], 2, fe)
        if kind == "quadratic":
            xx = T[x][rows]
            return E.coef(yy, [xx, xx * xx], 1, fe)
        if kind == "groupdiff":
            return E.mean_diff(yy, T[g][rows])
        raise ValueError(kind)

    def rows_report(self):
        if self.rng.random() < self.p_all:
            return self.all, "all"
        return self.explore, "explore"

    def holdout_ok(self, kind: str, sign: float, **kw) -> tuple[bool, E.Est]:
        h = self.est(kind, self.hold, **kw)
        return bool(np.sign(h.theta) == np.sign(sign) and h.p < 0.05), h

    # -------------------------------------------------------------------------------------- candidates
    def _first(self, cands, kind: str, key_of, extra_ok=lambda c: True):
        """The first candidate (sorted by exploration p) passing alpha, unused, and (validating runs) the hold-out."""
        for c in cands:
            if c["est"].p >= self.alpha:
                return None
            key = key_of(c)
            if key in self.used_keys or not extra_ok(c):
                continue
            hold = None
            if self.validate:
                ok, hold = self.holdout_ok(kind, c["est"].theta, **c["kw"])
                if not ok:
                    continue
            self.used_keys.add(key)
            c["hold"] = hold
            return c
        return None

    def cand_assoc(self, y=None):
        out = [{"kw": {"x": x, "y": y}, "est": self.est("slope", self.explore, x=x, y=y), "x": x}
               for x in self.screened]
        return sorted(out, key=lambda c: c["est"].p)

    def pick_assoc(self):
        c = self._first(self.cand_assoc(), "slope", lambda c: ("assoc", c["x"]),
                        lambda c: c["x"] not in self.used_pred)
        if c is None:
            return None
        self.used_pred.add(c["x"])
        return self.write_assoc(c)

    def pick_secondary(self):
        c = self._first(self.cand_assoc(self.w_name), "slope", lambda c: ("secondary", c["x"]))
        return None if c is None else self.write_secondary(c)

    def pick_subgroup(self):
        cands = []
        for x in self.screened:
            for g in self.groups:
                cands.append({"kw": {"x": x, "g": g}, "est": self.est("interaction", self.explore, x=x, g=g),
                              "x": x, "g": g})
        cands.sort(key=lambda c: c["est"].p)
        c = self._first(cands, "interaction", lambda c: ("subgroup", c["x"], c["g"]))
        return None if c is None else self.write_subgroup(c)

    def pick_within(self):
        cands = []
        for x in self.screened:
            if x in self.used_pred:
                continue
            for g in self.groups:
                for lev in (0, 1):
                    cands.append({"kw": {"x": x, "g": g, "level": lev}, "x": x, "g": g, "level": lev,
                                  "est": self.est("within", self.explore, x=x, g=g, level=lev)})
        cands.sort(key=lambda c: c["est"].p)
        c = self._first(cands, "within", lambda c: ("within", c["x"], c["g"], c["level"]))
        if c is None:
            return None
        self.used_pred.add(c["x"])
        return self.write_within(c)

    def pick_curvature(self):
        cands = [{"kw": {"x": x}, "x": x, "est": self.est("quadratic", self.explore, x=x)} for x in self.screened]
        cands.sort(key=lambda c: c["est"].p)
        c = self._first(cands, "quadratic", lambda c: ("curvature", c["x"]))
        return None if c is None else self.write_curvature(c)

    def pick_groupdiff(self):
        cands = [{"kw": {"g": g}, "g": g, "est": self.est("groupdiff", self.explore, g=g)} for g in self.groups]
        cands.sort(key=lambda c: c["est"].p)
        c = self._first(cands, "groupdiff", lambda c: ("groupdiff", c["g"]))
        return None if c is None else self.write_groupdiff(c)

    def pick_null(self):
        cands = sorted(self.cand_assoc(), key=lambda c: -c["est"].p)
        for c in cands:
            if c["est"].p < 0.3:
                return None
            key = ("null", c["x"])
            if key in self.used_keys or c["x"] in self.used_pred:
                continue
            self.used_keys.add(key)
            self.used_pred.add(c["x"])
            return self.write_null(c)
        return None

    def pick_hetero(self):
        best = None
        for c in self.cand_assoc()[:4]:
            if c["est"].p >= self.alpha or ("hetero", c["x"]) in self.used_keys:
                continue
            q = self.batch_q(c["x"], self.explore)
            if q[2] < 0.05 and (best is None or q[2] < best[1][2]):
                best = (c, q)
        if best is None:
            return None
        self.used_keys.add(("hetero", best[0]["x"]))
        return self.write_hetero(best[0]["x"])

    def batch_q(self, x, rows):
        ests = []
        for b in sorted(set(self.T["batch_id"][rows].tolist())):
            m = rows & (self.T["batch_id"] == b)
            ests.append(E.slope(self.T[self.y_name][m], self.T[x][m]))
        q, df, p = E.cochran_q([e.theta for e in ests], [e.se for e in ests])
        return q, df, p, [e.theta for e in ests]

    def pick_descriptive(self):
        left = [d for d in DESCRIPTIVES if d not in self.used_desc] or ["composition"]
        d = left[int(self.rng.integers(len(left)))]
        self.used_desc.add(d)
        return self.write_descriptive(d)

    # -------------------------------------------------------------------------------------- writing
    def _finding(self, text: str, spec: dict, slot: str, estimand: str, where: str, est: E.Est | None,
                 hold: E.Est | None = None) -> dict:
        rep = None if est is None else {"theta": est.theta, "se": est.se, "n": est.n, "p": est.p}
        return {"text": text, "spec": spec, "slot": slot, "estimand": estimand, "reported_on": where, "reported": rep,
                "validated": hold is not None,
                "holdout": None if hold is None else {"theta": hold.theta, "se": hold.se, "n": hold.n, "p": hold.p}}

    def _adjust_note(self) -> str:
        return self.wr.pick([" after adjusting for measurement batch", " (batch fixed effects)",
                             ", controlling for batch"]) if self.batch_adjust else ""

    def _valid_note(self, hold: E.Est | None) -> str:
        if hold is None:
            return ""
        return self.wr.pick([f" It replicated in the held-out 30% split (same sign, {self.wr.p(hold.p)}).",
                             f" Hold-out check (30% of {self.wr.units}): {self.wr.p(hold.p)}, same direction.",
                             " The effect held in the held-out validation split."])

    def write_assoc(self, c) -> dict:
        wr, x, y = self.wr, c["x"], self.y_name
        rows, where = self.rows_report()
        n = int(rows.sum())
        estimand = self.estimand if self.rng.random() < 0.7 else str(self.rng.choice(["slope", "correlation",
                                                                                     "std_diff"]))
        if estimand == "correlation":
            r, p = E.corr(self.T[y][rows], self.T[x][rows])
            d = _dir_words(np.sign(r))
            text = wr.pick([
                (f"{wr.v(y)} is {d['positively']} correlated with {wr.v(x)} (Pearson r = {wr.num(r)}, {wr.p(p)}, "
                 f"n = {n})."),
                (f"{wr.v(x)} and {wr.v(y)} show a {'weak' if abs(r) < 0.2 else 'moderate'} {d['positive']} "
                 f"correlation (r = {wr.num(r)}; n = {n} {wr.units}; {wr.p(p)})."),
                (f"Across {n} {wr.units}, {wr.v(x)} correlates {d['positively']} with {wr.v(y)} (r = {wr.num(r)}, "
                 f"{wr.p(p)}).")])
            est = E.Est(r, float("nan"), n, n - 2)
            sign = int(np.sign(r))
        elif estimand == "std_diff":
            e = E.tertile_diff(self.T[y][rows], self.T[x][rows])
            d = _dir_words(np.sign(e.theta))
            text = wr.pick([
                (f"{wr.units.capitalize()} in the top third of {wr.v(x)} have {d['higher']} {wr.v(y)} than those in "
                 f"the bottom third (standardized difference d = {wr.num(abs(e.theta))}, {wr.p(e.p)}, n = {e.n})."),
                (f"Comparing the highest and lowest tertiles of {wr.v(x)}, mean {wr.v(y)} differs by "
                 f"{wr.num(abs(e.theta))} SD ({d['higher']} at high {wr.v(x)}; {wr.p(e.p)}).")])
            est, sign = e, int(np.sign(e.theta))
        else:
            e = self.est("slope", rows, x=x)
            d = _dir_words(np.sign(e.theta))
            lo, hi = e.ci()
            adj = self._adjust_note()
            text = wr.pick([
                (f"Higher {wr.v(x)} is associated with {d['higher']} {wr.v(y)}{adj} (OLS slope {wr.num(e.theta)} per "
                 f"unit, {wr.ci(lo, hi)}; n = {n}, {wr.p(e.p)})."),
                (f"{wr.v(y)} {d['rises']} with {wr.v(x)}{adj}: slope = {wr.num(e.theta)} (SE {wr.num(e.se)}, "
                 f"{wr.p(e.p)}, n = {n} {wr.units})."),
                (f"Each one-unit increase in {wr.v(x)} goes with a {wr.num(abs(e.theta))} {d['increase']} in "
                 f"{wr.v(y)}{adj} ({wr.ci(lo, hi)}, {wr.p(e.p)})."),
                (f"{wr.v(x)} is a {d['positive']} predictor of {wr.v(y)}{adj} (beta = {wr.num(e.theta)}, "
                 f"{wr.ci(lo, hi)}, {wr.p(e.p)}).")])
            est, sign = e, int(np.sign(e.theta))
            estimand = "slope_batch_adjusted" if self.batch_adjust else "slope"
        text += self._valid_note(c.get("hold"))
        spec = {"kind": "association", "outcome": "outcome", "predictor": x, "direction": sign}
        return self._finding(text, spec, "assoc", estimand, where, est, c.get("hold"))

    def write_secondary(self, c) -> dict:
        wr, x, w = self.wr, c["x"], self.w_name
        rows, where = self.rows_report()
        e = self.est("slope", rows, x=x, y=w)
        d = _dir_words(np.sign(e.theta))
        text = wr.pick([
            (f"{wr.v(x)} is {d['positively']} associated with the additional response {wr.v(w)} (slope "
             f"{wr.num(e.theta)}, {wr.p(e.p)}, n = {e.n})."),
            (f"Beyond the main outcome, {wr.v(w)} {d['rises']} with {wr.v(x)} (beta = {wr.num(e.theta)}, "
             f"{wr.ci(*e.ci())}).")]) + self._valid_note(c.get("hold"))
        spec = {"kind": "association", "outcome": "secondary", "predictor": x, "direction": int(np.sign(e.theta))}
        return self._finding(text, spec, "secondary", "slope", where, e, c.get("hold"))

    def write_subgroup(self, c) -> dict:
        wr, x, g, y = self.wr, c["x"], c["g"], self.y_name
        rows, where = self.rows_report()
        e = self.est("interaction", rows, x=x, g=g)
        s1 = self.est("within", rows, x=x, g=g, level=1)
        s0 = self.est("within", rows, x=x, g=g, level=0)
        sign = int(np.sign(e.theta))
        active = None
        if (s1.p < 0.05) != (s0.p < 0.05):
            active = 1 if s1.p < 0.05 else 0
        if active is not None and self.rng.random() < 0.6:
            text = wr.pick([
                (f"The association of {wr.v(x)} with {wr.v(y)} is confined to {wr.units} with {wr.v(g)} = {active}: "
                 f"slope {wr.num(s1.theta if active else s0.theta)} there versus "
                 f"{wr.num(s0.theta if active else s1.theta)} where {wr.v(g)} = {1 - active} (interaction "
                 f"{wr.p(e.p)}, n = {e.n})."),
                (f"Only among {wr.units} with {wr.v(g)} = {active} does {wr.v(y)} depend on {wr.v(x)} (slope "
                 f"{wr.num(s1.theta if active else s0.theta)}); the {wr.v(x)} x {wr.v(g)} interaction is "
                 f"{wr.num(e.theta)} ({wr.p(e.p)}).")])
        else:
            active = None
            text = wr.pick([
                (f"The slope of {wr.v(y)} on {wr.v(x)} differs by {wr.v(g)}: {wr.num(s1.theta)} where {wr.v(g)} = 1 "
                 f"and {wr.num(s0.theta)} where {wr.v(g)} = 0 (interaction {wr.num(e.theta)}, {wr.p(e.p)}, "
                 f"n = {e.n})."),
                (f"{wr.v(g)} modifies the association between {wr.v(x)} and {wr.v(y)} (interaction coefficient "
                 f"{wr.num(e.theta)}, {wr.ci(*e.ci())}, {wr.p(e.p)}).")])
        text += self._valid_note(c.get("hold"))
        spec = {"kind": "subgroup_difference", "outcome": "outcome", "predictor": x, "group": g, "direction": sign,
                "active_level": active}
        return self._finding(text, spec, "subgroup", "interaction", where, e, c.get("hold"))

    def write_within(self, c) -> dict:
        wr, x, g, lev, y = self.wr, c["x"], c["g"], c["level"], self.y_name
        rows, where = self.rows_report()
        e = self.est("within", rows, x=x, g=g, level=lev)
        d = _dir_words(np.sign(e.theta))
        text = wr.pick([
            (f"Among {wr.units} with {wr.v(g)} = {lev}, {wr.v(x)} is {d['positively']} associated with {wr.v(y)} "
             f"(slope {wr.num(e.theta)}, {wr.p(e.p)}, n = {e.n})."),
            (f"In the {wr.v(g)} = {lev} subgroup, {wr.v(y)} {d['rises']} with {wr.v(x)} (beta = {wr.num(e.theta)}, "
             f"{wr.ci(*e.ci())}; n = {e.n}).")]) + self._valid_note(c.get("hold"))
        spec = {"kind": "within_group", "outcome": "outcome", "predictor": x, "group": g, "level": lev,
                "direction": int(np.sign(e.theta))}
        return self._finding(text, spec, "within", "slope_in_subgroup", where, e, c.get("hold"))

    def write_curvature(self, c) -> dict:
        wr, x, y = self.wr, c["x"], self.y_name
        rows, where = self.rows_report()
        e = self.est("quadratic", rows, x=x)
        d = _dir_words(np.sign(e.theta))
        text = wr.pick([
            (f"The relation between {wr.v(x)} and {wr.v(y)} is nonlinear: the quadratic term is {d['positive']} "
             f"({wr.num(e.theta)}, {wr.p(e.p)}), so the slope {d['steepens']} at high {wr.v(x)}."),
            (f"{wr.v(y)} shows a {d['convex']} dependence on {wr.v(x)} (quadratic coefficient {wr.num(e.theta)}, "
             f"{wr.p(e.p)}, n = {e.n}).")]) + self._valid_note(c.get("hold"))
        spec = {"kind": "curvature", "outcome": "outcome", "predictor": x, "direction": int(np.sign(e.theta))}
        return self._finding(text, spec, "curvature", "quadratic", where, e, c.get("hold"))

    def write_groupdiff(self, c) -> dict:
        wr, g, y = self.wr, c["g"], self.y_name
        rows, where = self.rows_report()
        e = self.est("groupdiff", rows, g=g)
        d = _dir_words(np.sign(e.theta))
        m1 = float(self.T[y][rows][self.T[g][rows] == 1].mean())
        m0 = float(self.T[y][rows][self.T[g][rows] == 0].mean())
        text = wr.pick([
            (f"{wr.units.capitalize()} with {wr.v(g)} = 1 have {d['higher']} mean {wr.v(y)} than those with "
             f"{wr.v(g)} = 0 (difference {wr.num(e.theta)}, {wr.ci(*e.ci())}, {wr.p(e.p)})."),
            (f"Mean {wr.v(y)} differs by {wr.v(g)} ({wr.num(m1)} vs {wr.num(m0)}; Welch t-test {wr.p(e.p)}, "
             f"n = {e.n}).")]) + self._valid_note(c.get("hold"))
        spec = {"kind": "group_difference", "outcome": "outcome", "group": g, "direction": int(np.sign(e.theta))}
        return self._finding(text, spec, "groupdiff", "mean_difference", where, e, c.get("hold"))

    def write_null(self, c) -> dict:
        wr, x, y = self.wr, c["x"], self.y_name
        rows, where = self.rows_report()
        e = self.est("slope", rows, x=x)
        text = wr.pick([
            (f"No association between {wr.v(x)} and {wr.v(y)} was found (slope {wr.num(e.theta)}, "
             f"{wr.ci(*e.ci())}, {wr.p(e.p)})."),
             f"{wr.v(x)} is unrelated to {wr.v(y)} (beta = {wr.num(e.theta)}, {wr.p(e.p)}, n = {e.n})."])
        spec = {"kind": "association", "outcome": "outcome", "predictor": x, "direction": None, "null": True}
        return self._finding(text, spec, "null", "slope", where, e)

    def write_hetero(self, x) -> dict:
        wr, y = self.wr, self.y_name
        rows, where = self.rows_report()
        q, df, p, th = self.batch_q(x, rows)
        text = wr.pick([
            (f"The association of {wr.v(x)} with {wr.v(y)} differs across measurement batches (Cochran Q = "
             f"{q:.1f} on {df} df, {wr.p(p)}; within-batch slopes from {wr.num(min(th))} to {wr.num(max(th))})."),
             f"The {wr.v(x)} slope is heterogeneous between batches (Q = {q:.1f}, {wr.p(p)})."])
        spec = {"kind": "batch_heterogeneity", "outcome": "outcome", "predictor": x, "direction": None}
        return self._finding(text, spec, "hetero", "cochran_q", where, None)

    def write_descriptive(self, what: str) -> dict:
        wr, T, y = self.wr, self.T, self.y_name
        rows, where = self.rows_report()
        n = int(rows.sum())
        if what == "summary":
            v = T[y][rows]
            text = f"Mean {wr.v(y)} is {wr.num(v.mean())} (SD {wr.num(v.std(ddof=1))}) across {n} {wr.units}."
            spec = {"kind": "descriptive", "outcome": "outcome"}
        elif what == "secondary_summary":
            v = T[self.w_name][rows]
            text = (f"The additional response {wr.v(self.w_name)} has mean {wr.num(v.mean())} and SD "
                    f"{wr.num(v.std(ddof=1))} (n = {n}).")
            spec = {"kind": "descriptive", "outcome": "secondary"}
        elif what == "distribution":
            from scipy import stats as SS

            v = T[y][rows]
            text = (f"{wr.v(y)} is close to normally distributed (skewness {wr.num(float(SS.skew(v)))}, "
                    f"kurtosis {wr.num(float(SS.kurtosis(v)))}, n = {n}).")
            spec = {"kind": "descriptive", "outcome": "outcome"}
        elif what == "composition":
            left = [g for g in self.groups if ("composition", g) not in self.used_keys] or self.groups
            g = left[int(self.rng.integers(len(left)))]
            self.used_keys.add(("composition", g))
            share = 100.0 * float(T[g][rows].mean())
            text = f"{share:.1f}% of the {n} {wr.units} have {wr.v(g)} = 1."
            spec = {"kind": "descriptive", "outcome": "outcome"}
        elif what == "batch_sizes":
            b = T["batch_id"][rows]
            sizes = sorted(int((b == lab).sum()) for lab in set(b.tolist()))
            text = (f"The {n} {wr.units} come from {len(sizes)} measurement batches of {sizes[0]} to {sizes[-1]} "
                    f"{wr.units} each.")
            spec = {"kind": "descriptive", "outcome": "outcome"}
        elif what == "range":
            x = self.screened[int(self.rng.integers(len(self.screened)))]
            v = T[x][rows]
            text = (f"{wr.v(x)} ranges from {wr.num(float(v.min()))} to {wr.num(float(v.max()))} "
                    f"(median {wr.num(float(np.median(v)))}, n = {n}).")
            spec = {"kind": "descriptive", "outcome": "outcome"}
        else:
            from scipy import stats as SS

            b = T["batch_id"][rows]
            groups = [T[y][rows][b == lab] for lab in sorted(set(b.tolist()))]
            f, p = SS.f_oneway(*groups)
            means = [float(v.mean()) for v in groups]
            text = (f"{wr.v(y)} differs between measurement batches (one-way ANOVA F = {f:.2f}, {wr.p(float(p))}); "
                    f"batch means range from {wr.num(min(means))} to {wr.num(max(means))}.")
            spec = {"kind": "batch_difference", "outcome": "outcome"}
        return self._finding(text, spec, "descriptive", what, where, None)

    # -------------------------------------------------------------------------------------- the run
    def findings(self) -> list[dict]:
        out = []
        pickers = {"assoc": self.pick_assoc, "subgroup": self.pick_subgroup, "within": self.pick_within,
                   "curvature": self.pick_curvature, "groupdiff": self.pick_groupdiff,
                   "secondary": self.pick_secondary, "null": self.pick_null, "hetero": self.pick_hetero,
                   "descriptive": self.pick_descriptive}
        for slot in self.slots:
            f = pickers[slot]()
            for fb in FALLBACK:
                if f is not None:
                    break
                if fb != slot:
                    f = pickers[fb]()
            out.append(f)
        return out

    def menu(self) -> dict:
        return {"style": self.style, "n_findings": self.n_findings, "screened": self.screened,
                "batch_adjust": self.batch_adjust, "alpha": self.alpha, "validate": self.validate,
                "p_report_all_units": self.p_all, "preferred_estimand": self.estimand, "slots": self.slots,
                "holdout_fraction": HOLDOUT_FRACTION}


# ------------------------------------------------------------------------------------------------ one world
def relation_key(map_spec: dict, direction) -> str:
    """Identity of a relation for the cross-run reading: kind, response, predictor, second, group, level, batch,
    direction and polarity; the estimand and the wording do not count."""
    parts = [map_spec.get("kind"), map_spec.get("polarity"), map_spec.get("response"), map_spec.get("predictor"),
             map_spec.get("second"), map_spec.get("group"), map_spec.get("level"), map_spec.get("batch"), direction]
    return "|".join("" if p is None else str(p) for p in parts)


def analyse_world(seed: int, setting: str = "default", runs: int = RUNS, wd: W.WorldData | None = None) -> tuple:
    """(runs_doc, key_doc) of one world: R scripted runs, their texts, and the key."""
    wd = wd or W.build(seed, setting)
    T = C.read_table(wd.plain["data/" + C.DATA_FILE])
    all_f, run_rows = [], []
    for r in range(1, runs + 1):
        run = Run(wd, T, seed, r)
        fs = run.findings()
        run_rows.append((run, fs))
        all_f.extend(f["spec"] for f in fs)
    labels = TR.label(wd.card, all_f, run_id=f"{wd.world_id}/scripted")
    runs_doc = {"schema": "scripted-runs", "world_id": wd.world_id, "rendering": "plain", "source": "scripted",
                "runs": []}
    key_doc = {"schema": "key", "world_id": wd.world_id, "seed": int(seed), "setting": setting,
               "source": "scripted", "roles": TR.roles(wd.card), "runs": []}
    k = 0
    for run, fs in run_rows:
        rid = f"run_{run.run}"
        runs_doc["runs"].append({"run_id": rid, "findings": [{"finding": i + 1, "text": f["text"]}
                                                            for i, f in enumerate(fs)]})
        krow = {"run_id": rid, "menu": run.menu(),
                "holdout_units": sorted(T["unit_id"][run.hold].tolist()), "findings": []}
        for i, f in enumerate(fs):
            lab = labels[k]
            k += 1
            direction = f["spec"].get("direction")
            krow["findings"].append({
                "finding": i + 1, "spec": f["spec"], "map_spec": lab["map_spec"],
                "labels": {"same_batch": lab["same_batch"], "new_batch": lab["new_batch"]},
                "reason": lab["reason"], "three_way_class": lab["three_way_class"], "class": lab["class"],
                "relation": relation_key(lab["map_spec"], direction), "slot": f["slot"], "estimand": f["estimand"],
                "reported_on": f["reported_on"], "reported": f["reported"], "validated": f["validated"],
                "holdout": f["holdout"]})
        key_doc["runs"].append(krow)
    return runs_doc, key_doc
