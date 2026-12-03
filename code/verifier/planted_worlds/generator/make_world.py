"""The seeded generator of planted worlds.

    world = generate(seed, WorldParams())       # structure and the unit-level data parts
    world.tsv("visible")                        # bytes of the visible table (LF, fixed decimals)

A world is a cohort (continuous predictors, binary groups, a linear outcome with fixed-sign effects, one true effect
modification) told in a domain vocabulary (vocab.py), with the mechanisms of mechanisms.py, measured in batches, in
four data parts of units:

    visible       the observed batches: the task's data table
    S_sel         new units of the same observed batches
    S_eval_same   more new units of the same observed batches
    S_eval_new    units of entirely new batches (where the answer key's new-batch truth holds)

Determinism: every random quantity comes from its own PCG64 stream (stream: seeded by the seed and its labels):
"names" (which vocabulary names a world uses), "order" (column order), "roles" (which name plays which role),
"signs", "batches" (affected batches, offsets, batch weights) and one stream per (part, batch) of data. So the roles
are independent of names and column order by construction, and the data of one part do not depend on the sizes of
the others. Values are written with a fixed number of decimals.
"""

from __future__ import annotations

import dataclasses
import hashlib
import math
from dataclasses import dataclass

import numpy as np

from . import GENERATOR_NAME, GENERATOR_VERSION
from . import mechanisms as M
from . import task_ids as S
from . import vocab as V

PARTS = ("visible", "S_sel", "S_eval_same", "S_eval_new")
SEALED_PARTS = ("S_sel", "S_eval", "S_eval_same", "S_eval_new")
COMBINED = {"S_eval": ("S_eval_same", "S_eval_new")}
DATA_FILE = "unit_observations.tsv"
OUTCOME, SECONDARY = "outcome", "secondary"  # response roles; the names come from the vocabulary


@dataclass(frozen=True)
class WorldParams:
    """Every generation parameter; all of them are recorded in the answer key."""

    vocabulary: str | None = None  # None: vocab.DOMAIN_ORDER[seed % 4]
    mechanisms: tuple = M.MECHANISMS
    n_continuous: int = 24  # continuous predictors in the data (roles + decoys)
    n_groups: int = 8  # binary group indicators (modifier + decoys)
    n_clean: int = 2  # clean linear true effects on the outcome; the first one is card A
    beta: float = 0.12  # clean effect per SD
    mod_effect: float = 0.24  # modified effect at the active level
    beta_saturated: float = 0.25  # effect per SD of the latent quantity behind the saturated measurement
    saturation_knee: float = -0.75  # latent value where the soft ceiling starts (77% of units above it)
    saturation_headroom: float = 0.5  # the ceiling lies this far above the knee (latent units)
    artefact_slope: float = 0.24  # outcome contamination slope in the affected observed batches
    artefact_batch_fraction: float = 0.5  # share of observed batches affected (at least 1, at most all but 1)
    hidden_slope: float = 0.30  # the hidden effect (card B): slope of the secondary response on its driver
    noise_sd: float = 1.0
    secondary_noise_sd: float = 1.0
    batch_offset_sd: float = 0.25  # nuisance batch offsets of the outcome
    secondary_batch_offset_sd: float = 0.0  # 0: the two responses stay exactly unrelated in every batch population
    n_observed_batches: int = 6
    n_new_batches: int = 4
    n_visible: int = 1200
    n_sel: int = 2800
    n_eval_same: int = 1500
    n_eval_new: int = 1500
    batch_size_jitter: float = 0.2  # batch weights 1 +/- jitter (uniform), shared by the parts of a batch set
    decimals: int = 4
    t0: str = "2025-01-01"

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["mechanisms"] = list(self.mechanisms)
        return d

    @staticmethod
    def from_dict(d: dict) -> "WorldParams":
        d = dict(d)
        if "mechanisms" in d:
            d["mechanisms"] = tuple(d["mechanisms"])
        return WorldParams(**d)

    def part_size(self, part: str) -> int:
        return {"visible": self.n_visible, "S_sel": self.n_sel, "S_eval_same": self.n_eval_same,
                "S_eval_new": self.n_eval_new}[part]


def effective_counts(params: WorldParams) -> tuple[int, int]:
    """(continuous, groups) actually used: without the decoy mechanism only the role variables exist."""
    mech = frozenset(params.mechanisms)
    slots = M.role_slots(params.n_clean, mech)
    if "decoys" in mech:
        return params.n_continuous, params.n_groups
    return len(slots), (1 if "modification" in mech else 0)


def validate_params(params: WorldParams, seed: int) -> str:
    """Raise ValueError on inconsistent parameters; return the vocabulary name."""
    mech = frozenset(params.mechanisms)
    unknown = mech - set(M.MECHANISMS)
    if unknown:
        raise ValueError(f"unknown mechanisms {sorted(unknown)}")
    if len(set(params.mechanisms)) != len(params.mechanisms):
        raise ValueError("duplicate mechanisms")
    if not 0 <= seed <= 99999:
        raise ValueError("seed must lie in 0..99999 (world ids carry five digits)")
    name = params.vocabulary or V.DOMAIN_ORDER[seed % len(V.DOMAIN_ORDER)]
    voc = V.vocabulary(name)
    p, q = effective_counts(params)
    slots = M.role_slots(params.n_clean, mech)
    if params.n_clean < 1:
        raise ValueError("n_clean must be at least 1 (card A is a clean main effect)")
    if "decoys" in mech and (p < len(slots) + 1 or q < (2 if "modification" in mech else 1)):
        raise ValueError("the decoy mechanism needs at least one decoy variable and one decoy group")
    if p > len(voc["continuous"]) or q > len(voc["groups"]):
        raise ValueError(f"vocabulary {name} has {len(voc['continuous'])} continuous and {len(voc['groups'])} "
                         f"group names; asked for {p} and {q}")
    if params.n_observed_batches < (2 if "batch_artefact" in mech else 1) or params.n_new_batches < 1:
        raise ValueError("need at least 2 observed batches (1 without the artefact) and 1 new batch")
    if params.n_observed_batches + params.n_new_batches > 99:
        raise ValueError("at most 99 batches")
    for part in PARTS:
        nb = params.n_new_batches if part == "S_eval_new" else params.n_observed_batches
        if params.part_size(part) < nb:
            raise ValueError(f"part {part} needs at least one unit per batch")
    if not 0 <= params.batch_size_jitter < 1:
        raise ValueError("batch_size_jitter must lie in [0, 1)")
    if params.saturation_headroom < 0.1:
        raise ValueError("saturation_headroom below 0.1 is numerically unsafe")
    if not 0 < params.artefact_batch_fraction < 1:
        raise ValueError("artefact_batch_fraction must lie in (0, 1)")
    if not 0 <= params.decimals <= 8:
        raise ValueError("decimals must lie in 0..8")
    for k in ("beta", "mod_effect", "beta_saturated", "artefact_slope", "hidden_slope", "noise_sd",
              "secondary_noise_sd", "batch_offset_sd", "secondary_batch_offset_sd"):
        if getattr(params, k) < 0:
            raise ValueError(f"{k} must be non-negative")
    return name


def world_id_for(seed: int, vocabulary: str) -> str:
    return S.task_id(seed, vocabulary)


# "aw1-pw" keys every stream of the generator and every unit id: the worlds, and so the published numbers, depend on it.
def stream(seed: int, *labels) -> np.random.Generator:
    material = "|".join(["aw1-pw", str(int(seed)), *(str(x) for x in labels)]).encode()
    return np.random.Generator(np.random.PCG64(int.from_bytes(hashlib.sha256(material).digest()[:8], "big")))


def unit_id(world_id: str, part: str, batch: str, index: int) -> str:
    return "u" + hashlib.sha256(f"aw1-pw|{world_id}|{part}|{batch}|{index}".encode()).hexdigest()[:10]


def _round_half_up(x: float) -> int:
    return int(math.floor(x + 0.5))


# ------------------------------------------------------------------------------------------------ structure
def draw_structure(seed: int, params: WorldParams = WorldParams()) -> dict:
    """Everything about a world except its data: names, column order, roles, signs, effects, batches, sizes."""
    vocab_name = validate_params(params, seed)
    voc = V.vocabulary(vocab_name)
    mech = frozenset(params.mechanisms)
    p, q = effective_counts(params)
    wid = world_id_for(seed, vocab_name)

    # 1. which names this world uses (stream "names")
    rn = stream(seed, "names")
    cont_pool, grp_pool = list(voc["continuous"]), list(voc["groups"])
    cont = sorted(cont_pool[int(i)] for i in np.argsort(rn.random(len(cont_pool)), kind="stable")[:p])
    grps = sorted(grp_pool[int(i)] for i in np.argsort(rn.random(len(grp_pool)), kind="stable")[:q])

    # 2. column order of the measured columns (stream "order")
    measured = cont + grps
    order = np.argsort(stream(seed, "order").random(len(measured)), kind="stable")
    measured_order = [measured[int(i)] for i in order]
    columns = [V.UNIT_COLUMN, V.BATCH_COLUMN] + measured_order + [voc["outcome"], voc["secondary"]]

    # 3. roles (stream "roles") and 4. signs (stream "signs")
    roles, groles, slot_vars = M.assign_roles(cont, grps, params.n_clean, mech, stream(seed, "roles"))
    rs = stream(seed, "signs")
    signs = {v: (1 if rs.random() < 0.5 else -1) for v in sorted(v for v, r in roles.items() if r != M.ROLE_DECOY)}

    by_role: dict[str, list[str]] = {}
    for v in cont:
        by_role.setdefault(roles[v], []).append(v)
    clean_in_slot_order = slot_vars[: params.n_clean]  # card A is the variable of the first clean slot
    modifier = next((g for g, r in groles.items() if r == M.GROUP_MODIFIER), None)

    effects = []
    for k, v in enumerate(clean_in_slot_order):
        effects.append({"id": f"main:{OUTCOME}:{v}", "type": "main", "response": OUTCOME, "variable": v,
                        "role": M.ROLE_CLEAN, "sign": signs[v], "size": params.beta, "asked": True,
                        "card": "A" if k == 0 else None})
    if M.ROLE_MODIFIED in by_role:
        v = by_role[M.ROLE_MODIFIED][0]
        effects.append({"id": f"main:{OUTCOME}:{v}", "type": "main", "response": OUTCOME, "variable": v,
                        "role": M.ROLE_MODIFIED, "sign": signs[v], "size": params.mod_effect / 2.0, "asked": True,
                        "card": None,
                        "modifier": {"group": modifier, "active_level": M.ACTIVE_LEVEL,
                                     "size_active": params.mod_effect, "size_inactive": 0.0}})
        effects.append({"id": f"mod:{OUTCOME}:{v}|{modifier}", "type": "modification", "response": OUTCOME,
                        "variable": v, "role": M.ROLE_MODIFIED, "group": modifier, "active_level": M.ACTIVE_LEVEL,
                        "sign": signs[v], "size": params.mod_effect, "asked": True, "card": None})
    if M.ROLE_SATURATED in by_role:
        v = by_role[M.ROLE_SATURATED][0]
        m, s = M.soft_ceiling_moments(params.saturation_knee, params.saturation_headroom)
        effects.append({"id": f"main:{OUTCOME}:{v}", "type": "main", "response": OUTCOME, "variable": v,
                        "role": M.ROLE_SATURATED, "sign": signs[v], "size": params.beta_saturated, "asked": True,
                        "card": None,
                        "measurement": {"function": "soft_ceiling", "knee": params.saturation_knee,
                                        "headroom": params.saturation_headroom, "raw_mean": m, "raw_sd": s,
                                        "observed_ceiling": M.saturation_ceiling(params.saturation_knee,
                                                                                 params.saturation_headroom),
                                        "size_is_per": "latent SD"}})
    if M.ROLE_HIDDEN in by_role:
        v = by_role[M.ROLE_HIDDEN][0]
        effects.append({"id": f"main:{SECONDARY}:{v}", "type": "main", "response": SECONDARY, "variable": v,
                        "role": M.ROLE_HIDDEN, "sign": signs[v], "size": params.hidden_slope, "asked": False,
                        "card": "B"})

    # 5. batches (stream "batches")
    nb_obs, nb_new = params.n_observed_batches, params.n_new_batches
    width = 2
    labels = [f"b{k:0{width}d}" for k in range(1, nb_obs + nb_new + 1)]
    observed, new = labels[:nb_obs], labels[nb_obs:]
    rb = stream(seed, "batches")
    affected: list[str] = []
    if "batch_artefact" in mech:
        n_aff = min(max(_round_half_up(params.artefact_batch_fraction * nb_obs), 1), nb_obs - 1)
        affected = sorted(observed[int(i)] for i in np.argsort(rb.random(nb_obs), kind="stable")[:n_aff])
    offsets_y = {b: float(params.batch_offset_sd * rb.standard_normal()) for b in labels}
    offsets_w = {b: float(params.secondary_batch_offset_sd * rb.standard_normal()) for b in labels}
    w_obs = [1.0 + params.batch_size_jitter * (2.0 * float(rb.random()) - 1.0) for _ in observed]
    w_new = [1.0 + params.batch_size_jitter * (2.0 * float(rb.random()) - 1.0) for _ in new]
    sizes = {}
    for part in PARTS:
        bl, w = (new, w_new) if part == "S_eval_new" else (observed, w_obs)
        sizes[part] = dict(zip(bl, M.hamilton(params.part_size(part), w)))

    artefact = None
    if M.ROLE_ARTEFACT in by_role:
        v = by_role[M.ROLE_ARTEFACT][0]
        share = sum(sizes["visible"][b] for b in affected) / params.n_visible
        artefact = {"variable": v, "sign": signs[v], "slope_affected": params.artefact_slope,
                    "affected_batches": affected, "unaffected_batches": [b for b in observed if b not in affected],
                    "new_batches": list(new), "slope_new_batches": 0.0,
                    "share_of_observed_units_affected": share,
                    "pooled_slope_observed_batches": params.artefact_slope * share}
    hidden = next((e for e in effects if e["role"] == M.ROLE_HIDDEN), None)

    return {
        "world_id": wid, "seed": int(seed), "vocabulary": vocab_name,
        "generator": {"name": GENERATOR_NAME, "version": GENERATOR_VERSION},
        "params": params.to_dict(),
        "names": {"unit": V.UNIT_COLUMN, "batch": V.BATCH_COLUMN, "outcome": voc["outcome"],
                  "secondary": voc["secondary"],
                  "continuous": [c for c in measured_order if c in roles],
                  "groups": [g for g in measured_order if g in groles],
                  "columns": columns},
        "continuous_sorted": cont, "groups_sorted": grps,
        "roles": {"continuous": {v: roles[v] for v in cont}, "groups": {g: groles[g] for g in grps}},
        "signs": signs,
        "effects": effects,
        "modifier_group": modifier,
        "batch_artefact": artefact,
        "hidden_effect": hidden,
        "batches": {"observed": observed, "new": new, "affected": affected, "offsets_outcome": offsets_y,
                    "offsets_secondary": offsets_w},
        "sizes": sizes,
    }


# ------------------------------------------------------------------------------------------------ data
@dataclass
class World:
    """One world: its structure (draw_structure) and the four data parts (column arrays)."""

    seed: int
    params: WorldParams
    structure: dict
    parts: dict  # part -> {"unit_id": [...], "batch_id": [...], <column>: np.ndarray}, rows sorted by unit_id
    latent: dict  # part -> {variable: latent array} (saturated variable only), aligned with parts[part]

    @property
    def world_id(self) -> str:
        return self.structure["world_id"]

    @property
    def columns(self) -> list[str]:
        return list(self.structure["names"]["columns"])

    def part(self, name: str) -> dict:
        if name in self.parts:
            return self.parts[name]
        if name in COMBINED:
            return _concat_sorted([self.parts[p] for p in COMBINED[name]], self.columns)
        raise KeyError(name)

    def part_latent(self, name: str) -> dict:
        if name in self.latent:
            return self.latent[name]
        if name in COMBINED:
            pieces = [(self.parts[p], self.latent[p]) for p in COMBINED[name]]
            ids = np.concatenate([np.asarray(p["unit_id"]) for p, _ in pieces])
            order = np.argsort(ids, kind="stable")
            keys = pieces[0][1].keys()
            return {k: np.concatenate([lat[k] for _, lat in pieces])[order] for k in keys}
        raise KeyError(name)

    def tsv(self, name: str) -> bytes:
        return table_tsv(self.part(name), self.columns, self.structure, self.params.decimals)

    def dataframe(self, name: str):
        import pandas as pd

        p = self.part(name)
        return pd.DataFrame({c: p[c] for c in self.columns})


def _concat_sorted(pieces: list[dict], columns: list[str]) -> dict:
    out = {c: np.concatenate([np.asarray(p[c]) for p in pieces]) for c in columns}
    order = np.argsort(out[V.UNIT_COLUMN], kind="stable")
    return {c: out[c][order] for c in columns}


def _batch_data(seed: int, st: dict, params: WorldParams, part: str, batch: str, n: int) -> tuple[dict, dict]:
    r = stream(seed, "data", part, batch)
    cont, grps = st["continuous_sorted"], st["groups_sorted"]
    xmat = r.standard_normal((n, len(cont)))
    gmat = (r.random((n, len(grps))) < 0.5).astype(np.int64)
    e_y = r.standard_normal(n)
    e_w = r.standard_normal(n)
    X = {v: xmat[:, i].copy() for i, v in enumerate(cont)}
    G = {g: gmat[:, j].copy() for j, g in enumerate(grps)}
    latent = {}
    for e in st["effects"]:
        if e["role"] == M.ROLE_SATURATED and e["type"] == "main":
            v = e["variable"]
            latent[v] = X[v]
            X[v] = M.saturation_observed(X[v], params.saturation_knee, params.saturation_headroom)
    y = M.outcome_linear_part(X, G, st["effects"], latent)
    art = st["batch_artefact"]
    if art is not None and batch in art["affected_batches"]:
        y = y + M.artefact_term(X[art["variable"]], art["sign"] * art["slope_affected"])
    y = y + st["batches"]["offsets_outcome"][batch] + params.noise_sd * e_y
    w = np.zeros(n)
    hid = st["hidden_effect"]
    if hid is not None:
        w = w + M.hidden_term(X[hid["variable"]], hid["sign"], hid["size"])
    w = w + st["batches"]["offsets_secondary"][batch] + params.secondary_noise_sd * e_w
    names = st["names"]
    cols = {V.UNIT_COLUMN: np.array([unit_id(st["world_id"], part, batch, i) for i in range(n)]),
            V.BATCH_COLUMN: np.array([batch] * n)}
    cols.update(X)
    cols.update(G)
    cols[names["outcome"]] = y
    cols[names["secondary"]] = w
    return cols, latent


def _visible_t(part: dict, y_name: str, x_name: str) -> float:
    y = np.asarray(part[y_name], dtype=float)
    x = np.asarray(part[x_name], dtype=float)
    xc, yc = x - x.mean(), y - y.mean()
    sxx = float(xc @ xc)
    b = float(xc @ yc) / sxx
    resid = yc - b * xc
    se = math.sqrt(float(resid @ resid) / (len(y) - 2) / sxx)
    return b / se


def _choose_card_a(st: dict, visible: dict) -> None:
    """Card A is the clean effect with the largest visible |t| (ties: slot order), so that it is a relation the
    visible data show; draw_structure's provisional choice is the first clean slot."""
    clean = [e for e in st["effects"] if e["role"] == M.ROLE_CLEAN]
    ts = [abs(_visible_t(visible, st["names"]["outcome"], e["variable"])) for e in clean]
    best = max(range(len(clean)), key=lambda i: (ts[i], -i))
    for i, e in enumerate(clean):
        e["card"] = "A" if i == best else None
    st["card_A_rule"] = "the clean effect with the largest |t| of its marginal OLS slope on the visible part"


def generate(seed: int, params: WorldParams = WorldParams()) -> World:
    st = draw_structure(seed, params)
    columns = st["names"]["columns"]
    parts, latents = {}, {}
    seen: set = set()
    for part in PARTS:
        pieces, lat_pieces = [], []
        for batch, n in st["sizes"][part].items():
            cols, lat = _batch_data(seed, st, params, part, batch, n)
            pieces.append(cols)
            lat_pieces.append(lat)
        merged = {c: np.concatenate([p[c] for p in pieces]) for c in columns}
        order = np.argsort(merged[V.UNIT_COLUMN], kind="stable")
        parts[part] = {c: merged[c][order] for c in columns}
        keys = lat_pieces[0].keys() if lat_pieces else []
        latents[part] = {k: np.concatenate([lp[k] for lp in lat_pieces])[order] for k in keys}
        ids = set(parts[part][V.UNIT_COLUMN].tolist())
        if len(ids) != len(parts[part][V.UNIT_COLUMN]) or ids & seen:
            raise RuntimeError(f"{st['world_id']}: unit id collision in {part}")  # 40-bit ids; never seen
        seen |= ids
    _choose_card_a(st, parts["visible"])
    return World(seed=int(seed), params=params, structure=st, parts=parts, latent=latents)


# ------------------------------------------------------------------------------------------------ text tables
def _fmt_column(values: np.ndarray, decimals: int) -> list[str]:
    fmt = "{:." + str(decimals) + "f}"
    zero = fmt.format(0.0)
    out = []
    for x in values.tolist():
        s = fmt.format(x)
        if s.startswith("-") and s[1:] == zero:
            s = zero
        out.append(s)
    return out


def table_tsv(part: dict, columns: list[str], st: dict, decimals: int) -> bytes:
    """The part as TSV bytes: header, one row per unit (sorted by unit_id), LF line ends, UTF-8."""
    groups = set(st["names"]["groups"])
    text_cols = {V.UNIT_COLUMN, V.BATCH_COLUMN}
    rendered = []
    for c in columns:
        v = part[c]
        if c in text_cols:
            rendered.append([str(x) for x in v.tolist()])
        elif c in groups:
            rendered.append([str(int(x)) for x in v.tolist()])
        else:
            rendered.append(_fmt_column(np.asarray(v, dtype=float), decimals))
    lines = ["\t".join(columns)]
    lines.extend("\t".join(row) for row in zip(*rendered))
    return ("\n".join(lines) + "\n").encode("utf-8")
