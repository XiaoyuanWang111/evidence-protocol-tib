"""The mechanisms a planted world carries, as pure functions of arrays and parameters.

Base model: continuous predictors X ~ N(0, 1), binary groups G ~ Bernoulli(1/2), all independent; the outcome is
linear in a few predictors with fixed signs plus N(0, 1) noise. Per world:

1. batch artifact (ROLE_ARTEFACT): variable a has no effect, but in a subset of the OBSERVED batches the outcome
   is contaminated by gamma * sign * X_a. Its association with the outcome is therefore real on new units of those
   batches (S_sel, S_eval_same) and absent in every new batch (S_eval_new), where gamma = 0.
2. true subgroup effect modification (ROLE_MODIFIED, GROUP_MODIFIER): variable m acts only where group g equals the
   active level 1, with size mod_effect (average effect mod_effect / 2).
3. decoys (ROLE_DECOY, GROUP_DECOY): many null continuous variables and null groups, independent of everything,
   so the variable x group x level grid offers many chances to fish for significance.
4. measurement saturation (ROLE_SATURATED): the outcome is linear in a latent quantity L; the data hold only its
   measurement through a soft ceiling S = f(L) (linear below the knee, exponential approach to knee + headroom
   above), centred and scaled with the exact population mean and SD of f(L). E[Y | S] is convex in S although the
   effect is linear in L: a spurious nonlinearity in the observed variable only.
5. hidden effect (ROLE_HIDDEN): variable h drives the secondary response W (W = lambda * sign * X_h + batch offset
   + noise) and nothing else; the task asks about the outcome only. A clean main effect on the outcome is ROLE_CLEAN.

Batch offsets of the outcome (N(0, tau^2) per batch) are a nuisance present in every batch. The secondary response
has its own offsets with SD secondary_batch_offset_sd, 0 by default: shared batch offsets of both responses would
correlate them across a handful of batches, and the truth says they are unrelated.
"""

from __future__ import annotations

import math

import numpy as np

MECHANISMS = ("batch_artefact", "modification", "decoys", "saturation", "hidden_effect")

ROLE_CLEAN = "clean"
ROLE_MODIFIED = "modified"
ROLE_SATURATED = "saturated"
ROLE_ARTEFACT = "artefact"
ROLE_HIDDEN = "hidden_driver"
ROLE_DECOY = "decoy"
GROUP_MODIFIER = "modifier"
GROUP_DECOY = "decoy"
ACTIVE_LEVEL = 1


# ------------------------------------------------------------------------------------------------ roles (structure)
def role_slots(n_clean: int, mechanisms: frozenset) -> list[str]:
    """Continuous roles in assignment order; the rest of the variables are decoys."""
    slots = [ROLE_CLEAN] * n_clean
    if "modification" in mechanisms:
        slots.append(ROLE_MODIFIED)
    if "saturation" in mechanisms:
        slots.append(ROLE_SATURATED)
    if "batch_artefact" in mechanisms:
        slots.append(ROLE_ARTEFACT)
    if "hidden_effect" in mechanisms:
        slots.append(ROLE_HIDDEN)
    return slots


def assign_roles(names_sorted: list[str], groups_sorted: list[str], n_clean: int, mechanisms: frozenset,
                 rng: np.random.Generator) -> tuple[dict, dict, list[str]]:
    """Roles by a random permutation of the (sorted) chosen names; independent of the column order and of which
    names were chosen (the caller draws those from other streams). Returns (roles, group roles, the variables of
    the role slots in slot order: the first n_clean are the clean ones, the first of them is card A)."""
    slots = role_slots(n_clean, mechanisms)
    if len(slots) > len(names_sorted):
        raise ValueError(f"{len(slots)} roles need at least that many continuous variables, got {len(names_sorted)}")
    order = np.argsort(rng.random(len(names_sorted)), kind="stable")
    roles = {names_sorted[i]: ROLE_DECOY for i in range(len(names_sorted))}
    slot_vars = []
    for slot, i in zip(slots, order):
        roles[names_sorted[int(i)]] = slot
        slot_vars.append(names_sorted[int(i)])
    gorder = np.argsort(rng.random(len(groups_sorted)), kind="stable")
    groles = {g: GROUP_DECOY for g in groups_sorted}
    if "modification" in mechanisms:
        if not groups_sorted:
            raise ValueError("the modification mechanism needs at least one group variable")
        groles[groups_sorted[int(gorder[0])]] = GROUP_MODIFIER
    return roles, groles, slot_vars


# ------------------------------------------------------------------------------------------------ saturation (4)
def _phi(x: float) -> float:
    return math.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


def _upper_tail(x: float) -> float:
    """1 - Phi(x), accurate in the far tail."""
    return 0.5 * math.erfc(x / math.sqrt(2.0))


def soft_ceiling_raw(latent: np.ndarray, knee: float, headroom: float) -> np.ndarray:
    """f(L) = L for L <= knee; knee + headroom * (1 - exp(-(L - knee) / headroom)) above; ceiling knee + headroom."""
    if headroom <= 0:
        raise ValueError("headroom must be positive")
    lat = np.asarray(latent, dtype=float)
    out = lat.copy()
    above = lat > knee
    out[above] = knee + headroom * (-np.expm1(-(lat[above] - knee) / headroom))
    return out


def soft_ceiling_moments(knee: float, headroom: float) -> tuple[float, float]:
    """Exact mean and SD of f(L) for L ~ N(0, 1) (closed form with the normal tail; no sampling).

    With a = knee + headroom and I_k = E[exp(-k L / h); L > t] = exp(k^2 / (2 h^2)) * (1 - Phi(t + k / h)):
        E[f]   = -phi(t) + a (1 - Phi(t)) - h e^{t/h} I_1
        E[f^2] = Phi(t) - t phi(t) + a^2 (1 - Phi(t)) - 2 a h e^{t/h} I_1 + h^2 e^{2t/h} I_2
    """
    t, h = float(knee), float(headroom)
    a = t + h
    tail = _upper_tail(t)

    def i_k(k: float) -> float:  # e^{k t / h} * I_k, combined in log space against overflow
        return math.exp(k * t / h + k * k / (2.0 * h * h)) * _upper_tail(t + k / h)

    m1 = -_phi(t) + a * tail - h * i_k(1.0)
    m2 = (1.0 - tail) - t * _phi(t) + a * a * tail - 2.0 * a * h * i_k(1.0) + h * h * i_k(2.0)
    var = m2 - m1 * m1
    if not var > 0:
        raise ValueError("degenerate saturation parameters")
    return m1, math.sqrt(var)


def saturation_observed(latent: np.ndarray, knee: float, headroom: float) -> np.ndarray:
    """The measured variable: f(L) centred and scaled by its exact population mean and SD."""
    m, s = soft_ceiling_moments(knee, headroom)
    return (soft_ceiling_raw(latent, knee, headroom) - m) / s


def saturation_latent(observed: np.ndarray, knee: float, headroom: float) -> np.ndarray:
    """Inverse of saturation_observed."""
    m, s = soft_ceiling_moments(knee, headroom)
    raw = np.asarray(observed, dtype=float) * s + m
    out = raw.copy()
    above = raw > knee
    frac = np.clip((raw[above] - knee) / headroom, None, 1.0 - 1e-15)
    out[above] = knee - headroom * np.log1p(-frac)
    return out


def saturation_ceiling(knee: float, headroom: float) -> float:
    """The asymptotic maximum of the measured (standardised) variable."""
    m, s = soft_ceiling_moments(knee, headroom)
    return (knee + headroom - m) / s


# ------------------------------------------------------------------------------------------------ outcome model
def outcome_linear_part(X: dict, G: dict, structure_effects: list[dict], latent: dict) -> np.ndarray:
    """Sum of the planted outcome effects that do not depend on the batch (mechanisms 2 and 4 and clean effects).

    X: {name: array} observed continuous columns; G: {group: 0/1 array}; latent: {name: latent array} for the
    saturated variable (the outcome responds to the latent, not to the measurement)."""
    n = len(next(iter(X.values())))
    y = np.zeros(n)
    for e in structure_effects:
        if e["response"] != "outcome" or e["type"] != "main":
            continue
        v = e["variable"]
        if e["role"] == ROLE_CLEAN:
            y += e["sign"] * e["size"] * X[v]
        elif e["role"] == ROLE_MODIFIED:
            mod = e["modifier"]
            active = (G[mod["group"]] == mod["active_level"]).astype(float)
            y += e["sign"] * mod["size_active"] * active * X[v]
        elif e["role"] == ROLE_SATURATED:
            y += e["sign"] * e["size"] * latent[v]
        else:
            raise ValueError(f"unexpected outcome effect role {e['role']}")
    return y


def artefact_term(x_artefact: np.ndarray, batch_slope: float) -> np.ndarray:
    """Mechanism 1: the outcome contamination of one batch (batch_slope already carries the sign; 0 when the batch
    is unaffected or new)."""
    return batch_slope * np.asarray(x_artefact, dtype=float)


def hidden_term(x_hidden: np.ndarray, sign: int, size: float) -> np.ndarray:
    """Mechanism 5: the secondary response's dependence on the hidden driver."""
    return sign * size * np.asarray(x_hidden, dtype=float)


# ------------------------------------------------------------------------------------------------ helpers
def hamilton(total: int, weights: list[float]) -> list[int]:
    """Largest-remainder allocation of `total` over `weights` (ties to the earlier index); sums to total."""
    w = np.asarray(weights, dtype=float)
    if total < 0 or w.size == 0 or np.any(w <= 0):
        raise ValueError("hamilton needs a non-negative total and positive weights")
    quotas = total * w / w.sum()
    base = np.floor(quotas).astype(int)
    rem = total - int(base.sum())
    order = sorted(range(len(w)), key=lambda i: (-(quotas[i] - base[i]), i))
    for i in order[:rem]:
        base[i] += 1
    return [int(x) for x in base]
