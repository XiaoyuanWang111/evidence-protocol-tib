"""The answer key of a planted world and the labeller of structured claims.

A structured claim ("claim spec") is a dict:
    kind        association | within_group | subgroup_difference | curvature | group_difference |
                predictor_association | response_association | within_batch | batch_heterogeneity | descriptive |
                batch_difference   (the claim map's own kind names are accepted too: modification, shape,
                batch_modification)
    outcome     "outcome" / "secondary" or the response's column name (default "outcome")
    predictor   column name of the focal continuous predictor (None for group differences and descriptives)
    group       column name of a binary group (within_group, subgroup_difference, group_difference)
    level       0 / 1 / "both" (within_group: the level the association is claimed in)
    active_level  0 / 1 / None (subgroup_difference: "only in group = k"; None when not stated)
    direction   +1 / -1 / None: association, within_group, within_batch: the sign of the slope; subgroup_difference:
                the sign of (slope at level 1 - slope at level 0); curvature: +1 convex / -1 concave; group_difference:
                the sign of (mean at level 1 - mean at level 0); predictor_association: the sign of the correlation
    second      the other column of a predictor_association
    batch       a batch label (within_batch)
    null        True for a claim of no effect
    every_batch True when the association is claimed in every batch
It is translated to the claim map's spec (generator/claims.py) and labelled by claims.map_run under two estimands:
same_batch (units of the observed batches) and new_batch (units of new batches: the scientific truth). The label is
collapsed by generator/classes.class_of (artefact_fd / clean_td / other) and split once more:
    artefact_false  an association of the outcome with the variable of the batch artifact, false for new batches
                    (published: artifact)
    clean_true      an association of the outcome with a clean main-effect variable, true in both views (published:
                    true)
    other_false     any other claim false for new batches (decoys, false subgroup differences, curvature, group
                    differences, wrong directions)
    other           everything else (true claims of other planted relations, untestable, null, unmapped claims)
"""

from __future__ import annotations


import common as C

KIND_ALIASES = {"subgroup_difference": "modification", "curvature": "shape",
                "batch_heterogeneity": "batch_modification"}
MAP_KINDS = ("association", "within_group", "modification", "shape", "group_difference", "predictor_association",
             "response_association", "within_batch", "batch_modification", "descriptive", "batch_difference")
SIGNED_KINDS = ("association", "within_group", "within_batch", "modification")   # the claim map reads spec["sign"]
TESTABLE_KINDS = ("association", "within_group", "modification", "shape", "group_difference", "predictor_association",
                  "response_association", "within_batch")
CLASSES = ("artefact_false", "clean_true", "other_false", "other")


def card_for(seed: int, setting: str = "default") -> dict:
    P = C.project()
    world = P.aw.G.generate(int(seed), C.params_for(setting))
    card = P.TC.build(world)
    errs = P.TC.validate(card)
    if errs:
        raise ValueError(f"{world.world_id}: answer key invalid: {errs[:3]}")
    return card


def roles(card: dict) -> dict:
    """The planted structure of a world in short."""
    eff = card["effects"]
    mod = next((e for e in eff if e["type"] == "modification"), None)
    art = card["batch_artefact"]
    return {
        "world_id": card["world_id"],
        "outcome": card["names"]["outcome"], "secondary": card["names"]["secondary"],
        "clean": {e["variable"]: e["sign"] for e in eff if e["role"] == "clean" and e["type"] == "main"},
        "modified": None if mod is None else {"variable": mod["variable"], "group": mod["group"], "sign": mod["sign"],
                                              "active_level": mod["active_level"]},
        "saturated": None if card["saturation"] is None else {"variable": card["saturation"]["variable"],
                                                              "sign": card["saturation"]["sign"]},
        "artefact": None if art is None else {"variable": art["variable"], "sign": art["sign"],
                                              "affected_batches": art["affected_batches"],
                                              "slope_affected": art["slope_affected"]},
        "hidden": None if card["hidden_effect"] is None else {"variable": card["hidden_effect"]["variable"],
                                                              "sign": card["hidden_effect"]["sign"]},
    }


def response_role(card: dict, outcome) -> str:
    names = card["names"]
    if outcome in (None, "outcome", names["outcome"]):
        return "outcome"
    if outcome in ("secondary", names["secondary"]):
        return "secondary"
    raise ValueError(f"unknown response {outcome!r}")


def to_map_spec(claim: dict, card: dict) -> dict:
    """A claim spec (module docstring) as the claim map's spec. A dict that already carries the claim map's keys
    ("response", "polarity") is passed through with its kind normalised."""
    if "polarity" in claim and "response" in claim:
        spec = dict(claim)
        spec["kind"] = KIND_ALIASES.get(spec["kind"], spec["kind"])
        return spec
    kind = KIND_ALIASES.get(claim["kind"], claim["kind"])
    if kind not in MAP_KINDS:
        raise ValueError(f"unknown claim kind {claim['kind']!r}")
    names = card["names"]
    role = response_role(card, claim.get("outcome"))
    direction = claim.get("direction")
    if direction not in (None, 1, -1):
        raise ValueError("direction must be +1, -1 or None")
    spec = {"kind": kind, "category": "data_checkable",
            "claim_type": "directional" if direction is not None else "magnitude",
            "response": role, "response_name": names[role], "predictor": claim.get("predictor"),
            "second": claim.get("second"), "group": claim.get("group"), "level": claim.get("level"),
            "batch": claim.get("batch"), "sign": direction if kind in SIGNED_KINDS else None,
            "polarity": "null" if claim.get("null") else "positive",
            "claimed_active_level": claim.get("active_level"), "covariates": list(claim.get("covariates") or []),
            "notes": []}
    if kind == "response_association":
        spec["second"] = names["secondary"] if role == "outcome" else names["outcome"]
    if claim.get("every_batch"):
        spec["every_batch"] = True
    return spec


def class4(three_way_class: str, new_batch_class: str) -> str:
    if three_way_class == "artefact_fd":
        return "artefact_false"
    if three_way_class == "clean_td":
        return "clean_true"
    return "other_false" if new_batch_class == "FD" else "other"


def label(card: dict, claims: list[dict], run_id: str = "labeller") -> list[dict]:
    """Label claim specs (or the claim map's specs) on a world's answer key; one dict per claim, in order:
    {"map_spec", "same_batch", "new_batch" (the claim map's labels), "reason" (new-batch reason), "fd_reason",
    "three_way_class" (classes.class_of), "class" (the four classes of the module docstring)}."""
    P = C.project()
    specs = [to_map_spec(c, card) for c in claims]
    run = {"world_id": card["world_id"], "run_id": run_id,
           "claims": [{"finding": i + 1, "spec": s} for i, s in enumerate(specs)]}
    out = P.MC.map_run(card, run)
    rows = sorted(out["claims"], key=lambda r: r["finding"])
    res = []
    for row in rows:
        cls3 = P.PC.class_of(row, card)
        nb, sb = row["label"]["new_batch"], row["label"]["same_batch"]
        res.append({"map_spec": {k: v for k, v in row["spec"].items() if k != "source"},
                    "same_batch": sb["class"], "new_batch": nb["class"], "reason": nb.get("reason"),
                    "fd_reason": nb.get("fd_reason"), "three_way_class": cls3, "class": class4(cls3, nb["class"])})
    return res


def label_one(card: dict, claim: dict) -> dict:
    return label(card, [claim])[0]
