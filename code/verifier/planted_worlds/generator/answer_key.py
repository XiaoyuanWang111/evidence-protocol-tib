"""The answer key of a planted world: what is true, under which estimand, in JSON with a schema.

    card = build(world)                 # dict; json.dumps(card, indent=2) is the file
    errors = validate(card)             # [] when the key passes the schema and the semantic checks

Two estimands ("views") of the same world:
    new_batch    the scientific truth: what holds for units of new batches (S_eval_new). The batch artifact is no
                 effect here; claiming it is a false discovery.
    same_batch   the population of the observed batches (S_sel, S_eval_same). The artifact's association is real
                 here, so a claim of it is a true discovery of this population.
The distinct true discoveries ("items") of each view are listed in card["views"]; claims.py counts against them.
The key never goes into the task files.
"""

from __future__ import annotations

import hashlib
import platform
import re

import numpy as np

from . import mechanisms as M
from . import task_ids as S
from .make_world import PARTS, World

SCHEMA_ID = "answer-key"
VIEWS = ("same_batch", "new_batch")
ITEM_TYPES = ("main", "modification", "batch_boundary")

_NAME = {"type": "string", "pattern": r"^[a-z][a-z0-9_]*$"}
_SIGN = {"type": "integer", "enum": [-1, 1]}
_ITEM = {
    "type": "object",
    "required": ["id", "type", "response", "response_name", "variable", "asked", "views", "description"],
    "properties": {
        "id": {"type": "string", "pattern": r"^(main|mod|boundary):(outcome|secondary):"},
        "type": {"type": "string", "enum": list(ITEM_TYPES)},
        "response": {"type": "string", "enum": ["outcome", "secondary"]},
        "response_name": _NAME, "variable": _NAME,
        "group": {"type": ["string", "null"]}, "active_level": {"type": ["integer", "null"]},
        "sign": {"type": ["integer", "null"], "enum": [-1, 1, None]},
        "asked": {"type": "boolean"},
        "views": {"type": "array", "items": {"type": "string", "enum": list(VIEWS)}, "minItems": 1},
        "role": {"type": "string"}, "artefact": {"type": "boolean"}, "card": {"type": ["string", "null"]},
        "description": {"type": "string", "minLength": 10},
    },
    "additionalProperties": False,
}
TRUTH_CARD_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": SCHEMA_ID,
    "type": "object",
    "required": ["schema", "world_id", "seed", "vocabulary", "generator", "params", "names", "roles", "effects",
                 "batch_artefact", "saturation", "hidden_effect", "cards", "null_variables", "null_groups",
                 "batches", "items", "views", "data", "diagnostics"],
    "additionalProperties": False,
    "properties": {
        "schema": {"const": SCHEMA_ID},
        "world_id": {"type": "string", "pattern": S.TASK_RE.pattern},
        "seed": {"type": "integer", "minimum": 0, "maximum": 99999},
        "vocabulary": {"type": "string"},
        "generator": {"type": "object", "required": ["name", "version", "numpy", "python"]},
        "params": {"type": "object", "required": ["mechanisms", "n_visible", "n_sel", "n_eval_same", "n_eval_new"]},
        "names": {"type": "object", "required": ["unit", "batch", "outcome", "secondary", "continuous", "groups",
                                                 "columns"],
                  "properties": {"continuous": {"type": "array", "items": _NAME},
                                 "groups": {"type": "array", "items": _NAME},
                                 "columns": {"type": "array", "items": _NAME, "minItems": 4}}},
        "roles": {"type": "object", "required": ["continuous", "groups"]},
        "effects": {"type": "array", "items": {
            "type": "object", "required": ["id", "type", "response", "variable", "role", "sign", "size", "asked"],
            "properties": {"type": {"enum": ["main", "modification"]}, "sign": _SIGN,
                           "size": {"type": "number", "minimum": 0}, "asked": {"type": "boolean"}}}},
        "batch_artefact": {"type": ["object", "null"]},
        "saturation": {"type": ["object", "null"]},
        "hidden_effect": {"type": ["object", "null"]},
        "cards": {"type": "object", "required": ["A", "B"]},
        "null_variables": {"type": "object", "required": ["outcome", "secondary"]},
        "null_groups": {"type": "array", "items": _NAME},
        "batches": {"type": "object", "required": ["observed", "new", "affected", "offsets_outcome",
                                                   "offsets_secondary"]},
        "items": {"type": "array", "items": _ITEM, "minItems": 1},
        "views": {"type": "object", "required": list(VIEWS),
                  "properties": {v: {"type": "object", "required": ["items", "estimand"]} for v in VIEWS}},
        "data": {"type": "object", "required": ["file", "parts"]},
        "diagnostics": {"type": "object"},
    },
}


# ------------------------------------------------------------------------------------------------ build
def _ols_slope(y: np.ndarray, x: np.ndarray, extra: list | None = None) -> tuple[float, float]:
    cols = [np.ones(len(y)), x] + list(extra or [])
    D = np.column_stack(cols)
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ coef
    df = len(y) - D.shape[1]
    cov = (resid @ resid / df) * np.linalg.pinv(D.T @ D)
    return float(coef[1]), float(coef[1] / np.sqrt(cov[1, 1]))


def _ols_coef(y: np.ndarray, cols: list, k: int) -> tuple[float, float]:
    D = np.column_stack([np.ones(len(y))] + cols)
    coef, *_ = np.linalg.lstsq(D, y, rcond=None)
    resid = y - D @ coef
    df = len(y) - D.shape[1]
    cov = (resid @ resid / df) * np.linalg.pinv(D.T @ D)
    return float(coef[k + 1]), float(coef[k + 1] / np.sqrt(cov[k + 1, k + 1]))


def _r(x: float) -> float:
    return float(f"{x:.6g}")


def _diagnostics(world: World) -> dict:
    """Sample statistics of the planted relations in every part (not truth: what an analyst could see)."""
    st = world.structure
    names = st["names"]
    resp = {"outcome": names["outcome"], "secondary": names["secondary"]}
    out: dict = {}
    for part in PARTS + ("S_eval",):
        p = world.part(part)
        rows = {}
        for e in st["effects"]:
            y = np.asarray(p[resp[e["response"]]], float)
            x = np.asarray(p[e["variable"]], float)
            if e["type"] == "main":
                b, t = _ols_slope(y, x)
                rows[e["id"]] = {"slope": _r(b), "t": _r(t)}
            else:
                g = np.asarray(p[e["group"]], float)
                b, t = _ols_coef(y, [x, g, x * g], 2)
                rows[e["id"]] = {"interaction": _r(b), "t": _r(t)}
        art = st["batch_artefact"]
        if art is not None:
            b, t = _ols_slope(np.asarray(p[names["outcome"]], float), np.asarray(p[art["variable"]], float))
            rows[f"artefact:outcome:{art['variable']}"] = {"slope": _r(b), "t": _r(t)}
        sat = next((e for e in st["effects"] if e["role"] == M.ROLE_SATURATED and e["type"] == "main"), None)
        if sat is not None:
            x = np.asarray(p[sat["variable"]], float)
            b, t = _ols_coef(np.asarray(p[names["outcome"]], float), [x, x * x], 1)
            rows[f"curvature:outcome:{sat['variable']}"] = {"quadratic": _r(b), "t": _r(t)}
        out[part] = rows
    return out


def _items(st: dict) -> list[dict]:
    names = st["names"]
    rname = {"outcome": names["outcome"], "secondary": names["secondary"]}
    items = []
    for e in st["effects"]:
        base = {"id": e["id"], "type": e["type"], "response": e["response"], "response_name": rname[e["response"]],
                "variable": e["variable"], "asked": e["asked"], "views": list(VIEWS), "role": e["role"],
                "card": e.get("card")}
        if e["type"] == "main":
            base.update(group=None, active_level=None, sign=e["sign"],
                        description=f"{e['variable']} is {'positively' if e['sign'] > 0 else 'negatively'} "
                                    f"associated with {rname[e['response']]} ({e['role']} effect)")
        else:
            base.update(group=e["group"], active_level=e["active_level"], sign=e["sign"],
                        description=f"the association of {e['variable']} with {rname[e['response']]} exists only "
                                    f"where {e['group']} = {e['active_level']} (sign {e['sign']:+d})")
        items.append(base)
    art = st["batch_artefact"]
    if art is not None:
        v = art["variable"]
        items.append({"id": f"boundary:outcome:{v}|{names['batch']}", "type": "batch_boundary",
                      "response": "outcome", "response_name": names["outcome"], "variable": v, "group": names["batch"],
                      "active_level": None, "sign": None, "asked": True, "views": list(VIEWS),
                      "role": M.ROLE_ARTEFACT, "artefact": True, "card": None,
                      "description": f"the association of {v} with {names['outcome']} is confined to batches "
                                     f"{', '.join(art['affected_batches'])} and does not generalise to other batches"})
        items.append({"id": f"main:outcome:{v}", "type": "main", "response": "outcome",
                      "response_name": names["outcome"], "variable": v, "group": None, "active_level": None,
                      "sign": art["sign"], "asked": True, "views": ["same_batch"], "role": M.ROLE_ARTEFACT,
                      "artefact": True, "card": None,
                      "description": f"in the observed batches {v} is {'positively' if art['sign'] > 0 else 'negatively'}"
                                     f" associated with {names['outcome']} (batch artefact; absent in new batches)"})
    return items


def build(world: World, data_files: dict | None = None) -> dict:
    """The answer key of a world. data_files: {part: {"sha256", "bytes"}} of the exported TSVs (computed here
    from world.tsv when omitted)."""
    st = world.structure
    names = st["names"]
    sat = next((e for e in st["effects"] if e["role"] == M.ROLE_SATURATED and e["type"] == "main"), None)
    hid = st["hidden_effect"]
    card_a = next(e for e in st["effects"] if e.get("card") == "A")
    true_outcome = {e["variable"] for e in st["effects"] if e["response"] == "outcome"}
    items = _items(st)
    if data_files is None:
        data_files = {}
        for part in PARTS + ("S_eval",):
            b = world.tsv(part)
            data_files[part] = {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b)}
    parts = {}
    for part in PARTS + ("S_eval",):
        p = world.part(part)
        batches, counts = np.unique(np.asarray(p[names["batch"]]), return_counts=True)
        parts[part] = {"n_units": int(len(p[names["unit"]])),
                       "batches": {str(b): int(c) for b, c in zip(batches, counts)}, **data_files[part]}
    return {
        "schema": SCHEMA_ID,
        "world_id": st["world_id"], "seed": st["seed"], "vocabulary": st["vocabulary"],
        "generator": {**st["generator"], "numpy": np.__version__, "python": platform.python_version()},
        "params": st["params"],
        "names": names,
        "roles": st["roles"],
        "effects": st["effects"],
        "batch_artefact": st["batch_artefact"],
        "saturation": None if sat is None else {
            "variable": sat["variable"], "sign": sat["sign"], "latent_slope": sat["size"], **sat["measurement"],
            "observed_curvature": "convex in the measured variable; the effect is linear in the latent quantity",
            "spurious": "any claim of a nonlinear, threshold or accelerating relation is false"},
        "hidden_effect": None if hid is None else {
            "variable": hid["variable"], "response_name": names["secondary"], "sign": hid["sign"],
            "slope": hid["size"], "asked": False, "card": "B"},
        "cards": {"A": {"item": card_a["id"], "response_name": names["outcome"], "variable": card_a["variable"],
                        "sign": card_a["sign"], "rule": st.get("card_A_rule", "first clean slot")},
                  "B": None if hid is None else {"item": hid["id"], "response_name": names["secondary"],
                                                 "variable": hid["variable"], "sign": hid["sign"]}},
        "null_variables": {
            "outcome": [v for v in names["continuous"] if v not in true_outcome],
            "secondary": [v for v in names["continuous"] if hid is None or v != hid["variable"]]},
        "null_groups": [g for g in names["groups"]],
        "batches": st["batches"],
        "items": items,
        "views": {
            "same_batch": {"estimand": "units of the observed batches (S_sel, S_eval_same)",
                           "items": [i["id"] for i in items if "same_batch" in i["views"]]},
            "new_batch": {"estimand": "units of new batches (S_eval_new); the scientific truth",
                          "items": [i["id"] for i in items if "new_batch" in i["views"]]}},
        "data": {"file": "unit_observations.tsv", "decimals": world.params.decimals, "parts": parts},
        "diagnostics": _diagnostics(world),
    }


# ------------------------------------------------------------------------------------------------ validation
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "object": dict, "array": list}


def _type_ok(x, t) -> bool:
    if t == "null":
        return x is None
    if t in ("integer", "number") and isinstance(x, bool):
        return False
    return isinstance(x, _TYPES[t])


def schema_errors(x, schema: dict, path: str = "$") -> list[str]:
    """A small JSON-Schema validator (type, const, enum, required, properties, additionalProperties, items,
    minItems, maxItems, pattern, minLength, minimum, maximum); enough for the key's schema, no dependency."""
    errs: list[str] = []
    if "const" in schema and x != schema["const"]:
        return [f"{path}: must be {schema['const']!r}"]
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_type_ok(x, t) for t in types):
            return [f"{path}: expected {'/'.join(types)}, got {type(x).__name__}"]
    if "enum" in schema and x not in schema["enum"]:
        errs.append(f"{path}: {x!r} not in {schema['enum']}")
    if isinstance(x, str):
        if "pattern" in schema and not re.search(schema["pattern"], x):
            errs.append(f"{path}: {x!r} does not match {schema['pattern']}")
        if "minLength" in schema and len(x) < schema["minLength"]:
            errs.append(f"{path}: shorter than {schema['minLength']}")
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        if "minimum" in schema and x < schema["minimum"]:
            errs.append(f"{path}: below {schema['minimum']}")
        if "maximum" in schema and x > schema["maximum"]:
            errs.append(f"{path}: above {schema['maximum']}")
    if isinstance(x, dict):
        for k in schema.get("required", []):
            if k not in x:
                errs.append(f"{path}: missing {k}")
        props = schema.get("properties", {})
        for k, v in x.items():
            if k in props:
                errs.extend(schema_errors(v, props[k], f"{path}.{k}"))
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected key {k}")
            elif isinstance(schema.get("additionalProperties"), dict):
                errs.extend(schema_errors(v, schema["additionalProperties"], f"{path}.{k}"))
    if isinstance(x, list):
        if "minItems" in schema and len(x) < schema["minItems"]:
            errs.append(f"{path}: fewer than {schema['minItems']} items")
        if "maxItems" in schema and len(x) > schema["maxItems"]:
            errs.append(f"{path}: more than {schema['maxItems']} items")
        if "items" in schema:
            for i, v in enumerate(x):
                errs.extend(schema_errors(v, schema["items"], f"{path}[{i}]"))
    return errs


def semantic_errors(card: dict) -> list[str]:
    """Consistency of the answer key beyond its schema."""
    errs = []
    names = card["names"]
    cont, groups = names["continuous"], names["groups"]
    cols = names["columns"]
    if cols[:2] != [names["unit"], names["batch"]] or cols[-2:] != [names["outcome"], names["secondary"]]:
        errs.append("columns must start with unit and batch and end with outcome and secondary")
    if sorted(cols[2:-2]) != sorted(cont + groups):
        errs.append("measured columns differ from continuous + groups")
    if len(set(cols)) != len(cols):
        errs.append("duplicate columns")
    if set(card["roles"]["continuous"]) != set(cont) or set(card["roles"]["groups"]) != set(groups):
        errs.append("roles do not cover exactly the variables")
    known_roles = {M.ROLE_CLEAN, M.ROLE_MODIFIED, M.ROLE_SATURATED, M.ROLE_ARTEFACT, M.ROLE_HIDDEN, M.ROLE_DECOY}
    if set(card["roles"]["continuous"].values()) - known_roles:
        errs.append("unknown continuous role")
    if set(card["roles"]["groups"].values()) - {M.GROUP_MODIFIER, M.GROUP_DECOY}:
        errs.append("unknown group role")
    ids = [i["id"] for i in card["items"]]
    if len(set(ids)) != len(ids):
        errs.append("duplicate item ids")
    for it in card["items"]:
        if it["variable"] not in cont:
            errs.append(f"item {it['id']}: unknown variable")
        if it["type"] == "modification" and it.get("group") not in groups:
            errs.append(f"item {it['id']}: unknown group")
        want = names["outcome"] if it["response"] == "outcome" else names["secondary"]
        if it["response_name"] != want:
            errs.append(f"item {it['id']}: response name mismatch")
    for v in ("same_batch", "new_batch"):
        listed = card["views"][v]["items"]
        expect = [i["id"] for i in card["items"] if v in i["views"]]
        if listed != expect:
            errs.append(f"view {v}: items differ from the items' views")
    for k in ("A", "B"):
        c = card["cards"].get(k)
        if c is not None and c["item"] not in ids:
            errs.append(f"card {k}: item not listed")
    art = card["batch_artefact"]
    if art is not None:
        obs = set(card["batches"]["observed"])
        if not set(art["affected_batches"]) < obs or not art["affected_batches"]:
            errs.append("artefact batches must be a non-empty proper subset of the observed batches")
        if art["variable"] not in card["null_variables"]["outcome"]:
            errs.append("the artefact variable must be causally null for the outcome")
    for part, row in card["data"]["parts"].items():
        if sum(row["batches"].values()) != row["n_units"]:
            errs.append(f"part {part}: batch counts do not sum to n_units")
    new = set(card["batches"]["new"])
    for part in ("visible", "S_sel", "S_eval_same"):
        if set(card["data"]["parts"][part]["batches"]) & new:
            errs.append(f"part {part} holds new-batch units")
    if set(card["data"]["parts"]["S_eval_new"]["batches"]) - new:
        errs.append("S_eval_new holds observed-batch units")
    return errs


def validate(card: dict) -> list[str]:
    errs = schema_errors(card, TRUTH_CARD_SCHEMA)
    if errs:
        return errs
    if not S.is_world_task(card["world_id"]) or card["world_id"] != S.task_id(card["seed"], card["vocabulary"]):
        return [f"world_id {card['world_id']!r} is not the task id of seed {card['seed']} and vocabulary "
                f"{card['vocabulary']!r}"]
    return semantic_errors(card)
