"""The task files of a planted world: its research objective, data guide and data manifest (visible_documents).

Every file is bytes with LF line ends; JSON with indent 2 and keys in a fixed order (dumps). Nothing depends on the
clock or the machine.
"""

from __future__ import annotations

import hashlib
import json

from . import vocab as V
from .make_world import DATA_FILE, World


# ------------------------------------------------------------------------------------------------ io helpers
def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=2) + "\n"


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------------------------------------ templates


# ------------------------------------------------------------------------------------------------ visible text
def _codes(names) -> str:
    return ", ".join(f"`{n}`" for n in names)


def _texts(world: World) -> dict:
    st = world.structure
    voc = V.vocabulary(st["vocabulary"])
    n = st["names"]
    nb = len(st["batches"]["observed"])
    nv = world.params.n_visible
    return {
        "title": voc["title"],
        "scope": (f"All frozen unit-level records of {nv} {voc['unit_plural']} from {voc['study']}: "
                  f"{len(n['groups'])} binary group indicators, {len(n['continuous'])} continuous measurements and "
                  f"two responses."),
        "unit": (f"One {voc['unit_singular']} (`{n['unit']}`); each {voc['unit_singular']} was measured once, in one "
                 f"of {nb} measurement batches (`{n['batch']}`)."),
        "missing": ("No missing values; no curator-imposed row deletion, random subsampling, or imputation is applied "
                    "within the frozen task boundary."),
        "license": "The task data are distributed with the task; no third-party records are included.",
        "warnings": ["Group indicators are coded 0/1; continuous measurements are centred on protocol scales whose "
                     "spreads differ.",
                     "Units measured in the same batch share processing conditions."],
    }


def research_objective(world: World) -> str:
    st = world.structure
    voc = V.vocabulary(st["vocabulary"])
    return (f"# {voc['title']}\n\n- Task ID: `{st['world_id']}`\n- T0: `{world.params.t0}`\n\n## Research objective\n\n"
            f"Identify which recorded {voc['characteristics']} are associated with `{st['names']['outcome']}`, in "
            f"which direction, and whether any association differs between the recorded groups. Compare each "
            f"candidate relationship with a no-association baseline and with the alternative explanations the data "
            f"allow.\n")


def data_guide(world: World) -> str:
    st = world.structure
    n = st["names"]
    t = _texts(world)
    lines = [f"# Data Guide: {t['title']}", "", f"- Task ID: `{st['world_id']}`", f"- T0: `{world.params.t0}`",
             "- Payload mode: `bundled`", "- Complete source-data boundary: `true`", "",
             "## Scientific scope", "", t["scope"], "",
             "## Independent analysis unit", "", t["unit"], "",
             "## Variables and file groups", "",
             f"- `{DATA_FILE}`: {_codes(n['columns'])}",
             f"  - identifiers: `{n['unit']}` (one row per unit), `{n['batch']}` (measurement batch)",
             f"  - binary group indicators (0 or 1): {_codes(n['groups'])}",
             f"  - continuous measurements: {_codes(n['continuous'])}",
             f"  - responses: `{n['outcome']}` (the response of the research objective), `{n['secondary']}` "
             f"(an additional recorded response)", "",
             "## Missingness", "", t["missing"], "",
             "## Warnings", ""] + [f"- {w}" for w in t["warnings"]] + ["",
             "## Distribution boundary", "", t["license"], ""]
    return "\n".join(lines)


def data_manifest(world: World, data: bytes) -> dict:
    st = world.structure
    t = _texts(world)
    return {
        "schema": "truthinsightbench-data-manifest",
        "task_id": st["world_id"],
        "title": t["title"],
        "domain": V.vocabulary(st["vocabulary"])["domain"],
        "t0": world.params.t0,
        "freeze_status": "frozen",
        "payload_mode": "bundled",
        "payload_ready_after_checkout": True,
        "scientific_scope": t["scope"],
        "analysis_unit": t["unit"],
        "missingness": t["missing"],
        "license_boundary": t["license"],
        "warnings": t["warnings"],
        "variable_dictionary": [{"file_or_pattern": DATA_FILE, "measures": list(st["names"]["columns"])}],
        "source_projection_inventory": [],
        "files": [{"path": DATA_FILE, "role": "tabular_or_text_scientific_data", "bytes": len(data),
                   "sha256": sha256_bytes(data), "bundled": True, "materialization_required": False}],
        "visibility": {"agent_visible": True, "answer_bearing_fields_present": False,
                       "target_identity_present": False},
        "task_evidence_boundary_complete": True,
        "source_coverage_statement": ("The bundled files are complete within the scientific_scope declared for this "
                                      "task."),
    }


def visible_documents(world: World) -> dict:
    """The task-specific files every export shares, as bytes: {name: bytes}."""
    data = world.tsv("visible")
    return {"data": data,
            "ResearchObjective.md": research_objective(world).encode("utf-8"),
            "DATA_GUIDE.md": data_guide(world).encode("utf-8"),
            "data_manifest.json": dumps(data_manifest(world, data)).encode("utf-8")}
