"""The domain step's labels of the published reading, in the form domain_evidence_readout.py reads them.

sources/verifier_domain_evidence_planted_worlds_labels.json holds, per world, evidence condition and grouping column,
the label the step gave (processing, substantive or unknown), whether it noted the column, and the label and note of
each of its two answers (columns in the drawn order and reversed), under the published words. load() returns
{seed: {"keys": the planted side of the world, condition: {roles, stated, agree, problems}}} in the code's names:
the label of each column, whether it is noted, whether the two answers gave the same label, and no problem (every
answer parsed without a repair). World k of the file is the world of the k-th seed of seven_groupings.SEEDS. The
planted side (each column's slot, kind, planted role and displayed name, the column of the wrong note and the order of
the columns) is drawn again by descriptions.py from the seed; the file does not hold it.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "planted_worlds", HERE.parent / "rule"):
    if str(_p) not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import descriptions as S  # noqa: E402
import names as N  # noqa: E402
import seven_groupings as RW  # noqa: E402

FILE = "verifier_domain_evidence_planted_worlds_labels.json"


def keys_side(sem) -> dict:
    """The planted side of one world's descriptions: the wrong column, the order, each column's slot, kind, role and
    displayed name."""
    return {"world_id": sem.world_id, "domain": sem.domain, "wrong": sem.wrong, "order": list(sem.order),
            "columns": {c: {k: v[k] for k in ("slot", "kind", "role", "name")} for c, v in sem.columns.items()}}


def load(path: Path, seeds=RW.SEEDS) -> dict:
    """{seed: {"keys": keys_side, condition: {roles, stated, agree, problems}}} of the labels file (module doc)."""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if len(doc["worlds"]) != len(seeds):
        raise SystemExit(f"{path} holds {len(doc['worlds'])} worlds, the reading {len(seeds)}")
    column_of = {N.plain("column", slot): c for c, slot in RW.SLOT.items()}
    out: dict = {}
    for seed, world in zip(seeds, doc["worlds"]):
        sem, _ = S.world_semantics(seed)
        d = out[int(seed)] = {"keys": keys_side(sem)}
        for word, cols in world["evidence"].items():
            cond = N.internal("evidence", word)
            if cond not in S.STEP_CONDITIONS or set(cols) != set(column_of):
                raise SystemExit(f"{path}: world {world['world']}, {word}: not a condition with the seven columns")
            d[cond] = {"roles": {column_of[k]: v["label"] for k, v in cols.items()},
                       "stated": {column_of[k]: bool(v["noted"]) for k, v in cols.items()},
                       "agree": {column_of[k]: v["in_order"][0] == v["reversed"][0] for k, v in cols.items()},
                       "problems": {"in_order": None, "reversed": None}}
    return out
