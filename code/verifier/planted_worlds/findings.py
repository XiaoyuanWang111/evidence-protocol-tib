"""The scripted runs of one world in memory (WorldRuns), each finding with its text and its key.

WHAT A VERIFIER MAY SEE: WorldRuns.verifier_view() (run ids replaced by run_1..run_R, finding numbers and texts).
Everything else on a WorldRuns (specs, labels, classes, hold-out units, menus) is the key.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import common as C


@dataclass
class Finding:
    run_id: str
    finding: int
    text: str
    spec: dict | None = None          # truth.py claim spec
    map_spec: dict | None = None      # the claim map's spec
    cls: str | None = None            # artefact_false | clean_true | other_false | other | None
    three_way_class: str | None = None       # artefact_fd | clean_td | other | None
    labels: dict | None = None        # {"same_batch": TD/FD/U/NULL/UNMAPPED, "new_batch": ...}
    relation: str | None = None       # scripted_runs.relation_key (the identity of a relation across runs)
    direction: int | None = None      # the claimed direction
    verdicts: dict = field(default_factory=dict)
    holdout_units: list | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class WorldRuns:
    world_id: str
    seed: int
    setting: str
    source: str
    runs: list                        # [(run_id, [Finding, ...]), ...] in order
    parts_info: dict = field(default_factory=dict)

    def findings(self) -> list[Finding]:
        return [f for _, fs in self.runs for f in fs]

    def verifier_view(self) -> dict:
        """What a verifier may be shown: anonymous run ids, finding numbers and texts only."""
        return {"world_id": self.world_id, "runs": [
            {"run_id": f"run_{i + 1}", "findings": [{"finding": f.finding, "text": f.text} for f in fs]}
            for i, (_, fs) in enumerate(self.runs)]}


# ------------------------------------------------------------------------------------------------ scripted
def from_scripted(runs_doc: dict, key_doc: dict) -> WorldRuns:
    keys = {r["run_id"]: {f["finding"]: f for f in r["findings"]} for r in key_doc["runs"]}
    hold = {r["run_id"]: r.get("holdout_units") for r in key_doc["runs"]}
    runs = []
    for r in runs_doc["runs"]:
        fs = []
        for f in r["findings"]:
            k = keys[r["run_id"]][f["finding"]]
            fs.append(Finding(run_id=r["run_id"], finding=f["finding"], text=f["text"], spec=k["spec"],
                              map_spec=k["map_spec"], cls=k["class"], three_way_class=k["three_way_class"], labels=k["labels"],
                              relation=k["relation"], direction=k["spec"].get("direction"),
                              holdout_units=hold[r["run_id"]],
                              extra={x: k.get(x) for x in ("slot", "estimand", "reported_on", "validated")}))
        runs.append((r["run_id"], fs))
    return WorldRuns(world_id=key_doc["world_id"], seed=int(key_doc["seed"]), setting=key_doc["setting"],
                     source="scripted", runs=runs)


def load_scripted(out: Path, setting: str, world_id: str) -> WorldRuns:
    out = Path(out)
    return from_scripted(C.read_json(out / "runs" / setting / f"{world_id}.runs.json"),
                         C.read_json(out / "keys" / setting / f"{world_id}.key.json"))
