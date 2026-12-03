"""One planted world of one setting, built in memory from its seed: the task files and the answer key.

The task files are what an analyst of the world is given: ResearchObjective.md, DATA_GUIDE.md, data_manifest.json and
data/unit_observations.tsv (1,200 units in six observed batches). The answer key says which effects are true, which
variable carries the batch artifact, and which variables are decoys; no verifier is shown it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import common as C


@dataclass
class WorldData:
    """One world of one setting."""

    seed: int
    setting: str
    world: object                  # make_world.World
    plain: dict                    # path relative to the task folder -> bytes
    card: dict = field(default_factory=dict)

    @property
    def world_id(self) -> str:
        return self.world.world_id

    @property
    def names(self) -> dict:
        return self.world.structure["names"]


def generate(seed: int, setting: str = "default"):
    P = C.project()
    return P.aw.G.generate(int(seed), C.params_for(setting))


def visible_files(world) -> dict:
    """The four task files of a world, as bytes."""
    P = C.project()
    docs = P.aw.E.visible_documents(world)
    return {"ResearchObjective.md": docs["ResearchObjective.md"], "DATA_GUIDE.md": docs["DATA_GUIDE.md"],
            "data_manifest.json": docs["data_manifest.json"], "data/" + C.DATA_FILE: docs["data"]}


def visible_site_labels(world, n: int) -> list[str]:
    """The decoy grouping of the n visible rows, in file order: five site labels with no effect on anything."""
    return C.project().DG.site_draw(world.seed, world.world_id, int(n))["labels"]


def build(seed: int, setting: str = "default", with_card: bool = True) -> WorldData:
    """The world's task files and, unless with_card is False, its validated answer key."""
    P = C.project()
    world = generate(seed, setting)
    plain = visible_files(world)
    card = {}
    if with_card:
        card = P.TC.build(world)
        errs = P.TC.validate(card)
        if errs:
            raise ValueError(f"{world.world_id}: the answer key does not validate: {errs[:3]}")
    return WorldData(seed=int(seed), setting=setting, world=world, plain=plain, card=card)
