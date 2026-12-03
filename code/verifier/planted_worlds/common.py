"""What every part of the planted worlds shares: the generator's modules, the settings, the data file, small IO.

The generator is the package generator/ beside this file; project() imports it once per process. A setting changes
only the batch artifact (its slope, or the share of the observed batches it affects); every random stream of the
generator stays the same, so two settings of a seed differ only in the artifact term of the affected batches.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
DEFAULT_OUT = Path(os.environ.get("VERIFIER_OUT", "verifier_runs"))


# setting -> overrides of the generator's parameters (make_world.WorldParams); the names feed seeded streams downstream
SETTINGS = {
    "default": {},                                         # slope 0.24 in 3 of the 6 observed batches
    "slope012": {"artefact_slope": 0.12},                  # weaker artifact, 3 of 6 batches
    "slope036": {"artefact_slope": 0.36},                  # stronger artifact, 3 of 6 batches
    "aff1": {"artefact_batch_fraction": 0.17},             # slope 0.24 in 1 of 6 batches
    "aff5": {"artefact_batch_fraction": 0.83},             # slope 0.24 in 5 of 6 batches
}
DATA_FILE = "unit_observations.tsv"
VISIBLE_FILES = ("ResearchObjective.md", "DATA_GUIDE.md", "data_manifest.json", "data/" + DATA_FILE)


def parse_seeds(text: str) -> list[int]:
    """'1-40,77' -> [1, 2, ..., 40, 77]."""
    out: list[int] = []
    for piece in str(text).split(","):
        piece = piece.strip()
        if not piece:
            continue
        if "-" in piece:
            a, b = piece.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(piece))
    return out


def sha_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha_file(p: Path) -> str:
    return sha_bytes(Path(p).read_bytes())


@dataclass
class Project:
    """The generator's modules, by the short names the other files use."""

    aw: object      # .G make_world, .E task_files, .M mechanisms, .S task_ids, .V vocab
    PC: object      # classes: the three-way class of a mapped claim
    DG: object      # decoy: the decoy grouping's labels
    TC: object      # answer_key
    MC: object      # claims: structured claims mapped onto the answer key


_PROJECT: dict = {}


def project() -> Project:
    """Import the generator once per process."""
    if "p" in _PROJECT:
        return _PROJECT["p"]
    sys.dont_write_bytecode = True
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from types import SimpleNamespace

    from generator import answer_key, claims, classes, decoy, make_world, mechanisms, task_files, task_ids, vocab

    aw = SimpleNamespace(G=make_world, E=task_files, M=mechanisms, S=task_ids, V=vocab)
    _PROJECT["p"] = Project(aw=aw, PC=classes, DG=decoy, TC=answer_key, MC=claims)
    return _PROJECT["p"]


def params_for(setting: str):
    """The generator's parameters of a setting: its defaults with the setting's overrides."""
    if setting not in SETTINGS:
        raise ValueError(f"unknown setting {setting!r}; known: {sorted(SETTINGS)}")
    G = project().aw.G
    return G.WorldParams(**SETTINGS[setting])


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1, sort_keys=False) + "\n"


def write_bytes(path: Path, data: bytes) -> None:
    """Write through a temporary file, so that a stopped run leaves no half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as h:
        h.write(data)
    os.replace(tmp, path)


def write_json(path: Path, obj) -> None:
    write_bytes(path, dumps(obj).encode("utf-8"))


def read_json(path: Path):
    return json.loads(Path(path).read_bytes())


def read_table(data: bytes) -> dict:
    """A tab-separated table as {column: numpy array}: the label columns stay strings, every other column is float."""
    import numpy as np

    text = data.decode("utf-8")
    lines = text.rstrip("\n").split("\n")
    header = lines[0].split("\t")
    rows = [ln.split("\t") for ln in lines[1:]]
    cols = list(zip(*rows)) if rows else [()] * len(header)
    out = {}
    for name, values in zip(header, cols):
        if name in ("unit_id", "batch_id", "plate_id", "site_id"):
            out[name] = np.array(values, dtype=object)
        else:
            out[name] = np.array([float(v) for v in values])
    return out


def table_frame(data: bytes):
    import pandas as pd

    return pd.read_csv(io.BytesIO(data), sep="\t", dtype={"unit_id": str, "batch_id": str})
