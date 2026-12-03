"""The task id of a planted world: <domain tag>_<100 + seed>_<vocabulary>, such as Agro_101_crop_yield.

The ids have the form of the benchmark's task ids, so a name the model step sees does not say that a world is
synthetic; the number range starts at 100, above the benchmark's two-digit task numbers.
"""

from __future__ import annotations

import re

DATA_FILE = "unit_observations.tsv"
# domain tag per vocabulary (vocab.py); the seed lies in 0..99999
VOCAB_TAG = {"blood_pressure": "Health", "crop_yield": "Agro", "student_scores": "Education",
             "battery_fade": "Energy", "neutral": "Data"}
TASK_RE = re.compile(r"^(Health|Agro|Education|Energy|Data)_([0-9]{3,6})_([a-z_]+)$")


def task_id(seed: int, vocabulary: str) -> str:
    """The task id of world `seed` with `vocabulary` (module docstring)."""
    if vocabulary not in VOCAB_TAG:
        raise ValueError(f"no domain tag for vocabulary {vocabulary!r}")
    if isinstance(seed, bool) or int(seed) != seed or not 0 <= int(seed) <= 99999:
        raise ValueError(f"seed {seed!r} outside 0..99999")
    return f"{VOCAB_TAG[vocabulary]}_{100 + int(seed)}_{vocabulary}"


def is_world_task(task: str) -> bool:
    m = TASK_RE.match(str(task))
    return bool(m) and 100 <= int(m.group(2)) <= 100099 and VOCAB_TAG.get(m.group(3)) == m.group(1)
