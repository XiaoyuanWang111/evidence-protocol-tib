"""The generator of planted worlds.

    make_world   the seeded world: structure, roles, batches, the unit-level data parts (generate)
    mechanisms   the mechanisms it plants (batch artifact, subgroup modification, decoys, saturation, a hidden effect)
    vocab        the domain vocabularies that name the columns
    answer_key   the answer key of a world (JSON), its schema and its validator
    task_files   the task files of a world: research objective, data guide, data manifest
    task_ids     the task id of a world
    claims       structured claim -> label against the answer key (TD / FD / U / NULL / UNMAPPED)
    classes      the three-way class of a mapped claim
    decoy        the site decoy, a grouping with no effect
"""

GENERATOR_NAME = "planted_worlds"
GENERATOR_VERSION = "1.0.0"
