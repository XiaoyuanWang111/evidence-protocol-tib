"""The repository's files use the plain names of the front page.

The pages a reader meets (the READMEs, the results and captions pages, the data files and the figure scripts) hold, in
their prose, no version number of a build, no reference to a numbered document, supplement or log section, no
calendar date and no seed number. No text file holds a version label of a build, a reference to a numbered document
section, a clock time of a run or a path of a particular machine, and no file name carries a version label. Outside
code/ no word, name or key is a version label, and in code/ no name begins with one. No key of a readout or data
file glues a code of letters and digits into a name. The verifier's readout files hold no seed, hash or date. No page
or file holds a drafting placeholder.
"""

import csv
import json
import pathlib
import re
import subprocess

import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
READER_FACING = [
    "README.md",
    "docs/results.md",
    "docs/what_did_not_work.md",
    "figures/CAPTIONS.md",
    "sources/README.md",
    "code/README.md",
    "examples/dev_run_earthscience_01/README.md",
    "data/predictions.csv",
    "data/predictions_verifier.csv",
    "data/fig3_hidden_dimensions.csv",
    "data/fig4_records_line_tests.csv",
    *sorted(str(path.relative_to(ROOT)) for path in (ROOT / "scripts").glob("make_fig*.py")),
]
# what a reader of the pages must not meet in prose
IN_PROSE = {
    "a version number of a build": re.compile(r"\bv\d+\.\d+[a-z]*\d*\b"),
    "a reference to a numbered document, supplement or log section": re.compile(
        r"\b(?:doc|document|supplement|supp\.|appendix|log) (?:section )?§?\d"
    ),
    "a calendar date": re.compile(r"\b20\d\d-[01]\d-[0-3]\d\b"),
    "a seed number": re.compile(r"\bseeds? \d"),
}
# what no file may hold, code and stored outputs included
ANYWHERE = {
    "a version label of a build": re.compile(r"\bv\d+\.\d+[a-z]+\d*\b"),
    "a reference to a numbered document section": re.compile(r"\b(?:doc|document|supplement|supp\.) ?\d+ section\b"),
    "a clock time of a run": re.compile(r"\b20\d\d-[01]\d-[0-3]\d[T ][0-2]\d:[0-5]\d"),
    "a path of a particular machine": re.compile(r"/home/\w|/Users/\w|/mnt/\w|/gpfs/\w|/scratch/\w|[A-Za-z]:\\\\?Users"),
}
# a version label as a word or at the head of a name or key; an underscore is a word character, so a word boundary
# alone misses a label followed by one, and a path segment after "/" is an API's version, not ours
VERSION_WORD = re.compile(r"(?<![A-Za-z/])v\d+[a-z]?(?=_|\b)")
# code/ is kept as it ran and its tests call two local values v1 and v2, so there only a name that begins with a label
VERSION_AT_THE_HEAD_OF_A_NAME = re.compile(r"(?<![A-Za-z/])v\d+[a-z]?_")
# a code glued into a key of a readout or data file: letters followed by digits as one part of the key, as a rubric item,
# a prediction or a run's seed written in short; a key that is a run's seed alone, as sources/README.md defines it,
# the name of a hash and the number of runs pooled after "pooled_k" are not codes
GLUED_CODE = re.compile(r"(?:^|_)[a-z]+\d+[a-z]*(?=_|$)")
NOT_A_CODE = re.compile(r"^s\d+$|^pooled_k\d+$|(?:^|_)sha256(?:_|$)")
PLACEHOLDER = re.compile(r"\[\[[A-Z][A-Z0-9_-]+\]\]")
TEXT_SUFFIXES = {".md", ".py", ".json", ".jsonl", ".csv", ".txt", ".log", ".sh", ".ts", ".mjs", ".toml"}
CODE_SPAN = re.compile(r"`[^`\n]*`")  # a path or a command is not prose


def tracked_text_files():
    """The text files of the repository: those git tracks and those it would track (not ignored)."""
    listed = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split("\n")
    return [
        name
        for name in sorted(set(listed))
        if name and pathlib.PurePosixPath(name).suffix in TEXT_SUFFIXES and (ROOT / name).is_file()
    ]


@pytest.mark.parametrize("name", READER_FACING)
def test_reader_facing_file_uses_plain_names(name):
    text = CODE_SPAN.sub(" ", (ROOT / name).read_text(encoding="utf-8"))

    found = {what: pattern.findall(text)[:3] for what, pattern in IN_PROSE.items() if pattern.search(text)}

    assert found == {}


def test_no_file_holds_a_version_label_clock_time_or_machine_path():
    found = {}
    for name in tracked_text_files():
        if name == "tests/test_plain_names.py":
            continue
        text = (ROOT / name).read_text(encoding="utf-8", errors="replace")
        for what, pattern in ANYWHERE.items():
            if pattern.search(text):
                found.setdefault(name, []).append(what)

    assert found == {}


def test_no_word_name_or_key_is_a_version_label():
    found = {}
    for name in tracked_text_files():
        if name == "tests/test_plain_names.py":
            continue
        pattern = VERSION_AT_THE_HEAD_OF_A_NAME if name.startswith("code/") else VERSION_WORD
        hits = sorted(set(pattern.findall((ROOT / name).read_text(encoding="utf-8", errors="replace"))))
        if hits:
            found[name] = hits[:3]

    assert found == {}


def keys_of(value):
    """Every key of a JSON value, at any depth."""
    if isinstance(value, dict):
        for key, inner in value.items():
            yield str(key)
            yield from keys_of(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from keys_of(inner)


def test_no_key_of_a_readout_or_data_file_glues_a_code_into_a_name():
    # code/ and the example run keep the names they ran with; the readouts and data files use plain names
    found = {}
    for name in tracked_text_files():
        if name.startswith(("code/", "examples/")) or not name.endswith((".json", ".csv")):
            continue
        text = (ROOT / name).read_text(encoding="utf-8")
        keys = set(keys_of(json.loads(text))) if name.endswith(".json") else set(next(csv.reader([text.split("\n")[0]])))
        hits = sorted(key for key in keys if GLUED_CODE.search(key) and not NOT_A_CODE.search(key))
        if hits:
            found[name] = hits[:3]

    assert found == {}


def test_file_names_hold_no_version_label():
    pattern = re.compile(r"v\d+[a-z]?\d*\b|_v\d")
    named = [name for name in tracked_text_files() if pattern.search(pathlib.PurePosixPath(name).stem)]

    assert named == []


def test_verifier_readouts_hold_no_seed_hash_or_date():
    # the verifier's readout files are copied from result files that carry seeds, hashes and dates
    pattern = re.compile(r"seed|sha256|\b(?=[0-9a-f]*[a-f])[0-9a-f]{12,}\b|\b20\d\d-\d\d-\d\d")
    found = {}
    for path in sorted((ROOT / "sources").glob("verifier_*.json")):
        hits = sorted(set(pattern.findall(path.read_text(encoding="utf-8"))))
        if hits:
            found[path.name] = hits

    assert found == {}


def test_no_placeholder_is_left():
    found = [
        name
        for name in tracked_text_files()
        if name != "tests/test_plain_names.py"
        and PLACEHOLDER.search((ROOT / name).read_text(encoding="utf-8", errors="replace"))
    ]

    assert found == []
