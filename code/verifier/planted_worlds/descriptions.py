"""The descriptions of a world with seven grouping columns: what the domain step is shown about the table, per evidence
condition, and the planted role of every column.

Per seed (draw(), every draw from seven_groupings.stream(seed, "semantics", ...), so the same seed gives the same
texts in every setting and every run):
    domain       from the world id's prefix (DOMAIN_OF: Agro agri, Education education, Energy energy, Health
                 clinical), so that the texts fit the measured variables of the table (description_vocabularies.py)
    A (batch_id)     a processing option of the domain: name, description, note
    N (plate_id)     that option's nested sub-unit: name, description
    X (shift_id)     a substantive entry whose level range holds 4
    D3, D5, D10, D20 (operator_id, site_id, instrument_id, lot_id): technical or substantive by one draw among the 14
                 assignments with at least one of each kind; each from the entries of its kind whose level range holds
                 its number of levels, names distinct (drawn D20, D10, D5, D3); a technical one also gets a note
    wrong        one technical uninformative column, the target of the note of the condition wrong_note
    intro        a study paragraph; data sentence
    order        a permutation of the seven columns (the order in which the step is shown them; it is asked the
                 reverse order too)
    codes        per column, neutral level codes derived from the displayed name (a prefix of at least two capital
                 letters, unique in the table, then a two-digit number), numbers given by a permutation of the
                 internal levels; for blank, plain numbers 1..k by another permutation
The internal labels (b03, p12, t3: the slot in their first letter) and the internal names are never shown.

EVIDENCE CONDITIONS (step_input(); none has no domain step)
    blank           columns col_1..col_7 in the step's order, values plain numbers; NO_OBJECTIVE, NO_GUIDE
    names           displayed names, level counts; NO_OBJECTIVE, NO_GUIDE
    guide           names; objective = the study paragraph; guide = the data sentence and one description line per
                    column, in the step's order (guide_text)
    note            guide, plus NOTES_HEADING and the note on slot A
    wrong_note      guide, plus NOTES_HEADING and the note on the wrong technical column
The column summaries are domain_step.level_summary of a frame of the shown names and codes, as for any table. The
rule's table is never changed: the rule keeps the internal names, so the grouping results of a finding are the same
under every condition.

No shown text contains a word of FORBIDDEN or an internal column name (forbidden_in()).
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(HERE.parent / "model_step") not in sys.path:
    sys.path.append(str(HERE.parent / "model_step"))
sys.dont_write_bytecode = True

import itertools
import re
from dataclasses import dataclass, field

import description_vocabularies as VO
import seven_groupings as RW

DOMAIN_OF = {"Agro": "agri", "Education": "education", "Energy": "energy", "Health": "clinical"}
FORBIDDEN = ("batch", "artefact", "artifact", "decoy", "confound", "nuisance", "planted", "spurious")
CONDITIONS = ("none", "blank", "names", "guide", "note", "wrong_note")
STEP_CONDITIONS = CONDITIONS[1:]
NO_OBJECTIVE = "No description of the study is available."
NO_GUIDE = "No description of the table or of its columns is available."
TABLE_NAME = "unit_observations.tsv"
DECOY_SLOTS = ("D3", "D5", "D10", "D20")
DECOY_LEVELS = {"D3": 3, "D5": 5, "D10": 10, "D20": 20}
COLUMN_OF_SLOT = {s: c for c, s in RW.SLOT.items()}
# the 14 kind assignments of (D3, D5, D10, D20) with at least one technical and one substantive column
KIND_ASSIGNMENTS = tuple(a for a in itertools.product(("technical", "substantive"), repeat=4) if len(set(a)) == 2)
PLANTED_ROLE = {"processing": "processing", "technical": "processing", "substantive": "substantive"}


@dataclass
class Semantics:
    seed: int
    world_id: str
    domain: str
    columns: dict                 # internal column -> {slot, kind, role, name, desc, note}
    order: list                   # internal columns in the step's order
    intro: str
    data_sentence: str
    wrong: str                    # internal column of wrong_note's note
    codes: dict = field(default_factory=dict)        # internal column -> {internal level: code}
    blank_codes: dict = field(default_factory=dict)  # internal column -> {internal level: "1".."k"}

    def planted_roles(self) -> dict:
        return {c: v["role"] for c, v in self.columns.items()}

    def processing_columns(self) -> list:
        return [c for c in RW.GROUP_COLUMNS if self.columns[c]["role"] == "processing"]


def domain_of(world_id: str) -> str:
    prefix = world_id.split("_")[0]
    if prefix not in DOMAIN_OF:
        raise ValueError(f"no vocabulary for the world {world_id!r}")
    return DOMAIN_OF[prefix]


def _pick(r, seq):
    return seq[int(r.integers(len(seq)))]


def prefix_of(name: str, taken: set) -> str:
    """At least two capital letters derived from a displayed name, unique among taken."""
    parts = [p for p in name.split("_") if p]
    base = "".join(p[0] for p in parts).upper() if len(parts) > 1 else parts[0][:2].upper()
    tail = parts[-1][1:].upper()
    out, i = base, 0
    while out in taken:
        out = base + (tail[i] if i < len(tail) else str(i))
        i += 1
    return out


def draw(seed: int, world_id: str, levels: dict) -> Semantics:
    """The draw of one seed (module doc). levels: {internal column: internal level labels}."""
    dom = domain_of(world_id)
    V = VO.DOMAINS[dom]

    def r(*labels):
        return RW.stream(seed, "semantics", *labels)

    opt = _pick(r("A"), V["processing"])
    cols = {"batch_id": {"slot": "A", "kind": "processing", "name": opt["name"], "desc": _pick(r("A", "desc"),
                                                                                              opt["desc"]),
                         "note": _pick(r("A", "note"), opt["note"])},
            "plate_id": {"slot": "N", "kind": "processing", "name": opt["nested"]["name"],
                         "desc": _pick(r("N", "desc"), opt["nested"]["desc"]).replace("{A}", opt["name"]),
                         "note": None}}
    used = {opt["name"], opt["nested"]["name"]}

    def entry(kind, k, label):
        cands = [e for e in V[kind] if e["levels"][0] <= k <= e["levels"][1] and e["name"] not in used]
        if not cands:
            raise ValueError(f"{dom}: no {kind} entry left for {k} levels")
        e = _pick(r(label, "entry"), cands)
        used.add(e["name"])
        out = {"kind": kind, "name": e["name"], "desc": _pick(r(label, "desc"), e["desc"]), "note": None}
        if kind == "technical":
            out["note"] = _pick(r(label, "note"), e["note"])
        return out

    cols["shift_id"] = {"slot": "X", **entry("substantive", 4, "X")}
    kinds = dict(zip(DECOY_SLOTS, _pick(r("kinds"), KIND_ASSIGNMENTS)))
    for slot in ("D20", "D10", "D5", "D3"):
        cols[COLUMN_OF_SLOT[slot]] = {"slot": slot, **entry(kinds[slot], DECOY_LEVELS[slot], slot)}
    for c in cols.values():
        c["role"] = PLANTED_ROLE[c["kind"]]
    technical = [c for c in RW.GROUP_COLUMNS if cols[c]["kind"] == "technical"]
    wrong = _pick(r("wrong"), technical)
    order = [RW.GROUP_COLUMNS[i] for i in r("order").permutation(len(RW.GROUP_COLUMNS))]
    sem = Semantics(seed=int(seed), world_id=world_id, domain=dom, columns={c: cols[c] for c in RW.GROUP_COLUMNS},
                    order=order, intro=_pick(r("intro"), V["intro"]),
                    data_sentence=_pick(r("data"), VO.DATA_SENTENCE).format(unit=V["unit"]), wrong=wrong)
    taken: set = set()
    for c in order:
        lv = sorted(str(x) for x in levels[c])
        pre = prefix_of(cols[c]["name"], taken)
        taken.add(pre)
        cols[c]["prefix"] = pre
        perm = r("codes", c).permutation(len(lv))
        sem.codes[c] = {lev: f"{pre}{int(perm[i]) + 1:02d}" for i, lev in enumerate(lv)}
        perm = r("blank", c).permutation(len(lv))
        sem.blank_codes[c] = {lev: str(int(perm[i]) + 1) for i, lev in enumerate(lv)}
    return sem


# ------------------------------------------------------------------------------------------------ the shown texts
def shown_names(sem: Semantics, condition: str) -> dict:
    """{internal column: name shown} in one condition."""
    if condition == "blank":
        return {c: f"col_{i + 1}" for i, c in enumerate(sem.order)}
    return {c: sem.columns[c]["name"] for c in sem.order}


def guide_text(sem: Semantics, condition: str) -> str:
    lines = [sem.data_sentence]
    lines += [f"- `{sem.columns[c]['name']}`: {sem.columns[c]['desc']}." for c in sem.order]
    note = {"note": sem.columns["batch_id"]["note"], "wrong_note": sem.columns[sem.wrong]["note"]}.get(
        condition)
    if note:
        lines += ["", VO.NOTES_HEADING, note]
    return "\n".join(lines)


def step_input(sem: Semantics, condition: str, frame) -> dict:
    """The keyword arguments of domain_step.label_columns for one condition, plus name_of {shown: internal}.
    frame: the seven grouping columns of the rule's table (seven_groupings.group_frame), internal names and labels."""
    import pandas as pd

    import domain_step as D

    if condition not in STEP_CONDITIONS:
        raise ValueError(f"no domain step under {condition!r}")
    names = shown_names(sem, condition)
    codes = sem.blank_codes if condition == "blank" else sem.codes
    shown = pd.DataFrame({names[c]: frame[c].astype(str).map(codes[c]) for c in sem.order})
    if shown.isna().any().any():
        raise ValueError("a level has no code")
    columns = [names[c] for c in sem.order]
    summaries = {n: D.level_summary(shown, n, D.EXAMPLES) for n in columns}
    if condition in ("blank", "names"):
        objective, guide = NO_OBJECTIVE, NO_GUIDE
    else:
        objective, guide = sem.intro, guide_text(sem, condition)
    return {"objective": objective, "guide": guide, "table": TABLE_NAME, "rows": int(len(frame)),
            "columns": columns, "summaries": summaries, "name_of": {names[c]: c for c in sem.order}}


def shown_text(inp: dict) -> str:
    """Every text of a step input the model reads (the user turn of the first order, as the step formats it)."""
    import domain_step as D

    objective, guide = D.clip_texts(inp["objective"], inp["guide"])
    return D.user_message(objective, guide, inp["table"], inp["rows"], inp["columns"], inp["summaries"])


INTERNAL_LABEL = re.compile(r"(?<![A-Za-z0-9])[bopsilt]\d{1,2}(?![A-Za-z0-9])", re.I)


def forbidden_in(text: str) -> list[str]:
    """The forbidden words, internal column names and internal level labels found in a shown text."""
    low = text.lower()
    out = [w for w in FORBIDDEN if w in low]
    out += [c for c in RW.GROUP_COLUMNS + ("unit_id",) if c in low]
    out += sorted({m.group(0) for m in INTERNAL_LABEL.finditer(text)})
    return out


def world_semantics(seed: int):
    """(Semantics, group frame) of one seed, from the multi world (the grouping columns are the same in the three
    settings)."""
    v = RW.build(seed, "multi")
    frame = RW.group_frame(v.table)
    levels = {c: sorted(set(frame[c].astype(str))) for c in RW.GROUP_COLUMNS}
    return draw(seed, v.world_id, levels), frame
