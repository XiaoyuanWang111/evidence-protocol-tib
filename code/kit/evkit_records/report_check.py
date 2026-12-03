#!/usr/bin/env python3
"""report_check.py -- the report check of the evidence protocol: after every agent turn (main,
discovery, self-review, referee revision) the adapter compares output/Result.md with the run's evkit records,
mechanically, next to validate_output.py.

Result.md is split into finding sections the way TruthInsightBench reads it: the finding headings of
agents/validate_output.py (FINDING_PATTERNS, copied below), and the sections of evaluation/evaluator/score_cohort.mjs
(splitFindings: for each finding number the marker with the strongest heading level, the section running to the next
finding's marker or to the next heading of the same or a higher level). Each section is mapped to the evkit id it
cites most by path (evidence/F<k>/..., next_test_decision_rule_F<k>); a tie goes to the id its heading names, then to
F<n> for Finding n, else the section stays unmapped. Without path references, the one id its heading names, else the
id it names most as a bare F<k>, with the same tie rule. Only ids in the ledger count. A section that cannot be mapped
is recorded and never fails the check. A section headed "Withdrawn tested findings" is not a finding section and is
cut out of the section it falls in.

Tiers come from the run's root ledger (the ledger service; without one the mirror, then the workspace ledger):
tested = locked and validated with a support or a reject; locked = locked without such a validation; exploratory =
recorded with ev.exploratory and never locked.

Checks between the start and the end of a turn:
  (a) a tested finding that was the main id of a section at the start is the main id of a section at the end; in the
      referee-revision turn a tested finding may instead sit in the "Withdrawn tested findings" section when that
      section links its evidence/F<k>/validation_result and the referee's report calls a finding circular;
  (b) in the discovery turn, every finding that was the main id of a section at the start still is one;
  (c) the label "exploratory (not separated)" (in a section's heading or its first two lines) sits only on ids
      recorded as exploratory; an exploratory id without it is a warning, not a violation.
A tested or discovery-turn finding that is missing but is a candidate of an ambiguous section at the end is a warning.
Not checked: the order of the findings (protocol step 9 asks for the tested ones first; TIB's scores do not depend on
it). fix_prompt() writes the one continuation turn that lists exactly what to fix.

With output_dir passed to snapshot() and records=True passed to check(), as the adapter of the final system does:
  (records) once evkit.finalize() has run (a final_asserted or records_lines_written event in the ledger), every
      finding section carries exactly the records line that the records core computes from the report, the ledger
      and the files under output/ (the same code as in evkit.py and in code/tools/records_line.py), and no other
      records line; a missing, edited or stale line is a violation whose fix is to run evkit.finalize() again. The
      records line of a finding whose last error-free validation counted as separated also cites
      output/evidence/F<k>/validation_result.json unless the section already cites it by path.

    python3 report_check.py --workspace WS [--socket NAME] [--mirror FILE]   # the report's map now, as JSON
"""

from __future__ import annotations

import argparse
import json
import re
import socket
from collections import Counter
from pathlib import Path
from typing import Any

# agents/validate_output.py FINDING_PATTERNS, copied (test_report_check.py compares them with the vendor file)
FINDING_PATTERNS = (
    re.compile(r"^(?:discovery|finding)\s*(?:d\s*)?([1-9][0-9]*)\b", re.IGNORECASE),
    re.compile(r"^d([1-9][0-9]*)\s*(?:[\s:—–-]|$)", re.IGNORECASE),
)
MARKER_HEADING = re.compile(r"^(#{2,6})\s+")  # validate_output.py _finding_markers
PEER_HEADING = re.compile(r"^(#{1,6})\s+")  # score_cohort.mjs splitFindings (applied to the raw line)
PATH_ID = re.compile(r"evidence/(F\d{1,3})\b|next_test_decision_rule_(F\d{1,3})\b")
TOKEN_ID = re.compile(r"(?<![\w/])(F\d{1,3})(?!\w)")
LABEL = re.compile(r"exploratory[^a-z0-9]{0,4}not[\s-]+separated", re.IGNORECASE)
WITHDRAWN = re.compile(r"withdrawn\s+tested\s+findings?", re.IGNORECASE)
CLIP = 160


# --- records core begin (keep this block identical in every file that carries it; tests compare the copies)
import re as _re_rc
from collections import Counter as _Counter_rc

RECORDS_PREFIX = "Records (evkit):"
_RC_FINDING_PATTERNS = (
    _re_rc.compile(r"^(?:discovery|finding)\s*(?:d\s*)?([1-9][0-9]*)\b", _re_rc.IGNORECASE),
    _re_rc.compile(r"^d([1-9][0-9]*)\s*(?:[\s:—–-]|$)", _re_rc.IGNORECASE),
)
_RC_MARKER_HEADING = _re_rc.compile(r"^(#{2,6})\s+")
_RC_PEER_HEADING = _re_rc.compile(r"^(#{1,6})\s+")
_RC_PATH_ID = _re_rc.compile(r"evidence/(F\d{1,3})\b|next_test_decision_rule_(F\d{1,3})\b")
_RC_TOKEN_ID = _re_rc.compile(r"(?<![\w/])(F\d{1,3})(?!\w)")
_RC_WITHDRAWN = _re_rc.compile(r"withdrawn\s+tested\s+findings?", _re_rc.IGNORECASE)


def _rc_markers(lines):
    out = []
    for number, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        heading = _RC_MARKER_HEADING.match(stripped)
        if not (heading or stripped.startswith("**")):
            continue
        label = _re_rc.sub(r"^#{2,6}\s+", "", stripped).lstrip("*").strip()
        for pattern in _RC_FINDING_PATTERNS:
            match = pattern.match(label)
            if match:
                out.append({"number": int(match.group(1)), "line": number,
                            "level": len(heading.group(1)) if heading else None})
                break
    return out


def _rc_is_withdrawn_heading(line):
    stripped = line.strip()
    heading = _RC_PEER_HEADING.match(stripped)
    return bool((heading or stripped.startswith("**")) and _RC_WITHDRAWN.search(stripped))


def _rc_sections(lines):
    """Finding sections exactly as report_check.finding_sections (score_cohort splitFindings), plus "limit": the
    first line index at which the line may no longer go, the section end or the next finding marker of any number
    inside it (validate_submission.py ends the piece it traces there)."""
    markers = _rc_markers(lines)
    chosen = []
    for n in sorted({m["number"] for m in markers}):
        candidates = sorted((m for m in markers if m["number"] == n), key=lambda m: m["line"])
        levelled = [m for m in candidates if m["level"] is not None]
        if levelled:
            strongest = min(m["level"] for m in levelled)
            chosen.append(next(m for m in levelled if m["level"] == strongest))
        else:
            chosen.append(candidates[0])
    out = []
    for i, marker in enumerate(chosen):
        start = max(0, marker["line"] - 1)
        end = max(start + 1, chosen[i + 1]["line"] - 1) if i + 1 < len(chosen) else len(lines)
        if marker["level"] is not None:
            for j in range(start + 1, len(lines)):
                heading = _RC_PEER_HEADING.match(lines[j])
                if heading and len(heading.group(1)) <= marker["level"]:
                    end = min(end, j)
                    break
        body = lines[start:end]
        for k in range(1, len(body)):
            if _rc_is_withdrawn_heading(body[k]):
                body = body[:k]
                break
        limit = start + len(body)
        for m in markers:  # validate_submission.py ends a traced piece at the next marker of any number
            if start < m["line"] - 1 < limit:
                limit = m["line"] - 1
        out.append({"number": marker["number"], "heading": lines[start].strip() if lines else "",
                    "lines": body, "span": [start, start + len(body)], "limit": limit})
    return out


def _rc_pick(counts, heading_id, own):
    best = max(counts.values())
    top = sorted((k for k, v in counts.items() if v == best), key=lambda k: int(k[1:]))
    if len(top) == 1:
        return top[0]
    for preferred in (heading_id, own):
        if preferred in top:
            return preferred
    return None


def _rc_map(section, known):
    """report_check.map_section: the section's evkit id, or None."""
    text = "\n".join(section["lines"])
    named = [t for t in dict.fromkeys(_RC_TOKEN_ID.findall(section["heading"])) if t in known]
    heading_id = named[0] if len(named) == 1 else None
    own = "F%d" % section["number"]
    paths = _Counter_rc(m.group(1) or m.group(2) for m in _RC_PATH_ID.finditer(text))
    paths = _Counter_rc({k: v for k, v in paths.items() if k in known})
    if paths:
        return _rc_pick(paths, heading_id, own)
    if heading_id:
        return heading_id
    tokens = _Counter_rc(t for t in _RC_TOKEN_ID.findall(text) if t in known)
    return _rc_pick(tokens, heading_id, own) if tokens else None


def _rc_strip(lines):
    """The report lines without records lines (and the blank line written before each)."""
    out = []
    for line in lines:
        if line.strip().startswith(RECORDS_PREFIX):
            if out and not out[-1].strip():
                out.pop()
            continue
        out.append(line)
    return out


def _rc_cited(text, rel, basenames):
    base = rel.rsplit("/", 1)[-1]
    return rel in text or ("output/" + rel) in text or (basenames.get(base.casefold(), 0) == 1 and base in text)


def _rc_script(value, files):
    """A script path relative to output/ that exists, from a split_code or a validation_command_id tail."""
    if not isinstance(value, str):
        return None
    rel = value.strip().replace("\\", "/")
    if not rel or rel.startswith("/") or ".." in rel.split("/") or rel not in files:
        return None
    return rel


def records_status(fid, events, files, read_json):
    """What the records say about one evkit id: ("separated", items) for a finding whose last error-free validation
    counted as separated in the ledger and in its validation_result.json, otherwise (status, []) with status one of
    "not_validated", "not_separated"; items are the code files to cite (existing paths relative to output/)."""
    execs = [e for e in events if e.get("event") == "validation_executed" and e.get("finding") == fid
             and e.get("error") is None]
    if not execs:
        return "not_validated", []
    last = execs[-1]
    result = read_json("evidence/%s/validation_result.json" % fid)
    if not isinstance(result, dict):
        result = last.get("result_content") if isinstance(last.get("result_content"), dict) else None
    if not (last.get("separated") is True and isinstance(result, dict) and result.get("separated") is True
            and result.get("error") is None and result.get("finding_id", fid) == fid):
        return "not_separated", []
    receipt = result.get("receipt") if isinstance(result.get("receipt"), dict) else {}
    split = result.get("split") if isinstance(result.get("split"), dict) else {}
    name = receipt.get("split_name") or split.get("split_name")
    items = []
    if "evidence/evkit.py" in files:
        items.append("evidence/evkit.py")
    manifest = read_json("evidence/split_manifest_%s.json" % name) if isinstance(name, str) and name else None
    if not isinstance(manifest, dict):
        created = [e.get("manifest_content") for e in events if e.get("event") == "split_created"
                   and e.get("split") == name and isinstance(e.get("manifest_content"), dict)]
        manifest = created[-1] if created else None
    if isinstance(manifest, dict) and not manifest.get("no_split"):
        s = _rc_script(manifest.get("split_code"), files)
        if s and s not in items:
            items.append(s)
    for command in (receipt.get("validation_command_id"),):
        if isinstance(command, str) and command.count(":") >= 2:
            s = _rc_script(command.split(":", 2)[2], files)
            if s and s not in items:
                items.append(s)
    return "separated", items


def records_lines(report_text, events, files, read_json):
    """One entry per finding section: number, id, status, items, line (None when nothing is cited), and the index
    (in the report lines without records lines) after which the line goes."""
    files = set(files)
    basenames = _Counter_rc(f.rsplit("/", 1)[-1].casefold() for f in files)
    lines = _rc_strip(report_text.splitlines())
    known = {e.get("finding") for e in events if isinstance(e.get("finding"), str)}
    out = []
    for section in _rc_sections(lines):
        fid = _rc_map(section, known)
        text = "\n".join(section["lines"])
        entry = {"number": section["number"], "id": fid, "status": None, "items": [], "line": None, "after": None}
        if fid is not None:
            status, code = records_status(fid, events, files, read_json)
            code = [p for p in code if not _rc_cited(text, p, basenames)]
            rep = "evidence/%s/replication_full_pipeline.json" % fid
            rep = [rep] if rep in files and not _rc_cited(text, rep, basenames) else []
            res = "evidence/%s/validation_result.json" % fid  # the separated validation's own result record
            res = [res] if (status == "separated" and res in files and res not in text) else []
            parts = []
            if code:
                parts.append("code " + ", ".join("`output/%s`" % p for p in code))
            if res:
                parts.append("validation result `output/%s`" % res[0])
            if rep:
                parts.append("replication `output/%s`" % rep[0])
            entry.update(status=status, items=code + res + rep)
            if parts:
                entry["line"] = RECORDS_PREFIX + " " + "; ".join(parts) + "."
                start, end = section["span"][0], section["limit"]
                last = max((i for i in range(start, end) if lines[i].strip()), default=start)
                entry["after"] = last
        out.append(entry)
    return out


def apply_records(report_text, events, files, read_json):
    """The report with every records line (re)written: earlier records lines removed, each new line placed after the
    last non-blank line of its section with one blank line before it. Applying it twice gives the same text."""
    entries = records_lines(report_text, events, files, read_json)
    lines = _rc_strip(report_text.splitlines())
    for entry in sorted((e for e in entries if e["line"]), key=lambda e: e["after"], reverse=True):
        lines[entry["after"] + 1:entry["after"] + 1] = ["", entry["line"]]
    tail = "\n" if report_text.endswith("\n") else ""
    return "\n".join(lines) + tail, entries
# --- records core end


def read_ledger(
    socket_name: str | None = None, mirror: Path | None = None, workspace_ledger: Path | None = None
) -> tuple[list[dict], str]:
    """The run's evkit events and where they came from: the root ledger service ("service"), else the mirror, else the
    workspace ledger ("none" when there is nothing)."""
    if socket_name:
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(30)
                s.connect("\0" + socket_name)
                s.sendall(b'{"op": "read"}\n')
                data = b""
                while not data.endswith(b"\n"):
                    chunk = s.recv(1 << 20)
                    if not chunk:
                        break
                    data += chunk
            reply = json.loads(data)
            if reply.get("ok"):
                return list(reply.get("events") or []), "service"
        except (OSError, ValueError):
            pass
    for path, source in ((mirror, "mirror"), (workspace_ledger, "workspace")):
        events = []
        try:
            for line in Path(path).read_text(errors="replace").splitlines() if path else []:
                try:
                    events.append(json.loads(line))
                except ValueError:
                    continue
        except OSError:
            continue
        if events:
            return events, source
    return [], "none"


def tiers(events: list[dict]) -> tuple[dict[str, str], dict[str, str]]:
    """Each evkit id's tier (tested, locked, exploratory) and the decision of its last validation."""
    locked, explored, decision = set(), set(), {}
    for e in events:
        finding, kind = e.get("finding"), e.get("event")
        if not finding:
            continue
        if kind == "decision_rule_frozen":
            locked.add(finding)
        elif kind == "exploratory_recorded":
            explored.add(finding)
        elif kind == "validation_executed" and e.get("error") is None and e.get("decision"):
            decision[finding] = e["decision"]
    out = {}
    for finding in locked | explored:
        if finding in locked:
            out[finding] = "tested" if decision.get(finding) in ("support", "reject") else "locked"
        else:
            out[finding] = "exploratory"
    return out, {k: v for k, v in decision.items() if k in locked}


def _markers(lines: list[str]) -> list[dict]:
    out = []
    for number, raw in enumerate(lines, start=1):
        stripped = raw.strip()
        heading = MARKER_HEADING.match(stripped)
        if not (heading or stripped.startswith("**")):
            continue
        label = re.sub(r"^#{2,6}\s+", "", stripped).lstrip("*").strip()
        for pattern in FINDING_PATTERNS:
            match = pattern.match(label)
            if match:
                out.append(
                    {"number": int(match.group(1)), "line": number, "level": len(heading.group(1)) if heading else None}
                )
                break
    return out


def _is_withdrawn_heading(line: str) -> tuple[bool, int | None]:
    stripped = line.strip()
    heading = PEER_HEADING.match(stripped)
    if (heading or stripped.startswith("**")) and WITHDRAWN.search(stripped):
        return True, len(heading.group(1)) if heading else None
    return False, None


def finding_sections(text: str) -> list[dict]:
    """The report's finding sections as score_cohort.mjs splitFindings cuts them (number, heading, lines), each cut at
    a "Withdrawn tested findings" heading inside it."""
    lines = text.splitlines()
    markers = _markers(lines)
    chosen = []
    for n in sorted({m["number"] for m in markers}):
        candidates = sorted((m for m in markers if m["number"] == n), key=lambda m: m["line"])
        levelled = [m for m in candidates if m["level"] is not None]
        if levelled:
            strongest = min(m["level"] for m in levelled)
            chosen.append(next(m for m in levelled if m["level"] == strongest))
        else:
            chosen.append(candidates[0])
    out = []
    for i, marker in enumerate(chosen):
        start = max(0, marker["line"] - 1)
        end = max(start + 1, chosen[i + 1]["line"] - 1) if i + 1 < len(chosen) else len(lines)
        if marker["level"] is not None:
            for j in range(start + 1, len(lines)):
                heading = PEER_HEADING.match(lines[j])
                if heading and len(heading.group(1)) <= marker["level"]:
                    end = min(end, j)
                    break
        body = lines[start:end]
        for k in range(1, len(body)):
            if _is_withdrawn_heading(body[k])[0]:
                body = body[:k]
                break
        out.append({"number": marker["number"], "heading": lines[start].strip() if lines else "", "lines": body})
    return out


def withdrawn_blocks(text: str) -> list[str]:
    """The text of every "Withdrawn tested findings" section: from its heading to the next heading of the same or a
    higher level (any heading after a bold label), or to the next finding marker."""
    lines = text.splitlines()
    marker_lines = {m["line"] - 1 for m in _markers(lines)}
    blocks = []
    for i, line in enumerate(lines):
        found, level = _is_withdrawn_heading(line)
        if not found:
            continue
        end = len(lines)
        for j in range(i + 1, len(lines)):
            heading = PEER_HEADING.match(lines[j].strip())
            if j in marker_lines or (heading and (level is None or len(heading.group(1)) <= level)):
                end = j
                break
        blocks.append("\n".join(lines[i:end]))
    return blocks


def _pick(counts: Counter, how: str, heading_id: str | None, own: str) -> tuple[str | None, str, list[str]]:
    best = max(counts.values())
    top = sorted((k for k, v in counts.items() if v == best), key=lambda k: int(k[1:]))
    if len(top) == 1:
        return top[0], how, top
    for preferred in (heading_id, own):
        if preferred in top:
            return preferred, how, top
    return None, "ambiguous", top


def map_section(section: dict, known: set[str]) -> dict:
    """The section's main evkit id (None when it cannot be told), how it was found and the tied candidates."""
    text = "\n".join(section["lines"])
    named = [t for t in dict.fromkeys(TOKEN_ID.findall(section["heading"])) if t in known]
    heading_id = named[0] if len(named) == 1 else None
    own = f"F{section['number']}"
    paths = Counter(m.group(1) or m.group(2) for m in PATH_ID.finditer(text))
    paths = Counter({k: v for k, v in paths.items() if k in known})
    if paths:
        finding, how, candidates = _pick(paths, "path", heading_id, own)
    elif heading_id:
        finding, how, candidates = heading_id, "heading", [heading_id]
    else:
        tokens = Counter(t for t in TOKEN_ID.findall(text) if t in known)
        finding, how, candidates = _pick(tokens, "token", heading_id, own) if tokens else (None, "none", [])
    top = [section["heading"]] + [line for line in section["lines"][1:] if line.strip()][:2]
    return {
        "number": section["number"],
        "heading": section["heading"][:CLIP],
        "id": finding,
        "how": how,
        "candidates": candidates,
        "exploratory_label": bool(LABEL.search("\n".join(top))),
    }


def _records_state(report_text: str, events: list[dict], output_dir: Path) -> dict:
    """The records line each finding section should carry (records core), the records lines it carries, and
    whether finalize() has run (only then is the rule checked)."""
    root = Path(output_dir)
    files = set()
    if root.is_dir():
        for p in root.rglob("*"):
            if p.is_file() and not p.is_symlink():
                files.add(p.relative_to(root).as_posix())

    def read_json(rel: str) -> Any:
        try:
            return json.loads((root / rel).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    expected = {str(e["number"]): e["line"] for e in records_lines(report_text, events, files, read_json)}
    present = {
        str(s["number"]): [line.strip() for line in s["lines"] if line.strip().startswith(RECORDS_PREFIX)]
        for s in finding_sections(report_text)
    }
    finalized = any(e.get("event") in ("final_asserted", "records_lines_written") for e in events)
    return {"expected": expected, "present": present, "finalized": finalized}


def snapshot(report_text: str, events: list[dict], output_dir: Path | None = None) -> dict:
    """The report's findings mapped to evkit ids, with the tiers of the given ledger events; with output_dir
    also the records line each finding section should carry and the records lines it carries ("records")."""
    tier, decision = tiers(events)
    known = set(tier)
    sections = [map_section(s, known) for s in finding_sections(report_text)]
    ids, with_result = set(), set()
    for block in withdrawn_blocks(report_text):
        for m in PATH_ID.finditer(block):
            finding = m.group(1) or m.group(2)
            if finding in known:
                ids.add(finding)
        for finding in known:
            if f"evidence/{finding}/validation_result" in block:
                with_result.add(finding)
    extra = {"records": _records_state(report_text, events, output_dir)} if output_dir is not None else {}
    return {
        **extra,
        "sections": sections,
        "tiers": tier,
        "decisions": decision,
        "withdrawn": {"ids": sorted(ids), "with_result": sorted(with_result & ids)},
    }


def check(
    start: dict, end: dict, *, discovery: bool = False, referee_text: str | None = None, records: bool = False
) -> dict:
    """Compare the report at the end of a turn with its start (both from snapshot()). referee_text: the referee's
    report in the referee-revision turn (None in every other turn). records=True (with the end snapshot
    taken with output_dir) adds the records rule. Violations get the continuation turn."""
    violations: list[dict] = []
    warnings: list[dict] = []
    end_ids = {s["id"] for s in end["sections"] if s["id"]}
    unresolved = {c for s in end["sections"] if not s["id"] for c in s["candidates"]}
    withdrawn = end.get("withdrawn") or {"ids": [], "with_result": []}
    circular = referee_text is not None and "circular" in referee_text.casefold()
    withdrawn_circular = []
    for s in start["sections"]:
        finding = s["id"]
        if not finding:
            if discovery:
                warnings.append({"rule": "b", "kind": "unmapped_at_start", "number": s["number"]})
            continue
        if finding in end_ids:
            continue
        tier = start["tiers"].get(finding)
        rule = "a" if tier == "tested" else "b" if discovery else None
        if rule is None:
            continue
        item = {"rule": rule, "id": finding, "tier": tier, "number": s["number"]}
        if tier == "tested":
            item["decision"] = (end.get("decisions") or {}).get(finding) or start["decisions"].get(finding)
        if finding in unresolved:
            warnings.append({**item, "kind": "unresolved"})
            continue
        if rule == "a" and finding in withdrawn["ids"]:
            if referee_text is None:
                item["kind"] = "withdrawn_outside_referee_turn"
            elif finding not in withdrawn["with_result"]:
                item["kind"] = "withdrawn_without_result"
            elif not circular:
                item["kind"] = "withdrawn_not_circular"
            else:
                withdrawn_circular.append(finding)
                continue
        else:
            item["kind"] = "missing"
        violations.append(item)
    for s in end["sections"]:
        finding = s["id"]
        tier = end["tiers"].get(finding) if finding else None
        if tier in ("tested", "locked") and s["exploratory_label"]:
            violations.append(
                {"rule": "c", "kind": f"label_on_{tier}", "id": finding, "tier": tier, "number": s["number"]}
            )
        elif tier == "exploratory" and not s["exploratory_label"]:
            warnings.append({"rule": "c", "kind": "exploratory_without_label", "id": finding, "number": s["number"]})
    # once finalize() has run, every finding section carries exactly the records line the records core computes
    # (a missing, edited or stale line, or a records line where none belongs, is a violation)
    if records and (end.get("records") or {}).get("finalized"):
        state = end["records"]
        for n in sorted(set(state["expected"]) | set(state["present"]), key=int):
            exp, pres = state["expected"].get(n), state["present"].get(n) or []
            if (exp and pres != [exp]) or (not exp and pres):
                violations.append(
                    {"rule": "records", "kind": "missing" if exp and not pres else "stale", "number": int(n),
                     "expected": exp, "present": pres}
                )
    numbers_at_start = {s["id"]: s["number"] for s in start["sections"] if s["id"]}
    renumbered = {
        s["id"]: [numbers_at_start[s["id"]], s["number"]]
        for s in end["sections"]
        if s["id"] in numbers_at_start and numbers_at_start[s["id"]] != s["number"]
    }
    return {
        "passed": not violations,
        "violations": violations,
        "warnings": warnings,
        "withdrawn_circular": withdrawn_circular,
        "unmapped_sections": [s["number"] for s in end["sections"] if not s["id"]],
        "renumbered": renumbered,
    }


def fix_prompt(result: dict, *, referee_turn: bool = False) -> str:
    """The continuation turn for a check with violations: exactly what to fix, one point per violation."""
    items = []
    for v in result["violations"]:
        finding, n = v.get("id"), v.get("number")
        if v["rule"] == "a":
            what = f"{finding} is a tested finding (locked and validated, held-out decision: {v.get('decision')})"
            if v["kind"] == "withdrawn_without_result":
                items.append(
                    f'{what}. It is in the "Withdrawn tested findings" section without its held-out result: link '
                    f"output/evidence/{finding}/validation_result.json there and state its held-out value and decision."
                )
                continue
            if v["kind"] == "withdrawn_not_circular":
                items.append(
                    f'{what}. It was moved to "Withdrawn tested findings", but the referee\'s report calls no finding '
                    f"circular, and only a circular tested finding leaves the findings: give {finding} its own finding "
                    "section again under its number, narrowed where the evidence requires."
                )
                continue
            text = (
                f"{what} and was Finding {n} at the start of this turn; no finding section is about {finding} now (no "
                f"section cites its records most). Keep a tested finding under its number: give {finding} its own "
                f"finding section again, with its held-out result and links to output/evidence/{finding}/"
                "validation_result.json and its other evidence files; narrow its text where the evidence requires, and "
                f'add any new numbers for the narrowed version to that section with ev.final_numbers("{finding}", ...) '
                "on all units, labelled as such. Never replace a tested finding by an exploratory one. If the report "
                "would then have more than five findings, drop or merge an exploratory finding instead."
            )
            if referee_turn:
                text += (
                    f" Only if the referee judged {finding} circular, move it instead to a section headed \"Withdrawn "
                    "tested findings\" (a plain heading, not a finding heading) with its held-out result and a link to "
                    f"output/evidence/{finding}/validation_result.json."
                )
            items.append(text)
        elif v["rule"] == "b":
            items.append(
                f"{finding} ({v.get('tier')}) was Finding {n} at the start of this turn and no finding section is "
                "about it now: restore it under its number. In this turn add new findings only into free places (five "
                "findings in total) and do not remove or renumber any existing finding; if the report would have more "
                "than five findings, leave out a finding you added in this turn."
            )
        elif v["rule"] == "c":
            record = (
                "a tested finding (locked and validated)"
                if v.get("tier") == "tested"
                else "a locked finding without a held-out decision"
            )
            items.append(
                f'Finding {n} is labelled "exploratory (not separated)", but its id {finding} is {record}: label it by '
                f'its record, and keep "exploratory (not separated)" for findings recorded with ev.exploratory.'
            )
        elif v["rule"] == "records":
            state = "missing" if v["kind"] == "missing" else "out of date or edited"
            items.append(
                f"The records line of Finding {n} is {state}: evkit writes it from the run's records when "
                'evkit.finalize() runs. Run `python3 -c "import evkit; evkit.finalize()"` after your last change to '
                f'output/Result.md, and do not write or edit lines that start with "{RECORDS_PREFIX}" by hand.'
            )
    points = "\n".join(f"- {item}" for item in items)
    return (
        "Continue the same task. A check of output/Result.md against evkit's records after this turn found what has to "
        "change before you finish. Fix exactly these points and change nothing else:\n"
        f"{points}\n"
        "Then run `python3 validate_output.py output` and fix any delivery errors."
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--socket", default=None)
    ap.add_argument("--mirror", type=Path, default=None)
    args = ap.parse_args()
    events, source = read_ledger(
        args.socket, args.mirror, args.workspace / "output" / "evidence" / "event_ledger.jsonl"
    )
    report = args.workspace / "output" / "Result.md"
    text = report.read_text(encoding="utf-8", errors="replace") if report.is_file() else ""
    print(json.dumps({**snapshot(text, events), "ledger_source": source}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
