"""records_line.py -- the per-finding records line that the kit of the final system (kit/evkit_records/) writes at
evkit.finalize(), computed for a finished run.

For every finding section of output/Result.md the line cites, by path, records that already exist in the run:
  - for a finding whose last error-free validation counted as separated (the ledger's validation_executed event and
    the finding's validation_result.json both say separated): output/evidence/evkit.py, the script named in the
    split manifest's split_code (the split that validation used), the script(s) named in the validation's
    validation_command_id, and output/evidence/F<k>/validation_result.json unless the section already cites it by
    path;
  - for every finding: output/evidence/F<k>/replication_full_pipeline.json when it exists.
Only files that exist under output/ are cited, a file the section already cites is left out, and a section that cannot
be mapped to an evkit id gets nothing. The line has one fixed wording, no numbers and no claims. It is a pure function
of the report text, the ledger events and the files under output/ (no model, no scores), so that converting a
finished run and the kit's own call at ev.finalize() give the same line for the same records.

Sections and ids follow the kit's report_check.py exactly (finding_sections: score_cohort.mjs splitFindings;
map_section: the id a section cites most by path, ties to its heading's id, then to F<n>); the section text is read
without earlier records lines, so applying the lines twice gives the same report.

The line cites the validation's own result because the evaluator shows its judge at most 18 files per finding, the
files a section cites first (score_cohort.mjs evidenceBundle): a line that cited the validation's code and not its
result would leave validation_result.json out of what the judge is shown whenever the section's own text does not
cite it. records_line_first_form.py, next to this file, is the earlier form of the line, without that item.

The code between "# --- records core begin" and "# --- records core end" is the same, byte for byte, in the kit's
evkit.py and report_check.py; a test of the kit compares the copies.

    python3 records_line.py OUTPUT_DIR            # print the lines as JSON (number, id, status, items, line)
    python3 records_line.py OUTPUT_DIR --apply    # print the new Result.md to stdout (never writes)
"""
from __future__ import annotations

import json
import os
import sys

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


def load_output(output_dir):
    """Report text, ledger events (workspace ledger), file set and a JSON reader for one output/ directory."""
    output_dir = os.path.abspath(output_dir)
    with open(os.path.join(output_dir, "Result.md"), encoding="utf-8") as f:
        report = f.read()
    events = []
    ledger = os.path.join(output_dir, "evidence", "event_ledger.jsonl")
    if os.path.exists(ledger):
        with open(ledger, encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if isinstance(e, dict):
                    events.append(e)
    files = set()
    for d, _dirs, names in os.walk(output_dir):
        for n in names:
            full = os.path.join(d, n)
            if os.path.isfile(full) and not os.path.islink(full):
                files.add(os.path.relpath(full, output_dir).replace(os.sep, "/"))

    def read_json(rel):
        try:
            with open(os.path.join(output_dir, rel), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    return report, events, files, read_json


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    report, events, files, read_json = load_output(argv[0])
    if "--apply" in argv:
        new, _entries = apply_records(report, events, files, read_json)
        sys.stdout.write(new)
        return 0
    print(json.dumps(records_lines(report, events, files, read_json), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
