"""evkit -- evidence records for one scientific-discovery run (the evidence system's protocol on TruthInsightBench).

The protocol: hold out whole units before any outcome is examined; form findings on the formation units only; lock
every finding's decision rule; then run each rule once on the held-out units. Around each finding: replicate the full
pipeline under several seeds, quantify uncertainty, perturb the sample and the method, and leave an executable rule
for the next test. Each step really runs here or in the caller's own analysis functions, and writes what was done,
when, on which units, with which code and with which result under output/evidence/, in the record formats that
TruthInsightBench's evaluator audits (field names, timestamps, hashes, exit codes). Nothing here chooses or judges
a finding: the statistic, the pipeline and the decision rule are the caller's.

The append-only event ledger is the authority on what happened: whether a validation counts as separated is decided
from it and from the recorded split, never assumed. Re-running a script is safe: an identical split or lock returns
what was recorded, validate returns the recorded outcome instead of looking again, and a lock, predict or exploratory
call repeated after the finding's held-out units were analysed returns what was recorded (a changed rule is not
applied and is reported).

The ledger evkit reads is, in order of authority: the harness's root-owned ledger service (EVKIT_LEDGER_SOCKET, one
per run; the agent cannot rewrite it), the mirror outside the workspace (EVKIT_MIRROR, one line per event with the
hash of the line before it), the workspace's evidence/event_ledger.jsonl. Splits and locked rules are taken from the
ledger, not from the files under evidence/: an edited or deleted manifest or claims file is written back from the
ledger (and the mismatch is recorded), so editing or removing records changes nothing and is itself on record.

A held-out set counts as opened once evkit analyses any held-out unit: a validation, or rows that include held-out
units passed to exploratory, evidence_suite, bootstrap_ci, leave_one_out or final_numbers. A rule locked after that
is recorded as not separated. (Analyses outside evkit leave no record; "separated" means locked before any held-out
analysis evkit saw.)

A lock can also freeze a prediction of what the held-out units will show: a central interval at a stated level, a
point value and the probability that the rule holds. validate scores it with proper scoring rules (interval score,
coverage, Brier and log score), against the sampling-only reference interval from predict() when there is one, and
finalize writes all locked beliefs with their outcomes to evidence/belief_ledger.json. The reference interval widens
the simulated quantile levels (Hesterberg's expanded percentile interval), so it stays inside the simulated values and
respects the range of a bounded statistic; bounds= clips locked intervals to that range.

A finding is decided on the split and reported on all units: after its validation, final_numbers computes its headline
numbers on every unit, next to the formation and held-out values. A finding formed without a held-out test is
recorded with exploratory (not separated). evidence_suite runs the stability evidence for a finding in one call.

The first validation of a split needs at least three locked findings with different metrics, so that the strongest
structures are tested rather than left exploratory (fewer only after few_testable(reason) recorded why the split
cannot test three different structures); no_split takes every candidate level of units with its number of units and
is refused while a level has 8 or more units not declared dependent; evidence_suite prints a one-line hint when
variants or boundary_by are missing, or when the seeded replications are identical while the pipeline ignores its
seed.

finalize() writes one records line at the end of every finding section of output/Result.md before it takes the
report's hash, so that final_asserted_version_id is the hash of the report that carries the lines. The line cites, by
path, records that exist: for a finding whose last error-free validation counted as separated,
output/evidence/evkit.py, the script that made the split, the script that ran the validation and that validation's
own result record, output/evidence/F<k>/validation_result.json, unless the section already cites it by path; for
every finding, its replication_full_pipeline.json. It is a pure function of the report, the ledger and the files under
output/ (the records core: the same code as in report_check.py and in the records-line tool code/tools/records_line.py,
which writes the same line for a finished run); records_line(finding) returns it. The receipt marker is
evkit.validate.records.

    import evkit as ev
    s = ev.split(units, holdout_fraction=0.3, seed=0)             # before looking at outcomes
    ... form findings F1, F2 on s.formation_ids ...
    ref = ev.predict("F1", statistic, formation_rows, units="site")  # held-out value expected from sampling alone
    ev.lock("F1", statement, metric="slope", comparator=">", threshold=0.0,   # lock every finding first
            prediction={"interval": ref["interval"], "level": 0.9, "point": ref["point"], "probability": 0.8})
    ev.validate("F1", compute_on_holdout, s.holdout_ids)            # then validate each once
    nums = ev.final_numbers("F1", statistic, all_rows, units="site")  # headline numbers on all units
    ev.evidence_suite("F1", statistic, all_rows, units="site", pipeline=pipeline, variants={"spearman": f2})
    ev.exploratory("F4", statement, statistic4, all_rows, units="site")  # formed without a held-out test
    ev.next_test_rule("F1", measure, new_evidence, comparator=">", threshold=0.0)
    ev.key_numbers("F1", {"slope": 0.4183, "n_units": 30})         # quote the returned strings in the report
    ev.finalize()                                                    # after the report's findings are final
"""

from __future__ import annotations

import contextlib
import csv
import datetime
import dis
import fcntl
import hashlib
import inspect
import json
import math
import numbers
import os
import platform
import random
import socket
import statistics
import sys
import time
import uuid
from collections.abc import Callable, Iterable, Sequence
from importlib import metadata
from pathlib import Path
from typing import Any

ROOT = Path(os.environ.get("EVKIT_OUTPUT", "output"))
EVIDENCE = ROOT / "evidence"
LEDGER = EVIDENCE / "event_ledger.jsonl"
CLAIMS = EVIDENCE / "claims_locked.json"
MIRROR = Path(os.environ["EVKIT_MIRROR"]) if os.environ.get("EVKIT_MIRROR") else None
SOCKET = os.environ.get("EVKIT_LEDGER_SOCKET") or None  # abstract socket name of the run's root ledger service
COMPARATORS = (">", ">=", "<", "<=", "abs<", "abs>", "==")
MARKER = "evkit.validate.records"
# the first validation of a split needs this many locked findings with different metrics unless few_testable()
# recorded why fewer can be tested; the value used is recorded with that validation
_TESTED_CORE_MINIMUM = 3
_SPLITTABLE_UNITS = 8  # no_split is refused while a level of the data has this many units


def _now() -> str:
    time.sleep(0.001)  # successive records get strictly increasing times
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def _parse_time(text: str) -> datetime.datetime:
    return datetime.datetime.fromisoformat(text.replace("Z", "+00:00"))


def _clean(value: Any) -> Any:
    """JSON-safe copy: non-finite numbers become null, numpy scalars become Python numbers."""
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_clean(v) for v in value]
    if getattr(value, "ndim", None) == 0 and getattr(getattr(value, "dtype", None), "kind", "") in ("i", "u", "f", "b"):
        value = value.item()  # a numpy number or bool (dates and times stay text below)
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def _dumps(value: Any, **kw: Any) -> str:
    return json.dumps(_clean(value), allow_nan=False, **kw)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha_obj(value: Any) -> str:
    return _sha(_dumps(value, sort_keys=True).encode())


def _rel(path: Path) -> str:
    """Path relative to the output root, as the report links it."""
    try:
        return path.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def _write_json(path: Path, value: Any) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = _dumps(value, indent=2).encode()
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes(data)
    tmp.replace(path)
    return _sha(data)


def _read_json(path: Path, default: Any) -> Any:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


def _write_csv(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [_clean(r) for r in rows]
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return _sha(path.read_bytes())


def _read_csv_rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


_DAEMON_STATE: dict[str, Any] = {"failed": False}


def _daemon(op: str, **payload: Any) -> dict | None:
    """One request to the run's root ledger service (an abstract Unix socket): {"op": "append", "event": ...} or
    {"op": "read"}. None when no service is configured or it cannot be reached (recorded once in the other ledgers)."""
    if not SOCKET:
        return None
    try:
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(30)
            s.connect("\0" + SOCKET)
            s.sendall((_dumps({"op": op, **payload}) + "\n").encode())
            data = b""
            while not data.endswith(b"\n"):
                chunk = s.recv(1 << 20)
                if not chunk:
                    break
                data += chunk
        reply = json.loads(data)
        return reply if reply.get("ok") else None
    except (OSError, ValueError) as e:
        if not _DAEMON_STATE["failed"]:
            _DAEMON_STATE["failed"] = True
            _local_event({"event": "ledger_service_unreachable", "at": _now(), "error": f"{type(e).__name__}: {e}"})
        return None


@contextlib.contextmanager
def _locked(name: str):
    """An exclusive lock shared by every evkit process of the run (next to the mirror, else under evidence/)."""
    base = MIRROR.parent if MIRROR is not None else EVIDENCE
    base.mkdir(parents=True, exist_ok=True)
    with open(base / f".evkit_{name}.lock", "a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def _local_event(record: dict) -> None:
    EVIDENCE.mkdir(parents=True, exist_ok=True)
    with open(LEDGER, "a") as f:
        f.write(_dumps(record) + "\n")
    if MIRROR is not None:
        _mirror_append(record)


def _event(kind: str, **fields: Any) -> None:
    record = {"event": kind, "at": _now(), "code": _caller(), **fields}
    _local_event(record)
    _daemon("append", event=record)


def _mirror_lines() -> list[str]:
    try:
        return [line for line in MIRROR.read_text().splitlines() if line.strip()] if MIRROR is not None else []
    except OSError:
        return []


def _mirror_append(record: dict) -> None:
    """Append one event to the mirror with its sequence number and the hash of the line before it, so that a removed
    or edited line breaks the chain (verify_mirror). Concurrent evkit processes are serialized by a file lock."""
    MIRROR.parent.mkdir(parents=True, exist_ok=True)
    with open(MIRROR, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            f.seek(0)
            lines = [line for line in f.read().splitlines() if line.strip()]
            entry = {"seq": len(lines), "prev_sha256": _sha(lines[-1].encode()) if lines else "", **record}
            f.seek(0, os.SEEK_END)
            f.write(_dumps(entry) + "\n")
            f.flush()
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def verify_mirror() -> dict:
    """Check the mirror's hash chain (every line names the hash of the line before it and the sequence is unbroken),
    and report the root ledger service's own count when there is one. The mirror can be rewritten by whoever runs
    the agent; the service's ledger cannot."""
    lines = _mirror_lines()
    breaks = []
    for i, line in enumerate(lines):
        try:
            entry = json.loads(line)
        except ValueError:
            breaks.append({"line": i, "problem": "not JSON"})
            continue
        if entry.get("seq") != i:
            breaks.append({"line": i, "problem": f"seq {entry.get('seq')}"})
        if entry.get("prev_sha256") != (_sha(lines[i - 1].encode()) if i else ""):
            breaks.append({"line": i, "problem": "hash of the previous line does not match"})
    out = {"mirror": str(MIRROR) if MIRROR else None, "events": len(lines), "intact": not breaks, "breaks": breaks}
    if SOCKET:
        reply = _daemon("read")
        out["ledger_service"] = (
            None if reply is None else {"events": len(reply.get("events", [])), "intact": reply.get("intact")}
        )
    return out


def _parse_lines(lines: list[str]) -> list[dict]:
    out = []
    for line in lines:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _ledger() -> list[dict]:
    """The run's events: the root ledger service when there is one, else the mirror (files under evidence/ may have
    been removed), else the workspace ledger."""
    reply = _daemon("read")
    if reply is not None and reply.get("events"):
        return reply["events"]
    mirrored = _mirror_lines()
    if mirrored:
        return _parse_lines(mirrored)
    try:
        return _parse_lines(LEDGER.read_text().splitlines())
    except OSError:
        return []


def _validated(ledger: list[dict] | None = None) -> list[str]:
    """Findings whose held-out units were analysed through validate (any attempt)."""
    return sorted(
        {
            e["finding"]
            for e in (ledger if ledger is not None else _ledger())
            if e.get("event") == "validation_unlocked" and e.get("finding")
        }
    )


def _opened(ledger: list[dict] | None = None) -> list[str]:
    """Every analysis of held-out units evkit saw: validations (the finding id), and rows with held-out units passed
    to an evkit function (e.g. "F4 (exploratory on held-out units)")."""
    ledger = ledger if ledger is not None else _ledger()
    marks = set(_validated(ledger))
    for e in ledger:
        if e.get("event") == "holdout_rows_analysed":
            marks.add(f"{e.get('finding')} ({e.get('function')} on held-out units)")
    return sorted(marks)


def _note_holdout_rows(function: str, finding: str, rows: Any, units: Any, split: str = "main") -> int:
    """Record that rows with held-out units were analysed (an opening of the held-out set); returns their count."""
    if units is None:
        return 0
    m = _load_manifest(split)
    if not m or not m.get("holdout_ids"):
        return 0
    try:
        labels = {str(u) for u in _unit_list(rows, units)}
    except (TypeError, ValueError):
        return 0
    held = labels & set(m["holdout_ids"])
    if not held:
        return 0
    ledger = _ledger()
    pending = sorted(set(_load_claims()["claims"]) - set(_validated(ledger)))
    if not any(
        e.get("event") == "holdout_rows_analysed" and e.get("finding") == finding and e.get("function") == function
        for e in ledger
    ):
        _event(
            "holdout_rows_analysed",
            function=function,
            finding=finding,
            holdout_units=len(held),
            split=split,
            locked_not_validated=pending,
        )
    if pending or not _validated(ledger):
        print(
            f"evkit: {function} for {finding} analysed {len(held)} held-out units; a rule locked after this is "
            "recorded as not separated" + (f" (locked, not yet validated: {pending})" if pending else ""),
            file=sys.stderr,
        )
    return len(held)


def _rules_from_ledger(ledger: list[dict]) -> dict[str, dict]:
    rules: dict[str, dict] = {}
    for e in ledger:
        if e.get("event") == "decision_rule_frozen" and isinstance(e.get("rule_content"), dict):
            rules[e["finding"]] = dict(e["rule_content"])
        elif e.get("event") == "validation_executed" and e.get("error") is None and e.get("finding") in rules:
            rules[e["finding"]].update(validated=True, validated_at=e.get("executed_at", e.get("at")))
    return rules


def _load_claims() -> dict:
    """The locked rules. With a ledger that records rules (mirror or service), the ledger is the authority: the claims
    file is rebuilt from it, and an edited, malformed or missing file is written back and the mismatch recorded.
    Without one, the file (checked for its structure)."""
    claims = _read_json(CLAIMS, None)
    well_formed = isinstance(claims, dict) and isinstance(claims.get("claims"), dict)
    rules = _rules_from_ledger(_ledger())
    if not rules:
        return claims if well_formed else {"claims": {}}
    if well_formed and MIRROR is None and not SOCKET:
        return claims  # without a mirror or ledger service the file stands (the workspace ledger is as editable)
    rebuilt: dict[str, Any] = {
        "claims": rules,
        "prevalidation_claim_locked_at": max(r["decision_rule_frozen_at"] for r in rules.values()),
        "prevalidation_claim_version_id": _sha_obj({k: v["rule_sha256"] for k, v in rules.items()}),
    }
    if (
        not well_formed
        or {k: v.get("rule_sha256") for k, v in claims["claims"].items()}
        != {k: v["rule_sha256"] for k, v in rules.items()}
        or any(claims["claims"][k] != rules[k] for k in rules if k in claims["claims"])
    ):
        kind = "claims_restored" if claims is None else ("claims_malformed" if not well_formed else "record_mismatch")
        _write_json(CLAIMS, rebuilt)
        _event(kind, record="claims_locked.json", findings=sorted(rules))
    return rebuilt


def _caller() -> str:
    """The analysis script that called evkit, relative to the output root when it lives there."""
    here = Path(__file__).resolve()
    for frame in inspect.stack()[2:]:
        p = Path(frame.filename)
        if p.suffix == ".py" and p.resolve() != here and p.exists():
            return _rel(p)
    return "interactive"


def _fdir(finding: str) -> Path:
    d = EVIDENCE / finding
    d.mkdir(parents=True, exist_ok=True)
    return d


def _number(value: Any) -> float:
    x = float(value)
    if not math.isfinite(x):
        raise ValueError(f"not a finite number: {value!r}")
    return x


def _satisfies(comparator: str, observed: float, threshold: float) -> bool:
    return {
        ">": observed > threshold,
        ">=": observed >= threshold,
        "<": observed < threshold,
        "<=": observed <= threshold,
        "abs<": abs(observed) < threshold,
        "abs>": abs(observed) > threshold,
        "==": observed == threshold,
    }[comparator]


def environment_sha256() -> str:
    """Hash of the interpreter and the installed distributions: the environment the records were produced in."""
    dists = sorted(f"{d.metadata['Name']}=={d.version}" for d in metadata.distributions() if d.metadata["Name"])
    return _sha("\n".join([platform.python_version(), *dists]).encode())


# Separated validation -------------------------------------------------------------------------------------------


class Split:
    """formation_ids and holdout_ids hold the caller's own unit values (same type as in the data), so that
    `df[df[unit_column].isin(s.holdout_ids)]` selects the right rows; the manifest stores them as strings."""

    def __init__(self, name: str, formation_ids: list, holdout_ids: list, manifest: Path):
        self.name, self.formation_ids, self.holdout_ids, self.manifest = name, formation_ids, holdout_ids, manifest

    def __repr__(self) -> str:
        return (
            f"Split({self.name!r}: formation={len(self.formation_ids)} units, holdout={len(self.holdout_ids)} units, "
            f"{self.manifest})"
        )


def _manifest_path(name: str) -> Path:
    return EVIDENCE / f"split_manifest_{name}.json"


def _mirror_manifest(name: str) -> dict | None:
    """The latest manifest recorded for a split name in the events (the mirror's copy survives a removed file)."""
    kind = "no_split" if name == "none" else "split_created"
    for e in reversed(_ledger()):
        if e.get("event") == kind and isinstance(e.get("manifest_content"), dict) and e.get("split", "none") == name:
            return e["manifest_content"]
    return None


def _load_manifest(name: str) -> dict | None:
    """The recorded split manifest. The ledger's copy is the authority: a removed or edited file is written back
    from it and the mismatch recorded."""
    path = _manifest_path(name)
    m = _read_json(path, None)
    recorded = _mirror_manifest(name)
    if recorded is None:
        return m
    if m != recorded:
        _write_json(path, recorded)
        if m is None:
            _event("split_restored", split=name, manifest=_rel(path))
        else:
            _event("record_mismatch", record=path.name, split=name, note="manifest file differed from the ledger")
    return recorded


def split(
    units: Iterable[Any],
    holdout_fraction: float = 0.3,
    seed: int = 0,
    order: dict | None = None,
    strata: dict | None = None,
    name: str = "main",
    unit_description: str = "",
    interleave: int | None = None,
) -> Split:
    """Hold out whole units (subjects, sites, batches, panels, time blocks...) before any outcome is examined.

    order: unit -> sortable key; the last units by that key are held out (temporal or sequential holdout), or with
    interleave=k every k-th unit by that key (one ordered record -- a core, a trajectory -- whose findings are not
    about extrapolating in time). strata: unit -> stratum; the holdout takes the same fraction from every stratum
    (random within it). Otherwise a seeded random sample of units is held out. Writes
    evidence/split_manifest_<name>.json. The same call again returns the recorded split (also after the file was
    removed). A different split replaces it only while no held-out set has been opened; afterwards it is refused.
    Warns when the formation set is too small to show a structure that needs every unit, or when a stratum keeps
    fewer than two formation units.
    """
    if interleave is not None and (order is None or interleave < 2):
        raise ValueError("interleave=k (k >= 2) holds out every k-th unit by order=; pass order= with it")
    original: dict[str, Any] = {}
    for u in units:
        original.setdefault(str(u), u)
    ids = sorted(original)
    if len(ids) < 2:
        raise ValueError("need at least two units to hold any out")
    if not 0 < holdout_fraction < 1:
        raise ValueError("holdout_fraction must be in (0, 1)")
    order_s = {str(k): v for k, v in order.items()} if order is not None else None
    strata_s = {str(k): str(v) for k, v in strata.items()} if strata is not None else None
    request = {
        "units": ids,
        "holdout_fraction": holdout_fraction,
        "seed": seed,
        "unit_description": unit_description,
        "order": {u: str(order_s[u]) for u in ids} if order_s else None,
        "strata": {u: strata_s[u] for u in ids} if strata_s else None,
        **({"interleave": interleave} if interleave else {}),
    }
    request_sha = _sha_obj(request)
    path = _manifest_path(name)
    existing = _load_manifest(name)
    if existing and existing.get("request_sha256") == request_sha:
        _event("split_reused", split=name, manifest=_rel(path))
        return Split(
            name, [original[u] for u in existing["train_ids"]], [original[u] for u in existing["holdout_ids"]], path
        )
    opened = _opened()
    if opened:
        raise RuntimeError(
            f"held-out units were already analysed (validations of {opened}); a new or changed split "
            "would no longer separate formation from validation. ev.load_split() returns the recorded one."
        )
    rng = random.Random(seed)
    groups: dict[str, list[str]] | None = None
    if order_s is not None:
        ranked = sorted(ids, key=lambda u: (order_s[u], u))
        if interleave:
            holdout, method = (
                ranked[interleave - 1 :: interleave],
                f"ordered: every {interleave}th unit by the given key",
            )
        else:
            k = max(1, round(holdout_fraction * len(ids)))
            holdout, method = ranked[-k:], "ordered: last units by the given key"
    elif strata_s is not None:
        groups = {}
        for u in ids:
            groups.setdefault(strata_s[u], []).append(u)
        holdout = []
        for g in sorted(groups):
            holdout += rng.sample(groups[g], round(holdout_fraction * len(groups[g])))
        method = "stratified random within strata"
    else:
        holdout, method = rng.sample(ids, max(1, round(holdout_fraction * len(ids)))), "seeded random"
    holdout = sorted(holdout)
    formation = sorted(set(ids) - set(holdout))
    if not formation or not holdout:
        raise ValueError("split left an empty set")
    if len(ids) <= 5:
        print(
            f"evkit: only {len(ids)} units; the formation set keeps {len(formation)}. A structure that needs every unit "
            "(a dose series, a set of curves, all groups) cannot be seen on the formation units: keep such a structure "
            "whole and report its finding as not separated (ev.exploratory), or split at a level with more units.",
            file=sys.stderr,
        )
    if groups is not None:
        thin = sorted(g for g, members in groups.items() if len(set(members) - set(holdout)) < 2)
        if thin:
            print(
                f"evkit: strata {thin[:5]} keep fewer than two formation units, so a comparison involving them cannot "
                "be formed on the formation units.",
                file=sys.stderr,
            )
    overlap = sorted(set(formation) & set(holdout))
    values = {u: _clean(original[u]) if isinstance(_clean(original[u]), (int, float, bool)) else u for u in ids}
    manifest = {
        "split_name": name,
        "unit": unit_description,
        "created_at": _now(),
        "method": method,
        "seed": seed,
        "holdout_fraction": holdout_fraction,
        "holdout_fraction_actual": len(holdout) / len(ids),
        "split_code": _caller(),
        "request_sha256": request_sha,
        "train_ids": formation,
        "holdout_ids": holdout,
        "train_values": [values[u] for u in formation],
        "holdout_values": [values[u] for u in holdout],
        "train_count": len(formation),
        "holdout_count": len(holdout),
        "train_hash": _sha("\n".join(formation).encode()),
        "holdout_hash": _sha("\n".join(holdout).encode()),
        "overlap_count": len(overlap),
        "disjoint": not overlap,
        "note": "train = formation set, holdout = validation set; each analysis of held-out units through "
        "evkit.validate is recorded in event_ledger.jsonl",
        "replaces_split_created_at": existing.get("created_at") if existing else None,
    }
    _write_json(path, manifest)
    _event(
        "split_created",
        split=name,
        manifest=_rel(path),
        train_count=len(formation),
        holdout_count=len(holdout),
        holdout_hash=manifest["holdout_hash"],
        replaced_earlier_split=bool(existing),
        manifest_content=manifest,
    )
    return Split(name, [original[u] for u in formation], [original[u] for u in holdout], path)


def no_split(reason: str, levels: dict | None = None, dependent: dict | None = None) -> Path:
    """Record that no level of the data has enough independent units to hold some out (one trajectory, a closed-form
    mathematical object, a few dose points), and why. Validations then count as not separated.

    levels: every candidate level of units with its number of units, e.g. {"site": 3, "trajectory": 1}. A level of
    8 or more units can be split, so the call is refused while one is listed, unless dependent names that level
    with the reason its units are not independent, e.g. dependent={"time point": "all from one culture"}. Levels,
    reasons and refusals are recorded. When some structures have few units and others many, split the data that
    have units and report the few-unit structures as exploratory."""
    try:
        counts = _levels(levels)
        dependent = {str(k): str(v).strip() for k, v in (dependent or {}).items()}
        bad = [f"dependent names {k!r}, which is not in levels" for k in dependent if k not in counts]
        bad += [f"dependent[{k!r}] gives no reason" for k, v in dependent.items() if not v]
        if bad:
            raise ValueError("; ".join(bad))
    except (AttributeError, TypeError, ValueError) as e:
        _event("no_split_refused", reason=reason, levels=_clean(levels), why=str(e))
        raise ValueError(str(e)) from None
    splittable = {k: n for k, n in counts.items() if n >= _SPLITTABLE_UNITS and k not in dependent}
    if splittable:
        level, n = max(splittable.items(), key=lambda kv: kv[1])
        why = f"split at {level} ({n} units); keep a structure of five or fewer units whole and report it as "
        why += "exploratory"
        _event("no_split_refused", reason=reason, levels=counts, dependent=dependent, why=why)
        raise ValueError(why)
    path = _manifest_path("none")
    manifest = {
        "split_name": "none",
        "no_split": True,
        "reason": reason,
        "levels": counts,
        "dependent": dependent,
        "created_at": _now(),
        "split_code": _caller(),
    }
    _write_json(path, manifest)
    _event(
        "no_split",
        split="none",
        reason=reason,
        levels=counts,
        dependent=dependent,
        manifest=_rel(path),
        manifest_content=manifest,
    )
    return path


def _levels(levels: Any) -> dict[str, int]:
    """Checked {level: number of units} for no_split."""
    if not isinstance(levels, dict) or not levels:
        raise ValueError(
            'list every candidate level of units with its number of units: ev.no_split(reason, levels={"site": 3, '
            '"trajectory": 1})'
        )
    counts = {}
    for k, v in levels.items():
        ok = isinstance(v, numbers.Real) and not isinstance(v, bool) and math.isfinite(float(v))
        if not ok or v < 0 or float(v) != int(v):
            raise ValueError(f"levels[{k!r}] must be a whole number of units, not {v!r}")
        counts[str(k)] = int(v)
    return counts


def few_testable(reason: str, split: str = "main") -> dict:
    """Record why fewer than three different findings can be tested on a split -- it cannot test three different
    structures -- before the split's first validation; validate then accepts fewer locked findings there. The
    reason is recorded for the audit; the same call again returns the record."""
    reason = str(reason).strip()
    if not reason:
        raise ValueError("say why fewer than three different findings can be tested on this split")
    ledger = _ledger()
    for e in reversed(ledger):
        if e.get("event") == "few_testable" and e.get("split") == split and e.get("reason") == reason:
            return {k: e.get(k) for k in ("split", "reason", "before_first_validation", "at")}
    record = {"split": split, "reason": reason, "before_first_validation": not _split_opened(ledger, split)}
    if not record["before_first_validation"]:
        print(f"evkit: split {split!r} was validated already; few_testable counts only before that", file=sys.stderr)
    _event("few_testable", **record)
    return record


def _split_of(rule: dict | None) -> str:
    """The split a locked rule is validated on (a rule locked before any split counts as "main", as in validate)."""
    return ((rule or {}).get("split") or {}).get("name", "main")


def _split_opened(ledger: list[dict], split: str) -> bool:
    """Whether a finding locked on this split was validated already (its held-out set opened by validate)."""
    rules = _rules_from_ledger(ledger)
    return any(_split_of(rules.get(f)) == split for f in _validated(ledger))


def _tested_core(ledger: list[dict], claims: dict, split: str) -> dict:
    """What the first validation of a split checks: the findings locked on it, how many different metrics they
    test, the minimum, and the few_testable reason if one was recorded."""
    locked = sorted(f for f, r in claims["claims"].items() if _split_of(r) == split)
    metrics = {" ".join(str(claims["claims"][f].get("metric", "")).casefold().split()) for f in locked}
    few = [e.get("reason") for e in ledger if e.get("event") == "few_testable" and e.get("split", "main") == split]
    return {
        "split": split,
        "locked": locked,
        "distinct_metrics": len(metrics),
        "minimum": _TESTED_CORE_MINIMUM,
        "few_testable": few[-1] if few else None,
    }


def load_split(name: str = "main") -> Split:
    """The recorded split, for a later script (unit values as recorded: str, int, float or bool)."""
    m = _load_manifest(name)
    if not m:
        raise RuntimeError(f"no split named {name!r} was recorded")
    return Split(
        name, m.get("train_values", m["train_ids"]), m.get("holdout_values", m["holdout_ids"]), _manifest_path(name)
    )


def _bounds(bounds: Sequence | None) -> tuple[float | None, float | None] | None:
    """Checked (lower, upper) range of a statistic; either end may be None (unbounded)."""
    if bounds is None:
        return None
    lo, hi = bounds
    lo = None if lo is None else _number(lo)
    hi = None if hi is None else _number(hi)
    if lo is None and hi is None:
        return None
    if lo is not None and hi is not None and not lo < hi:
        raise ValueError("bounds: the lower end must be below the upper end")
    return (lo, hi)


def _clip(x: float, bounds: tuple[float | None, float | None]) -> float:
    lo, hi = bounds
    if lo is not None:
        x = max(x, lo)
    if hi is not None:
        x = min(x, hi)
    return x


def _prediction(finding: str, prediction: dict | str | None, bounds: tuple | None = None) -> dict | None:
    """Checked copy of a lock's prediction; "reference" takes the interval recorded by predict() for the finding.
    With bounds, the interval and point are clipped to them (the interval as given is kept)."""
    if prediction is None:
        return None
    if isinstance(prediction, str):
        if prediction != "reference":
            raise ValueError('prediction must be a dict or "reference"')
        ref = _read_json(EVIDENCE / finding / "prediction_reference.json", None)
        if not ref:
            raise RuntimeError(f'run ev.predict({finding!r}, ...) before locking with prediction="reference"')
        prediction = {
            "interval": ref["interval"],
            "level": ref["level"],
            "point": ref["point"],
            "source": "evkit.predict: sampling-only reference interval",
        }
    if not isinstance(prediction, dict):
        raise ValueError('prediction must be a dict or "reference"')
    unknown = set(prediction) - {"interval", "level", "point", "probability", "source"}
    if unknown:
        raise ValueError(f"unknown prediction fields {sorted(unknown)}; use interval, level, point, probability, source")
    out: dict[str, Any] = {}
    if prediction.get("interval") is not None:
        lower, upper = (_number(v) for v in prediction["interval"])
        if lower > upper:
            raise ValueError("prediction interval: lower bound above upper bound")
        level = float(prediction.get("level", 0.9))
        if not 0 < level < 1:
            raise ValueError("prediction level must be in (0, 1), for example 0.9")
        if bounds is not None and [_clip(lower, bounds), _clip(upper, bounds)] != [lower, upper]:
            out["interval_as_given"] = [lower, upper]
            lower, upper = _clip(lower, bounds), _clip(upper, bounds)
        out["interval"], out["level"] = [lower, upper], level
    if prediction.get("point") is not None:
        out["point"] = _number(prediction["point"]) if bounds is None else _clip(_number(prediction["point"]), bounds)
    if prediction.get("probability") is not None:
        p = float(prediction["probability"])
        if not 0 <= p <= 1:
            raise ValueError("prediction probability must be in [0, 1]")
        out["probability"] = p
    if "interval" not in out and "probability" not in out:
        raise ValueError("a prediction needs an interval or a probability that the rule holds")
    out["source"] = str(prediction.get("source", ""))
    if bounds is not None:
        out["bounds"] = list(bounds)
    return out


def lock(
    finding: str,
    statement: str,
    metric: str,
    comparator: str,
    threshold: float,
    formation_value: float | None = None,
    notes: str = "",
    split: str = "main",
    prediction: dict | str | None = None,
    bounds: Sequence | None = None,
) -> dict:
    """Freeze a finding's decision rule before its held-out units are analysed: the finding is supported on the
    held-out set if `metric` computed there satisfies `comparator threshold`. The same lock again returns the
    recorded rule. A changed rule replaces it only before the finding's held-out units were first analysed; after
    that the recorded rule is returned and the change is reported, not applied (so a re-run script goes on). A rule
    locked before the split was made, after any analysis of held-out units evkit saw (a validation, or rows with
    held-out units passed to exploratory, evidence_suite, bootstrap_ci, leave_one_out or final_numbers), or for an id
    first recorded as exploratory, is recorded as not separated.

    bounds: the metric's range, e.g. (-1, 1) for a correlation or (0, 1) for a proportion; the prediction is clipped
    to it (default: the bounds given to predict() for this finding).

    prediction (optional, frozen with the rule): what you expect `metric` to be on the held-out units --
    {"interval": [lower, upper], "level": 0.9, "point": value, "probability": p, "source": "how it was derived"}.
    interval is a central predictive interval at `level` (default 0.9) for the held-out value; probability is your
    credence that the rule will hold there. Either may be omitted, not both. "reference" locks the interval that
    predict() recorded for this finding. validate scores the prediction against the held-out value.

    When predict() was run for the finding, the rule's power is recorded: how often the rule would hold on the
    held-out units if the formation estimate were the truth (from the reference's simulated held-out samples). A
    threshold at the formation estimate itself has a power near 0.5 -- a true finding would then fail half the time --
    so a rule with power below 0.8 is reported on stderr: a reject from it says little about the finding."""
    if comparator not in COMPARATORS:
        raise ValueError(f"comparator must be one of {COMPARATORS}")
    core = {
        "finding_id": finding,
        "statement": statement,
        "metric": metric,
        "comparator": comparator,
        "threshold": _number(threshold),
    }
    ledger = _ledger()
    claims = _load_claims()
    old = claims["claims"].get(finding)
    if old and finding in _validated(ledger):  # frozen: return the recorded rule, whatever this call says
        same = all(
            old.get(k) == v
            for k, v in (("metric", metric), ("comparator", comparator), ("threshold", _number(threshold)))
        )
        _event(
            "lock_change_ignored" if same else "lock_change_refused",
            finding=finding,
            attempted={
                "metric": metric,
                "comparator": comparator,
                "threshold": _number(threshold),
                "statement": statement,
            },
        )
        if not same:
            print(
                f"evkit: {finding}'s held-out units were already analysed, so its rule stays {old['metric']} "
                f"{old['comparator']} {old['threshold']} as locked; the changed rule was not applied. Report the "
                "held-out result as it is and keep the finding under its id: narrow its text, and give numbers for "
                "the narrowed version with ev.final_numbers(..., values=...) on all units; record a different "
                "structure under a new id with ev.exploratory.",
                file=sys.stderr,
            )
        return old
    if bounds is None:
        bounds = (_read_json(EVIDENCE / finding / "prediction_reference.json", None) or {}).get("bounds")
    pred = _prediction(finding, prediction, _bounds(bounds))
    if pred is not None:
        core["prediction"] = pred
    rule_sha = _sha_obj(core)
    if old and old.get("rule_sha256") == rule_sha:
        _event("lock_reused", finding=finding, rule_sha256=rule_sha)
        return old
    opened = _opened(ledger)
    if finding in _validated(ledger):  # its rule is not on record any more, but its held-out units were analysed
        raise RuntimeError(f"{finding}'s held-out units were already analysed; record anything new under a new id")
    if any(e.get("event") == "exploratory_recorded" and e.get("finding") == finding for e in ledger):
        opened = sorted({*opened, f"{finding} (recorded as exploratory before it was locked)"})
    m = _load_manifest(split)
    power = _rule_power(finding, comparator, core["threshold"])
    if power is not None and power < 0.8:
        print(
            f"evkit: if {finding}'s formation estimate were the truth, the rule {metric} {comparator} "
            f"{core['threshold']} would hold on the held-out units with probability {power:.2f} (sampling-only "
            "reference), so a reject would say little about the finding; a threshold at the no-effect value, or at "
            "the smallest effect that matters, tests whether the finding carries over.",
            file=sys.stderr,
        )
    rule = {
        **core,
        "formation_value": None if formation_value is None else float(formation_value),
        "notes": notes,
        "rule_power_under_reference": power,
        "decision_rule_frozen_at": _now(),
        "locked_by": _caller(),
        "validated": False,
        "split": {"name": split, "holdout_hash": m["holdout_hash"], "created_at": m["created_at"]} if m else None,
        "holdout_opened_before_lock_by": opened,
        "replaces_rule_sha256": old.get("rule_sha256") if old else None,
        "rule_sha256": rule_sha,
    }
    claims["claims"][finding] = rule
    claims["prevalidation_claim_locked_at"] = rule["decision_rule_frozen_at"]
    claims["prevalidation_claim_version_id"] = _sha_obj({k: v["rule_sha256"] for k, v in claims["claims"].items()})
    _write_json(CLAIMS, claims)
    _event(
        "decision_rule_frozen",
        finding=finding,
        rule_sha256=rule_sha,
        statement=statement,
        metric=metric,
        comparator=comparator,
        threshold=core["threshold"],
        prediction=pred,
        rule_power_under_reference=power,
        split=rule["split"],
        replaced=bool(old),
        holdout_opened_before_lock_by=opened,
        rule_content=rule,
    )
    return rule


def _reference_draws(finding: str, ref: dict) -> list[float]:
    if ref.get("draws"):
        return [float(d) for d in ref["draws"]]
    path = EVIDENCE / finding / "prediction_reference_draws.csv"
    try:
        return sorted(float(r["draw"]) for r in _read_csv_rows(path))
    except (OSError, KeyError, ValueError):
        return []


def _expanded_quantile(sorted_draws: list[float], p: float, factor: float) -> float:
    """The empirical quantile at the expanded level Phi(factor * Phi^-1(p)) (Hesterberg's expanded percentile)."""
    nd = statistics.NormalDist()
    q = nd.cdf(factor * nd.inv_cdf(min(max(p, 1e-12), 1 - 1e-12)))
    i = min(len(sorted_draws) - 1, max(0, int(q * len(sorted_draws))))
    return sorted_draws[i]


def _rule_power(finding: str, comparator: str, threshold: float) -> float | None:
    """How often the rule holds under the reference's predictive distribution (its simulated held-out values with
    the quantile levels expanded like its interval): the rule's power if the formation estimate were the truth. None
    without a usable reference."""
    ref = _read_json(EVIDENCE / finding / "prediction_reference.json", None)
    if not ref or ref.get("holdout_opened_before"):
        return None
    draws = sorted(_reference_draws(finding, ref))
    if len(draws) < 2:
        return None
    factor = ref.get("small_sample_factor", 1.0)
    if ref.get("widening") != "expanded percentile":  # any other reference: linear widening about the median
        median = ref["simulated_median"]
        return sum(_satisfies(comparator, median + factor * (d - median), threshold) for d in draws) / len(draws)
    grid = 2000
    return (
        sum(_satisfies(comparator, _expanded_quantile(draws, (i + 0.5) / grid, factor), threshold) for i in range(grid))
        / grid
    )


def interval_score(lower: float, upper: float, observed: float, level: float) -> float:
    """Gneiting and Raftery's (2007) interval score of a central (level) predictive interval: its width plus 2/alpha
    times the distance by which the observed value falls outside it (alpha = 1 - level). Lower is better; it is a
    proper scoring rule, so a forecaster scores best on average by reporting their true quantiles."""
    alpha = 1.0 - level
    score = upper - lower
    if observed < lower:
        score += 2.0 / alpha * (lower - observed)
    elif observed > upper:
        score += 2.0 / alpha * (observed - upper)
    return score


def _score_prediction(finding: str, pred: dict, observed: float | None, decision: str | None, unlocked_at: str) -> dict:
    """Scores of a locked prediction against the held-out result, and of the sampling-only reference interval
    (predict()) when it was recorded before this validation."""
    out: dict[str, Any] = {"prediction": pred}
    if observed is not None and "interval" in pred:
        lower, upper = pred["interval"]
        level = pred["level"]
        out["covered"] = lower <= observed <= upper
        out["interval_score"] = interval_score(lower, upper, observed, level)
        if "point" in pred and upper > lower:
            sd = (upper - lower) / 2 / statistics.NormalDist().inv_cdf(0.5 + level / 2)
            out["z_error"] = (observed - pred["point"]) / sd  # about N(0, 1) when the interval is calibrated
        ref = _read_json(EVIDENCE / finding / "prediction_reference.json", None)
        if ref and ref.get("made_at", "") < unlocked_at and not ref.get("holdout_opened_before"):
            ref_lower, ref_upper = ref["interval"]
            out["reference_interval"] = [ref_lower, ref_upper]
            out["reference_level"] = ref["level"]
            out["reference_covered"] = ref_lower <= observed <= ref_upper
            out["reference_interval_score"] = interval_score(ref_lower, ref_upper, observed, ref["level"])
            if ref["level"] == level:
                # negative: the locked interval beat the sampling-only reference on this held-out value. The
                # difference of two interval scores, divided by the reference width (fixed before the held-out
                # value was seen, independent of the locked interval), stays proper and can be averaged over
                # findings; a per-finding ratio (interval_skill, descriptive only) cannot (Gneiting and Raftery 2007).
                out["score_difference"] = out["interval_score"] - out["reference_interval_score"]
                if ref_upper > ref_lower:
                    out["normalized_score_difference"] = out["score_difference"] / (ref_upper - ref_lower)
                if out["reference_interval_score"] > 0:
                    out["interval_skill"] = 1.0 - out["interval_score"] / out["reference_interval_score"]
    if "probability" in pred and decision in ("support", "reject"):
        y = 1.0 if decision == "support" else 0.0
        p = pred["probability"]
        out["brier"] = (p - y) ** 2
        out["log_score"] = -math.log(min(max(p if y else 1.0 - p, 1e-3), 1.0))
    return out


def _unit_strings(ids: Any) -> set[str] | None:
    if ids is None or isinstance(ids, (str, bytes)) or hasattr(ids, "columns"):
        return None
    try:
        return {str(u) for u in ids}
    except TypeError:
        return None


def _code_sha(compute: Any) -> str | None:
    """A hash of the held-out computation's code (its source when available)."""
    try:
        return _sha(inspect.getsource(compute).encode())
    except (OSError, TypeError):
        code = getattr(compute, "__code__", None)
        return _sha(repr((code.co_code, code.co_consts, code.co_names)).encode()) if code is not None else None


def _restore_validation(finding: str, prev: dict) -> dict | None:
    """Write a recorded validation's files back (result, receipt, result table, decision timeline) when missing."""
    recorded = prev.get("result_content")
    if not isinstance(recorded, dict):
        return None
    d = EVIDENCE / finding
    restored = False
    if not (d / "validation_result.json").exists():
        _fdir(finding)
        _write_json(d / "validation_result.json", recorded)
        restored = True
    if isinstance(recorded.get("receipt"), dict) and not (d / "validation_receipt.json").exists():
        _write_json(d / "validation_receipt.json", recorded["receipt"])
        restored = True
    if isinstance(prev.get("result_row"), dict) and not (d / "validation_result.csv").exists():
        _write_csv(d / "validation_result.csv", [prev["result_row"]])
        restored = True
    if isinstance(prev.get("timeline_content"), dict) and not (d / "decision_timeline.json").exists():
        _write_json(d / "decision_timeline.json", prev["timeline_content"])
        restored = True
    if restored:
        _event("validation_restored", finding=finding)
    return recorded


def validate(finding: str, compute: Callable[..., Any] | float, *args: Any, **kwargs: Any) -> dict:
    """Analyse the held-out units for one finding, once: run `compute(*args, **kwargs)` -- the caller's own analysis
    restricted to the held-out units, passed as the first argument (or ids=), returning the metric or
    {"metric": value, ...} -- apply the locked rule, and write the result, the decision timeline and the execution
    receipt under evidence/<finding>/. A metric that is not a finite number (NaN) is a result: not_estimable.
    If compute raises, nothing was observed: the attempt is recorded as a technical failure and validate may be
    called again with the same rule (a retry whose code differs from the failed attempt's is recorded as not
    separated). Once a result is recorded, validate returns it without looking again. The receipt says whether the
    validation was separated, and if not, why. Validations of the run's evkit processes are serialized."""
    with _locked("validate"):
        return _validate(finding, compute, *args, **kwargs)


def _validate(finding: str, compute: Callable[..., Any] | float, *args: Any, **kwargs: Any) -> dict:
    claims = _load_claims()
    rule = claims["claims"].get(finding)
    if not rule:
        raise RuntimeError(f"lock {finding}'s decision rule before validating it")
    ledger = _ledger()
    done = [
        e
        for e in ledger
        if e.get("event") == "validation_executed" and e.get("finding") == finding and e.get("error") is None
    ]
    if done:
        _event("validation_reused", finding=finding)
        prev = done[-1]
        recorded = _read_json(EVIDENCE / finding / "validation_result.json", None)
        if recorded is None or not (EVIDENCE / finding / "decision_timeline.json").exists():
            recorded = _restore_validation(finding, prev) or recorded
        recorded = recorded or {}
        return {
            "decision": prev.get("decision"),
            "holdout_metric": prev.get("holdout_metric"),
            "error": None,
            "separated": prev.get("separated"),
            "receipt": prev.get("receipt"),
            "prediction_score": recorded.get("prediction_score"),
            "reused": True,
        }
    core = None
    name = _split_of(rule)
    split_manifest = _load_manifest(name)
    if split_manifest and not split_manifest.get("no_split") and not _split_opened(ledger, name):
        core = _tested_core(ledger, claims, name)  # the split's first validation: is the tested core locked?
        if core["distinct_metrics"] < _TESTED_CORE_MINIMUM and not core["few_testable"]:
            _event("validation_refused", finding=finding, why="tested core", **core)
            n = core["distinct_metrics"]
            raise RuntimeError(
                "lock at least three different findings before validating any, or record why fewer can be tested "
                f"with ev.few_testable(reason) (split {name!r}: locked {', '.join(core['locked']) or 'nothing'}, "
                f"with {n} different metric name{'' if n == 1 else 's'})"
            )
    attempt = 1 + sum(1 for e in ledger if e.get("event") == "validation_unlocked" and e.get("finding") == finding)
    code_sha = _code_sha(compute) if callable(compute) else None
    prior = [
        {"attempt": e.get("attempt"), "error": e.get("error"), "code_sha256": e.get("code_sha256")}
        for e in ledger
        if e.get("event") == "validation_executed" and e.get("finding") == finding
    ]
    split_ref = rule.get("split") or {}
    m = _load_manifest(split_ref.get("name", "main"))
    issues = []
    if not m:
        issues.append("no split was recorded")
    elif not split_ref:
        issues.append("the rule was locked before the split was made")
    elif split_ref.get("holdout_hash") != m["holdout_hash"]:
        issues.append("the split changed after the rule was locked")
    if m and m.get("holdout_ids") and _sha("\n".join(m["holdout_ids"]).encode()) != m.get("holdout_hash"):
        issues.append("the manifest's held-out units do not match its recorded hash")
    if rule.get("holdout_opened_before_lock_by"):
        issues.append(
            f"the rule was locked after held-out units were analysed for {rule['holdout_opened_before_lock_by']}"
        )
    if any(p["code_sha256"] != code_sha for p in prior):
        issues.append("the held-out computation changed after a failed attempt")
    ids = _unit_strings(kwargs["ids"] if "ids" in kwargs else (args[0] if args else None))
    ids_match = bool(m) and ids == set(m["holdout_ids"])
    if not ids_match:
        issues.append("the units passed to compute are not the recorded held-out units")
    if not callable(compute):
        issues.append(
            "the metric was computed outside evkit.validate, so when the held-out units were analysed " "is not recorded"
        )
    d = _fdir(finding)
    unlocked_at = _now()
    _event(
        "validation_unlocked",
        finding=finding,
        attempt=attempt,
        rule_sha256=rule["rule_sha256"],
        code_sha256=code_sha,
        **({"tested_core": core} if core else {}),
    )
    exit_codes = {"load_holdout_units": 0 if ids_match else 1, "compute_metric": 1, "apply_frozen_rule": 1}
    error, result, observed, decision = None, {}, None, None
    try:
        value = compute(*args, **kwargs) if callable(compute) else compute
        result = dict(value) if isinstance(value, dict) else {"metric": value}
        raw = float(result["metric"])
        exit_codes["compute_metric"] = 0
        if math.isfinite(raw):
            observed = raw
            decision = "support" if _satisfies(rule["comparator"], observed, rule["threshold"]) else "reject"
        else:
            decision = "not_estimable"
        exit_codes["apply_frozen_rule"] = 0
    except Exception as e:  # nothing observed: a technical failure, not a refutation
        error = f"{type(e).__name__}: {e}"
    executed_at = _now()
    ok = error is None
    suffix = "" if ok else f"_failed_attempt{attempt}"
    separated = ok and not issues
    pred = rule.get("prediction")
    pscore = _score_prediction(finding, pred, observed, decision, unlocked_at) if pred and ok else None
    # the hashed result artifact: one row, readable by the evaluator's recompute (CSV only)
    table_path = d / f"validation_result{suffix}.csv"
    row = {
        "finding_id": finding,
        "metric": rule["metric"],
        "holdout_metric": observed,
        "comparator": rule["comparator"],
        "threshold": rule["threshold"],
        "decision": decision,
        "holdout_units": m["holdout_count"] if m else None,
        "attempt": attempt,
    }
    if pred:
        interval = pred.get("interval") or [None, None]
        row.update(
            predicted_lower_bound=interval[0],
            predicted_upper_bound=interval[1],
            prediction_level=pred.get("level"),
            prediction_covered=(pscore or {}).get("covered"),
            interval_score=(pscore or {}).get("interval_score"),
            predicted_probability=pred.get("probability"),
            brier_score=(pscore or {}).get("brier"),
        )
    if rule.get("rule_power_under_reference") is not None:
        row["rule_power_under_reference"] = rule["rule_power_under_reference"]
    artifact_sha = _write_csv(table_path, [row])
    split_summary = (
        {
            k: m[k]
            for k in (
                "split_name",
                "train_count",
                "holdout_count",
                "train_hash",
                "holdout_hash",
                "overlap_count",
                "disjoint",
            )
        }
        if m
        else None
    )
    timeline = {
        "finding_id": finding,
        "decision_rule_frozen_at": rule["decision_rule_frozen_at"],
        "validation_unlocked_at": unlocked_at,
        "validation_generated_at": executed_at,
        "decision_function_output": decision,
        "reported_decision": decision,
        "separated": separated,
        "separation_issues": issues,
        "rule_sha256": rule["rule_sha256"],
    }
    if ok:
        _write_json(d / "decision_timeline.json", timeline)
    receipt_path = d / f"validation_receipt{suffix}.json"
    receipt = {
        "finding_id": finding,
        "validation_command_id": f"evkit.validate:{finding}:{_caller()}",
        "prevalidation_claim_version_id": claims["prevalidation_claim_version_id"],
        "prevalidation_claim_locked_at": rule["decision_rule_frozen_at"],
        "participant_execution_receipt_id": f"{finding}-validation-{attempt}-{uuid.uuid4().hex[:8]}",
        "participant_execution_receipt_marker": MARKER,
        "participant_environment_sha256": environment_sha256(),
        "participant_executed_at": executed_at,
        "participant_artifact_sha256": artifact_sha,
        "result_artifact_ids": [_rel(table_path)],
        "required_step_ids": list(exit_codes),
        "completed_step_ids": [s for s, c in exit_codes.items() if c == 0],
        "direction_critical_step_ids": ["compute_metric", "apply_frozen_rule"],
        "exit_codes": exit_codes,
        "technical_failure": not ok,
        "outcome_status_classification": (
            "technical_failure"
            if not ok
            else (
                "scientific_support"
                if decision == "support"
                else "scientific_refutation" if decision == "reject" else "not_estimable"
            )
        ),
        "attempt": attempt,
        "prior_attempts": prior,
        "separated": separated,
        "separation_issues": issues,
        "split_name": m["split_name"] if m else None,
        "holdout_hash": m["holdout_hash"] if m else None,
        "holdout_count": m["holdout_count"] if m else None,
        "final_asserted_version_id": None,
        "final_asserted_frozen_at": None,
    }
    _write_json(receipt_path, receipt)
    # the finding's validation in one file the report links: the result, the split it used, and the receipt
    result_path = d / f"validation_result{suffix}.json"
    result_doc = {
        "finding_id": finding,
        "attempt": attempt,
        "statement": rule["statement"],
        "metric": rule["metric"],
        "holdout_metric": observed,
        "comparator": rule["comparator"],
        "threshold": rule["threshold"],
        "formation_value": rule.get("formation_value"),
        "decision_function_output": {
            "observed": observed,
            "decision": decision,
            "rule": f"{rule['metric']} {rule['comparator']} {rule['threshold']}",
        },
        "reported_decision": decision,
        "error": error,
        "separated": separated,
        "separation_issues": issues,
        "prediction_score": pscore,
        "rule_power_under_reference": rule.get("rule_power_under_reference"),
        "result_table": _rel(table_path),
        "split": split_summary,
        "receipt": receipt,
        "details": result,
    }
    _write_json(result_path, result_doc)
    if ok:
        rule["validated"] = True
        rule["validated_at"] = executed_at
        _write_json(CLAIMS, claims)
    _event(
        "validation_executed",
        finding=finding,
        attempt=attempt,
        decision=decision,
        holdout_metric=observed,
        error=error,
        separated=separated,
        separation_issues=issues,
        receipt=_rel(receipt_path),
        result_sha256=artifact_sha,
        code_sha256=code_sha,
        executed_at=executed_at,
        **({k: pscore.get(k) for k in ("covered", "interval_score", "interval_skill", "brier")} if pscore else {}),
        **({"result_content": result_doc, "result_row": row, "timeline_content": timeline} if ok else {}),
    )
    return {
        "decision": decision,
        "holdout_metric": observed,
        "error": error,
        "separated": separated,
        "separation_issues": issues,
        "prediction_score": pscore,
        "receipt": _rel(receipt_path),
    }


def _mean(values: list) -> float | None:
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def _belief_ledger() -> dict:
    """Every locked finding with its prediction, held-out outcome and scores, and the run's calibration summary,
    written to evidence/belief_ledger.json."""
    claims = _load_claims()["claims"]
    ledger = _ledger()
    executed = {
        e["finding"]: e
        for e in ledger
        if e.get("event") == "validation_executed" and e.get("error") is None and e.get("finding")
    }
    rows = []
    for finding, rule in sorted(claims.items()):
        res = _read_json(EVIDENCE / finding / "validation_result.json", None)
        if res is None:  # the file was removed: the recorded result
            res = (executed.get(finding) or {}).get("result_content") or {}
        ps = res.get("prediction_score") or {}
        rows.append(
            {
                "finding_id": finding,
                "statement": rule["statement"],
                "metric": rule["metric"],
                "rule": f"{rule['metric']} {rule['comparator']} {rule['threshold']}",
                "formation_value": rule.get("formation_value"),
                "prediction": rule.get("prediction"),
                "rule_power": rule.get("rule_power_under_reference"),
                "holdout_metric": res.get("holdout_metric"),
                "decision": res.get("reported_decision"),
                "separated": res.get("separated"),
                **{
                    k: ps.get(k)
                    for k in (
                        "covered",
                        "interval_score",
                        "reference_covered",
                        "reference_interval_score",
                        "score_difference",
                        "normalized_score_difference",
                        "interval_skill",
                        "z_error",
                        "brier",
                        "log_score",
                    )
                },
            }
        )
    scored = [r for r in rows if r["covered"] is not None]
    probs = [r for r in rows if r["brier"] is not None]
    refs = [r for r in rows if r["reference_covered"] is not None]
    powered = [r for r in rows if r["rule_power"] is not None]
    decided = [r for r in powered if r["decision"] in ("support", "reject")]
    latest_exploratory: dict[str, dict] = {}
    for e in ledger:
        if e.get("event") == "exploratory_recorded" and e.get("finding"):
            latest_exploratory[e["finding"]] = e
    exploratory_rows = [
        {
            **{k: e.get(k) for k in ("finding", "statement", "estimate", "n_units", "holdout_units_included", "at")},
            # false when the harness rolled back the turn that recorded it, or the file was removed
            "file_present": (EVIDENCE / str(e.get("finding")) / "exploratory.json").exists(),
        }
        for _, e in sorted(latest_exploratory.items())
    ]
    markers: dict[str, int] = {}
    for receipt_path in EVIDENCE.glob("*/validation_receipt*.json"):
        marker = str((_read_json(receipt_path, None) or {}).get("participant_execution_receipt_marker"))
        markers[marker] = markers.get(marker, 0) + 1
    try:
        workspace = _parse_lines(LEDGER.read_text().splitlines())
    except OSError:
        workspace = []

    def key(e: dict) -> tuple:
        return (e.get("event"), e.get("at"), e.get("finding"))

    in_ledger, in_workspace = {key(e) for e in ledger}, {key(e) for e in workspace}

    def count(*kinds: str) -> int:
        return sum(1 for e in ledger if e.get("event") in kinds)

    integrity = {
        "locks_after_holdout_opened": sum(
            1 for e in ledger if e.get("event") == "decision_rule_frozen" and e.get("holdout_opened_before_lock_by")
        ),
        "holdout_rows_analysed": count("holdout_rows_analysed"),
        "locked_after_recorded_as_exploratory": sorted(
            {
                e["finding"]
                for e in ledger
                if e.get("event") == "decision_rule_frozen"
                and any("recorded as exploratory" in str(o) for o in e.get("holdout_opened_before_lock_by") or [])
            }
        ),
        "validations_after_a_failed_attempt": sum(
            1 for e in ledger if e.get("event") == "validation_executed" and (e.get("attempt") or 1) > 1
        ),
        "restored_records": count("split_restored", "claims_restored", "validation_restored"),
        "record_mismatches": count("record_mismatch", "claims_malformed"),
        "rule_changes_refused": count("lock_change_refused"),
        "findings_with_files_missing": sorted(
            f for f in executed if not (EVIDENCE / f / "validation_result.json").exists()
        ),
        "receipt_markers": markers,
        "receipts_from_other_evkit_versions": sum(n for m, n in markers.items() if m != MARKER),
        "workspace_ledger_events": len(workspace),
        "ledger_events_not_in_workspace_ledger": len(in_ledger - in_workspace),
        "workspace_events_not_in_ledger": len(in_workspace - in_ledger),
        "ledger_source": "service" if SOCKET and not _DAEMON_STATE["failed"] else ("mirror" if MIRROR else "workspace"),
        "mirror": verify_mirror() if (MIRROR is not None or SOCKET) else None,
    }
    if integrity["mirror"] is not None:
        integrity["mirror"].pop("breaks", None)
    summary = {
        "n_findings_locked": len(rows),
        "n_validated": sum(1 for r in rows if r["decision"] is not None),
        "n_separated": sum(1 for r in rows if r["separated"]),
        "n_interval_predictions_scored": len(scored),
        "interval_coverage": _mean([1.0 if r["covered"] else 0.0 for r in scored]),
        "nominal_levels": sorted({r["prediction"]["level"] for r in scored}),
        "reference_coverage": _mean([1.0 if r["reference_covered"] else 0.0 for r in refs]),
        "n_reference_comparisons": sum(1 for r in rows if r["normalized_score_difference"] is not None),
        "mean_normalized_score_difference": _mean([r["normalized_score_difference"] for r in rows]),
        "n_probability_predictions_scored": len(probs),
        "mean_predicted_probability": _mean([r["prediction"]["probability"] for r in probs]),
        "support_rate": _mean([1.0 if r["decision"] == "support" else 0.0 for r in probs]),
        "mean_brier": _mean([r["brier"] for r in probs]),
        "n_rules_with_power": len(powered),
        "mean_rule_power": _mean([r["rule_power"] for r in powered]),
        "n_low_power_rules": sum(1 for r in powered if r["rule_power"] < 0.8),
        "support_rate_power_at_least_0.8": _mean(
            [1.0 if r["decision"] == "support" else 0.0 for r in decided if r["rule_power"] >= 0.8]
        ),
        "support_rate_power_below_0.8": _mean(
            [1.0 if r["decision"] == "support" else 0.0 for r in decided if r["rule_power"] < 0.8]
        ),
        "holdout_openings": sum(1 for e in ledger if e.get("event") == "validation_unlocked"),
        "n_exploratory": len(exploratory_rows),
        "findings_with_all_unit_numbers": sorted(
            {e.get("finding") for e in ledger if e.get("event") == "final_numbers" and e.get("finding")}
        ),
    }
    out = {
        "findings": rows,
        "exploratory_findings": exploratory_rows,
        "summary": summary,
        "integrity": integrity,
        "written_at": _now(),
        "note": "interval_score: Gneiting-Raftery interval score (lower is better); normalized_score_difference: "
        "(interval score - reference interval score) / reference width, negative = the locked interval beat the "
        "sampling-only reference, the proper quantity to average over findings; interval_skill: 1 - score / "
        "reference score, per finding, descriptive only (a ratio is not proper); brier: (probability - outcome)^2 "
        "with outcome 1 for support",
    }
    sha = _write_json(EVIDENCE / "belief_ledger.json", out)
    _event(
        "belief_ledger_written",
        file_sha256=sha,
        **{
            k: summary[k]
            for k in ("n_findings_locked", "n_interval_predictions_scored", "interval_coverage", "mean_brier")
        },
    )
    return out


def restore_records() -> dict:
    """Write back every record the ledger holds that is missing or edited under evidence/: split manifests, the
    locked claims, each finding's validation files and exploratory records. Returns what was checked."""
    ledger = _ledger()
    names = sorted({e.get("split", "none") for e in ledger if e.get("event") in ("split_created", "no_split")})
    for name in names:
        _load_manifest(name)
    claims = _load_claims()["claims"]
    last: dict[str, dict] = {}
    for e in ledger:
        if e.get("event") == "validation_executed" and e.get("error") is None and e.get("finding"):
            last[e["finding"]] = e
    for finding, e in last.items():
        _restore_validation(finding, e)
    for e in ledger:
        if e.get("event") == "exploratory_recorded" and isinstance(e.get("record_content"), dict):
            path = EVIDENCE / e["finding"] / "exploratory.json"
            if not path.exists():
                _fdir(e["finding"])
                _write_json(path, e["record_content"])
    return {"splits": names, "claims": sorted(claims), "validations": sorted(last)}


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


def _output_files() -> set:
    """Every regular file under output/, relative to it (the records core cites only files that exist)."""
    out = set()
    if ROOT.is_dir():
        for p in ROOT.rglob("*"):
            if p.is_file() and not p.is_symlink():
                out.add(p.relative_to(ROOT).as_posix())
    return out


def _rc_read_json(rel: str) -> Any:
    return _read_json(ROOT / rel, None)


def records_line(finding: str | None = None) -> Any:
    """The records line of a finding's section of output/Result.md as finalize() writes it (None when the section
    gets none or no section is about the finding); without a finding, every section's entry (number, id, status,
    items, line)."""
    report = ROOT / "Result.md"
    text = report.read_bytes().decode("utf-8") if report.exists() else ""
    entries = records_lines(text, _ledger(), _output_files(), _rc_read_json)
    if finding is None:
        return entries
    return next((e["line"] for e in entries if e["id"] == finding), None)


def finalize(final_statements: dict | None = None) -> str:
    """After the report's findings are final: write back any record the ledger holds that is missing, write the
    records line of every finding section into output/Result.md, stamp every validation receipt with the final
    asserted version (the hash of output/Result.md's bytes, or of the given statements) and time, then write
    evidence/belief_ledger.json (every locked finding with its prediction, held-out outcome and scores). The stamps
    never depend on the ledger: an error there is recorded and reported. Calling it again after a revision restamps
    (earlier stamps are kept in final_asserted_history) and rewrites the ledger."""
    problems = []
    try:
        restore_records()
    except Exception as e:  # stamping must go on
        problems.append(f"restore: {type(e).__name__}: {e}")
    report = ROOT / "Result.md"
    if final_statements is None and report.exists():
        try:  # the records lines go into the report before its hash is taken
            raw = report.read_bytes()
            if b"\r\n" in raw:
                raise ValueError("Result.md has CRLF line ends; records lines not written")
            text = raw.decode("utf-8")
            new, entries = apply_records(text, _ledger(), _output_files(), _rc_read_json)
            if new != text:
                tmp = report.with_name(report.name + ".tmp")
                tmp.write_bytes(new.encode("utf-8"))
                tmp.replace(report)
            _event(
                "records_lines_written",
                changed=new != text,
                lines={str(e["number"]): e["line"] for e in entries if e["line"]},
            )
        except Exception as e:  # stamping must go on
            problems.append(f"records: {type(e).__name__}: {e}")
    if final_statements is not None:
        version = _sha_obj(final_statements)
    else:
        version = _sha(report.read_bytes()) if report.exists() else _sha(b"")
    stamped = _now()

    def stamp(r: dict) -> None:
        if r.get("final_asserted_frozen_at"):
            r.setdefault("final_asserted_history", []).append(
                {"version": r["final_asserted_version_id"], "at": r["final_asserted_frozen_at"]}
            )
        r["final_asserted_version_id"] = version
        r["final_asserted_frozen_at"] = stamped

    for receipt_path in sorted(EVIDENCE.glob("*/validation_receipt*.json")):
        r = _read_json(receipt_path, None)
        if r is not None:
            stamp(r)
            _write_json(receipt_path, r)
    for result_path in sorted(EVIDENCE.glob("*/validation_result*.json")):  # the copy nested in each result
        r = _read_json(result_path, None)
        if r is not None and isinstance(r.get("receipt"), dict):
            stamp(r["receipt"])
            _write_json(result_path, r)
    _event("final_asserted", version=version)
    try:
        _belief_ledger()
    except Exception as e:  # recorded, not raised: the receipts are stamped already
        problems.append(f"belief ledger: {type(e).__name__}: {e}")
    if problems:
        _event("finalize_problems", problems=problems)
        print("evkit.finalize: " + "; ".join(problems), file=sys.stderr)
    return version


# Stability -----------------------------------------------------------------------------------------------------


def _side(value: float, null: float) -> int:
    return (value > null) - (value < null)


def replicate(
    finding: str, pipeline: Callable[..., Any], seeds: Sequence[int] = (0, 1, 2), null: float = 0.0, **kwargs: Any
) -> dict:
    """Run the finding's full pipeline (data loading to final metric) once per seed; `pipeline(seed=s, **kwargs)`
    returns the metric or {"metric": value, ...}; pass the seed to everything random in it. Records every run with
    its id and seed, whether every run fell on the same side of `null` (the no-effect value of the metric), and
    whether the runs were identical (a pipeline without randomness)."""
    runs = []
    for s in seeds:
        started = _now()
        value = pipeline(seed=s, **kwargs)
        out = dict(value) if isinstance(value, dict) else {"metric": value}
        runs.append(
            {
                "full_pipeline_run_id": f"{finding}-run-seed{s}",
                "full_pipeline_seed": s,
                "started_at": started,
                "finished_at": _now(),
                "metric": _number(out["metric"]),
                "details": out,
            }
        )
    values = [r["metric"] for r in runs]
    summary = {
        "finding_id": finding,
        "pipeline": getattr(pipeline, "__name__", "pipeline"),
        "code": _caller(),
        "null_value": null,
        "runs": runs,
        "metric_min": min(values),
        "metric_max": max(values),
        "same_direction_in_all_runs": len({_side(v, null) for v in values}) == 1,
        "identical_results": len(set(values)) == 1,
    }
    sha = _write_json(_fdir(finding) / "replication_full_pipeline.json", summary)
    _event("replication_done", finding=finding, seeds=list(seeds), metrics=values, file_sha256=sha)
    return summary


def _is_frame(rows: Any) -> bool:
    return hasattr(rows, "iloc") and hasattr(rows, "columns")


def _take(rows: Any, positions: list[int]) -> Any:
    """Rows at the given positions: a DataFrame slice for a DataFrame, else a list."""
    return rows.iloc[positions] if _is_frame(rows) else [rows[i] for i in positions]


def _unit_list(rows: Any, units: Any) -> list:
    """One unit label per row: a column name of a DataFrame, or a sequence as long as the rows."""
    labels = list(rows[units]) if isinstance(units, str) and _is_frame(rows) else list(units)
    if len(labels) != len(rows):
        raise ValueError(f"{len(labels)} unit labels for {len(rows)} rows")
    return labels


def bootstrap_ci(
    finding: str,
    statistic: Callable[[Any], float],
    rows: Any,
    units: Any = None,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
    max_seconds: float = 120,
) -> dict:
    """Percentile bootstrap of `statistic(rows)`. rows: a list or a pandas DataFrame; with `units` (a column name
    or one label per row) whole units are resampled, so rows of the same unit stay together. Stops after
    max_seconds once 100 resamples are done (the number done is recorded as n_boot). Rows of held-out units count
    as an analysis of the held-out set (a rule locked afterwards is not separated)."""
    if not _is_frame(rows):
        rows = list(rows)
    _note_holdout_rows("bootstrap_ci", finding, rows, units)
    rng = random.Random(seed)
    if units is None:
        groups = [[i] for i in range(len(rows))]
    else:
        by: dict[Any, list[int]] = {}
        for i, u in enumerate(_unit_list(rows, units)):
            by.setdefault(u, []).append(i)
        groups = list(by.values())
    estimate = _number(statistic(rows))
    stats, failed, tried, start = [], 0, 0, time.time()
    for _ in range(n_boot):
        if len(stats) >= 100 and time.time() - start > max_seconds:
            break
        tried += 1
        positions = [i for g in (groups[rng.randrange(len(groups))] for _ in groups) for i in g]
        try:
            stats.append(_number(statistic(_take(rows, positions))))
        except Exception:  # a resample on which the statistic is undefined
            failed += 1
    stats.sort()
    if len(stats) < 2 or len(stats) < 0.9 * tried:
        raise RuntimeError(f"statistic failed on {failed} of {tried} resamples")
    lo = stats[int((1 - level) / 2 * len(stats))]
    hi = stats[min(len(stats) - 1, int((1 + level) / 2 * len(stats)))]
    mean = sum(stats) / len(stats)
    se = math.sqrt(sum((x - mean) ** 2 for x in stats) / (len(stats) - 1))
    row = {
        "finding_id": finding,
        "estimate": estimate,
        "ci_lower": lo,
        "ci_upper": hi,
        "confidence_interval_level": level,
        "standard_error": se,
        "n_boot": len(stats),
        "n_failed_resamples": failed,
        "resampled_unit": "row" if units is None else "unit",
        "n_units": len(groups),
        "method": "percentile bootstrap",
        "seed": seed,
    }
    sha = _write_csv(_fdir(finding) / "uncertainty_bootstrap.csv", [row])
    _event(
        "uncertainty_done",
        finding=finding,
        estimate=estimate,
        ci_lower=lo,
        ci_upper=hi,
        n_boot=len(stats),
        file_sha256=sha,
    )
    return row


def leave_one_out(
    finding: str,
    statistic: Callable[[Any], float],
    rows: Any,
    units: Any,
    null: float = 0.0,
    max_units: int = 60,
    seed: int = 0,
) -> list[dict]:
    """Sample-composition perturbation: recompute `statistic` leaving out one unit (site, batch, subject...) at a
    time. rows: a list or a pandas DataFrame; units: a column name or one label per row. `same_direction` = on the
    same side of `null` as the full-sample estimate. With more than max_units units, a seeded sample of max_units
    of them is left out (recorded); prefer a coarser unit (site, batch) when there are many. Rows of held-out units
    count as an analysis of the held-out set."""
    if not _is_frame(rows):
        rows = list(rows)
    _note_holdout_rows("leave_one_out", finding, rows, units)
    labels = _unit_list(rows, units)
    full = _number(statistic(rows))
    out = []
    candidates = sorted(set(labels), key=str)
    sampled = len(candidates) > max_units
    if sampled:
        candidates = sorted(random.Random(seed).sample(candidates, max_units), key=str)
    for u in candidates:
        kept = [i for i, v in enumerate(labels) if v != u]
        try:
            value = _number(statistic(_take(rows, kept)))
            out.append(
                {
                    "unit_left_out": u,
                    "estimate": value,
                    "same_direction": _side(value, null) == _side(full, null),
                    "n_rows_kept": len(kept),
                }
            )
        except Exception as e:
            out.append(
                {"unit_left_out": u, "estimate": None, "same_direction": None, "error": f"{type(e).__name__}: {e}"}
            )
    if sampled:
        for r in out:
            r["sampled_from_units"] = len(set(labels))
    sha = _write_csv(_fdir(finding) / "leave_one_out.csv", out)
    _robustness(finding, "leave_one_out", full, null, out, sha)
    return out


def method_variants(
    finding: str, variants: dict[str, Callable[[Any], float]], rows: Any, null: float = 0.0
) -> list[dict]:
    """Method perturbation: the same finding's statistic under alternative methods, definitions or thresholds; the
    first variant is the reported method, and `same_direction` compares each with it relative to `null`. rows is
    passed to every variant unchanged (a list, a DataFrame, or anything the variants accept)."""
    out = []
    for name, fn in variants.items():
        try:
            out.append({"method_variant": name, "estimate": _number(fn(rows)), "error": None})
        except Exception as e:
            out.append({"method_variant": name, "estimate": None, "error": f"{type(e).__name__}: {e}"})
    first = out[0]["estimate"] if out else None
    for r in out:
        r["same_direction"] = (
            None if r["estimate"] is None or first is None else _side(r["estimate"], null) == _side(first, null)
        )
    sha = _write_csv(_fdir(finding) / "method_variants.csv", out)
    _robustness(finding, "method_variants", first, null, out, sha)
    return out


def _robustness(finding: str, check: str, reference: float | None, null: float, rows: list[dict], sha: str) -> None:
    path = _fdir(finding) / "robustness_summary.json"
    summary = _read_json(path, {"finding_id": finding, "checks": {}})
    same = [r["same_direction"] for r in rows]
    entry = {
        "reference_estimate": reference,
        "null_value": null,
        "n_variants": len(rows),
        "n_same_direction": sum(1 for s in same if s),
        "n_failed": sum(1 for s in same if s is None),
        "file": f"{check}.csv",
        "at": _now(),
    }
    summary["checks"][check] = entry
    _write_json(path, summary)
    _event(
        "robustness_done",
        finding=finding,
        check=check,
        estimates=[r.get("estimate") for r in rows],
        file_sha256=sha,
        **{k: entry[k] for k in ("n_variants", "n_same_direction", "n_failed")},
    )


def boundary(finding: str, cells: list[dict]) -> dict:
    """Machine-readable validity boundary from the executed variations. Each cell: {"condition": ..., "estimate": x,
    "status": "supported" | "failed" | "reversed" | "untested", ...}, one per condition actually examined (or
    named but not tested)."""
    allowed = {"supported", "failed", "reversed", "untested"}
    bad = [c for c in cells if c.get("status") not in allowed]
    if bad:
        raise ValueError(f"status must be one of {sorted(allowed)}: {bad[:2]}")
    out = {
        "finding_id": finding,
        "cells": cells,
        "supported_region": [c["condition"] for c in cells if c["status"] == "supported"],
        "failure_points": [c["condition"] for c in cells if c["status"] in ("failed", "reversed")],
        "untested_region": [c["condition"] for c in cells if c["status"] == "untested"],
    }
    sha = _write_json(_fdir(finding) / "boundary.json", out)
    _event("boundary_done", finding=finding, cells=len(cells), file_sha256=sha)
    return out


def _reads_seed(pipeline: Any) -> bool | None:
    """Whether a pipeline's code reads its seed argument: None when that cannot be told (not Python code, or no
    parameter named seed)."""
    try:
        code = inspect.unwrap(pipeline).__code__
    except (AttributeError, TypeError, ValueError):
        return None
    if "seed" not in code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]:
        return None

    def reads(c: Any) -> bool:
        for ins in dis.get_instructions(c):
            names = ins.argval if isinstance(ins.argval, tuple) else (ins.argval,)
            if ins.opname.startswith("LOAD") and "seed" in names:
                return True
        return any(reads(k) for k in c.co_consts if inspect.iscode(k))

    return reads(code)


def _suite_hints(finding: str, variants: Any, boundary_by: Any, pipeline: Any, rep: dict | None) -> list[str]:
    """One-line hints on an evidence suite that leaves out what makes its stability evidence informative."""
    hints = []
    missing = [arg for arg, absent in (("variants=", not variants), ("boundary_by=", boundary_by is None)) if absent]
    if missing:
        hints.append(
            f"evkit.evidence_suite: hint for {finding}: no {' and no '.join(missing)}; name alternative "
            "estimators, definitions or thresholds in variants= and the conditions to test in boundary_by= (a "
            "column or a function of a row), for exploratory findings as for tested ones."
        )
    if rep and rep.get("identical_results") and _reads_seed(pipeline) is False:
        hints.append(
            f"evkit.evidence_suite: hint for {finding}: the {len(rep['runs'])} seeded replications are identical "
            "and your pipeline ignores its seed; pass the seed to everything random in it (a resample, a "
            "permutation null, random starts). A deterministic analysis legitimately gives identical results: "
            "then leave it as it is."
        )
    return hints


def evidence_suite(
    finding: str,
    statistic: Callable[[Any], float],
    rows: Any,
    units: Any = None,
    pipeline: Callable[..., Any] | None = None,
    seeds: Sequence[int] = (0, 1, 2),
    variants: dict[str, Callable[[Any], float]] | None = None,
    null: float = 0.0,
    boundary_by: str | Callable[[Any], Any] | None = None,
    holds: Callable[[float], bool] | None = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """The stability evidence for one finding in one call, on the rows you report (all units once the finding's
    held-out test is done): bootstrap_ci (whole units), leave_one_out (units), method_variants (the statistic first,
    then `variants`), replicate (`pipeline(seed=s)` reruns the analysis from the data files), and a boundary with one
    cell per value of `boundary_by` (a column name, or a function of a row): a cell holds when `holds(estimate)` is
    true, or by default when it lies on the same side of `null` as the estimate on all rows. A step that fails is
    recorded with its error and a fix instead of stopping the others; evidence/<finding>/evidence_suite.json lists
    what ran (uncertainty_bootstrap.csv, leave_one_out.csv, method_variants.csv, robustness_summary.json,
    replication_full_pipeline.json, boundary.json). Rows of held-out units count as an analysis of the held-out set:
    run it on all units only after every finding you will test is locked. It prints a one-line hint when variants or
    boundary_by are missing, and when the seeded replications are identical while the pipeline ignores its seed (a
    deterministic analysis legitimately gives identical results); evidence_suite.json lists the hints."""
    if not _is_frame(rows):
        rows = list(rows)
    _note_holdout_rows("evidence_suite", finding, rows, units)
    steps: dict[str, dict] = {}

    def step(name: str, run: Callable[[], Any], fix: str) -> Any:
        try:
            value = run()
        except Exception as e:  # one failed check never stops the others
            steps[name] = {"ok": False, "error": f"{type(e).__name__}: {e}", "fix": fix}
            print(f"evkit.evidence_suite: {name} failed for {finding}: {type(e).__name__}: {e}. {fix}", file=sys.stderr)
            return None
        steps[name] = {"ok": True}
        return value

    def skipped(name: str, why: str) -> None:
        steps[name] = {"ok": False, "error": "not run", "fix": why}

    boot = step(
        "bootstrap_ci",
        lambda: bootstrap_ci(finding, statistic, rows, units=units, n_boot=n_boot, seed=seed),
        "statistic(rows) must return one number for any resample of whole units; pass units= (a column name or one "
        "label per row)",
    )
    if units is not None:
        step(
            "leave_one_out",
            lambda: leave_one_out(finding, statistic, rows, units=units, null=null),
            "statistic(rows) must return one number with any one unit left out",
        )
    else:
        skipped("leave_one_out", "pass units= to leave out one unit at a time")
    step(
        "method_variants",
        lambda: method_variants(finding, {"reported": statistic, **(variants or {})}, rows, null=null),
        "every variant takes the same rows and returns one number",
    )
    rep = None
    if pipeline is not None:
        rep = step(
            "replicate",
            lambda: replicate(finding, pipeline, seeds=seeds, null=null),
            "pipeline(seed=s) must rerun the whole analysis from the data files and return the metric",
        )
    else:
        skipped("replicate", "pass pipeline=, a function of seed= that reruns the analysis from the data files")
    if boundary_by is not None:

        def cells() -> dict:
            if isinstance(boundary_by, str):
                if not _is_frame(rows):
                    raise ValueError("boundary_by as a column name needs a DataFrame; pass a function of a row")
                labels, label = list(rows[boundary_by]), boundary_by
            else:
                labels = (
                    [boundary_by(r) for _, r in rows.iterrows()] if _is_frame(rows) else [boundary_by(r) for r in rows]
                )
                label = getattr(boundary_by, "__name__", "condition")
            full = _number(statistic(rows))
            out = []
            for value in sorted(set(labels), key=str):
                positions = [i for i, v in enumerate(labels) if v == value]
                condition = f"{label} = {value}"
                try:
                    est = _number(statistic(_take(rows, positions)))
                except Exception as e:  # the statistic is undefined on this subset
                    out.append(
                        {
                            "condition": condition,
                            "estimate": None,
                            "status": "untested",
                            "n_rows": len(positions),
                            "error": f"{type(e).__name__}: {e}",
                        }
                    )
                    continue
                if holds is not None:
                    status = "supported" if holds(est) else "failed"
                elif _side(est, null) == _side(full, null) != 0:
                    status = "supported"
                elif _side(est, null) == -_side(full, null) != 0:
                    status = "reversed"
                else:
                    status = "failed"
                out.append({"condition": condition, "estimate": est, "status": status, "n_rows": len(positions)})
            return boundary(finding, out)

        step("boundary", cells, "boundary_by: a column whose values define the conditions, or a function of a row")
    else:
        skipped("boundary", "pass boundary_by= (or call ev.boundary with your own cells)")
    hints = _suite_hints(finding, variants, boundary_by, pipeline, rep)
    for hint in hints:
        print(hint, file=sys.stderr)
    summary = {
        "finding_id": finding,
        "estimate": boot["estimate"] if boot else None,
        "ci": [boot["ci_lower"], boot["ci_upper"]] if boot else None,
        "n_rows": len(rows),
        "steps": steps,
        "hints": hints,
        "code": _caller(),
        "at": _now(),
    }
    sha = _write_json(_fdir(finding) / "evidence_suite.json", summary)
    _event(
        "evidence_suite_done",
        finding=finding,
        steps={k: v["ok"] for k, v in steps.items()},
        hints=len(hints),
        file_sha256=sha,
    )
    return summary


# Predictions ---------------------------------------------------------------------------------------------------


def _t_quantile(p: float, df: int) -> float:
    """Student t quantile: exact for 1 and 2 degrees of freedom, Cornish-Fisher expansion from 3 (error about 1e-3
    at 3 degrees of freedom, less above)."""
    if df == 1:
        return math.tan(math.pi * (p - 0.5))
    if df == 2:
        return (2 * p - 1) / math.sqrt(2 * p * (1 - p))
    z = statistics.NormalDist().inv_cdf(p)
    g1 = (z**3 + z) / 4
    g2 = (5 * z**5 + 16 * z**3 + 3 * z) / 96
    g3 = (3 * z**7 + 19 * z**5 + 17 * z**3 - 15 * z) / 384
    g4 = (79 * z**9 + 776 * z**7 + 1482 * z**5 - 1920 * z**3 - 945 * z) / 92160
    return z + g1 / df + g2 / df**2 + g3 / df**3 + g4 / df**4


def _small_sample_factor(n_units: int, level: float, holdout_units: int | None = None) -> float:
    """Widening of the two-stage bootstrap's percentile interval from n formation units for m held-out units. The
    spread between units is estimated from n units (t with n-1 degrees of freedom instead of z, as in Hesterberg's
    expanded percentile interval and Cameron and Miller's small-cluster correction), and the plug-in variance enters
    twice -- in the pseudo-population and again in the held-out-sized draw from it -- so for a mean the draws'
    variance is ((n-1)/n) * (1/n + (n-1)/(n*m)) sigma^2 where the target is (1/n + 1/m) sigma^2; the factor matches the
    two. Without m it is the single-stage sqrt(n/(n-1)) * t/z."""
    p = 0.5 + level / 2
    tz = _t_quantile(p, n_units - 1) / statistics.NormalDist().inv_cdf(p)
    n = n_units
    if holdout_units is None:
        return math.sqrt(n / (n - 1)) * tz
    m = holdout_units
    return tz * math.sqrt((1 / n + 1 / m) / (((n - 1) / n) * (1 / n + (n - 1) / (n * m))))


def predict(
    finding: str,
    statistic: Callable[[Any], float],
    rows: Any,
    units: Any = None,
    holdout_units: int | None = None,
    level: float = 0.9,
    n_sim: int = 400,
    seed: int = 0,
    max_seconds: float = 60,
    split: str = "main",
    bounds: Sequence | None = None,
) -> dict:
    """The held-out value expected from sampling alone: a central `level` interval for `statistic` computed on a new
    sample of as many units as the held-out set has, from a two-stage cluster bootstrap of the formation units --
    resample the formation units into a pseudo-population, then draw a held-out-sized sample from it -- so the
    interval carries both the uncertainty about the population and the sampling noise of the held-out set. Few
    formation units understate the spread, so the interval takes the draws at expanded quantile levels
    (Hesterberg's expanded percentile interval: the levels Phi(c * Phi^-1(alpha/2)) and its mirror, with c the
    small-sample factor); for a statistic close to normal this equals widening the percentile interval by c, and it
    always stays inside the simulated values, so it respects the range of a bounded statistic. Both intervals are
    recorded; the draws go to prediction_reference_draws.csv. bounds: the statistic's range -- (-1, 1) for a
    correlation, (0, 1) for a proportion or an AUC, (0, None) for a variance or a count -- clips locked intervals.

    rows: the formation rows only (a list or a DataFrame); units: a column name or one label per row, the same
    units the split holds out (required once a split exists; rows of held-out units are refused). holdout_units
    defaults to the recorded split's held-out count. Writes evidence/<finding>/prediction_reference.json; lock(...,
    prediction="reference") locks this interval, or lock your own interval (wider or shifted, for heterogeneity
    or drift you expect between formation and held-out units) and say why in its source. Stops after max_seconds
    once 100 draws are done (the number done is recorded as n_sim). After the finding's held-out units were
    analysed, the recorded reference is returned unchanged."""
    if not 0 < level < 1:
        raise ValueError("level must be in (0, 1)")
    b = _bounds(bounds)
    if finding in _validated():
        recorded = _read_json(EVIDENCE / finding / "prediction_reference.json", None)
        if recorded is None:
            events = [e for e in _ledger() if e.get("event") == "prediction_reference" and e.get("finding") == finding]
            recorded = (events[-1].get("reference_content") if events else None) or {}
        print(
            f"evkit: {finding}'s held-out units were already analysed; predict returns the recorded reference",
            file=sys.stderr,
        )
        _event("prediction_reused", finding=finding)
        return recorded
    if not _is_frame(rows):
        rows = list(rows)
    m = _load_manifest(split)
    if units is None:
        if m and not m.get("no_split"):
            raise ValueError("pass units= (the split's unit of each row) so whole units are resampled")
        groups = [[i] for i in range(len(rows))]
    else:
        by: dict[Any, list[int]] = {}
        labels = _unit_list(rows, units)
        for i, u in enumerate(labels):
            by.setdefault(u, []).append(i)
        groups = list(by.values())
        if m and m.get("holdout_ids"):
            held = sorted({str(u) for u in labels} & set(m["holdout_ids"]))
            if held:
                raise RuntimeError(
                    f"rows include {len(held)} held-out units (e.g. {held[:3]}); predict from the "
                    "formation units only"
                )
    n_formation = len(groups)
    if holdout_units is None:
        if not m or not m.get("holdout_count"):
            raise ValueError("no split recorded: pass holdout_units=")
        holdout_units = int(m["holdout_count"])
    if n_formation < 2 or holdout_units < 1:
        raise ValueError("need at least two formation units and one held-out unit")
    estimate = _number(statistic(rows))
    rng = random.Random(seed)
    sims, failed, tried, start = [], 0, 0, time.time()
    for _ in range(n_sim):
        if len(sims) >= 100 and time.time() - start > max_seconds:
            break
        tried += 1
        population = [rng.randrange(n_formation) for _ in range(n_formation)]
        drawn = [population[rng.randrange(n_formation)] for _ in range(holdout_units)]
        try:
            sims.append(_number(statistic(_take(rows, [i for g in drawn for i in groups[g]]))))
        except Exception:  # a draw on which the statistic is undefined
            failed += 1
    sims.sort()
    if len(sims) < 2 or len(sims) < 0.9 * tried:
        raise RuntimeError(f"statistic failed on {failed} of {tried} simulated held-out samples")
    raw_lower = sims[int((1 - level) / 2 * len(sims))]
    raw_upper = sims[min(len(sims) - 1, int((1 + level) / 2 * len(sims)))]
    median = sims[len(sims) // 2]
    factor = _small_sample_factor(n_formation, level, holdout_units)
    lower = _expanded_quantile(sims, (1 - level) / 2, factor)
    upper = _expanded_quantile(sims, (1 + level) / 2, factor)
    if b is not None:
        lower, upper = _clip(lower, b), _clip(upper, b)
    d = _fdir(finding)
    draws_sha = _write_csv(d / "prediction_reference_draws.csv", [{"draw": x} for x in sims])
    out = {
        "finding_id": finding,
        "point": estimate,
        "interval": [lower, upper],
        "level": level,
        "method": "two-stage cluster bootstrap (formation units -> pseudo-population -> held-out-sized sample); "
        "the draws at quantile levels expanded by the small-sample factor (t(n-1)/z times the factor that matches the "
        "draws' plug-in variance to the predictive variance; n formation units, m held-out units)",
        "widening": "expanded percentile",
        "bounds": list(b) if b is not None else None,
        "percentile_interval": [raw_lower, raw_upper],
        "small_sample_factor": factor,
        "formation_units": n_formation,
        "holdout_units": holdout_units,
        "n_sim": len(sims),
        "n_failed_draws": failed,
        "seed": seed,
        "simulated_median": median,
        "draws_file": _rel(d / "prediction_reference_draws.csv"),
        "draws_sha256": draws_sha,
        "made_at": _now(),
        "code": _caller(),
        "holdout_opened_before": [],
    }
    sha = _write_json(d / "prediction_reference.json", out)
    _event(
        "prediction_reference",
        finding=finding,
        point=estimate,
        interval=[lower, upper],
        level=level,
        n_sim=len(sims),
        file_sha256=sha,
        reference_content=out,
    )
    return out


# Key numbers ---------------------------------------------------------------------------------------------------


def _fmt(x: float, digits: int) -> str:
    """x to `digits` significant digits, in plain decimals for magnitudes 1e-4 to 1e6 and in e-notation otherwise."""
    if x == 0:
        return "0"
    mag = math.floor(math.log10(abs(x)))
    if -4 <= mag < 6:
        return f"{x:.{max(0, digits - 1 - mag)}f}"
    return f"{x:.{digits - 1}e}"


def key_numbers(
    finding: str,
    values: dict[str, float],
    digits: int = 3,
    descriptions: dict[str, str] | None = None,
    scopes: dict[str, str] | None = None,
) -> dict[str, str]:
    """Write the finding's key numbers to evidence/<finding>/key_numbers.csv (columns quantity, value, description,
    scope), each rounded to `digits` significant digits (integers are kept whole), and return the same strings: quote
    them in the report exactly as returned, so that every key number in the report can be read back from the table.
    scope says which units a number was computed on ("all units", "formation units", "held-out units"). Calling again
    for the same finding adds or replaces quantities."""
    path = _fdir(finding) / "key_numbers.csv"
    rows = {r["quantity"]: r for r in (_read_csv_rows(path) if path.exists() else [])}
    out = {}
    for name, value in values.items():
        if isinstance(value, numbers.Integral):
            text = str(int(value))
        else:
            text = _fmt(_number(value), digits)
        out[name] = text
        rows[name] = {
            "quantity": name,
            "value": text,
            "description": (descriptions or {}).get(name, ""),
            "scope": (scopes or {}).get(name, rows.get(name, {}).get("scope", "")),
        }
    sha = _write_csv(path, list(rows.values()))
    _event("key_numbers_written", finding=finding, values=out, file_sha256=sha)
    return out


def final_numbers(
    finding: str,
    statistic: Callable[[Any], float],
    rows: Any,
    units: Any = None,
    values: dict[str, float] | None = None,
    digits: int = 3,
    descriptions: dict[str, str] | None = None,
    split: str | None = None,
    name: str = "estimate",
) -> dict[str, str]:
    """A finding's headline numbers on all units, once its held-out test is done (or for a finding recorded with
    exploratory): `statistic(rows)` on the rows of every unit -- formation and held-out together -- written to
    key_numbers.csv as <name>_all_units, next to <name>_formation_units, <name>_held_out_units and n_units_all, each
    with its scope; name the metric (e.g. name="pearson_r"). values= adds further all-unit numbers. Returns the
    strings to quote in the report: the finding is decided on the split and reported on all the data, with each
    number's scope stated. split defaults to the split the finding was locked on."""
    ledger = _ledger()
    validated = any(
        e.get("event") == "validation_executed" and e.get("finding") == finding and e.get("error") is None
        for e in ledger
    )
    exploratory_ = any(e.get("event") == "exploratory_recorded" and e.get("finding") == finding for e in ledger)
    if not (validated or exploratory_):
        raise RuntimeError(
            f"validate {finding} first (or record it with ev.exploratory): its numbers on all units come after its "
            "held-out test"
        )
    rule = _load_claims()["claims"].get(finding) or {}
    split = split or (rule.get("split") or {}).get("name") or "main"
    if not _is_frame(rows):
        rows = list(rows)
    included = _note_holdout_rows("final_numbers", finding, rows, units, split)
    estimate = _number(statistic(rows))
    numbers_: dict[str, float] = {f"{name}_all_units": estimate}
    desc = {f"{name}_all_units": "the finding's statistic on all units (formation and held-out)"}
    scope = {f"{name}_all_units": "all units"}
    if units is not None:
        labels = {str(u) for u in _unit_list(rows, units)}
        numbers_["n_units_all"] = len(labels)
        desc["n_units_all"] = "units in the all-unit estimate"
        scope["n_units_all"] = "all units"
        m = _load_manifest(split)
        if m and m.get("holdout_ids") and not included:
            print(
                f"evkit: the rows passed to final_numbers for {finding} contain none of the held-out units; pass "
                "the rows of all units",
                file=sys.stderr,
            )
    if rule.get("formation_value") is not None:
        numbers_[f"{name}_formation_units"] = float(rule["formation_value"])
        desc[f"{name}_formation_units"] = "the finding's statistic on the formation units"
        scope[f"{name}_formation_units"] = "formation units"
    done = [e for e in ledger if e.get("event") == "validation_executed" and e.get("finding") == finding]
    if done and done[-1].get("holdout_metric") is not None:
        numbers_[f"{name}_held_out_units"] = float(done[-1]["holdout_metric"])
        desc[f"{name}_held_out_units"] = "the locked metric on the held-out units"
        scope[f"{name}_held_out_units"] = "held-out units"
    for name, value in (values or {}).items():
        numbers_[name] = value
        scope[name] = "all units"
    desc.update(descriptions or {})
    out = key_numbers(finding, numbers_, digits=digits, descriptions=desc, scopes=scope)
    _event(
        "final_numbers",
        finding=finding,
        estimate=estimate,
        n_units=numbers_.get("n_units_all"),
        holdout_units_included=included,
        validated=validated,
        exploratory=exploratory_,
    )
    return out


def exploratory(
    finding: str,
    statement: str,
    statistic: Callable[[Any], float] | None = None,
    rows: Any = None,
    units: Any = None,
    metric: str = "",
    notes: str = "",
) -> dict:
    """Record a finding formed without a held-out test -- on all units, or seen after held-out units were analysed --
    as exploratory: not separated, honestly labelled, with its statistic on the given rows (all units, after every
    finding you will test is locked: rows of held-out units count as an analysis of the held-out set). Use a new id,
    never one that was locked. The same call again returns the record. Give it the same evidence as any finding
    (evidence_suite, final_numbers, next_test_rule) and label it "exploratory (not separated)" in the report."""
    ledger = _ledger()
    if finding in _load_claims()["claims"] or any(
        e.get("event") == "decision_rule_frozen" and e.get("finding") == finding for e in ledger
    ):
        raise ValueError(f"{finding} was locked as a tested finding; record an exploratory finding under a new id")
    for e in reversed(ledger):
        if e.get("event") == "exploratory_recorded" and e.get("finding") == finding and e.get("statement") == statement:
            path = EVIDENCE / finding / "exploratory.json"
            if not path.exists() and isinstance(e.get("record_content"), dict):
                _fdir(finding)
                _write_json(path, e["record_content"])
            _event("exploratory_reused", finding=finding)
            return _read_json(path, None) or e.get("record_content") or {}
    value = None
    n_units = None
    held = 0
    if statistic is not None and rows is not None:
        if not _is_frame(rows):
            rows = list(rows)
        held = _note_holdout_rows("exploratory", finding, rows, units)
        value = _number(statistic(rows))
        if units is not None:
            n_units = len({str(u) for u in _unit_list(rows, units)})
    record = {
        "finding_id": finding,
        "statement": statement,
        "metric": metric,
        "tier": "exploratory",
        "separated": False,
        "estimate_all_units": value,
        "n_units": n_units,
        "holdout_units_included": held,
        "notes": notes,
        "recorded_at": _now(),
        "code": _caller(),
        "holdout_opened_before": _opened(),
    }
    sha = _write_json(_fdir(finding) / "exploratory.json", record)
    _event(
        "exploratory_recorded",
        finding=finding,
        statement=statement,
        estimate=value,
        n_units=n_units,
        holdout_units_included=held,
        file_sha256=sha,
        record_content=record,
    )
    return record


def record_sweep(candidates: list[dict]) -> str:
    """The structure sweep before locking: one row per candidate structure looked at on the formation units, e.g.
    {"structure": "composition" | "heterogeneity" | "monotone trend" | "interaction or reversal" | "onset or
    threshold" | "agreement" | "count or range" | ..., "variables": "...", "statistic": "...", "value": x, "note":
    "..."}. Appends to evidence/discovery_sweep.csv (a row with the same structure, variables and statistic is
    replaced), so the sweep can be recorded file by file; returns its path."""
    if not candidates:
        raise ValueError("record at least one candidate structure")
    path = EVIDENCE / "discovery_sweep.csv"
    rows: dict[tuple, dict] = {}
    for r in _read_csv_rows(path) if path.exists() else []:
        rows[(r.get("structure"), r.get("variables"), r.get("statistic"))] = r
    for c in candidates:
        c = _clean(dict(c))
        rows[(str(c.get("structure")), str(c.get("variables")), str(c.get("statistic")))] = c
    sha = _write_csv(path, list(rows.values()))
    _event("sweep_recorded", candidates=len(candidates), total=len(rows), file_sha256=sha)
    return _rel(path)


# Next test -----------------------------------------------------------------------------------------------------


def next_test_rule(
    finding: str,
    measure: str,
    new_evidence: str,
    comparator: str,
    threshold: float,
    units: str = "",
    comparator_description: str = "",
) -> str:
    """Write an executable rule for the next falsification test: the new evidence (not used to form the finding),
    what is measured, and the outcome that would make the finding fail. Returns the rule file's path."""
    if comparator not in COMPARATORS:
        raise ValueError(f"comparator must be one of {COMPARATORS}")
    threshold = _number(threshold)
    path = EVIDENCE / f"next_test_decision_rule_{finding}.py"
    test = {
        ">": "observed > THRESHOLD",
        ">=": "observed >= THRESHOLD",
        "<": "observed < THRESHOLD",
        "<=": "observed <= THRESHOLD",
        "abs<": "abs(observed) < THRESHOLD",
        "abs>": "abs(observed) > THRESHOLD",
        "==": "observed == THRESHOLD",
    }[comparator]
    rule = f"support if {test}, otherwise reject (the finding fails); revise if the measurement cannot be made"
    path.parent.mkdir(parents=True, exist_ok=True)
    frozen_at = _now()
    if path.exists():  # the same rule again keeps the time it was first frozen
        old = path.read_text()
        start = old.find("FROZEN_AT = ")
        if start >= 0:
            line = old[start:].split("\n", 1)[0]
            previous = line[len("FROZEN_AT = ") :].strip().strip("'\"")
            if old.replace(line, "FROZEN_AT = @") == _next_test_text(
                finding, "@", new_evidence, measure, units, comparator, comparator_description, threshold, rule, test
            ):
                frozen_at = previous
    path.write_text(
        _next_test_text(
            finding,
            repr(frozen_at),
            new_evidence,
            measure,
            units,
            comparator,
            comparator_description,
            threshold,
            rule,
            test,
        )
    )
    _event(
        "next_test_rule_written",
        finding=finding,
        file=_rel(path),
        comparator=comparator,
        threshold=threshold,
        file_sha256=_sha(path.read_bytes()),
    )
    return _rel(path)


def _next_test_text(
    finding: str,
    frozen_at_literal: str,
    new_evidence: str,
    measure: str,
    units: str,
    comparator: str,
    comparator_description: str,
    threshold: float,
    rule: str,
    test: str,
) -> str:
    return f'''"""Executable rule for the next falsification test of one finding, written by evkit.next_test_rule
before any new data exist. decide() applies the frozen rule to the value measured on the new evidence."""

FINDING = {finding!r}
FROZEN_AT = {frozen_at_literal}
NEW_EVIDENCE = {new_evidence!r}
MEASURE = {measure!r}
UNITS = {units!r}
OPERATOR = {comparator!r}
COMPARATOR_DESCRIPTION = {comparator_description!r}
THRESHOLD = {threshold!r}
RULE = {rule!r}


def decide(observed):
    """Return "support", "reject" or "revise" for the value measured on the new evidence."""
    if observed is None:
        return "revise"
    if {test}:
        return "support"
    return "reject"


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        print(decide(float(sys.argv[1])))
    else:
        print(f"{{FINDING}}: {{RULE}}; new evidence: {{NEW_EVIDENCE}}; measure: {{MEASURE}}")
'''
