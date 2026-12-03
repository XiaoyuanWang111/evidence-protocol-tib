#!/usr/bin/env bash
# protocol_example_smoke.sh -- run the two worked-example scripts of the kit's protocol text unchanged (after a split
# script stratified by group, as in the split turn) on synthetic data of 20 sites in two groups (columns site, group,
# category, x, y), in a temporary run root laid out like TIB's, with the run's root ledger service (evkit_ledgerd.py)
# and the mirror outside the workspace. Before the finalize it does what the adapter does (evkit.py copied next to
# the records) and writes a four-finding Result.md that cites the held-out results of findings 1 and 3 by path and
# names finding 2's without its path, so finalize writes the validation-result item ("validation result
# `output/evidence/F2/validation_result.json`") in section 2's records line only. Then it stops the service, runs the
# root audit (evkit_audit.py) and prints what was recorded, the hints evkit printed, the integrity summary and the
# audit's verdicts; then each finding section's records line, the report check with the records rule, the sections
# whose line cites output/evidence/evkit.py and those whose line cites a validation result, and, with RECORDS_LINE
# set to the records-line tool (code/tools/records_line.py), whether the tool gives the same report from the report
# before the finalize (RECORDS_LINE must be an absolute path: the script works inside its temporary workspace). Ends
# with SMOKE OK (exit 0) or SMOKE FAILED (exit 1).
#   [RECORDS_LINE="$PWD/../../tools/records_line.py"] bash protocol_example_smoke.sh [kit dir] [protocol file] [python]
# The kit dir defaults to this script's folder, the protocol file to EVIDENCE_PROTOCOL.md in the kit dir, and the
# python to $PYTHON, else python3 on the PATH (it needs numpy, pandas and scipy). Everything the script writes goes
# to a temporary directory that is removed at exit.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
K=${1:-$HERE}
PROTOCOL=${2:-$K/EVIDENCE_PROTOCOL.md}
PY=${3:-${PYTHON:-python3}}
W=$(mktemp -d)
WS=$W/workspace
mkdir -p "$WS/data" "$WS/output" "$W/runtime/openscience"
"$PY" - "$WS/data/measurements.csv" <<'EOF'
import sys
import numpy as np
import pandas as pd
rng = np.random.default_rng(3)
rows = []
for site in range(20):
    group = "a" if site < 10 else "b"
    level = 5 + (1.5 if group == "a" else 0) + rng.normal(0, 0.7)
    slope = (0.9 if group == "a" else 0.3) + rng.normal(0, 0.15)
    x = rng.normal(0, 1, 12)
    rows.append(pd.DataFrame({"site": f"s{site:02d}", "group": group,
                              "category": rng.choice(["c1", "c2", "c3"], 12, p=[0.7, 0.2, 0.1]),
                              "x": x, "y": level + slope * x + rng.normal(0, 0.8, 12)}))
pd.concat(rows).to_csv(sys.argv[1], index=False)
EOF
cat > "$WS/output/split_units.py" <<'EOF'
# output/split_units.py -- writes output/evidence/split_manifest_main.json
import evkit as ev
import pandas as pd
sites = pd.read_csv("data/measurements.csv").drop_duplicates("site")
ev.split(sites["site"], holdout_fraction=0.3, seed=0, strata=dict(zip(sites["site"], sites["group"])),
         unit_description="site")
EOF
"$PY" - "$PROTOCOL" "$WS/output" <<'EOF'
import re
import sys
blocks = re.findall(r"```python\n(.*?)```", open(sys.argv[1]).read(), re.S)
assert len(blocks) == 2, f"expected two example scripts, found {len(blocks)}"
for i, code in enumerate(blocks):
    name = re.match(r"# output/(\S+\.py)", code).group(1)
    open(f"{sys.argv[2]}/{name}", "w").write(code)
    open(f"{sys.argv[2]}/.order", "a").write(name + "\n")
EOF
SOCK="evkit-smoke-$("$PY" -c 'import secrets; print(secrets.token_hex(8))')"
"$PY" "$K/evkit_ledgerd.py" --socket "$SOCK" --out "$W/ledger.jsonl" > "$W/ledgerd.log" 2>&1 &
LPID=$!
trap 'kill "$LPID" 2>/dev/null || true; rm -rf "$W"' EXIT
for _ in $(seq 1 50); do grep -q "ledger service on" "$W/ledgerd.log" 2>/dev/null && break; sleep 0.2; done
cd "$WS"
export PYTHONPATH="$K" EVKIT_OUTPUT="$WS/output" EVKIT_MIRROR="$W/runtime/openscience/evkit_mirror.jsonl"
export EVKIT_LEDGER_SOCKET="$SOCK" PYTHONDONTWRITEBYTECODE=1
"$PY" output/split_units.py
while read -r script; do
  "$PY" "output/$script" 2>> "$W/stderr.txt" || { tail -n 30 "$W/stderr.txt"; exit 1; }
done < output/.order
cp "$K/evkit.py" output/evidence/evkit.py   # the adapter copies it before its finalize
cat > output/Result.md <<'EOF'
# Result

## Finding 1 (F1, tested): y rises with x within sites
The held-out result is in `output/evidence/F1/validation_result.json`; the evidence suite in `output/evidence/F1/evidence_suite.json`.

## Finding 2 (F2, tested): sites of group a have a higher median y
The held-out result is in this finding's validation record.

## Finding 3 (F3, tested): category c1 makes up most measurements of a site
The held-out result is in `output/evidence/F3/validation_result.json`.

## Finding 4 (F4, exploratory (not separated)): the slope differs between the groups
The record is `output/evidence/F4/exploratory.json`.

## Methods
The scripts are under output/.
EOF
cp output/Result.md "$W/Result_before_finalize.md"
"$PY" -c "import evkit; evkit.finalize()"
kill "$LPID"
: > "$W/stdout.txt"
"$PY" "$K/evkit_audit.py" --run-root "$W" --ledger "$W/ledger.jsonl"
echo "hints printed by evkit: $(grep -c "hint for" "$W/stderr.txt")"
"$PY" - "$WS/output/evidence" "$W/evkit_audit.json" <<'EOF'
import json
import sys
from pathlib import Path
e = Path(sys.argv[1])
for f in ("F1", "F2", "F3", "F4"):
    print(f, sorted(p.name for p in (e / f).iterdir()))
for f in ("F1", "F2", "F3"):
    v = json.loads((e / f / "validation_result.json").read_text())
    print(f, "decision", v["reported_decision"], "held-out", v["holdout_metric"], "separated", v["separated"],
          "issues", v["separation_issues"])
print("F4", json.loads((e / "F4" / "exploratory.json").read_text())["tier"])
b = json.loads((e / "belief_ledger.json").read_text())
print("summary", {k: b["summary"][k] for k in ("n_findings_locked", "n_separated", "n_exploratory", "interval_coverage",
                                                  "mean_rule_power", "findings_with_all_unit_numbers")})
print("integrity", {k: v for k, v in b["integrity"].items() if k != "receipt_markers"})
a = json.loads(Path(sys.argv[2]).read_text())
print("audit", {k: a[k] for k in ("ledger_events", "ledger_chain_intact", "verdicts", "run_problems")})
EOF
"$PY" - "$WS/output" "$K" "$W/runtime/openscience/evkit_mirror.jsonl" "$W/Result_before_finalize.md" <<'EOF'
import importlib.util
import json
import os
import sys
from pathlib import Path
out, k, mirror, before = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), Path(sys.argv[4])
sys.path.insert(0, k)
import report_check as rc
events, source = rc.read_ledger(None, mirror, out / "evidence" / "event_ledger.jsonl")
text = (out / "Result.md").read_text(encoding="utf-8")
s = rc.snapshot(text, events, output_dir=out)
lines = [line for line in text.splitlines() if line.startswith("Records (evkit):")]
print("records lines", len(lines), "(ledger from", source + ")")
for n, present in sorted(s["records"]["present"].items(), key=lambda kv: int(kv[0])):
    print("section", n, present)
r = rc.check(s, s, records=True)
print("report check with the records rule:", "passed" if r["passed"] else "FAILED", r["violations"])
present = s["records"]["present"]
cites = sorted((n for n, v in present.items() if any("output/evidence/evkit.py" in x for x in v)), key=int)
print("sections citing output/evidence/evkit.py:", cites)
results = sorted((n for n, v in present.items() if any("validation result `output/evidence/" in x for x in v)), key=int)
print("sections whose line cites a validation result:", results)
f2 = json.loads((out / "evidence" / "F2" / "validation_result.json").read_text())
want = "; validation result `output/evidence/F2/validation_result.json`"
ok = (r["passed"] and s["records"]["finalized"] and len(lines) == 4 and cites == ["1", "2", "3"]
      and results == ["2"] and f2["separated"] is True and present["2"][0].count(want) == 1)
ref = os.environ.get("RECORDS_LINE")
if ref:
    spec = importlib.util.spec_from_file_location("records_line_ref", ref)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    report, evs, files, read_json = m.load_output(str(out))
    same = m.apply_records(before.read_text(encoding="utf-8"), evs, files, read_json)[0] == report
    again = m.apply_records(report, evs, files, read_json)[0] == report
    print("records-line tool on the report before the finalize gives the kit's report:", same, "; idempotent:", again)
    ok = ok and same and again
print("SMOKE", "OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
EOF
