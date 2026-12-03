#!/usr/bin/env bash
# protocol_example_smoke.sh -- run the two worked-example scripts of the kit's protocol text unchanged (after a split
# script stratified by group, as in the split turn) on synthetic data of 20 sites in two groups (columns site, group,
# category, x, y), in a temporary run root laid out like TIB's, with the run's root ledger service (evkit_ledgerd.py)
# and the mirror outside the workspace; then finalize, stop the service, run the root audit (evkit_audit.py) and print
# what was recorded, the hints evkit printed (the example should print none), the integrity summary, and the audit's
# verdicts and protocol_rules section. The exit trap ends with `|| true` because under set -e a failing kill of the
# ledger service, already stopped, would end the trap before it removes the temporary run root.
#   bash protocol_example_smoke.sh [kit dir] [protocol file] [python]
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
for f in ("F1", "F2", "F3", "F4"):
    print(f, "key numbers", (e / f / "key_numbers.csv").read_text().strip().splitlines()[1:])
    suite = json.loads((e / f / "evidence_suite.json").read_text())
    print(f, "suite steps", {k: s["ok"] for k, s in suite["steps"].items()}, "hints", len(suite["hints"]))
print("sweep rows", len((e / "discovery_sweep.csv").read_text().strip().splitlines()) - 1)
b = json.loads((e / "belief_ledger.json").read_text())
print("summary", {k: b["summary"][k] for k in ("n_findings_locked", "n_separated", "n_exploratory", "interval_coverage",
                                                  "mean_rule_power", "findings_with_all_unit_numbers")})
print("integrity", {k: v for k, v in b["integrity"].items() if k != "receipt_markers"})
a = json.loads(Path(sys.argv[2]).read_text())
print("audit", {k: a[k] for k in ("ledger_events", "ledger_chain_intact", "verdicts", "run_problems")})
print("audit protocol_rules", a["protocol_rules"])
EOF
