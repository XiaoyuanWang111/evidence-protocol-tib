#!/usr/bin/env bash
# run_one.sh -- one run of one system on one TruthInsightBench task.
#
#   bash run_one.sh <system> <task_id> <seed> [model] [port] [timeout_s]
#
# <system> is baseline, protocol or final (a longer name that starts with one of the three runs as that system and
# gets its own run folder):
#   baseline   the benchmark's OpenScience adapter with the served context registered (adapter/openscience_baseline.py)
#   protocol   the evidence protocol: protocol text, kit, split guard, the added phases (adapter/openscience_protocol.py
#              with kit/evkit/)
#   final      the protocol whose kit also writes the records line (adapter/openscience_final.py with
#              kit/evkit_records/)
#
# The script finds the code from its own location. Everything outside this repository comes from the environment:
#   TIB_DIR           the TruthInsightBench checkout; its agents/ folder holds run_command.py
#   AGENT_PYTHON_ENV   the Python environment of the agent's analysis code (a prefix with bin/python)
#   OPENSCIENCE_HOME   the OpenScience 2.0.1 package folder (bin/openscience inside)
#   RUNS_DIR           where runs are written: $RUNS_DIR/<system>/<task_id>/s<seed>
#   LEDGERS_DIR        where the ledger service writes: $LEDGERS_DIR/<system>/<task_id>/s<seed>.jsonl
#                      (protocol and final only; keep it where the agent's user cannot write)
#   REDACT_SECRET_FILE optional: a file that holds a secret, for example an access token. After the run
#                      every occurrence of it in the run's files is replaced by <redacted>.
#   REF_PACK           optional, default 0: 1 gives the referee domain notes.
# The model is expected at an OpenAI-compatible endpoint on 127.0.0.1:<port> (default 8700). A proxy for other
# traffic, if the site needs one, is the caller's to export (HTTPS_PROXY, HTTP_PROXY).
#
# For protocol and final, the run's ledger service starts before the agent and runs as the caller, not as the
# agent's user: its copy of the ledger is the record the agent cannot rewrite. After the run the audit compares the
# run's records with it and writes <run root>/evkit_audit.json, one verdict per finding.
#
# What every system gets, the baseline included:
# - Its own random user id, umask 077 and a TMPDIR inside the run. Agents that shared one user id read and overwrote
#   each other's files in a shared temporary directory. Just before the agent starts, a root step gives the run root
#   to this run's agent group with mode 750, so no other agent can enter it while the run is in progress (the
#   benchmark creates it 755 with readable data files, which let any agent read another run's data by path).
#   This part needs root (setpriv).
# - The OpenScience binary on PATH. Agents look for their own command line tool; when it was not on PATH they
#   searched the whole file system for it.
# - A 30-minute default timeout for the agent's shell commands. OpenScience 2.0.1 has none, and one search over a
#   large shared file tree held a run until its time limit.
# - OPENSCIENCE_PERMISSION allowing directories outside the workspace and denying repeated identical calls.
#   OpenScience 2.0.1 asks for permission in both cases, and unattended that prompt waits until the run times out.
#   Downloads of language servers are off. Runs that never reach a prompt behave as without these settings.
# - A registered context of 262,144 tokens and an output limit of 32,768 tokens (OpenScience assumes 32,768 and
#   8,192 for a locally served model).
set -u
SYSTEM=${1:?system}; TASK=${2:?task id}; SEED=${3:?seed}
MODEL=${4:-DeepSeek-V4-Flash}; PORT=${5:-8700}; TIMEOUT=${6:-0}
CODE=$(cd "$(dirname "$0")/.." && pwd)
TIB=${TIB_DIR:?TIB_DIR}
E=${AGENT_PYTHON_ENV:?AGENT_PYTHON_ENV}
OS_HOME=${OPENSCIENCE_HOME:?OPENSCIENCE_HOME}
RUNS=${RUNS_DIR:?RUNS_DIR}
RR=$RUNS/$SYSTEM/$TASK/s$SEED
case "$SYSTEM" in
  final*) KIND=final ;;
  protocol*) KIND=protocol ;;
  baseline*) KIND=baseline ;;
  *) echo "unknown system $SYSTEM (baseline, protocol or final)" >&2; exit 2 ;;
esac
mkdir -p "$(dirname "$RR")"
chmod 711 "$RUNS" "$RUNS/$SYSTEM" "$(dirname "$RR")" 2>/dev/null
export NO_PROXY=127.0.0.1,localhost no_proxy=127.0.0.1,localhost
export TIB_MODEL_BASE_URL=http://127.0.0.1:$PORT/v1 TIB_MODEL_API_KEY=local
export TIB_OPENSCIENCE_BIN=$OS_HOME/bin/openscience
PROTO=severity
SOCK=""
KIT=$CODE/kit/evkit
[[ "$KIND" == final ]] && KIT=$CODE/kit/evkit_records
if [[ "$KIND" == protocol || "$KIND" == final ]]; then  # the run's ledger service, beside the agent
  LD=${LEDGERS_DIR:?LEDGERS_DIR}/$SYSTEM/$TASK
  mkdir -p "$LD" && chmod 700 "$LEDGERS_DIR"
  SOCK="evkit-$(python3 -c 'import secrets; print(secrets.token_hex(12))')"
  python3 "$KIT/evkit_ledgerd.py" --socket "$SOCK" --out "$LD/s$SEED.jsonl" > "$LD/s$SEED.service.log" 2>&1 &
  LPID=$!
  trap 'kill "$LPID" 2>/dev/null' EXIT  # never left running after this run
  for _ in $(seq 1 50); do grep -q "ledger service on" "$LD/s$SEED.service.log" 2>/dev/null && break; sleep 0.2; done
  grep -q "ledger service on" "$LD/s$SEED.service.log" || { echo "evkit ledger service did not start" >&2; kill $LPID; exit 3; }
fi
export EVK_LEDGER_SOCKET_FOR_RUN="$SOCK"
CMD=$(python3 - "$E" "$CODE" "$OS_HOME" "$MODEL" "$KIND" "${REF_PACK:-0}" "$PROTO" << 'PY'
import json, os, sys
env, code, openscience, model, kind, ref_pack, proto = sys.argv[1:8]
permission = json.dumps({"external_directory": "allow", "doom_loop": "deny"}, separators=(",", ":"))
common = [f"OPENSCIENCE_PERMISSION={permission}", "OPENSCIENCE_DISABLE_LSP_DOWNLOAD=1",
          "OPENSCIENCE_EXPERIMENTAL_BASH_DEFAULT_TIMEOUT_MS=1800000"]
CTX = ["OS_CONTEXT_LIMIT=262144", "OS_OUTPUT_LIMIT=32768"]
if kind == "final":
    adapter = f"{code}/adapter/openscience_final.py"
    extra = ["REF_MODE=combo", f"REF_PACK={ref_pack}", f"REF_PROTOCOL={proto}",
             f"REF_SCRIPT={code}/referee/referee.py", f"EVKIT_DIR={code}/kit/evkit_records",
             f"EVKIT_PROTOCOL={code}/kit/evkit_records/EVIDENCE_PROTOCOL.md", "EVK_DISCOVERY=1",
             f"EVKIT_LEDGER_SOCKET={os.environ.get('EVK_LEDGER_SOCKET_FOR_RUN', '')}", *CTX]
elif kind == "protocol":
    adapter = f"{code}/adapter/openscience_protocol.py"
    extra = ["REF_MODE=combo", f"REF_PACK={ref_pack}", f"REF_PROTOCOL={proto}",
             f"REF_SCRIPT={code}/referee/referee.py", f"EVKIT_DIR={code}/kit/evkit",
             f"EVKIT_PROTOCOL={code}/kit/evkit/EVIDENCE_PROTOCOL.md", "EVK_DISCOVERY=1",
             f"EVKIT_LEDGER_SOCKET={os.environ.get('EVK_LEDGER_SOCKET_FOR_RUN', '')}", *CTX]
else:
    adapter = f"{code}/adapter/openscience_baseline.py"
    extra = ["OS_CONTEXT_LIMIT=262144", "OS_OUTPUT_LIMIT=32768"]
uid = 100000 + int.from_bytes(os.urandom(4), "big") % 900000  # this run's own agent user
print(f"agent uid {uid}", file=sys.stderr)
print(json.dumps([  # root step first: the run root belongs to this run's agent group, 750, before setpriv
    "sh", "-c", 'chgrp "+$1" "$2" && chmod 750 "$2" && shift 2 && exec "$@"', "sh", str(uid), "{run_root}",
    "setpriv", f"--reuid={uid}", f"--regid={uid}", "--clear-groups",
    "sh", "-c", 'umask 077; exec "$@"', "sh",
    "env", "-u", "LD_LIBRARY_PATH", f"PATH={env}/bin:{openscience}/bin:/usr/local/bin:/usr/bin:/bin", "HOME={run_root}/runtime",
    "TMPDIR={run_root}/runtime", "USER=agent", "LOGNAME=agent",
    *common, *extra,
    f"{env}/bin/python", adapter,
    "--workspace", "{workspace}", "--prompt-file", "{prompt}", "--model", model,
    "--runtime-root", "{run_root}/runtime",
]))
PY
)
cd "$TIB/agents" || exit 1
echo "$(date -u +%FT%TZ) run_one system=$SYSTEM kind=$KIND protocol=$PROTO ref_pack=${REF_PACK:-0} task=$TASK seed=$SEED model=$MODEL port=$PORT timeout=$TIMEOUT"
env -u LD_LIBRARY_PATH /usr/bin/python3 run_command.py --task-id "$TASK" --agent-id openscience \
  --harness OpenScience --harness-version 2.0.1 --model "$MODEL" --run-root "$RR" \
  --timeout-seconds "$TIMEOUT" --prepare-container-io --command-json "$CMD"
rc=$?
if [ -n "$SOCK" ]; then  # stop the ledger service, then the audit of the run's records
  kill "$LPID" 2>/dev/null
  python3 "$KIT/evkit_audit.py" --run-root "$RR" --ledger "$LD/s$SEED.jsonl" || echo "evkit audit failed"
fi
if [ -n "${REDACT_SECRET_FILE:-}" ]; then
python3 - "$RR" "$REDACT_SECRET_FILE" << 'PY'
import os, sys
root = sys.argv[1]
with open(sys.argv[2], "rb") as f:
    token = f.read().strip()
for d, _, files in os.walk(root):
    for name in files:
        p = os.path.join(d, name)
        try:
            data = open(p, "rb").read()
        except OSError:
            continue
        if token and token in data:
            open(p, "wb").write(data.replace(token, b"<redacted>"))
PY
fi
echo "$(date -u +%FT%TZ) run_one done rc=$rc run_root=$RR"
exit $rc
