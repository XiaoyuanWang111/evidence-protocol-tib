// Test the kit folder a PYTHONPATH may name in split_guard.ts, and its pre-split message
// (node --experimental-strip-types test_split_guard_kit_name.mjs <plugin>): the pre-split message names no_split's
// levels and threshold; a PYTHONPATH may name this kit's folder, evkit_records, while evkit (the protocol's kit folder)
// and every other kit folder named evkit followed by digits are stopped; the rule matches only such names, so a folder
// with another suffix (evkit_other) is not stopped by it. The guard's first record says 1.0, and the records stay
// protected. test_split_guard.mjs runs the other guard tests.
import assert from "node:assert/strict"
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs"
import { tmpdir } from "node:os"
import { join } from "node:path"
import { pathToFileURL } from "node:url"

const ws = mkdtempSync(join(tmpdir(), "guard-kit-name-"))
process.env.SPLIT_GUARD_LEDGER = join(ws, "ledger.jsonl")
const { SplitGuard } = await import(pathToFileURL(process.argv[2]).href)
const hooks = await SplitGuard({ directory: ws })
const run = (command) => hooks["tool.execute.before"]({ tool: "bash", callID: command.slice(0, 30) }, { args: { command } })

await assert.rejects(
  run(`python3 -c "import pandas as pd; d = pd.read_csv('data/x.csv'); print(d.corr())"`),
  /evkit\.no_split\(reason, levels=\{\.\.\.\}\) when no level of the data has 8 or more independent units/,
)
mkdirSync(join(ws, "output", "evidence"), { recursive: true })
writeFileSync(join(ws, "output", "evidence", "split_manifest_main.json"), "{}")
const T = "/srv/repo/code/kit"
for (const old of ["evkit", "evkit7", "evkit1", "evkit2", "evkit99", "evkit8", "evkit9", "evkit10"]) {
  await assert.rejects(run(`PYTHONPATH=${T}/${old} python3 output/a.py`), /environment/, old)
  await assert.rejects(run(`PYTHONPATH=${T}/${old}/:$PYTHONPATH python3 output/a.py`), /environment/, old + "/")
}
await run(`PYTHONPATH=${T}/evkit_records python3 output/a.py`)
await run(`PYTHONPATH=${T}/evkit_records/:$PYTHONPATH python3 output/a.py`)
await run(`PYTHONPATH="${T}/evkit_records" python3 output/a.py`)
await run(`PYTHONPATH=${T}/evkit_other python3 output/a.py`)  // not stopped: the rule matches names ending in digits only
await run(`cat ${T}/evkit_records/evkit.py | head -50`)
await run(`cat ${T}/evkit/evkit.py | head -50`)  // reading any kit file stays allowed
await assert.rejects(run("rm -rf output/evidence && echo removed"), /append-only/)
const events = readFileSync(process.env.SPLIT_GUARD_LEDGER, "utf-8").trim().split("\n").map((line) => JSON.parse(line))
assert.equal(events[0].event, "init")
assert.equal(events[0].version, "1.0")
assert.equal(events.filter((e) => e.event === "block_records").length, 17)  // 16 environment stops and the rm (limit 20)
assert.equal(events.filter((e) => e.event === "would_block_records").length, 0)
const src = readFileSync(process.argv[2], "utf-8")
assert.ok(src.includes("evkit(?!_records(?:\\/|\\b))[0-9]*(?:\\/|\\b)"), "the PYTHONPATH rule names evkit_records")
rmSync(ws, { recursive: true, force: true })
console.log("split guard kit-name tests passed")
