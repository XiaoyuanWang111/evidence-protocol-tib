// Test the kit folder a PYTHONPATH may name in split_guard.ts, and its pre-split message
// (node --experimental-strip-types test_split_guard_kit_name.mjs <plugin>): a PYTHONPATH may name this kit's folder,
// evkit, while a kit folder named evkit followed by digits is evkit's environment and is stopped; the pre-split message
// names no_split's levels and threshold; the guard's first record says 1.0. test_split_guard.mjs runs the other guard
// tests.
import assert from "node:assert/strict"
import { mkdirSync, mkdtempSync, readFileSync, writeFileSync } from "node:fs"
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
for (const old of ["evkit7", "evkit1", "evkit2", "evkit99"]) {
  await assert.rejects(run(`PYTHONPATH=/srv/repo/code/kit/${old} python3 output/a.py`), /environment/, old)
}
mkdirSync(join(ws, "output", "evidence"), { recursive: true })
writeFileSync(join(ws, "output", "evidence", "split_manifest_main.json"), "{}")
await run("PYTHONPATH=/srv/repo/code/kit/evkit python3 output/a.py")
await run("PYTHONPATH=/srv/repo/code/kit/evkit/:$PYTHONPATH python3 output/a.py")
const events = readFileSync(process.env.SPLIT_GUARD_LEDGER, "utf-8").trim().split("\n").map((line) => JSON.parse(line))
assert.equal(events[0].event, "init")
assert.equal(events[0].version, "1.0")
assert.equal(events.filter((e) => e.event === "block_records").length, 4)
console.log("split guard kit-name tests passed")
