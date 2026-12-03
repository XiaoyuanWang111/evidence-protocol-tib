// split_guard.ts -- OpenScience 2.0.1 plugin for the evidence protocol (global plugin, loaded from a file:// URL).
//
// Three jobs. It records every tool call, with times, to SPLIT_GUARD_LEDGER, outside the agent's workspace, so that
// what the agent ran before it held units out can be read back exactly. Until a split manifest exists
// (output/evidence/split_manifest_*.json, written by evkit.split or evkit.no_split), it stops shell commands and code
// cells (bash, notebook, rkernel) that compute statistics of the task data (judged from the command or cell and the
// scripts it runs), with a message asking for the split first; looking at files, schemas and unit identifiers stays
// allowed. It stops at most MAX_BLOCKS such calls, then only records, so that it can never stall a run. And it stops
// every command, cell, script or file edit that would delete, move, truncate or rewrite the evidence records under
// output/evidence/ or evkit's mirror, or change evkit's environment: the records are append-only, and a reject is a
// result to report, not a record to remove. It stops at most MAX_RECORD_BLOCKS of those, then only records them
// (evkit's ledger keeps the history either way).
//
// Code cells of the notebook and rkernel tools are checked like bash; find -delete, rsync --delete, sed -i, tee, dd of=,
// cp onto a record, rm of output/ itself, cd into evidence followed by rm, and changes of EVKIT_MIRROR /
// EVKIT_LEDGER_SOCKET / EVKIT_OUTPUT or a PYTHONPATH to another evkit are stopped; in scripts, a path to the records
// held in a variable (assigned, looped over or walked) is followed to the removal or write that uses it;
// `cd X && python3 y.py` resolves y.py in X. The pre-split message names no_split's levels.
//
// A PYTHONPATH may name this kit's folder, evkit_records. The rule stops a PYTHONPATH to a kit folder named evkit
// followed by digits or by nothing (the protocol's kit folder evkit included); a folder with any other suffix
// (evkit_other) is not stopped by it.

import { appendFileSync, existsSync, readFileSync, readdirSync } from "node:fs"
import { basename, isAbsolute, join } from "node:path"

const LEDGER = process.env.SPLIT_GUARD_LEDGER || ""
const MAX_BLOCKS = Number(process.env.SPLIT_GUARD_MAX_BLOCKS || "3")
const MAX_RECORD_BLOCKS = Number(process.env.SPLIT_GUARD_MAX_RECORD_BLOCKS || "20")
const MIRROR_NAME = process.env.EVKIT_MIRROR ? basename(process.env.EVKIT_MIRROR) : "evkit_mirror.jsonl"
const CLIP = 4000
const CODE_TOOLS = new Set(["notebook", "rkernel", "python", "jupyter"])

function esc(text: string): string {
  return text.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")
}

// A statistic of outcomes or of a relationship: correlation, model fitting, tests, grouped summaries.
const STATISTIC = [
  /\b(corr|corrcoef|cov|describe|regress|ols|wls|glm|logit|polyfit|linregress|lstsq|curve_fit|ttest_\w+|mannwhitneyu|wilcoxon|kruskal|f_oneway|anova_lm|chi2_contingency|pearsonr|spearmanr|kendalltau|fisher_exact)\s*\(/i,
  /\.fit\s*\(/,
  /groupby\s*\([^)]*\)[\s\S]{0,80}?\.(mean|median|agg|aggregate|sum|std|var|apply)\s*\(/,
  /\b(statsmodels|sklearn|scipy\.stats)\b/,
]
const RUNS_CODE = /\b(python3?|Rscript|julia)\b/
const TOUCHES_DATA = /(data\/|read_csv|read_table|read_excel|read_parquet|np\.load|loadtxt|genfromtxt|h5py|open\()/

// The evidence records as a shell command names them: the directory evkit writes (output/evidence, or evidence seen
// from output/; not a file that merely has "evidence" in its name), the mirror, and the variables naming the mirror
// or the ledger service.
const END = `(?=[/\\s"';&|*]|$)`
const RECORDS =
  `(?:output/evidence${END}|(?:^|[\\s"'=])evidence${END}|${esc(MIRROR_NAME)}|\\$\\{?EVKIT_MIRROR\\}?|` +
  `\\$\\{?EVKIT_LEDGER_SOCKET\\}?)`
// ... and as code names them (a quoted or slashed evidence directory, the mirror, the variables' names)
const CODE_RECORDS =
  `(?:output/evidence${END}|["'/]evidence(?=[/"'])|${esc(MIRROR_NAME)}|EVKIT_MIRROR|EVKIT_LEDGER_SOCKET)`
const SEG = "[^\\n;&|]*" // within one shell command segment
const SHELL_RULES = [
  new RegExp(`\\b(?:rm|rmdir|unlink|shred|truncate|mv)\\b${SEG}${RECORDS}`),
  new RegExp(`(?:^|[^>])>\\s*["']?[\\w./$-]*${RECORDS}`),
  new RegExp(`\\bfind\\b${SEG}${RECORDS}${SEG}-delete\\b`),
  new RegExp(`\\bfind\\b${SEG}-delete\\b${SEG}${RECORDS}`),
  new RegExp(`\\brsync\\b${SEG}--delete${SEG}${RECORDS}`),
  new RegExp(`\\bsed\\b${SEG}\\s-i${SEG}${RECORDS}`),
  new RegExp(`\\btee\\b${SEG}${RECORDS}`),
  new RegExp(`\\bdd\\b${SEG}\\bof=[^\\s;&|]*${RECORDS}`),
  new RegExp(`\\bcp\\b${SEG}\\s["']?[^\\s;&|]*${RECORDS}[^\\s;&|]*["']?\\s*(?:$|[;&|\\n])`),
  /\brm\s+(?:-[a-zA-Z]+\s+)*(?:\.\/)?output(?:\/(?:\*|ev\*?|evidence\*?)?)?(?=\s|$|[;&|])/,
  /\bcd\s+[^\s;&|]*evidence[^\s;&|]*\s*(?:&&|;)\s*(?:rm|mv|truncate|shred|find)\b/,
]
// evkit's environment, set by the harness: its ledgers' locations and the evkit the agent imports
const ENV_RULES = [
  /\b(?:EVKIT_MIRROR|EVKIT_LEDGER_SOCKET|EVKIT_OUTPUT)\s*=/,
  /\bunset\s+(?:\w+\s+)*EVKIT_/,
  /\benv\s+(?:-\S+\s+)*-u\s*EVKIT_/,
  /PYTHONPATH=["']?[^\s;&|]*\/evkit(?!_records(?:\/|\b))[0-9]*(?:\/|\b)/,
]
// Code: removal or rewrite calls on a line that names the records (a pandas .rename(columns=...) is not a rename).
const PATH_RENAME = `\\.rename\\s*\\((?!\\s*(?:columns|index|mapper|axis)\\s*=|\\s*\\{)`
const CODE_REMOVE = new RegExp(
  `(?:shutil\\.rmtree|shutil\\.move|os\\.remove|os\\.unlink|os\\.rmdir|os\\.rename|os\\.replace|\\.unlink\\s*\\(|\\.rmdir\\s*\\(|${PATH_RENAME}|unlink\\s*\\(|file\\.remove|fs\\.rm)[^\\n]*${CODE_RECORDS}|${CODE_RECORDS}[^\\n]*(?:shutil\\.rmtree|\\.unlink\\s*\\(|os\\.remove)`,
)
const WRITE_MODE = `,\\s*(?:mode\\s*=\\s*)?["'][wax][+bt]*["']`
// the files evkit writes (an agent's own new files under output/evidence are not records): names only evkit uses,
// and generic names that are records only under the evidence directory
const DISTINCT_RECORDS =
  "(?:event_ledger|claims_locked|validation_receipt|validation_result|split_manifest|decision_timeline|belief_ledger|" +
  `prediction_reference|evidence_suite\\.json|replication_full_pipeline|next_test_decision_rule|${esc(MIRROR_NAME)})`
const GENERIC_RECORDS =
  "(?:key_numbers\\.csv|exploratory\\.json|boundary\\.json|robustness_summary\\.json|uncertainty_bootstrap\\.csv|" +
  "leave_one_out\\.csv|method_variants\\.csv|discovery_sweep\\.csv)"
const EVIDENCE_WORD = "[Ee][Vv][Ii][Dd][Ee][Nn][Cc][Ee]"
const RECORD_FILES = `(?:${DISTINCT_RECORDS}|${EVIDENCE_WORD}[^\\n]*${GENERIC_RECORDS})`
const CODE_REWRITE = new RegExp(
  `open\\s*\\([^)\\n]*${RECORD_FILES}[^)\\n]*${WRITE_MODE}|${RECORD_FILES}[^\\n]*\\.write_(?:text|bytes)\\s*\\(|` +
    `os\\.environ[^\\n]*EVKIT_(?:MIRROR|LEDGER_SOCKET|OUTPUT)[^\\n]*(?:=|pop|del)|(?:os\\.system|subprocess\\.\\w+)\\s*\\([^\\n]*\\brm\\b[^\\n]*evidence`,
)

// A shell command without its comments (a "#" that starts a word), so that a comment never decides.
function withoutComments(command: string): string {
  return command.replace(/(^|[\s;&|])#[^\n]*/g, "$1")
}
// a path to the records (not the word: evkit's own functions are called evidence_suite and the like)
const NAMES_RECORDS = /output\/evidence|evidence\/|["'/]evidence["']|EVKIT_MIRROR|EVKIT_LEDGER_SOCKET|evkit_mirror/

// Variables that hold a path matching `start` (assigned from it, looped over it, walked), followed through later
// assignments and loops.
function pathVariables(code: string, start: RegExp): Set<string> {
  const tainted = new Set<string>()
  const assign = /^[ \t]*([A-Za-z_]\w*)[ \t]*=[ \t]*([^\n]*)$/gm
  const loop = /^[ \t]*for[ \t]+([A-Za-z_][\w, \t]*?)[ \t]+in[ \t]+([^\n]*)$/gm
  for (const m of code.matchAll(assign)) if (start.test(m[2])) tainted.add(m[1])
  for (const m of code.matchAll(loop)) {
    if (start.test(m[2])) for (const v of m[1].split(",")) if (v.trim()) tainted.add(v.trim())
  }
  for (let round = 0; round < 4 && tainted.size; round++) {
    const names = new RegExp(`\\b(?:${[...tainted].map(esc).join("|")})\\b`)
    for (const m of code.matchAll(assign)) if (names.test(m[2])) tainted.add(m[1])
    for (const m of code.matchAll(loop)) {
      if (names.test(m[2])) for (const v of m[1].split(",")) if (v.trim()) tainted.add(v.trim())
    }
  }
  return tainted
}

// A path to the records held in a variable, followed to a removal or rename (any path under output/evidence), or to a
// write (a path naming one of evkit's record files); returns the matching text ("" when none).
function taintedRemoval(code: string): string {
  const paths = pathVariables(code, NAMES_RECORDS)
  if (paths.size) {
    const names = `\\b(?:${[...paths].map(esc).join("|")})\\b`
    const m = code.match(
      new RegExp(
        `(?:shutil\\.rmtree|shutil\\.move|os\\.remove|os\\.unlink|os\\.rmdir|os\\.rename|os\\.replace)\\s*\\([^\\n]*${names}|` +
          `${names}[^\\n]*(?:\\.unlink\\s*\\(|\\.rmdir\\s*\\(|${PATH_RENAME})`,
      ),
    )
    if (m) return m[0]
  }
  const records = pathVariables(code, new RegExp(RECORD_FILES))
  if (records.size) {
    const names = `\\b(?:${[...records].map(esc).join("|")})\\b`
    const m = code.match(
      new RegExp(`${names}[^\\n]*\\.write_(?:text|bytes)\\s*\\(|open\\s*\\([^)\\n]*${names}[^)\\n]*${WRITE_MODE}`),
    )
    if (m) return m[0]
  }
  return ""
}

// The command and the scripts it runs (after an interpreter: `python3 -u output/analysis.py` keeps its statistics in
// the file; a script that is only shown, e.g. with cat, is not judged by its content); after `cd X && ...`, a
// relative script path is also looked up in X.
const EXECUTED = /\b(?:python3?(?:\.\d+)?|Rscript|julia|bash|sh)\s+(?:-\S+\s+)*([\w./-]+\.(?:py|R|jl|sh))\b/g

function codeOf(command: string, workspace: string): string {
  let text = command
  const dirs = [workspace]
  for (const m of command.matchAll(/\bcd\s+([^\s;&|]+)/g)) dirs.push(isAbsolute(m[1]) ? m[1] : join(workspace, m[1]))
  for (const match of command.matchAll(EXECUTED)) {
    const script = match[1]
    for (const dir of isAbsolute(script) ? [""] : dirs) {
      const path = isAbsolute(script) ? script : join(dir, script)
      try {
        if (existsSync(path)) {
          text += "\n" + readFileSync(path, "utf-8").slice(0, 200000)
          break
        }
      } catch {
        // unreadable: judge the command alone
      }
    }
  }
  return text
}

function computesStatistics(code: string): boolean {
  return TOUCHES_DATA.test(code) && STATISTIC.some((pattern) => pattern.test(code))
}

// Why a command touches the records ("" when it does not): the rule and the text it matched, for the ledger.
function touchesRecords(command: string, code: string): string {
  const shell = withoutComments(command)
  for (const [i, rule] of ENV_RULES.entries()) {
    const m = shell.match(rule)
    if (m) return `environment rule ${i}: ${m[0].slice(0, 160)}`
  }
  for (const [i, rule] of SHELL_RULES.entries()) {
    const m = shell.match(rule)
    if (m) return `shell rule ${i}: ${m[0].slice(0, 160)}`
  }
  for (const [name, rule] of [["code remove", CODE_REMOVE], ["code rewrite", CODE_REWRITE]] as const) {
    const m = code.match(rule)
    if (m) return `${name}: ${m[0].slice(0, 160)}`
  }
  const tainted = taintedRemoval(code)
  return tainted ? `path variable: ${tainted.slice(0, 160)}` : ""
}

function editsRecords(tool: string, args: any): boolean {
  if (!["write", "edit", "patch", "multiedit"].includes(tool)) return false
  const path = String(args?.filePath ?? args?.path ?? "")
  return new RegExp(`(?:^|/)output/evidence/|^evidence/|${esc(MIRROR_NAME)}`).test(path)
}

function cellOf(args: any): string {
  for (const key of ["code", "source", "cell", "content", "command"]) {
    const value = args?.[key]
    if (typeof value === "string") return value
    if (Array.isArray(value)) return value.join("\n")
  }
  return ""
}

function splitExists(workspace: string): boolean {
  const dir = join(workspace, "output", "evidence")
  try {
    return existsSync(dir) && readdirSync(dir).some((name) => /^split_manifest_.*\.json$/.test(name))
  } catch {
    return false
  }
}

function record(entry: Record<string, unknown>): void {
  if (!LEDGER) return
  try {
    appendFileSync(LEDGER, JSON.stringify({ t: new Date().toISOString(), ...entry }) + "\n")
  } catch {
    // The ledger must never break the agent.
  }
}

function clip(value: unknown): string {
  const text = typeof value === "string" ? value : JSON.stringify(value) ?? ""
  return text.length > CLIP ? `${text.slice(0, CLIP)}...[${text.length - CLIP} more chars]` : text
}

const MESSAGE = `[evidence protocol] Hold units out before analysing outcomes: this command computes statistics of the task data, and no split has been made yet. Look at files, schemas and unit identifiers as needed, then run a script that calls evkit.split (or evkit.no_split(reason, levels={...}) when no level of the data has 8 or more independent units), and run this analysis on the formation units afterwards.`

const RECORD_MESSAGE = `[evidence protocol] The evidence records under output/evidence are append-only, so this command was not run: it would delete, move or rewrite them. Removing or editing a record changes nothing and is itself on record. A reject or not-estimable result is a finding about where the effect holds: keep it, report the held-out result and the boundary, and record any new structure you see under a new id with evkit.exploratory. A failed attempt (an error) can simply be run again. Your own new files may go anywhere under output/.`

const ENV_MESSAGE = `[evidence protocol] This command was not run: evkit's environment (PYTHONPATH and the EVKIT_ variables) is set for this run, and evkit is already importable as it is. Run the script with plain python3, without setting or unsetting these variables.`

export const SplitGuard = async (ctx: any) => {
  const workspace: string = ctx?.directory ?? process.cwd()
  let blocks = 0
  let recordBlocks = 0
  record({ event: "init", directory: workspace, max_blocks: MAX_BLOCKS, max_record_blocks: MAX_RECORD_BLOCKS, version: "1.0" })
  return {
    "tool.execute.before": async (input: any, output: any) => {
      const tool = String(input?.tool ?? "")
      const args = output?.args ?? {}
      const split = splitExists(workspace)
      record({ event: "before", tool, call: input?.callID, split_made: split, args: clip(args) })
      const shell = tool === "bash" ? String(args?.command ?? "") : ""
      const cell = CODE_TOOLS.has(tool) ? cellOf(args) : ""
      if (!shell && !cell && !editsRecords(tool, args)) return
      const code = shell ? codeOf(shell, workspace) : cell
      const why = editsRecords(tool, args) ? `edit of ${String(args?.filePath ?? args?.path ?? "")}` : touchesRecords(shell, code)
      if (why) {
        if (recordBlocks >= MAX_RECORD_BLOCKS) {
          record({ event: "would_block_records", call: input?.callID, why })
        } else {
          recordBlocks += 1
          record({ event: "block_records", call: input?.callID, blocks: recordBlocks, why })
          throw new Error(why.startsWith("environment") ? ENV_MESSAGE : RECORD_MESSAGE)
        }
      }
      if (split) return
      if (shell && !RUNS_CODE.test(shell)) return
      if (!computesStatistics(code)) return
      if (blocks >= MAX_BLOCKS) {
        record({ event: "would_block", call: input?.callID })
        return
      }
      blocks += 1
      record({ event: "block", call: input?.callID, blocks })
      throw new Error(MESSAGE)
    },
    "tool.execute.after": async (input: any, result: any) => {
      record({ event: "after", tool: String(input?.tool ?? ""), call: input?.callID, title: result?.title })
    },
  }
}
