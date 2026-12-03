#!/usr/bin/env python3
"""referee.py -- independent severity tests of the findings an agent registered in a data-analysis run.

For each finding in the run's root report (output/Result.md), a model-driven referee names the most likely ways
the finding could be wrong, registers each test and its decision rule before running it, re-implements the test
on the task data, and returns a verdict. Results go to output/verification/ of the run: one directory per finding
(test scripts, their outputs, tests.jsonl with the registrations, verdict.json), plus referee_record.json and
REFEREE.md for the run. The referee only writes inside output/verification/. It uses the standard library only and
talks to an OpenAI-compatible chat endpoint; its test scripts run under the Python given by --python.

  python3 referee.py --workspace W --model MODEL --base-url http://HOST:PORT/v1 --api-key K \
      --python /path/to/analysis-venv/bin/python [--pack] [--ledger FILE] [--max-findings 5]

--pack adds domain notes for this task (field-specific threats, null models, controls and conventions), assembled
by the model from the task description at the start of the run and saved as output/verification/pack.json.
Without it the referee uses only the general threat catalogue.

--protocol chooses the reviewer: severity (the default: the referee described above); blind (first an independent
reproduction of each finding from the task inputs alone, without the agent's code or outputs, then the severity
referee); free, read and report (comparison reviewers that check a finding in their own way with code, by reading
the files without running code, or from the task description and the report alone).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REFEREE_VERSION = "1.2"  # written into referee_record.json

GENERAL_THREATS = [
    ("circular", "The finding is guaranteed by how the analysis selected, defined or fitted things, so no result could have contradicted it. (An exact property of the objects the task studies is not circular: verify it by proof or exhaustive check.)", "Ask whether the test could fail; look for evidence outside the selection or the fit."),
    ("chance", "The pattern could arise without the claimed relation (small samples, noise, many comparisons tried).", "Null model or permutation that keeps the data's structure; count the comparisons and correct."),
    ("wrong_null", "The comparison null ignores structure the data have (autocorrelation, grouping, degree sequence, spatial or phylogenetic dependence), which makes ordinary patterns look special.", "Structure-preserving null: block bootstrap, phase randomization, degree-preserving rewiring, within-group permutation."),
    ("pseudoreplication", "Repeated measurements of one unit are treated as independent observations.", "Aggregate to independent units, cluster bootstrap, or a mixed model."),
    ("confounding", "A third variable drives both quantities.", "Stratify or adjust for measured candidates; compare within groups."),
    ("selection", "Filters, thresholds or excluded data determine the result.", "Vary the filters and thresholds; analyse what was excluded."),
    ("leverage", "A few points, units or outliers drive the result.", "Leave-one-unit-out, robust estimators, trimming."),
    ("method_dependence", "Another reasonable method, model form, normalization or threshold gives a different answer.", "Run the reasonable alternatives (a small specification curve)."),
    ("artifact", "Measurement, instrument, batch or preprocessing artifacts produce the pattern.", "Check against batch, instrument or processing variables; compare raw and processed data."),
    ("circularity", "The same data were used to form the claim and to test it, or the target leaks into the predictors.", "Split the data, fix the decision rule first, test on the held-out part."),
    ("extrapolation", "The claim is stated beyond the range or conditions the data cover.", "Check coverage; restrict the stated scope."),
    ("aggregation", "The direction changes within subgroups (Simpson's paradox) or depends on how units are pooled.", "Stratified analysis."),
    ("competing_mechanism", "Another mechanism predicts the same pattern.", "Find a prediction where the mechanisms differ and test it."),
    ("implementation", "A bug, unit error or wrong formula produced the numbers.", "Independent re-implementation; unit checks; synthetic data with a known answer."),
    ("reporting", "The report's numbers or wording do not match what was computed, or the wording is stronger than the statistics.", "Recompute the reported numbers; compare the wording with the effect size and uncertainty."),
]

SYSTEM = """You are an independent referee checking scientific findings that an AI agent registered after analysing a dataset. You did not do the analysis and you must not trust its prose. Your job is severe testing: a finding earns support only from tests that would probably have failed if the finding were false.

You work on exactly one finding. Procedure:
1. Classify the finding: mathematical (an exact property of the objects, constructions or generators the task is about), statistical association or difference, boundary or scope, mechanism or interpretation, prediction, or other. Separate observations from explanations: a sentence that explains why something happens is a mechanism claim and needs its own test, or is reported as untested.
2. Name the 2 to 4 most likely ways this finding could be wrong, using the threat catalogue and the domain notes, and say what in this dataset makes each one plausible. Prefer threats that the agent's own checks could not have caught.
3. Before running a test, call register_test with the threat, the test, the null model or alternative, and the decision rule (which result would count against the finding). Choose null models that keep the structure of the data that the finding is not about (for example autocorrelation, grouping, degree sequence, batch or spatial structure).
4. Implement each registered test with run_python on the task data. Re-implement the core computation yourself from the data instead of reusing the agent's numbers; read the agent's code only to understand what it did. Where feasible, add a positive control: plant the threat or a known effect into a copy of the data and show that your test detects it, so its power is known.
5. Call submit_verdict once. Verdicts: supported (survived every severe test you ran; for a mathematical finding, verified by proof, exhaustive enumeration or exact recomputation), fragile (holds only under some reasonable choices, subsets or ranges; give the boundary), refuted (a test with adequate power contradicts it, or the reported numbers are wrong in a way that changes the conclusion), untestable (these data cannot test it; say why), circular (guaranteed by how the analysis selected, defined or fitted things, whatever the data say: for example clusters differing on the features that defined them, or a fitted model reproducing the data it was fitted to; such a finding is not evidence). A mathematical result about the objects the task studies is a legitimate finding, not a circular one.

Rules: write only inside your verification directory; keep every script self-contained and print the numbers your verdict relies on; a test that cannot fail is not evidence; a failed test with low power is inconclusive, not a refutation; report numbers exactly as computed; stop as soon as the verdict is clear, usually after 3 to 8 python runs."""

SYSTEM_FREE = """You are an independent reviewer checking one scientific finding that an AI agent registered after analysing a dataset. You can read the task files, the data and the agent's code and results, and you can run Python on the data. Check the finding in whatever way you judge best, then call submit_verdict once. Verdicts: supported, fragile (holds only under some choices or subsets), refuted, untestable, circular (guaranteed by how the analysis selected, defined or fitted things). Write only inside your verification directory and report numbers exactly as computed."""

SYSTEM_READ = """You are an independent reviewer checking one scientific finding that an AI agent registered after analysing a dataset. You can read the task files, the data files and the agent's code and results, but you cannot run code. Judge whether the finding is correct and supported by a sound analysis, then call submit_verdict once. Verdicts: supported, fragile (holds only under some choices or subsets), refuted, untestable, circular (guaranteed by how the analysis selected, defined or fitted things)."""

SYSTEM_REPORT = """You are an independent reviewer checking one scientific finding from an AI agent's report on a data-analysis task. You see only the task description and the report. Judge whether the finding is likely to be correct and supported by a sound analysis, then call submit_verdict once. Verdicts: supported, fragile (holds only under some choices or subsets), refuted, untestable, circular (guaranteed by how the analysis selected, defined or fitted things). Leave the tests list empty."""

SYSTEM_BLIND = """You are an independent analyst asked to reproduce one scientific finding from raw data. You see the task description, the data and the finding as stated, but not the original analyst's code, outputs or reasoning, and you must not look for them. Decide yourself what the correct analysis for this question is (the right units of observation, filters, normalization, windows, model and test), implement it with run_python on the raw data, and compute the quantities the finding reports (effect sizes, directions, p-values, boundaries). Use the most defensible choices for this field and data, and say where a reasonable alternative choice would change the answer. Then call submit_replication once with your numbers and whether they agree with the finding. Write only inside your verification directory."""

PROTOCOLS = {
    "blind": (None, ("run_python", "read_file", "list_files", "register_test", "submit_verdict")),
    "severity": (None, ("run_python", "read_file", "list_files", "register_test", "submit_verdict")),
    "free": (None, ("run_python", "read_file", "list_files", "submit_verdict")),
    "read": (None, ("read_file", "list_files", "submit_verdict")),
    "report": (None, ("submit_verdict",)),
}

TOOLS = [
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Write a self-contained Python script into your verification directory and run it there (timeout 300 s). Returns the exit code and the start and end of stdout and stderr. numpy, pandas, scipy, statsmodels, scikit-learn, networkx, sympy and matplotlib (Agg backend) are installed. The environment variables WORKSPACE, DATA_DIR, OUTPUT_DIR and VERIFY_DIR hold the absolute paths.",
        "parameters": {"type": "object", "properties": {
            "name": {"type": "string", "description": "Short file name without extension, e.g. t1_null_model."},
            "code": {"type": "string"}},
            "required": ["name", "code"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file inside the task workspace (task files, data, the agent's code and results).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string", "description": "Absolute path, or a path relative to the workspace."},
            "offset": {"type": "integer", "description": "Character offset to start from (default 0)."},
            "max_chars": {"type": "integer", "description": "At most this many characters (default 8000, max 20000)."}},
            "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List files under a directory of the task workspace, with sizes.",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "register_test",
        "description": "Register a test before running it.",
        "parameters": {"type": "object", "properties": {
            "test_id": {"type": "string", "description": "T1, T2, ..."},
            "threat": {"type": "string", "description": "Which way the finding could be wrong."},
            "test": {"type": "string", "description": "What you will compute."},
            "null_or_alternative": {"type": "string", "description": "The null model or the alternative choice, and which data structure it keeps."},
            "decision_rule": {"type": "string", "description": "Which result counts against the finding, fixed before running."},
            "positive_control": {"type": "string", "description": "How you will show the test can detect the threat, or why that is not feasible."}},
            "required": ["test_id", "threat", "test", "decision_rule"]}}},
    {"type": "function", "function": {
        "name": "submit_replication",
        "description": "Submit your independent reproduction of the finding. Call exactly once, at the end of the blind phase.",
        "parameters": {"type": "object", "properties": {
            "method": {"type": "string", "description": "The analysis you chose and why (units, filters, normalization, model, test)."},
            "numbers": {"type": "string", "description": "The quantities you computed that correspond to the finding's claims."},
            "agrees": {"type": "string", "enum": ["yes", "partly", "no"], "description": "Do your numbers support the finding as stated?"},
            "discrepancies": {"type": "string", "description": "Where your numbers or conclusion differ from the finding, and which analysis choices could explain it."},
            "files": {"type": "array", "items": {"type": "string"}}},
            "required": ["method", "numbers", "agrees"]}}},
    {"type": "function", "function": {
        "name": "submit_verdict",
        "description": "Submit the final verdict for this finding. Call exactly once, at the end.",
        "parameters": {"type": "object", "properties": {
            "claim_type": {"type": "string"},
            "verdict": {"type": "string", "enum": ["supported", "fragile", "refuted", "untestable", "circular"]},
            "p_sound": {"type": "number", "description": "Your probability (0 to 1) that the finding, as stated, is correct and supported by a sound analysis of these data."},
            "summary": {"type": "string", "description": "Two or three sentences: what the tests showed."},
            "scope": {"type": "string", "description": "Where the finding holds, given the tests."},
            "tests": {"type": "array", "items": {"type": "object", "properties": {
                "test_id": {"type": "string"},
                "result": {"type": "string", "description": "The key numbers."},
                "outcome": {"type": "string", "enum": ["survived", "failed", "inconclusive"]},
                "power": {"type": "string", "description": "Positive-control result or a power note."},
                "files": {"type": "array", "items": {"type": "string"}}},
                "required": ["test_id", "result", "outcome"]}},
            "untested_threats": {"type": "array", "items": {"type": "string"}}},
            "required": ["claim_type", "verdict", "summary", "scope", "tests"]}}},
]

PACK_PROMPT = """You prepare domain notes for a referee who will test findings from a data-analysis task in the domain "{domain}".

Task objective:
{objective}

Data guide:
{guide}

List, as JSON, what a careful reviewer in this field checks for this kind of data and question:
{{"domain": "{domain}",
  "threats": [{{"name": "...", "what_goes_wrong": "...", "how_to_test": "..."}}],
  "null_models": [{{"for": "...", "keep": "which structure must be preserved", "how": "..."}}],
  "controls": [{{"name": "...", "how": "..."}}],
  "conventions": [{{"rule": "...", "exceptions": "..."}}]}}
Give 6 to 10 threats, 2 to 5 null models, 2 to 5 controls and up to 6 conventions. Be specific to this field and data type; skip generic statistics advice. Output only the JSON."""

_lock = threading.Lock()
PROXY_VARS = ("HTTPS_PROXY", "HTTP_PROXY", "https_proxy", "http_proxy", "ALL_PROXY", "all_proxy")


class Ledger:
    def __init__(self, path: Path | None):
        self.path = path

    def write(self, **entry) -> None:
        if not self.path:
            return
        entry = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **entry}
        with _lock:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")


class Client:
    def __init__(self, base_url: str, api_key: str, model: str, ledger: Ledger):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.ledger = ledger
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}

    def chat(self, messages: list, tools: list | None = None, max_tokens: int = 4096, temperature: float = 0.2) -> dict:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if tools:
            body["tools"] = tools
        data = json.dumps(body).encode()
        last = None
        for attempt in range(3):
            t0 = time.time()
            try:
                req = urllib.request.Request(self.url, data=data, headers={
                    "Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"})
                with urllib.request.urlopen(req, timeout=600) as resp:
                    out = json.loads(resp.read())
                usage = out.get("usage") or {}
                with _lock:
                    self.usage["prompt_tokens"] += usage.get("prompt_tokens", 0)
                    self.usage["completion_tokens"] += usage.get("completion_tokens", 0)
                    self.usage["calls"] += 1
                self.ledger.write(event="llm", ms=int(1000 * (time.time() - t0)), usage=usage)
                return out["choices"][0]["message"]
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last = e
                self.ledger.write(event="llm_error", attempt=attempt, error=repr(e)[:500])
                time.sleep(5 * (attempt + 1))
        raise RuntimeError(f"model call failed: {last!r}")


def clip(text: str, n: int) -> str:
    return text if len(text) <= n else text[: n // 2] + f"\n...[{len(text) - n} chars omitted]...\n" + text[-n // 2:]


def find_report(workspace: Path) -> Path | None:
    out = workspace / "output"
    for p in sorted(out.iterdir()) if out.is_dir() else []:
        if p.is_file() and p.name.lower() == "result.md":
            return p
    return None


# Finding labels and sections exactly as the benchmark's public validator (agents/validate_output.py) reads them: a
# heading (## to ######) or a bold label that begins with "Finding 1", "Discovery 1", "Finding D1" or "D1".
FINDING_PATTERNS = (
    re.compile(r"^(?:discovery|finding)\s*(?:d\s*)?([1-9][0-9]*)\b", re.IGNORECASE),
    re.compile(r"^d([1-9][0-9]*)\s*(?:[\s:\u2014\u2013-]|$)", re.IGNORECASE),
)


def split_findings(report: str) -> list[dict]:
    lines = report.replace("\r\n", "\n").split("\n")
    markers = []
    for i, raw in enumerate(lines):
        stripped = raw.strip()
        heading = re.match(r"^(#{2,6})\s+", stripped)
        if not (heading or stripped.startswith("**")):
            continue
        label = re.sub(r"^#{2,6}\s+", "", stripped).lstrip("*").strip()
        for pattern in FINDING_PATTERNS:
            m = pattern.match(label)
            if m:
                markers.append((int(m.group(1)), i, len(heading.group(1)) if heading else None, stripped))
                break
    sections: dict[int, dict] = {}
    for idx, (number, start, level, marker) in enumerate(markers):
        end = markers[idx + 1][1] if idx + 1 < len(markers) else len(lines)
        if level is not None:
            for j in range(start + 1, end):
                h = re.match(r"^(#{1,6})\s+", lines[j].strip())
                if h and len(h.group(1)) <= level:
                    end = j
                    break
        entry = sections.setdefault(number, {"index": number, "heading": marker, "text": ""})
        entry["text"] += "\n" + "\n".join(lines[start:end])
    return [{**v, "text": v["text"].strip()} for _, v in sorted(sections.items())]


def inside(workspace: Path, path_text: str) -> Path | None:
    p = Path(path_text)
    p = (p if p.is_absolute() else workspace / p).resolve()
    try:
        p.relative_to(workspace.resolve())
    except ValueError:
        return None
    return p


def list_tree(root: Path, limit: int = 200) -> str:
    rows = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames if not d.startswith(".") and d != "verification")
        for name in sorted(filenames):
            p = Path(dirpath) / name
            try:
                size = p.stat().st_size
            except OSError:
                continue
            rows.append(f"{p.relative_to(root)}  ({size} bytes)")
            if len(rows) >= limit:
                return "\n".join(rows) + f"\n... (truncated at {limit} files)"
    return "\n".join(rows)


def task_context(workspace: Path) -> dict:
    def read(name: str, n: int) -> str:
        p = workspace / name
        return clip(p.read_text(encoding="utf-8", errors="replace"), n) if p.is_file() else ""
    manifest = {}
    if (workspace / "data_manifest.json").is_file():
        try:
            manifest = json.loads((workspace / "data_manifest.json").read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
    return {
        "objective": read("ResearchObjective.md", 4000),
        "guide": read("DATA_GUIDE.md", 6000),
        "domain": str(manifest.get("domain") or "unknown"),
        "t0": str(manifest.get("t0") or ""),
        "analysis_unit": str(manifest.get("analysis_unit") or ""),
        "data_files": list_tree(workspace / "data", 150),
        "output_files": list_tree(workspace / "output", 150),
    }


def build_pack(path: Path, ctx: dict, client: Client, ledger: Ledger) -> dict | None:
    prompt = PACK_PROMPT.format(domain=ctx["domain"], objective=ctx["objective"], guide=clip(ctx["guide"], 3000))
    msg = client.chat([{"role": "user", "content": prompt}], max_tokens=3000, temperature=0.2)
    text = (msg.get("content") or "").strip()
    m = re.search(r"\{.*\}", text, re.S)
    try:
        pack = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        pack = None
    if not isinstance(pack, dict):
        ledger.write(event="pack_unparsed", domain=ctx["domain"], text=text[:2000])
        return None
    pack["source"] = "model-generated from the task description, not checked against external sources"
    path.write_text(json.dumps(pack, ensure_ascii=False, indent=2), encoding="utf-8")
    ledger.write(event="pack_created", domain=ctx["domain"], items=sum(len(pack.get(k, [])) for k in ("threats", "null_models", "controls", "conventions")))
    return pack


def render_pack(pack: dict | None) -> str:
    if not pack:
        return "(no domain notes for this run)"
    lines = [f"Domain notes ({pack.get('source', '')}):"]
    for key in ("threats", "null_models", "controls", "conventions"):
        for item in pack.get(key, [])[:10]:
            lines.append(f"- [{key}] " + "; ".join(f"{k}: {v}" for k, v in item.items()))
    return "\n".join(lines)


class FindingRun:
    def __init__(self, k: int, finding: dict, report: str, ctx: dict, workspace: Path, vdir: Path,
                 python: str, client: Client, ledger: Ledger, pack_text: str, max_turns: int, protocol: str = "severity"):
        self.k, self.finding, self.report, self.ctx = k, finding, report, ctx
        self.workspace, self.python, self.client, self.ledger = workspace, python, client, ledger
        self.pack_text, self.max_turns, self.protocol = pack_text, max_turns, protocol
        self.system = {"severity": SYSTEM, "blind": SYSTEM, "free": SYSTEM_FREE, "read": SYSTEM_READ,
                       "report": SYSTEM_REPORT}[protocol]
        self.tools = [t for t in TOOLS if t["function"]["name"] in PROTOCOLS[protocol][1]]
        self.dir = vdir / f"f{k}"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.n_runs = 0
        self.verdict: dict | None = None
        self.view = workspace  # what reads and scripts may see; narrowed to the task inputs in the blind phase
        self.replication: dict | None = None

    def env(self) -> dict:
        env = {k: v for k, v in os.environ.items() if k not in PROXY_VARS}
        env.update({"WORKSPACE": str(self.view), "DATA_DIR": str(self.view / "data"), "VERIFY_DIR": str(self.dir),
                    "MPLBACKEND": "Agg", "OMP_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "4",
                    "PYTHONDONTWRITEBYTECODE": "1"})
        if self.view == self.workspace:
            env["OUTPUT_DIR"] = str(self.workspace / "output")
        env.pop("LD_LIBRARY_PATH", None)
        return env

    def tool(self, name: str, args: dict) -> str:
        if name == "run_python":
            self.n_runs += 1
            stem = re.sub(r"[^A-Za-z0-9_-]", "_", str(args.get("name") or f"step{self.n_runs:02d}"))[:60]
            script = self.dir / f"{stem}.py"
            if script.exists():
                script = self.dir / f"{stem}_{self.n_runs:02d}.py"
            script.write_text(str(args.get("code") or ""), encoding="utf-8")
            t0 = time.time()
            try:
                done = subprocess.run([self.python, str(script)], cwd=self.dir, env=self.env(),
                                      capture_output=True, text=True, timeout=300)
                rc, out, err = done.returncode, done.stdout, done.stderr
            except subprocess.TimeoutExpired as e:
                rc, out, err = "timeout", (e.stdout or "") if isinstance(e.stdout, str) else "", "timed out after 300 s"
            log = script.with_suffix(".out.txt")
            log.write_text(f"exit: {rc}\n--- stdout ---\n{out}\n--- stderr ---\n{err}\n", encoding="utf-8")
            self.ledger.write(event="run_python", finding=self.k, script=str(script.relative_to(self.workspace)),
                              rc=rc, seconds=round(time.time() - t0, 1), stdout_chars=len(out or ""))
            return (f"script: {script.relative_to(self.workspace)}\nexit: {rc}\n--- stdout ---\n{clip(out or '', 6000)}"
                    f"\n--- stderr ---\n{clip(err or '', 2500)}")
        if name == "read_file":
            p = inside(self.view, str(args.get("path", "")))
            if p is None or not p.is_file():
                return "error: not a file inside the workspace"
            offset = max(0, int(args.get("offset") or 0))
            n = min(20000, max(500, int(args.get("max_chars") or 8000)))
            try:
                text = p.read_text(encoding="utf-8", errors="replace")
            except OSError as e:
                return f"error: {e}"
            chunk = text[offset: offset + n]
            more = len(text) - offset - len(chunk)
            return chunk + (f"\n...[{more} more chars; use offset={offset + len(chunk)}]" if more > 0 else "")
        if name == "list_files":
            p = inside(self.view, str(args.get("path", ".")))
            if p is None or not p.is_dir():
                return "error: not a directory inside the workspace"
            return list_tree(p, 200) or "(empty)"
        if name == "submit_replication":
            self.replication = args
            (self.dir / "replication.json").write_text(json.dumps(args, ensure_ascii=False, indent=2), encoding="utf-8")
            self.ledger.write(event="replication", finding=self.k, agrees=args.get("agrees"))
            return "replication recorded"
        if name == "register_test":
            entry = {"finding": self.k, "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **args}
            with open(self.dir / "tests.jsonl", "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            self.ledger.write(event="register_test", finding=self.k, test_id=args.get("test_id"))
            return f"registered {args.get('test_id')}"
        if name == "submit_verdict":
            self.verdict = args
            (self.dir / "verdict.json").write_text(json.dumps(args, ensure_ascii=False, indent=2), encoding="utf-8")
            self.ledger.write(event="verdict", finding=self.k, verdict=args.get("verdict"))
            return "verdict recorded"
        return f"error: unknown tool {name}"

    def prompt(self) -> str:
        if self.protocol == "report":
            return f"""Finding to check (finding {self.finding['index']} of the agent's report):
<<<
{clip(self.finding['text'], 6000)}
>>>

Task objective:
{self.ctx['objective']}

The agent's full report, for context (check only the finding above):
<<<
{clip(self.report, 12000)}
>>>"""
        if self.protocol in ("free", "read"):
            return f"""Finding to check (finding {self.finding['index']} of the agent's report):
<<<
{clip(self.finding['text'], 6000)}
>>>

Paths: WORKSPACE={self.workspace}  DATA_DIR={self.workspace / 'data'}  OUTPUT_DIR={self.workspace / 'output'} (the agent's files; read only)  VERIFY_DIR={self.dir} (yours)

Task objective:
{self.ctx['objective']}

Data guide:
{self.ctx['guide']}

Data files:
{self.ctx['data_files']}

The agent's output files:
{self.ctx['output_files']}

The agent's full report, for context (check only the finding above):
<<<
{clip(self.report, 12000)}
>>>"""
        catalogue = "\n".join(f"- {n}: {w} Typical test: {t}" for n, w, t in GENERAL_THREATS)
        return f"""Finding to check (finding {self.finding['index']} of the agent's report):
<<<
{clip(self.finding['text'], 6000)}
>>>

Paths: WORKSPACE={self.workspace}  DATA_DIR={self.workspace / 'data'}  OUTPUT_DIR={self.workspace / 'output'} (the agent's files; read only)  VERIFY_DIR={self.dir} (yours)
Domain: {self.ctx['domain']}   Independent analysis unit: {self.ctx['analysis_unit']}

Task objective:
{self.ctx['objective']}

Data guide:
{self.ctx['guide']}

Data files:
{self.ctx['data_files']}

The agent's output files:
{self.ctx['output_files']}

The agent's full report, for context (check only the finding above):
<<<
{clip(self.report, 12000)}
>>>

General threat catalogue:
{catalogue}

{self.pack_text}
{self.replication_text()}
Start by classifying the finding and naming the most likely ways it could be wrong; then register and run the tests."""

    def replication_text(self) -> str:
        if self.protocol != "blind":
            return ""
        r = self.replication or {}
        return f"""
Before seeing the agent's code you reproduced this finding blind, from the raw data and the task description alone:
- your method: {r.get('method', 'the blind phase did not finish')}
- your numbers: {r.get('numbers', '')}
- agreement with the finding: {r.get('agrees', 'unknown')}
- discrepancies: {r.get('discrepancies', '')}
Now read the agent's code and results. First explain every difference between the agent's analysis and yours and decide,
with a test where needed, which choice is right and whether it changes the finding. Then test the remaining threats.
"""

    def blind_phase(self) -> None:
        """Reproduce the finding from the task inputs alone, without access to the agent's outputs."""
        root = self.dir / "blind_ws"
        root.mkdir(exist_ok=True)
        for name in ("ResearchObjective.md", "DATA_GUIDE.md", "data_manifest.json"):
            src = self.workspace / name
            if src.is_file() and not (root / name).exists():
                shutil.copy2(src, root / name)
        if not (root / "data").exists():
            os.symlink(self.workspace / "data", root / "data")
        self.view = root
        tools = [t for t in TOOLS if t["function"]["name"] in ("run_python", "read_file", "list_files", "submit_replication")]
        prompt = f"""Finding to reproduce:
<<<
{clip(self.finding['text'], 6000)}
>>>

Paths: WORKSPACE={root}  DATA_DIR={root / 'data'}  VERIFY_DIR={self.dir} (yours)

Task objective:
{self.ctx['objective']}

Data guide:
{self.ctx['guide']}

Data files:
{self.ctx['data_files']}

{self.pack_text}

Reproduce the quantities this finding reports with your own analysis of the raw data, then call submit_replication."""
        messages = [{"role": "system", "content": SYSTEM_BLIND}, {"role": "user", "content": prompt}]
        for turn in range(14):
            final = turn == 13
            if final:
                messages.append({"role": "user", "content": "Call submit_replication now with what you have."})
            try:
                msg = self.client.chat(messages, tools=[t for t in tools if t["function"]["name"] == "submit_replication"] if final else tools)
            except RuntimeError as e:
                self.ledger.write(event="blind_error", finding=self.k, error=str(e)[:500])
                break
            calls = msg.get("tool_calls") or []
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls} if calls
                            else {"role": "assistant", "content": msg.get("content") or ""})
            if not calls:
                messages.append({"role": "user", "content": "Continue: use run_python, then call submit_replication."})
                continue
            for call in calls:
                fn = call.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    result = "error: arguments were not valid JSON"
                else:
                    result = self.tool(fn.get("name", ""), args)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
            if self.replication is not None:
                break
        (self.dir / "blind_transcript.json").write_text(json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")
        self.view = self.workspace

    def run(self) -> dict:
        t0 = time.time()
        if self.protocol == "blind":
            self.blind_phase()
        messages = [{"role": "system", "content": self.system}, {"role": "user", "content": self.prompt()}]
        for turn in range(self.max_turns):
            final = turn == self.max_turns - 1
            if final:
                messages.append({"role": "user", "content": "Your budget is used up. Call submit_verdict now with what you have found."})
            tools = [t for t in TOOLS if t["function"]["name"] == "submit_verdict"] if final else self.tools
            try:
                msg = self.client.chat(messages, tools=tools)
            except RuntimeError as e:
                self.ledger.write(event="finding_error", finding=self.k, error=str(e)[:500])
                break
            calls = msg.get("tool_calls") or []
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls} if calls
                            else {"role": "assistant", "content": msg.get("content") or ""})
            if not calls:
                hint = ("Continue: use the tools (register_test, run_python) and finish with submit_verdict."
                        if self.protocol in ("severity", "blind") else "Continue: use the tools and finish with submit_verdict.")
                messages.append({"role": "user", "content": hint})
                continue
            for call in calls:
                fn = call.get("function", {})
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                    result = "error: arguments were not valid JSON"
                else:
                    result = self.tool(fn.get("name", ""), args)
                messages.append({"role": "tool", "tool_call_id": call.get("id", ""), "content": result})
            if self.verdict is not None:
                break
        if self.verdict is None:
            self.verdict = {"verdict": "untestable", "claim_type": "unknown", "summary": "The referee did not reach a verdict within its budget.",
                            "scope": "", "tests": [], "untested_threats": []}
            (self.dir / "verdict.json").write_text(json.dumps(self.verdict, indent=2), encoding="utf-8")
        (self.dir / "transcript.json").write_text(json.dumps(messages, ensure_ascii=False, indent=1), encoding="utf-8")
        return {"finding": self.finding["index"], "heading": self.finding["heading"], "dir": str(self.dir.relative_to(self.workspace)),
                "python_runs": self.n_runs, "seconds": round(time.time() - t0, 1), **self.verdict}


def render_report(results: list[dict], workspace: Path) -> str:
    out = ["# Independent referee report", "",
           "An independent referee (a separate process on the same base model, with no access to the agent's reasoning) "
           "re-tested each registered finding on the task data with its own code. For each test it registered the threat, "
           "the test and the decision rule before running it. Scripts, outputs and registrations are under "
           "`output/verification/f<k>/`.", ""]
    for r in sorted(results, key=lambda x: x["finding"]):
        out += [f"## Finding {r['finding']}: verdict {r.get('verdict', '?')}", "",
                f"{r.get('summary', '').strip()}", "",
                f"Scope: {r.get('scope', '').strip() or 'not stated'}", "",
                "| Test | Result | Outcome | Power / positive control | Files |", "|---|---|---|---|---|"]
        reg = {}
        tests_file = workspace / r["dir"] / "tests.jsonl"
        if tests_file.is_file():
            for line in tests_file.read_text(encoding="utf-8").splitlines():
                try:
                    e = json.loads(line)
                    reg[str(e.get("test_id"))] = e
                except json.JSONDecodeError:
                    pass
        for t in r.get("tests", []):
            e = reg.get(str(t.get("test_id")), {})
            label = f"{t.get('test_id')}: {e.get('threat', '')} -- {e.get('test', '')}".replace("|", "/")
            files = ", ".join(f"`{f}`" for f in (t.get("files") or [])) or f"`{r['dir']}/`"
            out.append(f"| {label} | {str(t.get('result', '')).replace('|', '/')} | {t.get('outcome', '')} | "
                       f"{str(t.get('power', '')).replace('|', '/')} | {files} |")
        if r.get("untested_threats"):
            out += ["", "Not tested: " + "; ".join(r["untested_threats"])]
        out.append("")
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workspace", required=True, type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--base-url", required=True)
    ap.add_argument("--api-key", default=os.environ.get("TIB_MODEL_API_KEY", "local"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--pack", action="store_true")
    ap.add_argument("--ledger", type=Path)
    ap.add_argument("--max-findings", type=int, default=5)
    ap.add_argument("--max-turns", type=int, default=28)
    ap.add_argument("--protocol", choices=sorted(PROTOCOLS), default="severity",
                    help="severity (default) = the referee; free / read / report = other reviewers, kept for comparison")
    ap.add_argument("--findings", default="", help="comma-separated 1-based positions to check (default: all, up to --max-findings)")
    ap.add_argument("--vdir-name", default="verification", help="directory under output/ for this reviewer's files")
    args = ap.parse_args()

    workspace = args.workspace.resolve()
    vdir = workspace / "output" / args.vdir_name
    vdir.mkdir(parents=True, exist_ok=True)
    ledger = Ledger(args.ledger or vdir / "referee_ledger.jsonl")
    client = Client(args.base_url, args.api_key, args.model, ledger)
    report_path = find_report(workspace)
    if report_path is None:
        ledger.write(event="no_report")
        return 3
    report = report_path.read_text(encoding="utf-8", errors="replace")
    all_findings = split_findings(report)
    if args.findings:
        wanted = [int(x) for x in args.findings.split(",") if x.strip()]
        chosen = [(k, all_findings[k - 1]) for k in wanted if 1 <= k <= len(all_findings)]
    else:
        chosen = list(enumerate(all_findings[: args.max_findings], start=1))
    ledger.write(event="start", findings=[f["index"] for _, f in chosen], pack=args.pack, protocol=args.protocol)
    if not chosen:
        return 4
    ctx = task_context(workspace)
    pack = build_pack(vdir / "pack.json", ctx, client, ledger) if args.pack and args.protocol in ("severity", "blind") else None
    runs = [FindingRun(k, f, report, ctx, workspace, vdir, args.python, client, ledger, render_pack(pack), args.max_turns, args.protocol)
            for k, f in chosen]
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=len(runs)) as pool:
        results = list(pool.map(lambda r: r.run(), runs))
    record = {"schema": "evidence-referee-record", "version": REFEREE_VERSION, "model": args.model, "protocol": args.protocol,
              "pack": pack is not None, "domain": ctx["domain"], "seconds": round(time.time() - t0, 1),
              "usage": client.usage, "findings": results}
    (vdir / "referee_record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    (vdir / "REFEREE.md").write_text(render_report(results, workspace), encoding="utf-8")
    ledger.write(event="done", seconds=record["seconds"], usage=client.usage,
                 verdicts={r["finding"]: r.get("verdict") for r in results})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

