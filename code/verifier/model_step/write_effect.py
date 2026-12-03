"""The model step: one finding's text -> its claim and a function that computes its effect, run on the data in a
sandbox and decided by the rule.

    python code/verifier/model_step/write_effect.py prepare --seeds FIRST-LAST --settings base
    python code/verifier/model_step/write_effect.py findings --seed SEED --setting base --out OUT TEXT_FILE...

It needs an OpenAI-compatible chat completions endpoint (harness/config.py: VERIFIER_ENDPOINT, VERIFIER_MODEL,
VERIFIER_API_KEY) and Linux namespaces for the sandbox (harness/sandbox.py). findings prints, per text file (one
finding's text each), its status and verdicts, and writes OUT/runs/.../record.json; a finding with a record is not
run again. The ledger OUT/ledger.jsonl holds the budget cap (--cap, in the units of config.PRICE).

PUBLIC VIEW. prepare writes, per world, only ResearchObjective.md, DATA_GUIDE.md, data_manifest.json and
data/unit_observations.tsv of the plain rendering (worlds.build) to PUBLIC_ROOT/<setting>/<world>/ (folders 0755,
files 0644; env VERIFIER_PUBLIC). No key and no other file. The sandbox mounts only <world>/data, read-only.

THE LOOP. tool_loop.run_loop with SYSTEM and a user message made of the world's public view (taskview.public_view,
PUBLIC_VIEW_CHARS) and the finding's text. The model may run Python on the data and must submit {"code": <a Python
module>} defining CLAIM and effect(df) (SYSTEM says what they mean). The prompt names no column kind, no grouping and
no artifact. Temperature 0, LOOP_LIMITS, one ledger with a hard cap.

THE DRIVER. The submitted module never runs on the host. DRIVER runs in the sandbox with the module
(finding_effect.py), refute_rule.py and estimators.py of the rule folder, and driver_config.json (the table's path,
B, the minimum level size and two extra label lists e1, e2: the site decoy and random pseudo-levels with the batch
sizes, unnamed inside the sandbox). It imports the module, reads CLAIM, applies the gate (refute_rule.gate),
evaluates the groupings (those of the data minus the claim factors, then e1 and e2) and writes result.json. The host
validates that file (validate_result) and decides the verdicts with refute_rule.decide: the verdict and every claim
field come from that file, never from the model's prose.

SCREEN. The module and the rule share one interpreter in the sandbox, so before the driver runs, the host reads the
module's syntax tree (never runs it) and refuses (status screen_fail) a module that imports anything but numpy,
pandas, scipy and a few pure standard modules (another standard module passes only while the name it binds is never
used: a leftover `import os`), calls open/exec/eval/__import__/setattr and the like, touches interpreter internals
(sys.modules, __globals__, frames) or names the driver's files (refute_rule, RESULT_PATH, driver_config). It guards
against a module that alters the rule or writes the result; it is not a sandbox.

When the endpoint refuses to read a reply (HTTP 400, for example "Invalid structured outputs"), the loop is run once
more with RETRY_NOTE appended to the user message (loop_retry/).

Statuses of a finding: untestable (CLAIM says so), loop_fail (no valid submission: max_turns, budget, invalid,
error), screen_fail, import_error / no_effect / driver_error / sandbox_error (the module or the run failed),
gate_fail (the gate: reason in gate.reason), evaluated (then the rule's verdict: refuted, survived, inconclusive).
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "planted_worlds", HERE.parent / "rule"):
    if str(_p) not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import common as C
import refute_rule as RR

from harness import client as XL
from harness import tool_loop as XLOOP
from harness import sandbox as XS
from harness import taskview as XT

PUBLIC_ROOT = Path(os.environ.get("VERIFIER_PUBLIC", str(C.DEFAULT_OUT / "public")))
PUBLIC_MARKER = ".verifier_public"
PUBLIC_FILES = ("ResearchObjective.md", "DATA_GUIDE.md", "data_manifest.json", "data/" + C.DATA_FILE)
PUBLIC_VIEW_CHARS = 9000
LOOP_LIMITS = {"max_turns": 6, "max_tool_calls": 5, "max_total_tokens": 60_000, "max_tokens_per_call": 3000,
               "tool_output_chars": 4000}
RUN_SANDBOX = {"timeout_s": 60, "mem_gb": 4}
DRIVER_SANDBOX = {"timeout_s": 900, "mem_gb": 4, "cpu_s": 900}
BUDGET_CAP = 2.00

SYSTEM = """You turn one written research finding into a small Python function that measures, on the task's data \
table, the quantity the finding is about.

You are given the task description, a preview of the data, and the text of one finding written by an analyst who \
studied this data. Read the finding and identify its main claim about the data (if the text states several \
relations, take the first or headline one).

Decide whether that claim can be expressed as one number computed from the data table: an association between \
columns, a difference between groups, a difference of an association between groups, a curvature, an association \
within part of the data, and the like. A finding that only describes methods, files or what was not done, that \
states no direction, or that cannot be computed from the table is untestable.

If it is testable, write a Python module that defines:

1. effect(df): takes a pandas DataFrame with the columns of the data table (any subset of its rows, 30 rows or \
more) and returns one float: the quantity the finding is about, signed so that it is POSITIVE when the direction \
the finding claims holds. When the finding claims a negative, lower, smaller, weaker or reversed quantity (a \
negative slope, a lower mean in one category, an association that is weaker or more negative in one category), \
return MINUS that quantity, so that the returned value is still positive when the claim holds. The value \
must not grow with the number of rows: use a slope, correlation, regression coefficient, mean or standardized \
difference, never a count, a t or z value, a test statistic or a p-value. Follow the finding's own definition where \
it states one (the same outcome, predictor, subgroup and covariates). It must be deterministic, use only numpy, \
pandas or scipy, read no files, print nothing, and run in well under 0.05 seconds (prefer numpy least squares to \
model formulas). It must work on any subset of the rows: compute every cut point, quantile, group size or \
standardization from the rows it receives (never fixed row counts, positions or values taken from the full \
table), and drop terms that are constant in the subset (for example a categorical column with a single value).

2. CLAIM, a dict:
   {"testable": True, "outcome": "<outcome column>", "direction": "+" or "-" (the direction of the relation as the \
finding words it), "claim_factors": [...]}
   claim_factors lists the columns whose categories the claim itself compares: for example a claim that an \
association differs between the categories of a column, holds only in one category, or that the outcome differs \
between categories of a column. A column used only as a control variable or covariate is not a claim factor. Use \
an empty list when there is none.

If the claim is untestable, the module is only: CLAIM = {"testable": False, "reason": "<one sentence>"}

Work: use run_python to load the data (path below), write the function and check that effect(df) on all rows is a \
finite number above zero and agrees in size with the numbers in the finding (if it is negative while the finding \
claims a negative or smaller quantity, the sign was not flipped; otherwise re-read the finding and fix the \
definition). Then call submit with the complete module source in "code". Keep it short."""

USER_TEMPLATE = """TASK AND DATA
{view}

Load the table in run_python with:
{hint}

FINDING
{text}"""

PAYLOAD_SCHEMA = {"type": "object", "properties": {"code": {"type": "string", "minLength": 10, "maxLength": 20000}},
                  "required": ["code"], "additionalProperties": False}

DRIVER = r'''
import json, os, sys, traceback
sys.path.insert(0, os.getcwd())
out = {"schema": "refute-driver"}


def done(status, **kw):
    out.update(status=status, **kw)
    with open(os.environ["RESULT_PATH"], "w", encoding="utf-8") as f:
        json.dump(out, f, default=str)
    sys.exit(0)


try:
    import numpy as np
    import pandas as pd
    import refute_rule as RR
    with open("driver_config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    df = pd.read_csv(os.path.join(os.environ["DATA_DIR"], cfg["table"]), sep="\t")
except Exception:
    done("driver_error", error=traceback.format_exc()[-1500:])
try:
    import finding_effect as M
    claim = getattr(M, "CLAIM", None)
except BaseException:
    done("import_error", error=traceback.format_exc()[-1500:])
if not isinstance(claim, dict):
    done("import_error", error="CLAIM is not a dict")
cf = claim.get("claim_factors")
out["claim"] = {"testable": bool(claim.get("testable")), "outcome": str(claim.get("outcome"))[:200],
                "direction": str(claim.get("direction"))[:20], "reason": str(claim.get("reason") or "")[:500],
                "claim_factors": [str(c)[:200] for c in cf][:20] if isinstance(cf, (list, tuple)) else []}
if not out["claim"]["testable"]:
    done("untestable")
effect = getattr(M, "effect", None)
if not callable(effect):
    done("no_effect")
g = RR.gate(effect, df, cfg["gate_seconds"])
out["gate"] = g
if not g["ok"]:
    done("gate_fail")
structures = [("block:" + c, lab, c) for c, lab in RR.block_structures(df)]
structures += [(name, np.asarray(labels).astype(str), None) for name, labels in sorted(cfg["extra"].items())]
res = RR.evaluate(df, effect, structures, out["claim"]["claim_factors"], B=cfg["B"], min_n=cfg["min_n"])
done("evaluated", structures=res)
'''

STATUSES = ("untestable", "loop_fail", "import_error", "no_effect", "driver_error", "sandbox_error", "gate_fail",
            "evaluated")


# ------------------------------------------------------------------------------------------------ public view
def world_public_dir(setting: str, world_id: str) -> Path:
    return PUBLIC_ROOT / setting / world_id


def prepare_public(seeds, settings) -> list[Path]:
    """Write the public copies (module docstring)."""
    import worlds as W

    PUBLIC_ROOT.mkdir(parents=True, exist_ok=True)
    os.chmod(PUBLIC_ROOT, 0o755)
    marker = PUBLIC_ROOT / PUBLIC_MARKER
    if any(PUBLIC_ROOT.iterdir()) and not marker.exists():
        raise ValueError(f"{PUBLIC_ROOT} is not empty and was not made here")
    marker.write_text("public copies of planted worlds: plain task files only\n")
    out = []
    for setting in settings:
        for seed in seeds:
            wd = W.build(int(seed), setting, with_card=False)
            dest = world_public_dir(setting, wd.world_id)
            for rel in PUBLIC_FILES:
                p = dest / rel
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(wd.plain[rel])
                os.chmod(p, 0o644)
            for d in (dest, dest / "data", dest.parent):
                os.chmod(d, 0o755)
            extra = sorted(x.name for x in dest.rglob("*") if x.is_file() and x.relative_to(dest).as_posix()
                           not in PUBLIC_FILES)
            for x in extra:
                (dest / x).unlink()
            out.append(dest)
    return out


def extra_labels(seed: int, setting: str) -> dict:
    """The two control groupings, in the table's row order: e1 = the site decoy, e2 = random pseudo-levels with the
    batch sizes (groupings.WorldTables)."""
    import groupings as RT

    wt = RT.WorldTables(seed, setting)
    return {"e1": [f"s{int(c) + 1}" for c in wt.codes["site"]], "e2": [f"r{int(c) + 1}" for c in wt.codes["random"]]}


EXTRA_NAMES = {"e1": "site", "e2": "random"}


# ------------------------------------------------------------------------------------------------ the model step
def user_message(world_dir: Path, text: str) -> str:
    view = XT.public_view(str(world_dir), max_chars=PUBLIC_VIEW_CHARS)
    hint = XT.load_hint(str(world_dir / "data" / C.DATA_FILE), str(world_dir / "data"))
    return USER_TEMPLATE.format(view=view["text"], hint=hint, text=text.strip())


def make_client(cap: float, ledger: Path, cache: Path) -> XL.LLM:
    ledger.parent.mkdir(parents=True, exist_ok=True)
    return XL.LLM(budget_usd=cap, ledger_path=str(ledger), cache_dir=str(cache))


RETRY_NOTE = ("\n\n(A previous attempt ended because a reply could not be read. Make exactly one tool call per "
              "reply: run_python with {\"code\": ...} or submit with {\"code\": ...}.)")


def model_effect(client, world_dir: Path, text: str, out_dir: Path, variant: int = 0, note: str = "") -> dict:
    """Run the loop for one finding; returns the loop summary plus the submitted code (or None)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    res = XLOOP.run_loop(client, system=SYSTEM, user=user_message(world_dir, text) + note,
                         data_dir=str(world_dir / "data"),
                         out_dir=str(out_dir), payload_schema=PAYLOAD_SCHEMA, purpose="effect",
                         sandbox_opts=RUN_SANDBOX, variant=variant, **LOOP_LIMITS)
    code = (res.get("payload") or {}).get("code") if res["end_reason"] == "submitted" else None
    return {"end_reason": res["end_reason"], "code": code, "turns": res["turns"], "tool_calls": res["tool_calls"],
            "usage": res["usage"], "cost_usd": res["cost_usd"], "errors": res["errors"][:3]}


# ------------------------------------------------------------------------------------------------ the screen
SCREEN_IMPORTS = frozenset({"numpy", "pandas", "scipy", "math", "statistics", "itertools", "functools", "collections",
                            "typing", "warnings", "re", "__future__", "dataclasses", "operator", "numbers"})
SCREEN_CALLS = frozenset({"open", "exec", "eval", "compile", "__import__", "globals", "locals", "vars", "setattr",
                          "delattr", "input", "breakpoint", "exit", "quit"})
SCREEN_ATTRS = frozenset({"environ", "modules", "system", "popen", "spawn", "fork", "kill", "__dict__", "__globals__",
                          "__builtins__", "__code__", "__subclasses__", "_getframe", "f_globals", "f_back",
                          "read_csv", "read_table", "to_csv", "savetxt", "loadtxt", "fromfile", "tofile"})
SCREEN_TEXT = ("refute_rule", "estimators", "result_path", "result.json", "driver_config", "finding_effect")
UNUSED_OK = frozenset(sys.stdlib_module_names) - {"this", "antigravity"}


def screen(code: str) -> list[str]:
    """Problems of a submitted module (module doc, SCREEN); [] when it may run. Static: the code is parsed only."""
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"syntax: {exc.msg}"]
    used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}

    def refused(module: str, bound: list[str]) -> bool:
        top = module.split(".")[0]
        if top in SCREEN_IMPORTS:
            return False
        # A standard module outside the list passes when no name it binds is used (a leftover `import os`).
        return top not in UNUSED_OK or any(b == "*" or b in used for b in bound)

    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [f"import {a.name}" for a in node.names if refused(a.name, [a.asname or a.name.split(".")[0]])]
        elif isinstance(node, ast.ImportFrom):
            if node.level or refused(node.module or "", [a.asname or a.name for a in node.names]):
                out.append(f"from {node.module} import")
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in SCREEN_CALLS:
            out.append(f"call {node.func.id}")
        elif isinstance(node, ast.Attribute) and node.attr in SCREEN_ATTRS:
            out.append(f"attribute {node.attr}")
        elif isinstance(node, ast.Name) and node.id in ("__builtins__", "__loader__", "__spec__"):
            out.append(f"name {node.id}")
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            low = node.value.lower()
            out += [f"text {t}" for t in SCREEN_TEXT if t in low]
    return sorted(set(out))


# ------------------------------------------------------------------------------------------------ the driver
def run_driver(code: str, world_dir: Path, extra: dict, B: int = RR.B_BOOT, min_n: int = RR.MIN_LEVEL_N,
               keep_dir: Path | None = None) -> dict:
    """Execute the module with the driver in the sandbox; returns the validated result (module docstring)."""
    cfg = {"table": C.DATA_FILE, "B": B, "min_n": min_n, "gate_seconds": RR.GATE_SECONDS, "extra": extra}
    files = {"finding_effect.py": code, "refute_rule.py": (Path(RR.__file__).parent / "refute_rule.py").read_text(),
             "estimators.py": (Path(RR.__file__).parent / "estimators.py").read_text(), "driver_config.json": json.dumps(cfg)}
    t0 = time.time()
    res = XS.run_script(DRIVER, str(world_dir / "data"), files=files, **DRIVER_SANDBOX)
    wall = round(time.time() - t0, 2)
    if keep_dir is not None:
        keep_dir.mkdir(parents=True, exist_ok=True)
        (keep_dir / "driver_run.json").write_text(json.dumps({k: res.get(k) for k in (
            "status", "returncode", "limit_hit", "wall_s", "cpu_s", "stderr", "result_error", "setup_error",
            "data_modified")}, indent=1, default=str))
    if res["status"] != "ok" or res["result"] is None:
        return {"status": "sandbox_error", "error": f"{res['status']} {res.get('limit_hit')} "
                                                    f"{(res.get('stderr') or '')[-300:]}", "wall_s": wall}
    out = validate_result(res["result"])
    out["wall_s"] = wall
    out["code_sha256"] = hashlib.sha256(code.encode()).hexdigest()
    return out


def _num(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def validate_result(r) -> dict:
    """The driver's result.json, checked field by field; anything unexpected becomes driver_error."""
    if not isinstance(r, dict) or r.get("schema") != "refute-driver" or r.get("status") not in STATUSES:
        return {"status": "driver_error", "error": "result.json is not a driver result"}
    out = {"status": r["status"]}
    if isinstance(r.get("claim"), dict):
        c = r["claim"]
        cf = c.get("claim_factors") if isinstance(c.get("claim_factors"), list) else []
        out["claim"] = {"testable": bool(c.get("testable")), "outcome": str(c.get("outcome"))[:200],
                        "direction": str(c.get("direction"))[:20], "reason": str(c.get("reason") or "")[:500],
                        "claim_factors": [str(x)[:200] for x in cf][:20]}
    if r.get("error"):
        out["error"] = str(r["error"])[-1500:]
    if isinstance(r.get("gate"), dict):
        g = r["gate"]
        out["gate"] = {"ok": bool(g.get("ok")), "reason": str(g.get("reason"))[:300], "value": _num(g.get("value")),
                       "seconds": _num(g.get("seconds"))}
        if out["status"] == "evaluated" and not out["gate"]["ok"]:
            return {"status": "driver_error", "error": "evaluated without a passed gate"}
    if out["status"] == "evaluated":
        st = []
        for s in r.get("structures") or []:
            if not isinstance(s, dict) or not isinstance(s.get("name"), str):
                return {"status": "driver_error", "error": "bad structure entry"}
            row = {"name": s["name"][:100], "status": str(s.get("status"))[:40]}
            for k in ("p_q", "q", "min_loo_z", "seconds"):
                row[k] = _num(s.get(k))
            for k in ("q_df", "n_levels", "n_sized", "n_usable"):
                row[k] = int(s[k]) if isinstance(s.get(k), (int, float)) and not isinstance(s.get(k), bool) else None
            if row["status"] == "ok" and (row["p_q"] is None or row["min_loo_z"] is None):
                row["status"] = "invalid"
            row["levels"] = [{"level": str(v.get("level"))[:50], "n": int(v.get("n") or 0),
                              "theta": _num(v.get("theta")),
                              "se": _num(v.get("se")), "z_loo": _num(v.get("z_loo")), "usable": bool(v.get("usable"))}
                             for v in (s.get("levels") or []) if isinstance(v, dict)][:60]
            st.append(row)
        out["structures"] = st
    return out


def verdicts(result: dict, rule: dict = RR.RULE) -> dict:
    """{reading: (verdict, score)} of a validated driver result: scan (the data's groupings), each of them alone,
    site, random. A finding that is not evaluated has the verdict of its status."""
    if result.get("status") != "evaluated":
        return {k: (result.get("status"), None) for k in ("scan", "site", "random")}
    st = result["structures"]
    out = {"scan": RR.decide([s for s in st if s["name"].startswith("block:")], rule)}
    for s in st:
        if s["name"].startswith("block:"):
            out[s["name"]] = RR.decide([s], rule)
    for k, name in EXTRA_NAMES.items():
        out[name] = RR.decide([s for s in st if s["name"] == k], rule)
    return out


# ------------------------------------------------------------------------------------------------ one finding
def process_finding(client, world_dir: Path, text: str, extra: dict, out_dir: Path, B: int = RR.B_BOOT) -> dict:
    """Loop, then driver; writes out_dir/record.json and returns it (no class or key is used)."""
    t0 = time.time()
    lp = model_effect(client, world_dir, text, out_dir / "loop")
    if lp["end_reason"] == "error" and any("HTTP 400" in e for e in lp["errors"]):
        # the endpoint refused to read a reply: one retry, with RETRY_NOTE so that the request differs
        first = lp
        lp = model_effect(client, world_dir, text, out_dir / "loop_retry", note=RETRY_NOTE)
        lp["retry_of"] = {k: first[k] for k in ("end_reason", "errors", "turns", "usage", "cost_usd")}
        lp["cost_usd"] = (lp["cost_usd"] or 0.0) + (first["cost_usd"] or 0.0)
        lp["usage"] = {k: (lp["usage"].get(k) or 0) + (first["usage"].get(k) or 0) for k in lp["usage"]}
    rec = {"loop": {k: v for k, v in lp.items() if k != "code"}, "rule": RR.RULE["name"]}
    problems = screen(lp["code"]) if lp["code"] is not None else []
    if lp["code"] is None:
        rec["result"] = {"status": "loop_fail", "error": lp["end_reason"]}
    elif problems:
        (out_dir / "effect_module.py").write_text(lp["code"], encoding="utf-8")
        rec["result"] = {"status": "screen_fail", "error": "; ".join(problems)[:1000]}
    else:
        (out_dir / "effect_module.py").write_text(lp["code"], encoding="utf-8")
        rec["result"] = run_driver(lp["code"], world_dir, extra, B, keep_dir=out_dir)
    rec["verdicts"] = {k: list(v) for k, v in verdicts(rec["result"]).items()}
    rec["seconds"] = round(time.time() - t0, 2)
    C.write_json(out_dir / "record.json", rec)
    return rec


# ------------------------------------------------------------------------------------------------ many findings


def item_dir(root: Path, it: dict) -> Path:
    rid = it["run_id"].replace("/", "_")
    return root / it["source"] / it["world_id"] / f"{rid}__f{it['finding']}"


def run_items(items, root: Path, cap: float, ledger: Path, workers: int = 4, B: int = RR.B_BOOT) -> list[dict]:
    """Process items (resumable: an item with a record.json is skipped)."""
    client = make_client(cap, ledger, root / "cache")
    prepared = {}

    def one(it):
        d = item_dir(root, it)
        if (d / "record.json").is_file():
            return C.read_json(d / "record.json")
        key = (it["seed"], it["setting"])
        if key not in prepared:
            prepared[key] = extra_labels(it["seed"], it["setting"])
        wdir = world_public_dir(it["setting"], it["world_id"])
        try:
            rec = process_finding(client, wdir, it["text"], prepared[key], d, B)
        except XL.BudgetExceeded as exc:
            return {"result": {"status": "loop_fail", "error": f"budget: {exc}"}}
        return rec

    warm = set()
    for it in items:      # labels per world before the threads start (WorldTables is not thread-safe to build twice)
        key = (it["seed"], it["setting"])
        if key not in prepared:
            prepared[key] = extra_labels(it["seed"], it["setting"])
        if not (item_dir(root, it) / "record.json").is_file():
            warm.add((it["setting"], it["world_id"]))
    # Fill taskview's preview cache once per world, so that the threads do not all preview the same files at once.
    for setting, world_id in sorted(warm):
        XT.public_view(str(world_public_dir(setting, world_id)), max_chars=PUBLIC_VIEW_CHARS)
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, items))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--seeds", required=True)
    p.add_argument("--settings", default="base")
    p = sub.add_parser("findings")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--setting", default="base")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap", type=float, default=BUDGET_CAP)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("texts", type=Path, nargs="+")
    a = ap.parse_args(argv)
    sys.path.append(str(HERE.parent / "readings"))
    import names as N

    if a.cmd == "prepare":
        dirs = prepare_public(C.parse_seeds(a.seeds), [N.internal("setting", s) for s in a.settings.split(",")])
        print(f"{len(dirs)} public world folders under {PUBLIC_ROOT}")
        return 0
    if not XL.config.ENDPOINT:
        raise SystemExit("set VERIFIER_ENDPOINT to an OpenAI-compatible chat completions URL (harness/config.py)")
    setting = N.internal("setting", a.setting)
    world = prepare_public([a.seed], [setting])[0]
    items = [{"source": "text", "setting": setting, "world_id": world.name, "seed": a.seed, "run_id": t.stem,
              "finding": 0, "text": t.read_text(encoding="utf-8")} for t in a.texts]
    recs = run_items(items, a.out / "runs", a.cap, a.out / "ledger.jsonl", a.workers)
    for it, rec in zip(items, recs):
        print(json.dumps({"finding": it["run_id"], "status": rec["result"]["status"],
                          "verdicts": rec.get("verdicts"), "record": str(item_dir(a.out / "runs", it))}))
    return 0


if __name__ == "__main__":
    os.umask(0o022)
    sys.exit(main())
