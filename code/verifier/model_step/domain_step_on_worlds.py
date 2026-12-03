"""The domain step on the worlds with seven grouping columns: one call of domain_step.label_columns per seed and
evidence condition (both orders inside), on the texts of planted_worlds/descriptions.py.

    python code/verifier/model_step/domain_step_on_worlds.py labels --out DIR --cap CAP [--seeds FIRST-LAST]
        [--conditions column_names,...] [--threads 2] [--ledger L] [--cache C]
    python code/verifier/model_step/domain_step_on_worlds.py status --out DIR

It needs an OpenAI-compatible chat completions endpoint (harness/config.py: VERIFIER_ENDPOINT, VERIFIER_MODEL,
VERIFIER_API_KEY); labels refuses to start without VERIFIER_ENDPOINT. CAP is the spending limit of the client's
ledger. The seeds default to the 40 of the published reading (seven_groupings.SEEDS); conditions are given in the
published words (readings/names.py), by default the five conditions with a domain step.

The step is domain_step.py, unchanged: its system prompt, user template, repair turn, parser and two-order agreement,
the verifier's model, temperature 0, JSON mode; this module only builds the inputs (descriptions.step_input) and keeps
the records. The step sees the texts and the column summaries of one condition and nothing else: no finding, effect,
class, key or rule result. A shown text with a forbidden word, an internal column name or an internal level label is
refused before any call (descriptions.forbidden_in).

OUTPUT (DIR, outside the repository): run_config.json (the prompt's sha256 and the sha256 of domain_step.py,
descriptions.py and description_vocabularies.py; a restart refuses a different one), records/<seed>/<condition>.json
(written last; a record that exists is not asked again), ledger.jsonl (one hard cap, reserved before every call by
harness/client.py) and cache/ (by request hash: a rerun costs nothing); --ledger and --cache name other places for the
last two. A record holds the key side of the draw (slots, planted roles, the wrong column), what was shown, the step's
answer, its labels in internal names, and every call's request hash, cost and content. The labels of a seed and
condition serve the three settings. load_labels reads a run's records in the form domain_evidence_readout.py reads;
reproduce.py domain_evidence --labels DIR reads the reading from them.

Stops: at the first cap refusal (BudgetExceeded), and after three endpoint failures in a row (LLMError); no retry loop
beyond the client's own.
"""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "planted_worlds", HERE.parent / "rule"):
    if str(_p) not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), str(_p))
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import common as C

import descriptions as S
import seven_groupings as RW

SCHEMA = "domain-step-record"
CONFIG_SCHEMA = "domain-step-run"


def _sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_config(mode: str) -> dict:
    import domain_step as D

    return {"schema": CONFIG_SCHEMA, "mode": mode,
            "prompt_sha256": D.prompt_sha256(D.EXAMPLES), "examples": D.EXAMPLES,
            "domain_step_sha256": _sha(Path(D.__file__)),
            "descriptions_sha256": _sha(Path(S.__file__)), "vocabularies_sha256": _sha(Path(S.VO.__file__)),
            "conditions": list(S.STEP_CONDITIONS)}


def record_path(out: Path, seed: int, condition: str) -> Path:
    return Path(out) / "records" / str(int(seed)) / f"{condition}.json"


def keys_side(sem: S.Semantics) -> dict:
    return {"world_id": sem.world_id, "domain": sem.domain, "wrong": sem.wrong, "order": list(sem.order),
            "columns": {c: {k: v[k] for k in ("slot", "kind", "role", "name")} for c, v in sem.columns.items()}}


def label_one(client, sem: S.Semantics, frame, condition: str) -> dict:
    """The record of one seed and condition (module doc)."""
    import domain_step as D

    inp = S.step_input(sem, condition, frame)
    bad = S.forbidden_in(S.shown_text(inp))
    if bad:
        raise SystemExit(f"refused before the call: seed {sem.seed} {condition} shows {bad}")
    name_of = inp.pop("name_of")
    res = D.label_columns(client, **inp)
    calls = [dict(c, order=o) for o, a in res["answers"].items() for c in a["calls"]]
    return {"schema": SCHEMA, "seed": sem.seed, "condition": condition,
            "prompt_sha256": D.prompt_sha256(D.EXAMPLES),
            "keys": keys_side(sem), "shown": inp, "name_of": name_of, "result": res,
            "labels": {f: {name_of[k]: v for k, v in res[f].items()} for f in ("roles", "stated", "agree",
                                                                              "agree_stated")},
            "calls": [{k: c[k] for k in ("order", "request_sha", "from_cache", "cost_usd", "finish_reason")}
                      for c in calls],
            "cost_usd": round(sum(float(c["cost_usd"] or 0) for c in calls), 8),
            "problems": {o: a["problem"] for o, a in res["answers"].items()}}


def run(seeds, conditions, out: Path, *, cap: float, threads: int = 2, client=None,
        mode="labels", ledger=None, cache=None, log=sys.stderr) -> dict:
    from harness import client as XL

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cfg = run_config(mode)
    path = out / "run_config.json"
    if path.exists():
        if C.read_json(path) != cfg:
            raise SystemExit(f"{path} differs from this start (prompt, domain step or texts); start a new DIR")
    else:
        C.write_json(path, cfg)
    if client is None:
        client = XL.LLM(budget_usd=cap, ledger_path=str(ledger or out / "ledger.jsonl"),
                        cache_dir=str(cache or out / "cache"))
    todo = [(s, c) for s in seeds for c in conditions if not record_path(out, s, c).is_file()]
    worlds: dict = {}
    for s in sorted({s for s, _ in todo}):
        worlds[s] = S.world_semantics(s)
    lock = threading.Lock()
    state = {"done": 0, "failures_in_row": 0, "stop": None, "failed": 0}

    def job(item):
        s, c = item
        with lock:
            if state["stop"]:
                return
        sem, frame = worlds[s]
        try:
            rec = label_one(client, sem, frame, c)
        except XL.BudgetExceeded as exc:
            with lock:
                state["stop"] = f"cap: {exc}"
            return
        except XL.LLMError as exc:
            with lock:
                state["failed"] += 1
                state["failures_in_row"] += 1
                if state["failures_in_row"] >= 3:
                    state["stop"] = f"three endpoint failures in a row: {str(exc)[:200]}"
            return
        C.write_json(record_path(out, s, c), rec)
        with lock:
            state["done"] += 1
            state["failures_in_row"] = 0
            if log is not None and state["done"] % 20 == 0:
                print(f"domain step: {state['done']} of {len(todo)} records, ${client.spent():.4f}", file=log,
                      flush=True)

    with ThreadPoolExecutor(max(1, min(2, int(threads)))) as ex:
        list(ex.map(job, todo))
    return {"to_do_at_start": len(todo), "done": state["done"], "failed": state["failed"], "stopped": state["stop"],
            "spent_usd_in_ledger": round(client.spent(), 5)}


def status(out: Path) -> dict:
    out = Path(out)
    c: dict = {"records": 0, "by_condition": {}, "problems": 0}
    for p in sorted(out.glob("records/*/*.json")):
        r = C.read_json(p)
        c["records"] += 1
        c["by_condition"][r["condition"]] = c["by_condition"].get(r["condition"], 0) + 1
        c["problems"] += sum(v is not None for v in r["problems"].values())
    led = out / "ledger.jsonl"
    if led.exists():
        rows = [json.loads(x) for x in led.read_text(encoding="utf-8").splitlines() if x.strip()]
        c["ledger_rows"] = len(rows)
        c["ledger_usd"] = round(sum(float(r.get("cost_usd") or 0) for r in rows), 5)
    return c


def load_labels(out: Path, seeds=None) -> dict:
    """{seed: {"keys": keys side, condition: {roles, stated, agree, agree_stated, problems}}} of a domain run."""
    out = Path(out)
    by: dict = {}
    for p in sorted(out.glob("records/*/*.json")):
        r = C.read_json(p)
        if seeds is not None and r["seed"] not in seeds:
            continue
        d = by.setdefault(r["seed"], {"keys": r["keys"]})
        d[r["condition"]] = {**r["labels"], "problems": r["problems"], "cost_usd": r["cost_usd"],
                             "request_sha": [c["request_sha"] for c in r["calls"]]}
    return by


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("labels")
    p.add_argument("--seeds", default=f"{RW.SEEDS[0]}-{RW.SEEDS[-1]}")
    p.add_argument("--conditions", default="", help="published words, comma-separated (default: all five)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cap", type=float, required=True)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--ledger", type=Path, default=None)
    p.add_argument("--cache", type=Path, default=None)
    p = sub.add_parser("status")
    p.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    if Path(a.out).resolve().is_relative_to(C.REPO.resolve()):
        raise SystemExit("outputs go outside the repository")
    if a.cmd == "status":
        print(json.dumps(status(a.out), indent=1))
        return 0
    from harness import client as XL

    if not XL.config.ENDPOINT:
        raise SystemExit("set VERIFIER_ENDPOINT to an OpenAI-compatible chat completions URL (harness/config.py)")
    sys.path.append(str(HERE.parent / "readings"))
    import names as N

    conditions = [N.internal("evidence", w) for w in a.conditions.split(",") if w] or list(S.STEP_CONDITIONS)
    if [c for c in conditions if c not in S.STEP_CONDITIONS]:
        raise SystemExit("a condition without a domain step was named")
    t0 = time.time()
    res = run(C.parse_seeds(a.seeds), conditions, a.out, cap=a.cap, threads=a.threads, ledger=a.ledger,
              cache=a.cache)
    res["seconds"] = round(time.time() - t0, 1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
