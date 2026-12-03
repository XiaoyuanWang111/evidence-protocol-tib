"""evidence_selectors.py -- does domain evidence from earlier literature help pick, among the findings of several runs of
one task, the ones that reach the hidden target?

It extends model_selectors.py (unchanged) with a domain-evidence pack per task and the selectors that use it:

  importance          as in model_selectors.py: the model gets the research objective, the data guide and the candidates
                      (shuffled, neutral labels) and names the five most important results; VOTES calls, Borda points.
  evidence            the same call with the same system prompt plus one sentence, and the task's domain-evidence pack
                      (titles and abstracts of works published before the task's T0) between the data guide and the
                      candidates. VOTES calls, Borda points.
  consensus           as in model_selectors.py: one grouping call; the five groups found by the most runs, each
                      represented by its member with the best judge score (uses the judge's per-finding score).
  consensus_evidence  judge-free: the same groups, ordered by the number of runs that found them, ties broken by the
                      group's best evidence points; each represented by its member with the most evidence points.
  evidence_distinct   (derived) the evidence ranking, skipping a candidate whose group already has a chosen member.

Domain-evidence packs (`packs`): one OpenAlex search per task with the title of its research objective, restricted to
works published before the task's T0 (the benchmark's own knowledge boundary) and with an abstract. A leak filter
removes any work whose DOI is the task's source DOI or article DOI, or whose title shares at least 60% of its words
with the source title; it reads the benchmark's provenance file in code and prints only aggregate counts. The first
PACK_WORKS works that remain form the pack. No model is called to build a pack.

    python3 -I evidence_selectors.py packs --root ROOT --runs RUNS --tasks-dir TASKS --provenance PROV.json --out-dir DIR
    python3 -I evidence_selectors.py plan  --root ROOT --runs RUNS --tasks-dir TASKS --out-dir DIR
    python3 -I evidence_selectors.py call  (same) --endpoint URL --model ID --budget-usd 0.6
    python3 -I evidence_selectors.py read  (same) [--json-out FILE]
    python3 -I evidence_selectors.py selftest

DIR/packs.jsonl, DIR/answers.jsonl and DIR/ledger.jsonl hold per-task content and stay out of every repository.
`read` prints aggregates only (means over tasks with 95% bootstrap intervals). The key is read from the environment
variable named by --key-env (default MODEL_API_KEY).
"""

import argparse
import concurrent.futures
import datetime
import http.server
import json
import os
import random
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_selectors as ms  # noqa: E402
import pooled_runs as pool_select  # noqa: E402

M, VOTES = ms.M, ms.VOTES
PACK_WORKS = 12
ABSTRACT_CHARS = 900
SEARCH_PER_PAGE = 30
TITLE_OVERLAP = 0.6
OPENALEX = "https://api.openalex.org/works"
EVIDENCE_NOTE = (
    " You are also given domain evidence: abstracts of work published before this dataset existed. Use it to judge "
    "which quantities and relationships matter most for the research objective."
)
EVIDENCE_SYSTEM = ms.IMPORTANCE_SYSTEM.replace(
    "Judge importance for the objective,", EVIDENCE_NOTE.strip() + " Judge importance for the objective,", 1
)
SELECTORS = ("importance", "evidence", "consensus", "consensus_evidence", "evidence_distinct")
T0_LINE = re.compile(r"T0:\s*`?(\d{4}-\d{2}-\d{2})`?")
DOI = re.compile(r"10\.\d{4,9}/[^\s\"<>]+", re.I)
WORD = re.compile(r"[a-z0-9]+")


# --- domain-evidence packs


def task_header(tasks_dir, task):
    with open(os.path.join(tasks_dir, task, "ResearchObjective.md"), encoding="utf-8", errors="replace") as f:
        text = f.read()
    title = next((line.lstrip("# ").strip() for line in text.splitlines() if line.startswith("# ")), task)
    t0 = T0_LINE.search(text)
    return title, (t0.group(1) if t0 else None)


def norm_doi(text):
    found = DOI.search(text or "")
    return found.group(0).lower().rstrip(".,;)") if found else None


def words(text):
    return set(WORD.findall((text or "").lower())) - pool_select.STOPWORDS


def overlap(a, b):
    a, b = words(a), words(b)
    return len(a & b) / min(len(a), len(b)) if a and b else 0.0


def abstract_text(inverted):
    if not inverted:
        return ""
    slots = {}
    for word, places in inverted.items():
        for place in places:
            slots[place] = word
    return " ".join(slots[i] for i in sorted(slots))


def source_of(provenance, task):
    for entry in provenance.get("tasks", []):
        if entry.get("task_id") == task:
            return {
                "dois": {d for d in (norm_doi(entry.get("doi")), norm_doi(entry.get("canonical_article_url"))) if d},
                "title": entry.get("title") or "",
            }
    return {"dois": set(), "title": ""}


def is_leak(work, source):
    return (norm_doi(work.get("doi")) in source["dois"]) or overlap(work.get("title"), source["title"]) >= TITLE_OVERLAP


def search(title, before, fetch=None):
    """OpenAlex works about `title` published before the date `before` (YYYY-MM-DD), with an abstract."""
    last_day = (datetime.date.fromisoformat(before) - datetime.timedelta(days=1)).isoformat()
    query = urllib.parse.urlencode(
        {
            "search": title,
            "filter": f"to_publication_date:{last_day},has_abstract:true",
            "per-page": SEARCH_PER_PAGE,
            "select": "id,doi,title,publication_date,abstract_inverted_index",
        }
    )
    if fetch:
        return fetch(query)
    for attempt in range(5):
        try:
            with urllib.request.urlopen(f"{OPENALEX}?{query}", timeout=60) as response:
                return json.loads(response.read().decode("utf-8")).get("results", [])
        except (urllib.error.URLError, OSError, ValueError):
            time.sleep(2 * (attempt + 1))
    raise RuntimeError("OpenAlex did not answer")


def build_packs(args, by_task, fetch=None):
    with open(args.provenance, encoding="utf-8") as f:
        provenance = json.load(f)
    os.makedirs(args.out_dir, exist_ok=True)
    path = os.path.join(args.out_dir, "packs.jsonl")
    done = {row["task"] for row in ms.read_jsonl(path)}
    removed = affected = short = 0
    with open(path, "a", encoding="utf-8") as out:
        for task in sorted(by_task):
            if task in done:
                continue
            title, t0 = task_header(args.tasks_dir, task)
            if not t0:
                raise SystemExit(f"no T0 in the research objective of a task ({len(done)} packs written)")
            source = source_of(provenance, task)
            works, dropped = [], 0
            for work in search(title, t0, fetch):
                if (work.get("publication_date") or "9999") >= t0:
                    dropped += 1  # the filter is applied again here: a work dated on or after T0 never enters
                    continue
                if is_leak(work, source):
                    dropped += 1
                    continue
                text = ms.squeeze(abstract_text(work.get("abstract_inverted_index")), ABSTRACT_CHARS)
                if text:
                    works.append({"title": ms.squeeze(work.get("title"), 300), "year": (work.get("publication_date") or "")[:4], "abstract": text})
                if len(works) == PACK_WORKS:
                    break
            removed += dropped
            affected += dropped > 0
            short += len(works) < PACK_WORKS
            out.write(json.dumps({"task": task, "t0": t0, "works": works}) + "\n")
            out.flush()
            if not fetch:
                time.sleep(0.5)
    rows = ms.read_jsonl(path)
    sizes = [len(r["works"]) for r in rows]
    print(
        f"packs {len(rows)} | works per pack mean {sum(sizes) / len(sizes):.1f}, min {min(sizes)} | "
        f"works removed by the date or leak filter in this pass {removed} (tasks {affected}) | packs short of {PACK_WORKS}: {short}"
    )
    return 0


def pack_block(pack):
    lines = [f"[E{i + 1:02d}] {w['title']} ({w['year']}). {w['abstract']}" for i, w in enumerate(pack["works"])]
    return "\n\n".join(lines) if lines else "(no earlier work was found)"


# --- calls


def messages(kind, tasks_dir, task, runs, labels, packs):
    if kind == "groups":
        return ms.messages("groups", tasks_dir, task, runs, labels)
    context = "\n\n".join(f"## {name}\n{text}" for name, text in ms.task_context(tasks_dir, task))
    if kind == "importance":
        return ms.messages("importance", tasks_dir, task, runs, labels)
    pack = packs[task]
    user = (
        f"{context}\n\n## Domain evidence (work published before {pack['t0']})\n{pack_block(pack)}"
        f"\n\n## Candidate findings\n{ms.candidate_block(runs, labels)}"
    )
    return [{"role": "system", "content": EVIDENCE_SYSTEM}, {"role": "user", "content": user}]


def calls_of_task(task, keys):
    out = [(f"importance_{v}", "importance", ms.shuffled_labels(task, v, keys)) for v in range(VOTES)]
    # the evidence votes use the same shuffles as the importance votes, so the two differ only by the pack
    out += [(f"evidence_{v}", "evidence", ms.shuffled_labels(task, v, keys)) for v in range(VOTES)]
    out.append(("groups", "groups", ms.shuffled_labels(task, "groups", keys)))
    return out


def one_call(args, task, call_id, kind, labels, runs, packs):
    msgs = messages(kind, args.tasks_dir, task, runs, labels, packs)
    max_tokens = 1500 if kind == "groups" else 300
    check = ms.valid_groups if kind == "groups" else ms.valid_importance
    ledger, value = [], None
    for attempt in (1, 2):
        try:
            text, usage = ms.chat(args.endpoint, args.model, args.key, msgs, max_tokens)
        except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
            ledger.append({"task_hash": ms.stable_seed(task) % 10**8, "call": call_id, "attempt": attempt, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
            continue
        ledger.append({"task_hash": ms.stable_seed(task) % 10**8, "call": call_id, "attempt": attempt, **ms.cost_of(usage)})
        value = check(ms.first_json(text) or {}, labels)
        if value is not None:
            break
        msgs = [*msgs, {"role": "assistant", "content": text[:2000]}, {"role": "user", "content": ms.RETRY_NOTE}]
    return {"task": task, "call": call_id, "kind": kind, "value": value, "labels": {k: list(v) for k, v in labels.items()}}, ledger


def load_packs(out_dir):
    return {row["task"]: row for row in ms.read_jsonl(os.path.join(out_dir, "packs.jsonl"))}


def todo_calls(args, by_task, packs):
    done = {(r["task"], r["call"]) for r in ms.read_jsonl(os.path.join(args.out_dir, "answers.jsonl")) if r.get("value") is not None}
    out = []
    for task in sorted(by_task):
        if task not in packs:
            raise SystemExit("a task has no domain-evidence pack: run `packs` first")
        for call_id, kind, labels in calls_of_task(task, ms.candidates(by_task[task])):
            if (task, call_id) not in done:
                out.append((task, call_id, kind, labels))
    return out


def plan(args, by_task, packs):
    calls = tokens = 0
    for task, _, kind, labels in todo_calls(args, by_task, packs):
        calls += 1
        tokens += ms.estimate_tokens(messages(kind, args.tasks_dir, task, by_task[task], labels, packs))
    worst = 2 * (tokens * ms.PRICE["input"] + calls * 1500 * ms.PRICE["output"]) / 1e6
    likely = (tokens * ms.PRICE["input"] + calls * 400 * ms.PRICE["output"]) / 1e6
    print(f"tasks {len(by_task)} | calls to make {calls} | prompt tokens about {tokens / 1e6:.2f} M | cost about ${likely:.2f}, at most ${worst:.2f}")
    return 0


def run_calls(args, by_task, packs):
    os.makedirs(args.out_dir, exist_ok=True)
    answers_path, ledger_path = os.path.join(args.out_dir, "answers.jsonl"), os.path.join(args.out_dir, "ledger.jsonl")
    spent = sum(r.get("usd", 0.0) for r in ms.read_jsonl(ledger_path))
    todo = todo_calls(args, by_task, packs)
    lock = threading.Lock()
    state = {"spent": spent, "stopped": False, "made": 0, "unusable": 0}

    def work(item):
        task, call_id, kind, labels = item
        runs = by_task[task]
        worst = 2 * (ms.estimate_tokens(messages(kind, args.tasks_dir, task, runs, labels, packs)) * ms.PRICE["input"] + 1500 * ms.PRICE["output"]) / 1e6
        with lock:
            if state["stopped"] or state["spent"] + worst > args.budget_usd:
                state["stopped"] = True
                return
            state["spent"] += worst
        row, ledger = one_call(args, task, call_id, kind, labels, runs, packs)
        real = sum(r.get("usd", 0.0) for r in ledger)
        with lock:
            state["spent"] += real - worst
            state["made"] += 1
            state["unusable"] += row["value"] is None
            with open(answers_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            with open(ledger_path, "a", encoding="utf-8") as f:
                for r in ledger:
                    f.write(json.dumps(r) + "\n")

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(work, todo))
    print(
        f"calls to make {len(todo)} | made {state['made']} | without a usable answer {state['unusable']} | "
        f"spent in all ${state['spent']:.4f} of ${args.budget_usd:.2f}" + (" | STOPPED AT THE BUDGET" if state["stopped"] else "")
    )
    return 0


# --- reading


def borda(rows, label_key):
    points, first = {}, {}
    for row in rows:
        for rank, label in enumerate(row["value"]):
            key = label_key(row, label)
            points[key] = points.get(key, 0) + (M - rank)
        if not first:
            first = {label_key(row, label): i for i, label in enumerate(sorted(row["labels"]))}
    ranked = sorted(points, key=lambda k: (-points[k], first.get(k, 10**6), k))
    return points, ranked


def selections_of_task(task, runs, answers):
    keys = ms.candidates(runs)
    by_call = {r["call"]: r for r in answers if r["task"] == task and r.get("value") is not None}

    def key_of(row, label):
        run_key, fid = row["labels"][label]
        return (tuple(run_key), fid)

    out = {}
    votes = {}
    for kind in ("importance", "evidence"):
        rows = [by_call[f"{kind}_{v}"] for v in range(VOTES) if f"{kind}_{v}" in by_call]
        votes[kind] = len(rows)
        points, ranked = borda(rows, key_of)
        out[kind] = set(ranked[:M]) if rows else None
        out[f"_{kind}_points"], out[f"_{kind}_ranked"] = points, ranked
    out["_votes"] = votes

    groups_row = by_call.get("groups")
    if groups_row is None:
        for name in ("consensus", "consensus_evidence", "evidence_distinct"):
            out[name] = None
        return out
    groups = [[key_of(groups_row, label) for label in group] for group in groups_row["value"]]
    listed = {k for g in groups for k in g}
    groups.extend([k] for k in keys if k not in listed)
    n_runs = [len({k[0] for k in g}) for g in groups]

    def judge(k):
        return runs[k[0]]["findings"][k[1]]["score"]

    order = sorted(range(len(groups)), key=lambda g: (-n_runs[g], -max(judge(k) for k in groups[g]), g))
    out["consensus"] = {max(groups[g], key=lambda k: (judge(k), -keys.index(k))) for g in order[:M]}

    if votes["evidence"]:
        ep = out["_evidence_points"]
        order_e = sorted(range(len(groups)), key=lambda g: (-n_runs[g], -max(ep.get(k, 0) for k in groups[g]), g))
        out["consensus_evidence"] = {max(groups[g], key=lambda k: (ep.get(k, 0), -keys.index(k))) for g in order_e[:M]}
        group_of = {k: g for g, group in enumerate(groups) for k in group}
        chosen, used = [], set()
        for k in out["_evidence_ranked"]:
            if group_of[k] not in used:
                chosen.append(k)
                used.add(group_of[k])
            if len(chosen) == M:
                break
        out["evidence_distinct"] = set(chosen)
    else:
        out["consensus_evidence"] = out["evidence_distinct"] = None
    return out


def read(args, by_task, wanted):
    answers = ms.read_jsonl(os.path.join(args.out_dir, "answers.jsonl"))
    ledger = ms.read_jsonl(os.path.join(args.out_dir, "ledger.jsonl"))
    rng = random.Random(pool_select.BOOT_SEED)
    rows, missing = [], {n: 0 for n in SELECTORS}
    for task in sorted(by_task):
        runs = by_task[task]
        base = pool_select.read_task(runs, M, 0.6, rng)
        chosen = selections_of_task(task, runs, answers)
        row = {"single": base["single"], "judge": base["find_judge"], "random": base["find_random"], "oracle": base[f"pooled_k{len(runs)}"]}
        for name in SELECTORS:
            if chosen[name] is None:
                missing[name] += 1
                row[name] = 0.0
            else:
                row[name] = pool_select.hidden_of_findings(runs, chosen[name])
        rows.append(row)
    n = len(rows)
    rng = random.Random(pool_select.BOOT_SEED)

    def stat(values):
        low, high = pool_select.interval(values, rng)
        return {"mean": sum(values) / n, "interval": [low, high]}

    s = {
        "tasks": n,
        "runs": [f"{arm}:s{seed}" for arm, seed in wanted],
        "m": M,
        "votes": VOTES,
        "model": args.model,
        "readings": {k: stat([r[k] for r in rows]) for k in ("single", "random", "judge", *SELECTORS, "oracle")},
        "minus_single": {k: stat([r[k] - r["single"] for r in rows]) for k in ("random", "judge", *SELECTORS, "oracle")},
        "minus_judge": {k: stat([r[k] - r["judge"] for r in rows]) for k in SELECTORS},
        "evidence_minus_importance": stat([r["evidence"] - r["importance"] for r in rows]),
        "consensus_evidence_minus_consensus": stat([r["consensus_evidence"] - r["consensus"] for r in rows]),
        "tasks_without_usable_answer": missing,
        "calls": len([r for r in ledger if "usd" in r]),
        "call_errors": len([r for r in ledger if "error" in r]),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in ledger),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in ledger),
        "usd": sum(r.get("usd", 0.0) for r in ledger),
    }
    gain = s["minus_single"]["oracle"]["mean"]
    s["share_of_oracle_gain"] = {k: (s["minus_single"][k]["mean"] / gain if gain else None) for k in ("judge", *SELECTORS)}
    if pool_select.SCORE_MODE != "judge":
        s["judge_score"] = pool_select.SCORE_MODE
        print(f"judge score of a finding: {pool_select.SCORE_MODE}")
    print(render(s))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(s, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


def render(s):
    def sg(x):
        return f"{x:+.2f}"

    def iv(d):
        return f"{sg(d['mean'])} [{sg(d['interval'][0])}, {sg(d['interval'][1])}]"

    lines = [
        f"evidence_selectors | {s['tasks']} tasks | runs {', '.join(s['runs'])} | {s['m']} findings chosen | model {s['model']}",
        f"calls {s['calls']} (errors {s['call_errors']}) | prompt tokens {s['prompt_tokens']} | completion tokens {s['completion_tokens']} | ${s['usd']:.4f}",
        "hidden target, mean over tasks [95% bootstrap interval]; difference from one run; share of the oracle's gain",
    ]
    for k in ("single", "random", "judge", *SELECTORS, "oracle"):
        r = s["readings"][k]
        text = f"  {k:<20s} {r['mean']:.2f} [{r['interval'][0]:.2f}, {r['interval'][1]:.2f}]"
        if k != "single":
            text += f" | {iv(s['minus_single'][k])}"
        if s["share_of_oracle_gain"].get(k) is not None:
            text += f" | share {s['share_of_oracle_gain'][k]:.2f}"
        lines.append(text)
    lines.append("difference from the judge's five best findings")
    for k, d in s["minus_judge"].items():
        lines.append(f"  {k:<20s} {iv(d)}")
    lines.append(f"evidence - importance: {iv(s['evidence_minus_importance'])}")
    lines.append(f"consensus_evidence - consensus: {iv(s['consensus_evidence_minus_consensus'])}")
    lines.append(f"tasks without a usable answer: {s['tasks_without_usable_answer']}")
    return "\n".join(lines)


# --- self-test


def selftest():
    with tempfile.TemporaryDirectory() as tmp:
        root, tasks_dir, out_dir = os.path.join(tmp, "root"), os.path.join(tmp, "tasks"), os.path.join(tmp, "out")
        layout = {
            "T_one": {
                1: ({"A": (1.0, "f1"), "B": (0.0, None)}, {"f1": ("alpha rises", 60), "f2": ("gamma flat", 90), "f3": ("delta", 80)}),
                2: ({"A": (0.5, "f1"), "B": (1.0, "f3")}, {"f1": ("alpha rises", 50), "f2": ("epsilon", 95), "f3": ("beta falls", 40)}),
                3: ({"A": (1.0, "f1"), "B": (0.0, None)}, {"f1": ("alpha rises", 70), "f2": ("zeta", 85), "f3": ("eta", 75)}),
            },
        }
        for task, runs in layout.items():
            os.makedirs(os.path.join(tasks_dir, task))
            with open(os.path.join(tasks_dir, task, "ResearchObjective.md"), "w", encoding="utf-8") as f:
                f.write("# Alpha and beta in a test world\n\n- T0: `2022-01-01`\n")
            with open(os.path.join(tasks_dir, task, "DATA_GUIDE.md"), "w", encoding="utf-8") as f:
                f.write("guide")
            for seed, (cards, findings) in runs.items():
                d = os.path.join(root, "arm", task, f"s{seed}", "final")
                os.makedirs(d)
                level = sum(c[0] for c in cards.values()) / len(cards)
                result = {
                    "run_results": [
                        {
                            "findings": [
                                {"claim_text": t, "score": sc, "families": {"separated_validation": {"points": 0}}, "discovery_id": fid}
                                for fid, (t, sc) in findings.items()
                            ],
                            "run": {
                                "hidden_target_recovery_0_10": 10 * level,
                                "top_discovery_quality_0_80": 50,
                                "target_matches": [{"card_id": c, "level": lv, "discovery_id": fid} for c, (lv, fid) in cards.items()],
                            },
                        }
                    ]
                }
                with open(os.path.join(d, "final_scoring_result.json"), "w", encoding="utf-8") as f:
                    json.dump(result, f)
        prov = os.path.join(tmp, "prov.json")
        with open(prov, "w", encoding="utf-8") as f:
            json.dump({"tasks": [{"task_id": "T_one", "doi": "https://doi.org/10.1234/SRC.1", "title": "Alpha and beta in the source paper", "canonical_article_url": ""}]}, f)

        def fetch(query):
            q = urllib.parse.parse_qs(query)
            assert q["filter"] == ["to_publication_date:2021-12-31,has_abstract:true"], q["filter"]
            return [
                {"doi": "https://doi.org/10.1234/src.1", "title": "Something else", "publication_date": "2021-05-01", "abstract_inverted_index": {"leak": [0]}},
                {"doi": None, "title": "Alpha and beta in the source paper", "publication_date": "2021-05-01", "abstract_inverted_index": {"leak": [0]}},
                {"doi": None, "title": "Late work", "publication_date": "2022-01-01", "abstract_inverted_index": {"late": [0]}},
                {"doi": None, "title": "Beta is known to fall", "publication_date": "2019-03-01", "abstract_inverted_index": {"beta": [0], "falls": [1]}},
            ]

        wanted = [("arm", 1), ("arm", 2), ("arm", 3)]
        by_task, _ = pool_select.read_runs(root, wanted)
        args = argparse.Namespace(tasks_dir=tasks_dir, out_dir=out_dir, provenance=prov, endpoint=None, model="mock", key="k", budget_usd=1.0, workers=1, json_out=os.path.join(tmp, "s.json"))
        build_packs(args, by_task, fetch=fetch)
        packs = load_packs(out_dir)
        assert [w["title"] for w in packs["T_one"]["works"]] == ["Beta is known to fall"], packs
        assert packs["T_one"]["works"][0]["abstract"] == "beta falls"

        state = {"requests": 0}

        class Mock(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                state["requests"] += 1
                system, user = body["messages"][0]["content"], body["messages"][1]["content"]
                labels = re.findall(r"\[(C\d\d)\] ([^\n]*)", user)
                if "Group the candidates" in system:
                    by_text = {}
                    for label, text in labels:
                        by_text.setdefault(text, []).append(label)
                    answer = {"groups": list(by_text.values())}
                elif "domain evidence" in system:
                    assert "Beta is known to fall" in user and "Domain evidence (work published before 2022-01-01)" in user
                    order = sorted(labels, key=lambda x: (0 if "beta" in x[1] else 1 if "alpha" in x[1] else 2, x[0]))
                    answer = {"chosen": [label for label, _ in order[:5]]}
                else:
                    assert "Domain evidence" not in user
                    order = sorted(labels, key=lambda x: (0 if "gamma" in x[1] or "epsilon" in x[1] else 1, x[0]))
                    answer = {"chosen": [label for label, _ in order[:5]]}
                data = json.dumps({"choices": [{"message": {"content": json.dumps(answer)}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 100}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        args.endpoint = f"http://127.0.0.1:{server.server_address[1]}/v1"
        run_calls(args, by_task, packs)
        assert state["requests"] == 2 * VOTES + 1, state
        run_calls(args, by_task, packs)
        assert state["requests"] == 2 * VOTES + 1  # nothing asked twice
        read(args, by_task, wanted)
        with open(args.json_out, encoding="utf-8") as f:
            s = json.load(f)
        answers = ms.read_jsonl(os.path.join(out_dir, "answers.jsonl"))
        sel = selections_of_task("T_one", by_task["T_one"], answers)
        assert pool_select.hidden_of_findings(by_task["T_one"], sel["evidence"]) == 10.0
        # consensus_evidence: the group "alpha rises" (3 runs) first; its representative has the most evidence points
        assert sum(1 for k in sel["consensus_evidence"] if k[1] == "f1") == 1
        assert s["readings"]["evidence"]["mean"] == 10.0 and s["tasks_without_usable_answer"]["evidence"] == 0
        args2 = argparse.Namespace(**{**vars(args), "out_dir": os.path.join(tmp, "out2"), "budget_usd": 0.0})
        os.makedirs(args2.out_dir)
        with open(os.path.join(args2.out_dir, "packs.jsonl"), "w", encoding="utf-8") as f:
            f.write(json.dumps(packs["T_one"]) + "\n")
        run_calls(args2, by_task, load_packs(args2.out_dir))
        assert state["requests"] == 2 * VOTES + 1  # the budget stops the calls
        server.shutdown()
    assert EVIDENCE_SYSTEM != ms.IMPORTANCE_SYSTEM and EVIDENCE_SYSTEM.count("domain evidence") == 1
    assert overlap("Alpha and beta in the source paper", "alpha beta source") == 1.0
    assert norm_doi("https://doi.org/10.5281/ZENODO.123.") == "10.5281/zenodo.123"
    print("selftest ok")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("packs", "plan", "call", "read", "selftest"))
    parser.add_argument("--root")
    parser.add_argument("--runs")
    parser.add_argument("--tasks-dir")
    parser.add_argument("--provenance")
    parser.add_argument("--out-dir")
    parser.add_argument("--endpoint")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Flash")
    parser.add_argument("--key-env", default="MODEL_API_KEY")
    parser.add_argument("--budget-usd", type=float, default=0.6)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--json-out")
    pool_select.add_score_argument(parser)
    args = parser.parse_args()
    if args.mode == "selftest":
        return selftest()
    wanted = [(arm, int(seed)) for arm, seed in (item.split(":") for item in args.runs.split(","))]
    pool_select.use_score_argument(args)  # no prompt holds a judge score: only "read" depends on it
    by_task, _ = pool_select.read_runs(args.root, wanted)
    by_task = {t: r for t, r in by_task.items() if os.path.isdir(os.path.join(args.tasks_dir, t))}
    if args.mode == "packs":
        return build_packs(args, by_task)
    packs = load_packs(args.out_dir)
    if args.mode == "plan":
        return plan(args, by_task, packs)
    if args.mode == "call":
        args.key = os.environ.get(args.key_env, "")
        return run_calls(args, by_task, packs)
    return read(args, by_task, wanted)


if __name__ == "__main__":
    sys.exit(main())
