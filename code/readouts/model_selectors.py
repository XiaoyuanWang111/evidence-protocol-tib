"""model_selectors.py -- can a model pick, among the findings of several runs of one task, the ones that reach the hidden target?

The candidates are the findings of K finished runs of one task (pooled_runs.py reads
them from the evaluator's scoring files). A selector chooses M of them without seeing the hidden cards. The reading
is that of pooled_runs.py: a card counts at the level of a run whose matched finding was chosen.

Selectors that call a model (an OpenAI-compatible chat endpoint):

  importance   the model is given the task's research objective and data guide and the candidates in a shuffled
               order under neutral labels, and names the M most important results, most important first. VOTES
               calls per task with different shuffles; the candidates are ranked by their Borda points over the
               votes (M points for a first place down to 1), ties by label order of the first shuffle.
  consensus    one call per task: the model groups the candidates that state the same result. The M groups found by
               the most runs are taken (ties: the group's best judge score, then its first label), and each is
               represented by its member with the best judge score.
               --score without-novelty (read mode) reads the judge score without the points of the novelty item,
               which a scoring pass without a working search gives only to a finding matched to a card
               (pooled_runs.py).
  importance_distinct   (derived, no further call) the importance ranking, skipping a candidate whose group already
               has a chosen member. Only candidates that got a vote are ranked, so it can choose fewer than M.

    python3 -I model_selectors.py plan  --root ROOT --runs protocol:1,protocol:2,earlier_version:1,earlier_version:2 --tasks-dir TASKS
    python3 -I model_selectors.py call  (same) --out-dir DIR --endpoint URL --model ID [--budget-usd 0.8]
    python3 -I model_selectors.py read  (same) --out-dir DIR [--json-out FILE]
    python3 -I model_selectors.py selftest

`call` writes DIR/answers.jsonl (one line per call and task: PER-TASK CONTENT, never copied into a repository) and
DIR/ledger.jsonl (token counts and cost per call, no text). It stops before a call that could pass the budget and
can be started again: calls already answered are not repeated. `read` prints aggregates only (means over tasks with
95% bootstrap intervals), so it can read held-out tasks. The key is read from the environment variable named by
--key-env (default MODEL_API_KEY).
"""

import argparse
import concurrent.futures
import hashlib
import http.server
import json
import os
import random
import re
import ssl
import sys
import tempfile
import threading
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pooled_runs as pool_select  # noqa: E402

M = 5
VOTES = 3
CLAIM_CHARS = 2500
GUIDE_CHARS = 3000
PRICE = {"input": 0.09, "cached": 0.018, "output": 0.18}  # USD per million tokens
CHARS_PER_TOKEN = 3.5
IMPORTANCE_SYSTEM = (
    "You are a senior scientist in the field of the research task below. Several independent analyses of the same "
    "dataset produced the candidate findings listed. Choose the five candidates that are the most important "
    "scientific results for the research objective: the central phenomena that a paper on this dataset would report "
    "as its main results. Judge importance for the objective, not how carefully a finding was validated or how well "
    "it is written. Do not choose two candidates that state the same result. Answer with JSON only: "
    '{"chosen": ["C01", "C02", "C03", "C04", "C05"]}, five different labels, the most important first.'
)
GROUPS_SYSTEM = (
    "Several independent analyses of the same dataset produced the candidate findings listed. Group the candidates "
    "that state the same scientific result: the same object, the same relationship or quantity and the same "
    "direction, even when the wording or the exact numbers differ. A candidate that states a different result stays "
    'alone in its group. Answer with JSON only: {"groups": [["C01", "C07"], ["C02"]]}. Every label appears exactly '
    "once."
)
RETRY_NOTE = "Your previous answer could not be used. Answer again with JSON only, in exactly the format asked for."


# --- candidates and prompts


def stable_seed(*parts):
    return int.from_bytes(hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()[:8], "big")


def candidates(runs):
    """The pooled findings of a task as [(run key, finding id)], in a fixed order."""
    return [(run_key, fid) for run_key in sorted(runs) for fid in sorted(runs[run_key]["findings"])]


def shuffled_labels(task, vote, keys):
    """{label: key} for one call: the candidates in an order that depends only on the task and the vote."""
    order = list(keys)
    random.Random(stable_seed(task, vote)).shuffle(order)
    return {f"C{i + 1:02d}": key for i, key in enumerate(order)}


def squeeze(text, limit):
    text = re.sub(r"\s+", " ", text or "").strip()
    return text if len(text) <= limit else text[:limit].rstrip() + " ..."


def task_context(tasks_dir, task):
    parts = []
    for name, limit in (("ResearchObjective.md", 4000), ("DATA_GUIDE.md", GUIDE_CHARS)):
        path = os.path.join(tasks_dir, task, name)
        with open(path, encoding="utf-8", errors="replace") as f:
            parts.append((name, squeeze(f.read(), limit)))
    return parts


def candidate_block(runs, labels):
    lines = []
    for label in sorted(labels):
        run_key, fid = labels[label]
        lines.append(f"[{label}] {squeeze(runs[run_key]['findings'][fid]['text'], CLAIM_CHARS)}")
    return "\n\n".join(lines)


def messages(kind, tasks_dir, task, runs, labels):
    if kind == "importance":
        context = "\n\n".join(f"## {name}\n{text}" for name, text in task_context(tasks_dir, task))
        user = f"{context}\n\n## Candidate findings\n{candidate_block(runs, labels)}"
        return [{"role": "system", "content": IMPORTANCE_SYSTEM}, {"role": "user", "content": user}]
    user = f"## Candidate findings\n{candidate_block(runs, labels)}"
    return [{"role": "system", "content": GROUPS_SYSTEM}, {"role": "user", "content": user}]


def calls_of_task(task, keys):
    """The calls of one task: (call id, kind, {label: key})."""
    out = [(f"importance_{vote}", "importance", shuffled_labels(task, vote, keys)) for vote in range(VOTES)]
    out.append(("groups", "groups", shuffled_labels(task, "groups", keys)))
    return out


# --- answers


def first_json(text):
    start = text.find("{")
    while start >= 0:
        depth = 0
        for end in range(start, len(text)):
            if text[end] == "{":
                depth += 1
            elif text[end] == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(text[start : end + 1])
                    except ValueError:
                        break
        start = text.find("{", start + 1)
    return None


def valid_importance(answer, labels):
    chosen = answer.get("chosen") if isinstance(answer, dict) else None
    if not isinstance(chosen, list):
        return None
    seen = []
    for label in chosen:
        if isinstance(label, str) and label in labels and label not in seen:
            seen.append(label)
    return seen[:M] if len(seen) >= M else None


def valid_groups(answer, labels):
    groups = answer.get("groups") if isinstance(answer, dict) else None
    if not isinstance(groups, list):
        return None
    seen, out = set(), []
    for group in groups:
        members = [x for x in group if isinstance(x, str) and x in labels and x not in seen] if isinstance(group, list) else []
        seen.update(members)
        if members:
            out.append(members)
    if len(seen) < 0.8 * len(labels):
        return None
    out.extend([label] for label in sorted(labels) if label not in seen)
    return out


def cost_of(usage):
    prompt = int(usage.get("prompt_tokens") or 0)
    cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
    output = int(usage.get("completion_tokens") or 0)
    usd = ((prompt - cached) * PRICE["input"] + cached * PRICE["cached"] + output * PRICE["output"]) / 1e6
    return {"prompt_tokens": prompt, "cached_tokens": cached, "completion_tokens": output, "usd": usd}


def chat(endpoint, model, key, msgs, max_tokens, timeout=300):
    body = {
        "model": model,
        "messages": msgs,
        "temperature": 0,
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "reasoning": {"enabled": False},
        "response_format": {"type": "json_object"},
    }
    context = ssl.create_default_context() if endpoint.startswith("https") else None
    # an endpoint that refuses a field (HTTP 400 or 422) is asked again without the JSON mode, then without the
    # two fields that switch thinking off; the prompt itself never changes
    for drop in ((), ("response_format",), ("response_format", "reasoning_effort", "reasoning")):
        request = urllib.request.Request(
            endpoint.rstrip("/") + "/chat/completions",
            data=json.dumps({k: v for k, v in body.items() if k not in drop}).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout, context=context) as response:
                data = json.loads(response.read().decode("utf-8"))
            return data["choices"][0]["message"].get("content") or "", data.get("usage") or {}
        except urllib.error.HTTPError as exc:
            if exc.code not in (400, 422) or len(drop) == 3:
                raise
    raise ValueError("no request shape was accepted")


def estimate_tokens(msgs):
    return sum(len(m["content"]) for m in msgs) / CHARS_PER_TOKEN


def one_call(args, task, call_id, kind, labels, runs):
    """Ask once, and once more after an answer that cannot be used. Returns the answer row and the ledger rows."""
    msgs = messages(kind, args.tasks_dir, task, runs, labels)
    max_tokens = 300 if kind == "importance" else 1500
    check = valid_importance if kind == "importance" else valid_groups
    ledger, value, error = [], None, None
    for attempt in (1, 2):
        try:
            text, usage = chat(args.endpoint, args.model, args.key, msgs, max_tokens)
        except (urllib.error.URLError, OSError, KeyError, ValueError) as exc:
            error = f"{type(exc).__name__}: {str(exc)[:200]}"
            ledger.append({"task_hash": stable_seed(task) % 10**8, "call": call_id, "attempt": attempt, "error": error})
            continue
        ledger.append({"task_hash": stable_seed(task) % 10**8, "call": call_id, "attempt": attempt, **cost_of(usage)})
        value = check(first_json(text) or {}, labels)
        if value is not None:
            break
        msgs = [*msgs, {"role": "assistant", "content": text[:2000]}, {"role": "user", "content": RETRY_NOTE}]
    row = {"task": task, "call": call_id, "kind": kind, "value": value, "labels": {k: list(v) for k, v in labels.items()}}
    return row, ledger


def read_jsonl(path):
    if not os.path.isfile(path):
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_calls(args, by_task):
    os.makedirs(args.out_dir, exist_ok=True)
    answers_path, ledger_path = os.path.join(args.out_dir, "answers.jsonl"), os.path.join(args.out_dir, "ledger.jsonl")
    done = {(row["task"], row["call"]) for row in read_jsonl(answers_path) if row.get("value") is not None}
    spent = sum(row.get("usd", 0.0) for row in read_jsonl(ledger_path))
    todo = []
    for task in sorted(by_task):
        keys = candidates(by_task[task])
        for call_id, kind, labels in calls_of_task(task, keys):
            if (task, call_id) not in done:
                todo.append((task, call_id, kind, labels))
    if args.limit_tasks:
        keep = sorted({t for t, *_ in todo})[: args.limit_tasks]
        todo = [c for c in todo if c[0] in keep]
    lock = threading.Lock()
    state = {"spent": spent, "stopped": False, "made": 0, "unusable": 0}

    def work(item):
        task, call_id, kind, labels = item
        runs = by_task[task]
        worst = 2 * (estimate_tokens(messages(kind, args.tasks_dir, task, runs, labels)) * PRICE["input"] + 1500 * PRICE["output"]) / 1e6
        with lock:
            if state["stopped"] or state["spent"] + worst > args.budget_usd:
                state["stopped"] = True
                return
            state["spent"] += worst  # reserved; replaced by the real cost below
        row, ledger = one_call(args, task, call_id, kind, labels, runs)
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
        f"spent in all ${state['spent']:.4f} of ${args.budget_usd:.2f}"
        + (" | STOPPED AT THE BUDGET" if state["stopped"] else "")
    )
    return 0


# --- reading


def selections_of_task(task, runs, answers):
    """{selector: set of (run key, finding id)} from the stored answers of one task, or None for a missing selector."""
    keys = candidates(runs)
    by_call = {row["call"]: row for row in answers if row["task"] == task and row.get("value") is not None}

    def key_of(row, label):
        run_key, fid = row["labels"][label]
        return (tuple(run_key), fid)

    points, first_order = {}, {}
    votes = 0
    for vote in range(VOTES):
        row = by_call.get(f"importance_{vote}")
        if row is None:
            continue
        votes += 1
        for rank, label in enumerate(row["value"]):
            key = key_of(row, label)
            points[key] = points.get(key, 0) + (M - rank)
        if not first_order:
            first_order = {key_of(row, label): i for i, label in enumerate(sorted(row["labels"]))}
    out = {"_votes": votes}
    ranked = sorted(points, key=lambda k: (-points[k], first_order.get(k, 10**6), k))
    out["importance"] = set(ranked[:M]) if votes else None

    groups_row = by_call.get("groups")
    if groups_row is None:
        out["consensus"] = None
        out["importance_distinct"] = None
        return out
    groups = [[key_of(groups_row, label) for label in group] for group in groups_row["value"]]
    listed = {key for group in groups for key in group}
    groups.extend([key] for key in keys if key not in listed)

    def score(key):
        return runs[key[0]]["findings"][key[1]]["score"]

    def best(group):
        return max(group, key=lambda k: (score(k), -keys.index(k)))

    order = sorted(
        range(len(groups)),
        key=lambda g: (-len({k[0] for k in groups[g]}), -max(score(k) for k in groups[g]), g),
    )
    out["consensus"] = {best(groups[g]) for g in order[:M]}
    out["_groups"] = len(groups)
    out["_groups_in_several_runs"] = sum(1 for g in groups if len({k[0] for k in g}) > 1)
    group_of = {key: g for g, group in enumerate(groups) for key in group}
    if votes:
        chosen, used = [], set()
        for key in ranked:
            if group_of[key] not in used:
                chosen.append(key)
                used.add(group_of[key])
            if len(chosen) == M:
                break
        out["importance_distinct"] = set(chosen)
    else:
        out["importance_distinct"] = None
    return out


def read(args, by_task, wanted):
    answers = read_jsonl(os.path.join(args.out_dir, "answers.jsonl"))
    ledger = read_jsonl(os.path.join(args.out_dir, "ledger.jsonl"))
    rng = random.Random(pool_select.BOOT_SEED)
    names = ("importance", "consensus", "importance_distinct")
    rows, missing, votes, groups, shared = [], {n: 0 for n in names}, [], [], []
    for task in sorted(by_task):
        runs = by_task[task]
        base = pool_select.read_task(runs, M, 0.6, rng)
        chosen = selections_of_task(task, runs, answers)
        row = {
            "single": base["single"],
            "judge": base["find_judge"],
            "random": base["find_random"],
            "oracle": base[f"pooled_k{len(runs)}"],
        }
        for name in names:
            if chosen[name] is None:
                missing[name] += 1
                row[name] = 0.0  # a task without a usable answer counts as nothing chosen
            else:
                row[name] = pool_select.hidden_of_findings(runs, chosen[name])
        votes.append(chosen["_votes"])
        if "_groups" in chosen:
            groups.append(chosen["_groups"] / base["_n_findings"])
            shared.append(chosen["_groups_in_several_runs"])
        rows.append(row)
    n = len(rows)
    rng = random.Random(pool_select.BOOT_SEED)

    def stat(values):
        low, high = pool_select.interval(values, rng)
        return {"mean": sum(values) / n, "interval": [low, high]}

    summary = {
        "tasks": n,
        "runs": [f"{arm}:s{seed}" for arm, seed in wanted],
        "m": M,
        "votes": VOTES,
        "model": args.model,
        "readings": {name: stat([r[name] for r in rows]) for name in ("single", "random", "judge", *names, "oracle")},
        "minus_single": {name: stat([r[name] - r["single"] for r in rows]) for name in ("random", "judge", *names, "oracle")},
        "minus_judge": {name: stat([r[name] - r["judge"] for r in rows]) for name in names},
        "tasks_without_usable_answer": missing,
        "mean_importance_votes_per_task": sum(votes) / n,
        "mean_groups_per_candidate": sum(groups) / len(groups) if groups else None,
        "mean_groups_found_by_several_runs": sum(shared) / len(shared) if shared else None,
        "calls": len([r for r in ledger if "usd" in r]),
        "call_errors": len([r for r in ledger if "error" in r]),
        "prompt_tokens": sum(r.get("prompt_tokens", 0) for r in ledger),
        "completion_tokens": sum(r.get("completion_tokens", 0) for r in ledger),
        "usd": sum(r.get("usd", 0.0) for r in ledger),
    }
    gain = summary["minus_single"]["oracle"]["mean"]
    summary["share_of_oracle_gain"] = {
        name: (summary["minus_single"][name]["mean"] / gain if gain else None) for name in ("judge", *names)
    }
    if pool_select.SCORE_MODE != "judge":
        summary["judge_score"] = pool_select.SCORE_MODE
        print(f"judge score of a finding: {pool_select.SCORE_MODE}")
    print(render(summary))
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8", newline="\n") as f:
            json.dump(summary, f, indent=1, sort_keys=True)
            f.write("\n")
    return 0


def render(s):
    def sg(x):
        return f"{x:+.2f}"

    lines = [
        f"model_selectors | {s['tasks']} tasks | runs {', '.join(s['runs'])} | {s['m']} findings chosen | model {s['model']}",
        f"calls {s['calls']} (errors {s['call_errors']}) | prompt tokens {s['prompt_tokens']} | "
        f"completion tokens {s['completion_tokens']} | ${s['usd']:.4f}",
        "hidden target, mean over tasks [95% bootstrap interval]; difference from one run; share of the oracle's gain",
    ]
    for name in ("single", "random", "judge", "importance", "consensus", "importance_distinct", "oracle"):
        r = s["readings"][name]
        text = f"  {name:<20s} {r['mean']:.2f} [{r['interval'][0]:.2f}, {r['interval'][1]:.2f}]"
        if name != "single":
            d = s["minus_single"][name]
            text += f" | {sg(d['mean'])} [{sg(d['interval'][0])}, {sg(d['interval'][1])}]"
        if name in s["share_of_oracle_gain"] and s["share_of_oracle_gain"][name] is not None:
            text += f" | share {s['share_of_oracle_gain'][name]:.2f}"
        lines.append(text)
    lines.append("difference from the judge's five best findings")
    for name, d in s["minus_judge"].items():
        lines.append(f"  {name:<20s} {sg(d['mean'])} [{sg(d['interval'][0])}, {sg(d['interval'][1])}]")
    lines.append(
        f"tasks without a usable answer: {s['tasks_without_usable_answer']} | importance votes per task "
        f"{s['mean_importance_votes_per_task']:.2f} | groups per candidate "
        + (f"{s['mean_groups_per_candidate']:.2f}" if s["mean_groups_per_candidate"] is not None else "n/a")
        + " | groups found by several runs, per task "
        + (f"{s['mean_groups_found_by_several_runs']:.2f}" if s["mean_groups_found_by_several_runs"] is not None else "n/a")
    )
    return "\n".join(lines)


def plan(args, by_task, dropped):
    calls = tokens = findings = 0
    for task in sorted(by_task):
        keys = candidates(by_task[task])
        findings += len(keys)
        for _, kind, labels in calls_of_task(task, keys):
            calls += 1
            tokens += estimate_tokens(messages(kind, args.tasks_dir, task, by_task[task], labels))
    worst = 2 * (tokens * PRICE["input"] + calls * 1500 * PRICE["output"]) / 1e6
    likely = (tokens * PRICE["input"] + calls * 400 * PRICE["output"]) / 1e6
    print(
        f"tasks {len(by_task)} (without every run: {dropped}) | candidates {findings} ({findings / len(by_task):.1f} per task) | "
        f"calls {calls} | prompt tokens about {tokens / 1e6:.2f} M | cost about ${likely:.2f}, at most ${worst:.2f} "
        "(every call asked twice, longest answers)"
    )
    return 0


# --- self-test


def selftest():
    def finding(text, score):
        return {"claim_text": text, "score": score, "families": {"separated_validation": {"points": 0}}}

    def scoring(cards, findings):
        level = sum(c[0] for c in cards.values()) / len(cards)
        return {
            "run_results": [
                {
                    "findings": [dict(finding(t, s), discovery_id=fid) for fid, (t, s) in findings.items()],
                    "run": {
                        "hidden_target_recovery_0_10": 10 * level,
                        "top_discovery_quality_0_80": 50,
                        "target_matches": [{"card_id": c, "level": lv, "discovery_id": fid} for c, (lv, fid) in cards.items()],
                    },
                }
            ]
        }

    with tempfile.TemporaryDirectory() as tmp:
        root, tasks_dir, out_dir = os.path.join(tmp, "root"), os.path.join(tmp, "tasks"), os.path.join(tmp, "out")
        # two tasks, three runs each; in every run finding f1 states result "alpha"; card A is alpha, card B is beta
        layout = {
            "T_one": {
                1: ({"A": (1.0, "f1"), "B": (0.0, None)}, {"f1": ("alpha rises", 60), "f2": ("gamma flat", 90), "f3": ("delta", 80)}),
                2: ({"A": (0.5, "f1"), "B": (1.0, "f3")}, {"f1": ("alpha rises", 50), "f2": ("epsilon", 95), "f3": ("beta falls", 40)}),
                3: ({"A": (1.0, "f1"), "B": (0.0, None)}, {"f1": ("alpha rises", 70), "f2": ("zeta", 85), "f3": ("eta", 75)}),
            },
            "T_two": {
                1: ({"A": (0.0, None), "B": (0.0, None)}, {"f1": ("alpha rises", 60), "f2": ("theta", 90), "f3": ("iota", 80)}),
                2: ({"A": (0.0, None), "B": (0.0, None)}, {"f1": ("alpha rises", 50), "f2": ("kappa", 95), "f3": ("lambda", 40)}),
                3: ({"A": (1.0, "f2"), "B": (0.0, None)}, {"f1": ("alpha rises", 70), "f2": ("mu", 85), "f3": ("nu", 75)}),
            },
        }
        for task, runs in layout.items():
            os.makedirs(os.path.join(tasks_dir, task))
            for name in ("ResearchObjective.md", "DATA_GUIDE.md"):
                with open(os.path.join(tasks_dir, task, name), "w", encoding="utf-8") as f:
                    f.write(f"{name} of {task}")
            for seed, (cards, findings) in runs.items():
                d = os.path.join(root, "arm", task, f"s{seed}", "final")
                os.makedirs(d)
                with open(os.path.join(d, "final_scoring_result.json"), "w", encoding="utf-8") as f:
                    json.dump(scoring(cards, findings), f)

        state = {"requests": 0, "bad_first": True}

        class Mock(http.server.BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                state["requests"] += 1
                assert self.headers["Authorization"] == "Bearer test-key"
                assert body["temperature"] == 0 and body["reasoning"] == {"enabled": False}
                user = body["messages"][1]["content"]
                labels = re.findall(r"\[(C\d\d)\] ([^\n]*)", user)
                if "Group the candidates" in body["messages"][0]["content"]:
                    by_text = {}
                    for label, text in labels:
                        by_text.setdefault(text, []).append(label)
                    answer = {"groups": list(by_text.values())}
                else:
                    assert "ResearchObjective.md of" in user
                    # the mock's "importance": results whose text has "beta" or "alpha" first, then by label
                    order = sorted(labels, key=lambda x: (0 if "beta" in x[1] else 1 if "alpha" in x[1] else 2, x[0]))
                    answer = {"chosen": [label for label, _ in order[:5]]}
                    if state["bad_first"]:
                        state["bad_first"] = False
                        answer = {"chosen": ["C01"]}  # an answer that cannot be used: asked again
                text = "Here you are: " + json.dumps(answer)
                data = json.dumps(
                    {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 1000, "completion_tokens": 100}}
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Mock)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        endpoint = f"http://127.0.0.1:{server.server_address[1]}/v1"
        wanted = [("arm", 1), ("arm", 2), ("arm", 3)]
        by_task, dropped = pool_select.read_runs(root, wanted)
        args = argparse.Namespace(
            tasks_dir=tasks_dir, out_dir=out_dir, endpoint=endpoint, model="mock", key="test-key", budget_usd=1.0,
            workers=1, limit_tasks=0, json_out=os.path.join(tmp, "s.json"),
        )
        assert dropped == 0 and len(by_task) == 2
        run_calls(args, by_task)
        made = state["requests"]
        assert made == 2 * (VOTES + 1) + 1, made  # one answer was asked again
        run_calls(args, by_task)
        assert state["requests"] == made  # nothing is asked twice
        read(args, by_task, wanted)
        with open(args.json_out, encoding="utf-8") as f:
            s = json.load(f)
        # T_one: importance picks beta and alpha findings: card A at 1.0, card B at 1.0 -> 10; T_two: alpha findings
        # only (card A's match "mu" is not chosen: 4 other results are picked by label) ...
        answers = read_jsonl(os.path.join(out_dir, "answers.jsonl"))
        one = selections_of_task("T_one", by_task["T_one"], answers)
        assert pool_select.hidden_of_findings(by_task["T_one"], one["importance"]) == 10.0
        # consensus: "alpha rises" is the only group found by all three runs; its representative is run 3's (score 70)
        assert (("arm", 3), "f1") in one["consensus"] and one["_groups"] == 7 and one["_groups_in_several_runs"] == 1
        assert one["_votes"] == VOTES and len(one["importance"]) == 5
        assert 1 <= len(one["importance_distinct"]) <= 5  # only candidates that got a vote are ranked
        assert sum(1 for key in one["importance_distinct"] if key[1] == "f1") == 1  # one alpha finding only
        assert s["tasks"] == 2 and s["tasks_without_usable_answer"] == {"importance": 0, "consensus": 0, "importance_distinct": 0}
        assert abs(s["usd"] - (made * (1000 * 0.09 + 100 * 0.18) / 1e6)) < 1e-9
        # the budget stops the calls
        args2 = argparse.Namespace(**{**vars(args), "out_dir": os.path.join(tmp, "out2"), "budget_usd": 0.0})
        run_calls(args2, by_task)
        assert state["requests"] == made
        server.shutdown()
    assert valid_importance({"chosen": ["C01", "C01", "C02", "C03", "C04", "C05"]}, {f"C0{i}": 1 for i in range(1, 7)}) == [
        "C01", "C02", "C03", "C04", "C05",
    ]
    assert valid_groups({"groups": [["C01", "C02"], ["C02", "C03"]]}, {"C01": 1, "C02": 1, "C03": 1}) == [["C01", "C02"], ["C03"]]
    assert valid_groups({"groups": [["C01"]]}, {f"C0{i}": 1 for i in range(1, 8)}) is None
    assert first_json('noise {"a": {"b": 1}} tail') == {"a": {"b": 1}}
    print("selftest ok")
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("mode", choices=("plan", "call", "read", "selftest"))
    parser.add_argument("--root")
    parser.add_argument("--runs")
    parser.add_argument("--tasks-dir")
    parser.add_argument("--out-dir")
    parser.add_argument("--endpoint")
    parser.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Flash")
    parser.add_argument("--key-env", default="MODEL_API_KEY")
    parser.add_argument("--budget-usd", type=float, default=0.8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit-tasks", type=int, default=0)
    parser.add_argument("--json-out")
    pool_select.add_score_argument(parser)
    args = parser.parse_args()
    if args.mode == "selftest":
        return selftest()
    wanted = [(arm, int(seed)) for arm, seed in (item.split(":") for item in args.runs.split(","))]
    pool_select.use_score_argument(args)  # no prompt holds a judge score: only "read" depends on it
    by_task, dropped = pool_select.read_runs(args.root, wanted)
    by_task = {task: runs for task, runs in by_task.items() if os.path.isdir(os.path.join(args.tasks_dir, task))}
    if args.mode == "plan":
        return plan(args, by_task, dropped)
    if args.mode == "call":
        args.key = os.environ.get(args.key_env, "")
        return run_calls(args, by_task)
    return read(args, by_task, wanted)


if __name__ == "__main__":
    sys.exit(main())
