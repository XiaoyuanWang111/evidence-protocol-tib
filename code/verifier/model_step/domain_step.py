"""The domain step: label each grouping column of a table as processing, substantive or unknown, and say whether the
table's texts state that the conditions of measurement or of data production differed between its levels.

One function labels the columns of one table from texts and column summaries that the caller gives:

    import domain_step
    from harness import client

    llm = client.LLM(budget_usd=0.40, ledger_path="ledger.jsonl", cache_dir="cache")
    out = domain_step.label_columns(llm, objective=OBJECTIVE, guide=GUIDE, table="data/x.tsv", rows=240,
                                    columns=["lot", "site"], summaries={"lot": S1, "site": S2})

  client      a harness.client.LLM (or anything with its chat(messages, purpose=, max_tokens=, json_mode=,
              temperature=) returning {content, request_sha, from_cache, cost_usd, usage, finish_reason}); the LLM
              needs an OpenAI-compatible endpoint (harness/config.py: VERIFIER_ENDPOINT, VERIFIER_MODEL).
  objective, guide   the research objective and the data guide (the description of the table and its columns) as
              text; clipped here to OBJECTIVE_CHARS and GUIDE_CHARS (harness.taskview._clip).
  table, rows the table's name as the model should read it and its number of rows.
  columns     the grouping column names in the caller's order (the order "in_order"; the order "reversed" is asked
              too).
  summaries   {column: {"levels", "min_rows", "max_rows", "examples": [[value, rows], ...]}}; level_summary(df,
              column, k) builds one from a pandas DataFrame (k = EXAMPLES example values; 0 shows none).
  returns     {"roles": {column: role}, "stated": {column: bool}, "agree": {column: bool},
              "agree_stated": {column: bool}, "orders": {order: [column]}, "orders_identical": bool,
              "answers": {order: {"parsed": {column: {role, stated, reason}} or None, "problem": str or None,
                                  "calls": [{request_sha, from_cache, cost_usd, usage, finish_reason, content}]}}}
  The function opens no file and writes nothing; a client's BudgetExceeded propagates. prompt_sha256(examples) is
  the hash of everything that shapes a request (the three prompt texts and the constants of prompt_config).

WHAT THE MODEL SEES (user_message). The objective and the guide (clipped); the table's name and its number of rows;
and per column its name, its number of distinct values and the smallest and largest number of rows per value, and,
when EXAMPLES > 0, its EXAMPLES most frequent values with their row counts. Nothing else: no finding, effect, claim or
verdict, and nothing of the rule.

THE CALLS. One chat call per table and order of the columns (ORDERS: the caller's order and its reverse), the
verifier's model (harness/config.py MODEL), temperature 0, JSON mode, MAX_TOKENS; the client caches every answer on
disk by the sha256 of the request, so a rerun costs nothing. A table with one column, whose two orders are the same
prompt, is asked once and that answer stands for both orders. The answer must be
{"columns": [{"column", "role", "stated", "reason"}]} with every listed column once, a role of ROLES and "stated" a
JSON true or false; otherwise one repair call (REPAIR_TEMPLATE) names the problem. A column's role is the role both
orders gave; it is "unknown" when they differ or when an order gave no valid answer after the repair. Its "stated" is
true only when both orders gave a valid answer with "stated": true.

"stated" asks only what the texts say: true when the research objective or the data guide states that the conditions
of measurement or of data production differed between the column's levels (for example a guide that says each
compilation used its own method); false otherwise, also when such a difference is likely in the field.
"""

import collections
import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (HERE, os.path.join(os.path.dirname(HERE), "rule")):
    if _p not in sys.path:
        sys.path.insert(0 if _p == HERE else len(sys.path), _p)

from harness import config as XC
from harness import taskview as XT

import refute_rule as RR

ROLES = ("processing", "substantive", "unknown")
ORDERS = ("in_order", "reversed")
VIEW_CHARS = 9000            # the characters of a task view the texts are taken from (part of the prompt's hash)
OBJECTIVE_CHARS = 4000
GUIDE_CHARS = 8000
EXAMPLES = 0                 # most frequent values shown per column (0: names and counts only)
EXAMPLE_CHARS = 40
MAX_TOKENS = 2000
REASON_CHARS = 300
PURPOSE = "domain"

SYSTEM = """You classify the grouping columns of one data table from a research task. A grouping column splits the \
rows of the table into groups, one group per value (its levels). For each column, decide what its levels are, \
using the task's texts, the column's name and values, and what is known in the field.

Roles:
- "processing": the levels are units at which the conditions of measurement or of data production change: a \
batch, plate, run, lane, chip or array; a date, session or campaign of measurement; an instrument, facility, \
detector, calibration standard or measurement technique; an operator or observer; the laboratory, study, \
publication, reference, database or compilation that the rows come from; a setting of sample preparation or of \
analysis (a filter or sieve size, the size fraction analysed, the standard used to normalise a measurement).
- "substantive": the levels are properties of the units studied: a place, region or site; a species, strain, \
genotype or population; a method or treatment applied to the units (how a material was made, what a subject \
received); a material, sample or tissue type; a sex or age class; a category, class or type of the object \
studied; an identifier of a studied object, event, series, group or individual; a time point or duration of a \
time course or of the experimental design (when the units were observed or how long they were treated).
- "unknown": the texts, the name and the values do not show which of the two the column is, the column is both, \
or its levels have no stated meaning (for example a column without a real name that the texts do not describe).

Answer "processing" only when the column's name, its values or the texts show that its levels are such units of \
measurement or data production. That the levels were observed or recorded separately is not enough: separate \
series, events or individuals of the study are substantive.

After the role, say for each column whether the task's texts (the research objective and the data guide) state \
that the conditions of measurement or of data production differed between the column's levels ("stated"): true \
when the texts say so for this column or for what its levels are, for example that each compilation or study used \
its own method, or that the levels were measured with different techniques, instruments, standards or protocols; \
false when the texts do not say so, even when such a difference is likely in the field. Judge "stated" from what \
the texts say only; it does not change the role.

Answer with one JSON object and nothing else:
{"columns": [{"column": "<the column name exactly as given>", "reason": "<one short sentence on what the levels \
are>", "role": "processing" or "substantive" or "unknown", "stated": true or false}]}
List every column given, once each, in the order given."""

USER_TEMPLATE = """RESEARCH OBJECTIVE
{objective}

DATA GUIDE
{guide}

TABLE
{table}: {rows} rows

GROUPING COLUMNS
{columns}"""

REPAIR_TEMPLATE = """Your answer could not be used: {problem}. Answer again with the JSON object only, with one \
entry for each of these columns, in this order: {names}."""


# ------------------------------------------------------------------------------------------------ constants
def prompt_config(examples=EXAMPLES):
    return {"model": XC.MODEL, "temperature": 0, "json_mode": True,
            "max_tokens": MAX_TOKENS, "view_chars": VIEW_CHARS, "objective_chars": OBJECTIVE_CHARS,
            "guide_chars": GUIDE_CHARS, "examples": int(examples), "example_chars": EXAMPLE_CHARS,
            "orders": list(ORDERS), "roles": list(ROLES)}


def prompt_sha256(examples=EXAMPLES):
    """One hash over the three prompt texts and every constant that shapes a request."""
    h = hashlib.sha256()
    for part in (SYSTEM, USER_TEMPLATE, REPAIR_TEMPLATE,
                 json.dumps(prompt_config(examples), ensure_ascii=False, indent=1, sort_keys=True) + "\n"):
        h.update(part.encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ the prompt
def _clip_value(v):
    v = str(v).replace("\n", " ").replace("\r", " ")
    return v if len(v) <= EXAMPLE_CHARS else v[:EXAMPLE_CHARS - 3] + "..."


def level_summary(df, column, k=EXAMPLES):
    """{levels, min_rows, max_rows, examples: [[value, rows]]} of one column, its values read as
    refute_rule.block_structures reads them (str, stripped; refute_rule.MISSING left out)."""
    vals = ["" if v is None else str(v).strip() for v in df[column].tolist()]
    c = collections.Counter(v for v in vals if v.lower() not in RR.MISSING)
    order = sorted(c.items(), key=lambda kv: (-kv[1], kv[0]))
    return {"levels": len(c), "min_rows": min(c.values()) if c else 0, "max_rows": max(c.values()) if c else 0,
            "examples": [[_clip_value(v), n] for v, n in order[:max(0, int(k))]]}


def structure_line(column, summary):
    line = (f"- {json.dumps(column, ensure_ascii=False)}: {summary['levels']} distinct values, "
            f"{summary['min_rows']} to {summary['max_rows']} rows each")
    if summary["examples"]:
        line += "; most frequent: " + ", ".join(f"{json.dumps(v, ensure_ascii=False)} ({n})"
                                                for v, n in summary["examples"])
    return line


def clip_texts(objective, guide):
    """(objective, guide) clipped; clipping twice gives the same text."""
    return XT._clip(str(objective or ""), OBJECTIVE_CHARS), XT._clip(str(guide or ""), GUIDE_CHARS)


def user_message(objective, guide, table, rows, columns, summaries):
    """The user turn of one order: the clipped texts, the table's name and rows, one line per column."""
    return USER_TEMPLATE.format(objective=objective, guide=guide, table=table, rows=rows,
                                columns="\n".join(structure_line(c, summaries[c]) for c in columns))


def column_orders(columns):
    cols = list(columns)
    return {"in_order": cols, "reversed": cols[::-1]}


# ------------------------------------------------------------------------------------------------ the answer
_FENCE = re.compile(r"^```[a-zA-Z]*\s*|\s*```$")


def parse(content, columns):
    """({column: {role, stated, reason}}, problem): the model's answer checked against the listed columns."""
    text = _FENCE.sub("", (content or "").strip())
    i, j = text.find("{"), text.rfind("}")
    if i < 0 or j <= i:
        return None, "no JSON object in the answer"
    try:
        obj = json.loads(text[i:j + 1])
    except ValueError as exc:
        return None, f"the JSON does not parse ({str(exc)[:80]})"
    entries = obj.get("columns") if isinstance(obj, dict) else None
    if not isinstance(entries, list):
        return None, 'the object has no list "columns"'
    want = list(columns)
    stripped = {c.strip(): c for c in want}
    out = {}
    for e in entries:
        if not isinstance(e, dict) or not isinstance(e.get("column"), str):
            return None, "an entry is not an object with a column name"
        name = e["column"] if e["column"] in want else stripped.get(e["column"].strip())
        if name is None:
            return None, f"the column {json.dumps(e['column'][:80])} was not listed"
        if name in out:
            return None, f"the column {json.dumps(name[:80])} is given twice"
        role = e.get("role")
        if role not in ROLES:
            return None, f"the role of {json.dumps(name[:80])} is not one of {', '.join(ROLES)}"
        stated = e.get("stated")
        if not isinstance(stated, bool):
            return None, f'the "stated" of {json.dumps(name[:80])} is not true or false'
        out[name] = {"role": role, "stated": stated, "reason": str(e.get("reason") or "")[:REASON_CHARS]}
    missing = [c for c in want if c not in out]
    if missing:
        return None, f"no entry for {', '.join(json.dumps(c[:80]) for c in missing)}"
    return out, None


def _call(client, messages):
    r = client.chat(messages, purpose=PURPOSE, max_tokens=MAX_TOKENS, json_mode=True, temperature=0)
    return {"content": r["content"], "request_sha": r["request_sha"], "from_cache": r["from_cache"],
            "cost_usd": r["cost_usd"], "usage": r["usage"], "finish_reason": r["finish_reason"]}


def ask(client, user, columns):
    """One order: the call, its parse, and at most one repair call."""
    messages = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    first = _call(client, messages)
    parsed, problem = parse(first["content"], columns)
    out = {"calls": [first], "parsed": parsed, "problem": problem}
    if problem is not None:
        names = ", ".join(json.dumps(c, ensure_ascii=False) for c in columns)
        repair = messages + [{"role": "assistant", "content": first["content"]},
                             {"role": "user", "content": REPAIR_TEMPLATE.format(problem=problem, names=names)}]
        second = _call(client, repair)
        parsed, problem = parse(second["content"], columns)
        out.update(calls=[first, second], parsed=parsed, problem=problem)
    return out


def _given(answers, column, field="role"):
    return [(a["parsed"] or {}).get(column, {}).get(field) for a in answers.values()]


def agreement(answers, columns, field="role"):
    """{column: True when every order gave a valid answer and the same value of the field}."""
    return {c: None not in _given(answers, c, field) and len(set(_given(answers, c, field))) == 1 for c in columns}


def combine(answers, columns):
    """{column: role}: the role both orders gave, else unknown (module doc)."""
    agree = agreement(answers, columns)
    return {c: _given(answers, c)[0] if agree[c] else "unknown" for c in columns}


def combine_stated(answers, columns):
    """{column: bool}: true only when every order gave a valid answer with "stated": true."""
    return {c: all(v is True for v in _given(answers, c, "stated")) and bool(answers) for c in columns}


def label_columns(client, *, objective, guide, table, rows, columns, summaries):
    """Label the grouping columns of one table from texts and summaries given by the caller (module doc). Both
    orders are asked; an order identical to the first (one column) is not asked again."""
    columns = list(columns)
    if not columns or len(set(columns)) != len(columns):
        raise ValueError("columns must be a non-empty list of distinct names")
    missing = [c for c in columns if c not in summaries]
    if missing:
        raise ValueError(f"no summary for {len(missing)} of the columns")
    objective, guide = clip_texts(objective, guide)
    orders = column_orders(columns)
    answers = {}
    for name in ORDERS:
        if name != ORDERS[0] and orders[name] == orders[ORDERS[0]]:
            answers[name] = answers[ORDERS[0]]
            continue
        answers[name] = ask(client, user_message(objective, guide, table, rows, orders[name], summaries),
                            orders[name])
    return {"roles": combine(answers, columns), "stated": combine_stated(answers, columns),
            "agree": agreement(answers, columns), "agree_stated": agreement(answers, columns, "stated"),
            "orders": orders, "orders_identical": orders["in_order"] == orders["reversed"],
            "answers": {k: {"parsed": a["parsed"], "problem": a["problem"],
                            "calls": [{f: c[f] for f in ("request_sha", "from_cache", "cost_usd", "usage",
                                                         "finish_reason", "content")} for c in a["calls"]]}
                        for k, a in answers.items()}}
