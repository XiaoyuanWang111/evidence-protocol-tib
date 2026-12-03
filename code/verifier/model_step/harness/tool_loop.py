"""A bounded tool loop: the model runs Python on a task's data in the sandbox, then submits a payload.

    res = run_loop(client, system=SYSTEM, user=USER, data_dir="<world>/data", out_dir=OUT,
                   payload_schema={"type": "object", ...}, purpose="effect")
    res["end_reason"]   submitted | max_turns | budget | invalid | error
    res["payload"]      the validated payload (None unless submitted)
    res["usage"], res["cost_usd"], res["turns"], res["tool_calls"], res["submitted_via"] (tool | text)

Tools offered to the model: run_python(code), executed by sandbox.run_script against data_dir (a fresh working
dir per call; output clipped), and submit(...), whose arguments ARE the payload when payload_schema is an object
schema (otherwise submit takes {"payload": ...}). A payload that fails the schema gets one repair turn in which only
submit is offered; a second failure ends the loop with "invalid". The last allowed turn, a used-up tool-call cap
and a token cap that is about to be reached all switch to a submit-only turn with a short note.

Answers without a tool call are handled too: a fenced ```python block is executed as run_python and its output is
returned in a user message; a JSON object in the text that passes the schema counts as a submission
(submitted_via "text"); tool-call markup that the endpoint left in the content (DSML_CALL_RE) is parsed as tool
calls.

Everything is written under out_dir: transcript.json (messages and per-turn usage, rewritten after every turn),
scripts/step_NN.py and step_NN.json (each executed script and its sandbox result), and summary.json.
"""

import json
import os
import re

from . import client as llm_mod
from . import sandbox

RUN_PYTHON_DESCRIPTION = (
    "Run a self-contained Python 3.12 script in a sandbox without network access. The task's data files are under "
    "the directory named by the environment variable DATA_DIR (read-only). Each run starts in a new, empty working "
    "directory and nothing persists between runs. numpy, pandas, scipy, statsmodels, scikit-learn, h5py and "
    "openpyxl are installed. Print the numbers you need; long output is cut."
)
SUBMIT_DESCRIPTION = "Submit the final answer. This ends the task; call it exactly once."
NOTES = {
    "final": "No more code runs are available. Call submit now with what you have found.",
    "nudge": "Use the run_python tool to run code, and call submit when you are done.",
    "fenced": "Your python block was run as if you had called run_python. Output:\n{output}\n\n"
    "Next time call the run_python tool, and call submit when you are done.",
    "invalid": "The submission does not match the required schema:\n{errors}\nCall submit again with a corrected "
    "payload.",
    "no_calls_left": "error: no more code runs are available; call submit now.",
}


# --- a JSON-schema subset


_TYPES = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "boolean": lambda v: isinstance(v, bool),
    "null": lambda v: v is None,
}


def validate(value, schema, path="$"):
    """Errors of `value` against a JSON schema (a subset: type, enum, const, properties, required,
    additionalProperties, items, min/maxItems, uniqueItems, minimum, maximum, exclusiveMinimum/Maximum,
    min/maxLength, pattern, anyOf, oneOf, allOf). Unknown keywords are ignored. An empty list means valid."""
    if schema is True or schema is None or schema == {}:
        return []
    if schema is False:
        return [f"{path}: no value is allowed here"]
    errors = []
    types = schema.get("type")
    if types is not None:
        types = [types] if isinstance(types, str) else list(types)
        if not any(_TYPES.get(t, lambda v: True)(value) for t in types):
            return [f"{path}: expected {' or '.join(types)}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errors.append(f"{path}: must be one of {schema['enum']}")
    if "const" in schema and value != schema["const"]:
        errors.append(f"{path}: must equal {schema['const']!r}")
    if isinstance(value, dict):
        props = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in value:
                errors.append(f"{path}: missing required property '{key}'")
        for key, sub in value.items():
            if key in props:
                errors.extend(validate(sub, props[key], f"{path}.{key}"))
            elif schema.get("additionalProperties") is False:
                errors.append(f"{path}: unexpected property '{key}'")
            elif isinstance(schema.get("additionalProperties"), dict):
                errors.extend(validate(sub, schema["additionalProperties"], f"{path}.{key}"))
    if isinstance(value, list):
        if "minItems" in schema and len(value) < schema["minItems"]:
            errors.append(f"{path}: needs at least {schema['minItems']} items")
        if "maxItems" in schema and len(value) > schema["maxItems"]:
            errors.append(f"{path}: allows at most {schema['maxItems']} items")
        if schema.get("uniqueItems") and len({json.dumps(v, sort_keys=True) for v in value}) < len(value):
            errors.append(f"{path}: items must be unique")
        if isinstance(schema.get("items"), dict):
            for i, item in enumerate(value):
                errors.extend(validate(item, schema["items"], f"{path}[{i}]"))
    if _TYPES["number"](value):
        for key, ok in (
            ("minimum", lambda b: value >= b),
            ("maximum", lambda b: value <= b),
            ("exclusiveMinimum", lambda b: value > b),
            ("exclusiveMaximum", lambda b: value < b),
        ):
            if key in schema and isinstance(schema[key], (int, float)) and not ok(schema[key]):
                errors.append(f"{path}: violates {key} {schema[key]}")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errors.append(f"{path}: shorter than {schema['minLength']} characters")
        if "maxLength" in schema and len(value) > schema["maxLength"]:
            errors.append(f"{path}: longer than {schema['maxLength']} characters")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errors.append(f"{path}: does not match pattern {schema['pattern']}")
    if "allOf" in schema:
        for sub in schema["allOf"]:
            errors.extend(validate(value, sub, path))
    if "anyOf" in schema and not any(not validate(value, sub, path) for sub in schema["anyOf"]):
        errors.append(f"{path}: matches none of the allowed forms (anyOf)")
    if "oneOf" in schema and sum(1 for sub in schema["oneOf"] if not validate(value, sub, path)) != 1:
        errors.append(f"{path}: must match exactly one allowed form (oneOf)")
    return errors


# --- parsing model answers


FENCE_RE = re.compile(r"```([A-Za-z0-9_+-]*)[ \t]*\n(.*?)```", re.DOTALL)
DSML_CALL_RE = re.compile(
    r"tool[▁_ ]sep[｜|]>\s*([A-Za-z_][A-Za-z0-9_]*)\s*(.*?)(?:<[｜|]tool[▁_ ]call[▁_ ]end|$)", re.DOTALL
)


def fenced_blocks(text):
    """[(language, code)] of the fenced blocks in a text."""
    return [(lang.lower(), code) for lang, code in FENCE_RE.findall(text or "")]


def python_from_text(text):
    blocks = [code for lang, code in fenced_blocks(text) if lang in ("python", "py", "python3")]
    if not blocks:
        for lang, code in fenced_blocks(text):
            if lang == "" and not code.lstrip().startswith(("{", "[")) and re.search(r"\b(import|print)\b", code):
                blocks.append(code)
    return "\n\n".join(b.strip("\n") for b in blocks) if blocks else None


def first_json_object(text):
    start = (text or "").find("{")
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


def markup_tool_calls(text):
    """Tool calls written as DeepSeek special-token markup in the content (the endpoint failed to parse them)."""
    if not text or "tool" not in text or ("<｜tool" not in text and "<|tool" not in text):
        return []
    calls = []
    for i, (name, rest) in enumerate(DSML_CALL_RE.findall(text)):
        args = first_json_object(rest)
        if args is not None:
            calls.append(
                {"id": f"markup_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
            )
    return calls


# --- the loop


def _tool_defs(payload_schema, run_description, submit_description):
    is_object = isinstance(payload_schema, dict) and payload_schema.get("type") == "object"
    params = (
        payload_schema
        if is_object
        else {"type": "object", "properties": {"payload": payload_schema}, "required": ["payload"]}
    )
    run = {
        "type": "function",
        "function": {
            "name": "run_python",
            "description": run_description,
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string", "description": "The script."}},
                "required": ["code"],
            },
        },
    }
    submit = {
        "type": "function",
        "function": {"name": "submit", "description": submit_description, "parameters": params},
    }
    return run, submit, is_object


def _clean_assistant(message):
    out = {"role": "assistant", "content": message.get("content") or ""}
    if message.get("tool_calls"):
        out["tool_calls"] = [
            {
                "id": c.get("id"),
                "type": c.get("type") or "function",
                "function": {
                    "name": (c.get("function") or {}).get("name"),
                    "arguments": (c.get("function") or {}).get("arguments") or "{}",
                },
            }
            for c in message["tool_calls"]
        ]
    return out


def render_execution(res, limit):
    head = f"status: {res['status']}"
    if res["returncode"] is not None:
        head += f" (exit {res['returncode']})"
    if res["signal"]:
        head += f" (signal {res['signal']})"
    if res["limit_hit"]:
        head += f" (limit hit: {res['limit_hit']})"
    # no timings here: the text goes into the next request, and identical reruns must hit the cache
    parts = [head, "--- stdout ---", sandbox.clip(res["stdout"], limit) or "(empty)"]
    if res["stderr"].strip():
        parts += ["--- stderr ---", sandbox.clip(res["stderr"], max(500, limit // 3))]
    if res["result"] is not None:
        parts += [
            "--- result.json ---",
            sandbox.clip(json.dumps(res["result"], ensure_ascii=False), max(500, limit // 3)),
        ]
    elif res["result_error"]:
        parts += [f"--- result.json --- {res['result_error']}"]
    if res["setup_error"]:
        parts += ["--- sandbox error ---", res["setup_error"][-500:]]
    return "\n".join(parts)


def run_loop(
    client,
    *,
    system,
    user,
    data_dir,
    out_dir,
    payload_schema,
    purpose,
    max_turns=8,
    max_tool_calls=12,
    max_total_tokens=150_000,
    max_tokens_per_call=4096,
    tool_output_chars=6000,
    sandbox_opts=None,
    variant=0,
    files=None,
    run_python_description=RUN_PYTHON_DESCRIPTION,
    submit_description=SUBMIT_DESCRIPTION,
    notes=None,
):
    """Run the loop; see the module docstring. `client` is an llm.LLM; `sandbox_opts` go to sandbox.run_script."""
    notes = {**NOTES, **(notes or {})}
    os.makedirs(os.path.join(out_dir, "scripts"), exist_ok=True)
    run_tool, submit_tool, is_object = _tool_defs(payload_schema, run_python_description, submit_description)
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    turns_meta, executions = [], []
    st = {
        "turns": 0,
        "tool_calls": 0,
        "fenced_runs": 0,
        "tokens": 0,
        "cost": 0.0,
        "repair_pending": False,
        "repair_used": False,
        "final_noted": False,
        "payload": None,
        "end": None,
        "via": None,
        "invalid_payload": None,
        "errors": [],
        "last_prompt": 0,
    }
    usage = {"prompt_tokens": 0, "cached_tokens": 0, "completion_tokens": 0, "calls": 0, "cache_hits": 0}

    def save():
        with open(os.path.join(out_dir, "transcript.json"), "w", encoding="utf-8") as f:
            json.dump(
                {
                    "purpose": purpose,
                    "variant": variant,
                    "messages": messages,
                    "turns": turns_meta,
                    "executions": executions,
                    "end_reason": st["end"],
                },
                f,
                ensure_ascii=False,
                indent=1,
            )

    def execute(code):
        st["tool_calls"] += 1
        n = st["tool_calls"]
        with open(os.path.join(out_dir, "scripts", f"step_{n:02d}.py"), "w", encoding="utf-8") as f:
            f.write(code)
        res = sandbox.run_script(code, data_dir, files=files, **(sandbox_opts or {}))
        with open(os.path.join(out_dir, "scripts", f"step_{n:02d}.json"), "w", encoding="utf-8") as f:
            json.dump(res, f, ensure_ascii=False, indent=1)
        executions.append(
            {
                "step": n,
                "status": res["status"],
                "wall_s": res["wall_s"],
                "data_modified": res["data_modified"],
                "isolation": res["isolation"]["mode"],
            }
        )
        if res["data_modified"]:
            st["errors"].append(f"step {n}: data dir modified: {res['data_changes']}")
        return render_execution(res, tool_output_chars)

    def accept(raw, via):
        """Validate a submission. Returns (accepted, message for the model)."""
        payload = raw
        if (
            is_object
            and isinstance(raw, dict)
            and set(raw) == {"payload"}
            and "payload" not in payload_schema.get("properties", {})
        ):
            payload = raw["payload"]
        elif not is_object:
            payload = raw.get("payload") if isinstance(raw, dict) else raw
        errors = validate(payload, payload_schema)
        if not errors:
            st.update(payload=payload, end="submitted", via=via)
            return True, "submitted"
        st["invalid_payload"] = payload
        if st["repair_used"]:
            st["end"] = "invalid"
            return False, "invalid"
        st["repair_used"] = st["repair_pending"] = True
        return False, notes["invalid"].format(errors="\n".join(f"- {e}" for e in errors[:15]))

    while st["end"] is None:
        repair = st["repair_pending"]
        if st["turns"] >= max_turns and not repair:
            st["end"] = "max_turns"
            break
        final = repair or st["turns"] >= max_turns - 1 or st["tool_calls"] >= max_tool_calls
        est_prompt = max(st["last_prompt"], len(llm_mod.canonical(messages)) / 3.0)
        max_tokens = max_tokens_per_call
        if st["tokens"] + est_prompt + max_tokens > max_total_tokens:
            room = max_total_tokens - st["tokens"] - est_prompt
            if room < 500:
                st["end"] = "budget"
                break
            final, max_tokens = True, int(room)
        if final and not repair and not st["final_noted"]:
            messages.append({"role": "user", "content": notes["final"]})
            st["final_noted"] = True
        tools = [submit_tool] if final else [run_tool, submit_tool]
        try:
            out = client.chat(messages, purpose=purpose, max_tokens=max_tokens, tools=tools, variant=variant)
        except llm_mod.BudgetExceeded as exc:
            st["end"] = "budget"
            st["errors"].append(str(exc))
            break
        except llm_mod.LLMError as exc:
            st["end"] = "error"
            st["errors"].append(str(exc))
            break
        st["turns"] += 1
        st["repair_pending"] = False
        u = out["usage"]
        st["tokens"] += u["prompt_tokens"] + u["completion_tokens"]
        st["last_prompt"] = u["prompt_tokens"] + u["completion_tokens"]
        st["cost"] += out["cost_usd"]
        for k in ("prompt_tokens", "cached_tokens", "completion_tokens"):
            usage[k] += u[k]
        usage["calls"] += 1
        usage["cache_hits"] += int(out["from_cache"])
        calls = out["tool_calls"] or markup_tool_calls(out["content"])
        turns_meta.append(
            {
                "turn": st["turns"],
                "usage": u,
                "cost_usd": out["cost_usd"],
                "from_cache": out["from_cache"],
                "latency_s": out["latency_s"],
                "finish_reason": out["finish_reason"],
                "tools_offered": [t["function"]["name"] for t in tools],
                "tool_calls": len(calls),
                "request_sha": out["request_sha"],
                "markup_calls": bool(calls and not out["tool_calls"]),
            }
        )
        assistant = _clean_assistant({"content": out["content"], "tool_calls": calls})
        messages.append(assistant)
        if not calls:
            code = python_from_text(out["content"])
            if code and not final:
                st["fenced_runs"] += 1
                result = execute(code)
                messages.append({"role": "user", "content": notes["fenced"].format(output=result)})
            else:
                candidate = first_json_object(out["content"])
                if (
                    candidate is not None
                    and not validate(
                        candidate if is_object else (candidate.get("payload") if isinstance(candidate, dict) else None),
                        payload_schema,
                    )
                    or repair
                    and candidate is not None
                ):
                    accept(candidate, "text")
                else:
                    messages.append({"role": "user", "content": notes["final"] if final else notes["nudge"]})
            save()
            continue
        for call in calls:
            fn = call.get("function") or {}
            name = fn.get("name")
            try:
                args = json.loads(fn.get("arguments") or "{}")
            except ValueError as exc:
                args, result = None, f"error: the arguments were not valid JSON ({exc}); send them again."
            if args is not None:
                if st["end"] is not None:
                    result = "ignored: the task has already ended."
                elif name == "run_python":
                    code = args.get("code") if isinstance(args, dict) else None
                    if final or st["tool_calls"] >= max_tool_calls:
                        result = notes["no_calls_left"]
                    elif not isinstance(code, str) or not code.strip():
                        result = "error: run_python needs a non-empty 'code' string."
                    else:
                        result = execute(code)
                elif name == "submit":
                    _, result = accept(args, "tool")
                else:
                    result = f"error: unknown tool {name!r}; the tools are run_python and submit."
            messages.append({"role": "tool", "tool_call_id": call.get("id") or "", "content": result})
        save()

    save()
    summary = {
        "end_reason": st["end"],
        "payload": st["payload"],
        "submitted_via": st["via"],
        "invalid_payload": st["invalid_payload"] if st["end"] == "invalid" else None,
        "turns": st["turns"],
        "tool_calls": st["tool_calls"],
        "fenced_runs": st["fenced_runs"],
        "usage": {**usage, "total_tokens": usage["prompt_tokens"] + usage["completion_tokens"]},
        "cost_usd": st["cost"],
        "errors": st["errors"],
        "out_dir": out_dir,
    }
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    return summary
