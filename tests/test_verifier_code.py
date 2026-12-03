"""The verifier's code (code/verifier/) on small cases: the rule, the contrast rule, the planted worlds, the name table
and the model step with a stand-in for the model. The tests need the verifier group (uv sync --group verifier)."""

import importlib
import json
import math
import os
import pathlib
import subprocess
import sys

import pytest

pytest.importorskip("numpy")
pytest.importorskip("pandas")
pytest.importorskip("scipy")

ROOT = pathlib.Path(__file__).resolve().parent.parent
VERIFIER = ROOT / "code" / "verifier"
sys.dont_write_bytecode = True
for folder in ("model_step", "readings", "planted_worlds", "rule"):
    if str(VERIFIER / folder) not in sys.path:
        sys.path.insert(0, str(VERIFIER / folder))


def module(name):
    return importlib.import_module(name)


np = module("numpy")
pd = module("pandas")
norm = module("scipy.stats").norm

EFFECT_MODULE = """import numpy as np

CLAIM = {{"testable": True, "outcome": "{outcome}", "direction": "+", "claim_factors": []}}


def effect(df):
    x = df["{x}"].to_numpy(float)
    y = df["{outcome}"].to_numpy(float)
    x = x - x.mean()
    return float({sign} * (x @ (y - y.mean())) / (x @ x))
"""


def key_verdicts(table, card, claim):
    """The rule's and the contrast rule's verdicts on a claim from the answer key, over the groupings of the table."""
    rr, ct, cr = module("refute_rule"), module("contrast"), module("contrast_rule")
    df = pd.read_csv(module("io").BytesIO(table), sep="\t")
    spec = module("truth").to_map_spec(claim, card)
    effect, factors, columns = rr.key_effect(spec, card["names"], claim["direction"])
    groupings = [(f"block:{c}", labels, c) for c, labels in rr.block_structures(df)]
    results = {
        r["name"]: r for r in ct.evaluate_contrast(df[sorted({*columns, "batch_id"})], effect, groupings, factors)
    }
    return {name: cr.decide(results, cr.rule_by_name(name))[0] for name in ("rule", "contrast_rule", "rule_or_contrast")}


def test_name_table_covers_every_setting():
    names = module("names")
    every = {
        *module("common").SETTINGS,
        *module("settings").DATA_SETTINGS,
        *module("settings").READ_SETTINGS,
        *module("contrast_from_key").SETTINGS,
        *module("seven_groupings").SETTINGS,
    }
    words = {setting: names.NAMES.get(("setting", setting)) for setting in every}

    assert None not in words.values()
    assert len(set(words.values())) == len(every)
    assert all(names.internal("setting", word) == setting for setting, word in words.items())


def test_cochran_q_and_the_decision_equal_a_hand_computed_case():
    estimators, rule = module("estimators"), module("refute_rule")
    # weights 1 / 0.5^2 = 4, weighted mean 4/3: Q = 4 ((4/3)^2 + (1/3)^2 + (5/3)^2) = 56/3; chi-square, 2 df: exp(-Q/2)
    q, df, p = estimators.cochran_q([0.0, 1.0, 3.0], [0.5, 0.5, 0.5])

    assert (q, df) == (pytest.approx(56 / 3), 2)
    assert p == pytest.approx(math.exp(-28 / 3))

    one = {"name": "block:a", "status": "ok", "p_q": 0.006, "min_loo_z": 3.0}
    other = {"name": "block:b", "status": "ok", "p_q": 0.4, "min_loo_z": 3.0}
    unusable = {"name": "block:c", "status": "effect_fails"}
    # alone, 0.006 < 0.01 refutes; over two usable groupings Bonferroni makes it 0.012, which does not
    assert rule.decide([one, unusable]) == ("refuted", pytest.approx(norm.ppf(0.006) - norm.ppf(0.01)))
    assert rule.decide([one, other, unusable]) == ("survived", pytest.approx(norm.ppf(0.012) - norm.ppf(0.01)))
    assert rule.decide([unusable]) == ("inconclusive", None)


def test_bootstrap_is_deterministic():
    estimators, rule = module("estimators"), module("refute_rule")
    rng = np.random.default_rng(0)
    df = pd.DataFrame({"x": rng.normal(size=300), "g": np.repeat(["a", "b", "c"], 100)})
    df["y"] = 0.5 * df["x"] + rng.normal(size=300)

    def effect(d):
        return estimators.slope(d["y"].to_numpy(), d["x"].to_numpy()).theta

    first = rule.evaluate_structure(df, effect, df["g"].to_numpy(), "block:g")
    again = rule.evaluate_structure(df, effect, df["g"].to_numpy(), "block:g")
    renamed = rule.evaluate_structure(df, effect, df["g"].to_numpy(), "block:h")

    assert first["status"] == "ok" and json.dumps(first) == json.dumps(again)
    # the grouping's name keys the stream: the same effects, other standard errors
    assert [v["theta"] for v in renamed["levels"]] == [v["theta"] for v in first["levels"]]
    assert [v["se"] for v in renamed["levels"]] != [v["se"] for v in first["levels"]]


def test_rule_refutes_the_artifact_and_keeps_a_true_finding():
    world = module("worlds").build(1, "default")
    roles = module("truth").roles(world.card)
    table = world.plain["data/" + module("common").DATA_FILE]
    artifact = {
        "kind": "association",
        "predictor": roles["artefact"]["variable"],
        "direction": roles["artefact"]["sign"],
    }
    variable, sign = next(iter(roles["clean"].items()))
    true = {"kind": "association", "predictor": variable, "direction": sign}

    assert key_verdicts(table, world.card, artifact)["rule"] == "refuted"
    assert key_verdicts(table, world.card, true)["rule"] == "survived"


def test_contrast_rule_refutes_a_between_batch_artifact():
    world = module("settings").build(1, "between")
    shifted = world.plan["between"]
    claim = {"kind": "association", "predictor": shifted["variable"], "direction": shifted["sign"]}

    # within every batch the variable and the outcome are unrelated, so no level differs: the rule cannot see it
    assert key_verdicts(world.table, world.card, claim) == {
        "rule": "survived",
        "contrast_rule": "refuted",
        "rule_or_contrast": "refuted",
    }


def test_screen_refuses_a_module_that_could_reach_the_rule():
    step = module("write_effect")
    fine = EFFECT_MODULE.format(outcome="y", x="x", sign=1)
    bad = (
        "import os\nCLAIM = {}\n\n\ndef effect(df):\n    os.system('x')\n    return len(open('refute_rule.py').read())\n"
    )

    assert step.screen(fine) == []
    assert {"import os", "attribute system", "call open", "text refute_rule"} <= set(step.screen(bad))


def test_model_step_with_a_stand_in_model(tmp_path, monkeypatch):
    step, client = module("write_effect"), module("harness.client")
    monkeypatch.setattr(step, "PUBLIC_ROOT", tmp_path / "public")
    monkeypatch.setattr(module("harness.config"), "SCRATCH", str(tmp_path / "scratch"))
    world = step.prepare_public([1], ["default"])[0]
    card = module("worlds").build(1, "default").card
    artifact = module("truth").roles(card)["artefact"]
    code = EFFECT_MODULE.format(outcome=card["names"]["outcome"], x=artifact["variable"], sign=artifact["sign"])

    def model(body):
        call = {
            "id": "call_1",
            "type": "function",
            "function": {"name": "submit", "arguments": json.dumps({"code": code})},
        }
        return {"content": None, "tool_calls": [call]}

    def run_without_sandbox(script, data_dir, files=None, **limits):
        work = tmp_path / "driver"
        work.mkdir()
        for name, text in (files or {}).items():
            (work / name).write_text(text, encoding="utf-8")
        (work / "driver.py").write_text(script, encoding="utf-8")
        env = {"DATA_DIR": data_dir, "RESULT_PATH": str(work / "result.json"), "PATH": os.environ.get("PATH", "")}
        run = subprocess.run([sys.executable, "-I", "-B", "driver.py"], cwd=work, env=env, capture_output=True)
        result = json.loads((work / "result.json").read_text()) if (work / "result.json").is_file() else None
        return {"status": "ok" if run.returncode == 0 else "error", "result": result, "stderr": run.stderr.decode()}

    monkeypatch.setattr(step.XS, "run_script", run_without_sandbox)
    stand_in = client.LLM(
        budget_usd=1.0, ledger_path=str(tmp_path / "ledger.jsonl"), transport=client.MockTransport(model)
    )

    record = step.process_finding(stand_in, world, "a finding", step.extra_labels(1, "default"), tmp_path / "finding")

    assert record["loop"]["end_reason"] == "submitted"
    assert record["result"]["status"] == "evaluated"
    assert record["result"]["claim"]["outcome"] == card["names"]["outcome"]
    assert record["verdicts"]["scan"][0] == "refuted"
    assert (tmp_path / "finding" / "record.json").is_file()


def test_selections_from_a_hand_written_label_table():
    sel = module("selections")
    batch, d3, d5, d10, d20, nested, crossed = sel.COLUMNS
    planted = {batch: "processing", nested: "processing", d3: "processing", crossed: "substantive"}
    planted.update({d5: "substantive", d10: "processing", d20: "substantive"})
    roles = {batch: "processing", nested: "processing", d20: "processing", crossed: "substantive"}
    roles.update({d3: "substantive", d5: "unknown", d10: "substantive"})
    # a noted column that is not labelled processing is in no selection
    noted = {batch: True, crossed: True}

    chosen = sel.selections(roles, noted, planted)

    assert chosen == {
        "scan": (sel.COLUMNS, None),
        "oracle": ((batch,), None),
        "oracle_processing": ((batch, d3, d10, nested), None),
        "roles": ((batch, d20, nested), None),
        "stated": ((batch,), None),
        "weighted": ((batch, d20, nested), (batch,)),
    }
    # nothing noted: the noted selection is the processing one; nothing labelled processing: every column
    assert sel.selections(roles, {}, planted)["stated"] == ((batch, d20, nested), None)
    unknown = sel.selections(dict.fromkeys(sel.COLUMNS, "unknown"), {}, planted)
    assert unknown["roles"] == unknown["stated"] == unknown["weighted"] == (sel.COLUMNS, None)
    assert sel.selections(None, None, planted).keys() == {"scan", "oracle", "oracle_processing"}


def test_weighted_bonferroni_gives_half_the_level_to_the_noted_columns():
    sel = module("selections")
    batch, nested, d20 = sel.COLUMNS[0], sel.COLUMNS[5], sel.COLUMNS[4]
    p = {batch: 0.004, d20: 0.3, nested: 0.5}
    row = {"structures": {sel.STRUCT[c]: {"status": "ok", "p_q": v} for c, v in p.items()}}
    columns = (batch, d20, nested)

    assert sel.multipliers(["a", "b", "c"], {"a"}) == {"a": 2, "b": 4, "c": 4}
    assert sel.multipliers(["a", "b", "c"], {"a", "b", "c"}) == {"a": 3, "b": 3, "c": 3}
    # plain Bonferroni over three columns: 3 x 0.004 = 0.012 survives; with batch noted, 2 x 0.004 = 0.008 refutes
    assert sel.decide_selection(row, columns, None, "rule") == (
        "survived",
        pytest.approx(norm.ppf(0.012) - norm.ppf(0.01)),
    )
    assert sel.decide_selection(row, columns, (batch,), "rule") == (
        "refuted",
        pytest.approx(norm.ppf(0.008) - norm.ppf(0.01)),
    )
    # the table of every set of columns, and the exact mean over the sets of one column: only batch alone refutes
    table = sel.subset_table(row)
    assert table["rule"][sel.mask_of((batch,))] and not table["rule"][sel.mask_of(columns)]
    assert sel.random_k(table, 1)["rule"] == pytest.approx(1 / 7)


def test_labels_file_agrees_with_the_published_step_table():
    labels = json.loads((ROOT / "sources" / "verifier_domain_evidence_planted_worlds_labels.json").read_text())
    published = json.loads((ROOT / "sources" / "verifier_domain_evidence_planted_worlds.json").read_text())
    step = published["domain_step"]
    columns = ["batch", "nested", "crossed", *(f"uninformative_{k}_levels" for k in (3, 5, 10, 20))]

    assert labels["columns"] == columns and len(labels["worlds"]) == step["worlds"] == 40
    assert labels["evidence"] == list(step["evidence"])
    planted = {"batch": "processing", "nested": "processing", "crossed": "substantive"}
    for evidence in labels["evidence"]:
        cells = {c: [w["evidence"][evidence][c] for w in labels["worlds"]] for c in columns}
        for c, entries in cells.items():
            assert {e["label"] for e in entries} <= set(labels["labels"])
            # the label is the two answers' label when they agree, unknown otherwise; noted only when both note it
            for e in entries:
                agree = e["in_order"][0] == e["reversed"][0]
                assert e["label"] == (e["in_order"][0] if agree else "unknown")
                assert e["noted"] == (e["in_order"][1] and e["reversed"][1])
            shares = {
                "labelled_processing": [e["label"] == "processing" for e in entries],
                "labelled_unknown": [e["label"] == "unknown" for e in entries],
                "two_orders_agree": [e["in_order"][0] == e["reversed"][0] for e in entries],
                "noted": [e["noted"] for e in entries],
            }
            if c in planted:
                shares["labelled_as_planted"] = [e["label"] == planted[c] for e in entries]
            row = step["evidence"][evidence]["columns"][c]
            assert row["columns_labelled"] == len(entries)
            for name, values in shares.items():
                assert round(sum(values) / len(values), 4) == row[name]["estimate"], (evidence, c, name)
        per_world = step["evidence"][evidence]["per_world"]
        processing = [sum(cells[c][i]["label"] == "processing" for c in columns) for i in range(40)]
        noted = [sum(cells[c][i]["noted"] for c in columns) for i in range(40)]
        assert round(sum(processing) / 40, 4) == per_world["columns_labelled_processing"]["estimate"]
        assert round(sum(n == 0 for n in processing) / 40, 4) == per_world["no_column_labelled_processing"]["estimate"]
        assert round(sum(noted) / 40, 4) == per_world["columns_noted"]["estimate"]


def test_descriptions_never_show_a_forbidden_word():
    texts = module("descriptions")
    sem, frame = texts.world_semantics(module("seven_groupings").SEEDS[0])

    assert {v["role"] for v in sem.columns.values()} == {"processing", "substantive"}
    assert sem.columns[sem.wrong]["kind"] == "technical"
    for condition in texts.STEP_CONDITIONS:
        inp = texts.step_input(sem, condition, frame)
        assert texts.forbidden_in(texts.shown_text(inp)) == [], condition
        assert sorted(inp["name_of"].values()) == sorted(sem.columns)
    assert texts.guide_text(sem, "note").endswith(sem.columns["batch_id"]["note"])
    assert texts.guide_text(sem, "wrong_note").endswith(sem.columns[sem.wrong]["note"])
    assert sorted(texts.shown_names(sem, "blank").values()) == [f"col_{i}" for i in range(1, 8)]


def listed_columns(user_turn):
    """The column names of a domain-step user turn, in the order shown."""
    lines = user_turn.split("GROUPING COLUMNS\n", 1)[1].split("\n")
    return [json.loads(line[2:].split(": ", 1)[0]) for line in lines]


def answer(labels):
    return json.dumps({"columns": [{"column": c, "reason": "", "role": r, "stated": s} for c, (r, s) in labels.items()]})


def test_domain_step_asks_both_orders_repairs_and_merges(tmp_path):
    step = module("domain_step")
    client = module("harness.client")
    summary = {"levels": 4, "min_rows": 10, "max_rows": 12, "examples": []}
    columns = ["lot", "site", "plate"]
    first = {"lot": ("processing", True), "site": ("substantive", False), "plate": ("processing", True)}
    second = {"lot": ("processing", True), "site": ("substantive", False), "plate": ("substantive", True)}

    def model(body):
        user = body["messages"][1]["content"]
        if listed_columns(user) == columns:
            return {"content": "```json\n" + answer(first) + "\n```"}
        if len(body["messages"]) == 2:
            return {"content": answer({c: second[c] for c in ("plate", "site")})}  # one column left out
        return {"content": answer({c: second[c] for c in ("plate", "site", "lot")})}

    transport = client.MockTransport(model)
    stand_in = client.LLM(budget_usd=1.0, ledger_path=str(tmp_path / "ledger.jsonl"), transport=transport)
    out = step.label_columns(
        stand_in,
        objective="Yield of plots.",
        guide="One row per plot.",
        table="plots.tsv",
        rows=44,
        columns=columns,
        summaries=dict.fromkeys(columns, summary),
    )

    assert out["orders"] == {"in_order": columns, "reversed": columns[::-1]}
    assert listed_columns(transport.bodies[1]["messages"][1]["content"]) == columns[::-1]
    assert transport.calls == 3 and len(out["answers"]["reversed"]["calls"]) == 2
    repair = transport.bodies[2]["messages"][-1]["content"]
    assert repair == step.REPAIR_TEMPLATE.format(problem='no entry for "lot"', names='"plate", "site", "lot"')
    assert out["answers"]["in_order"]["problem"] is None and out["answers"]["reversed"]["problem"] is None
    # the role both orders gave, else unknown; stated only when both orders state it
    assert out["roles"] == {"lot": "processing", "site": "substantive", "plate": "unknown"}
    assert out["stated"] == {"lot": True, "site": False, "plate": True}
    assert out["agree"] == {"lot": True, "site": True, "plate": False}
    # an answer still unusable after the repair leaves every column unknown and nothing stated
    bad = client.LLM(
        budget_usd=1.0,
        ledger_path=str(tmp_path / "bad.jsonl"),
        transport=client.MockTransport(lambda body: {"content": "no"}),
    )
    out = step.label_columns(bad, objective="", guide="", table="t", rows=1, columns=["a"], summaries={"a": summary})
    assert out["roles"] == {"a": "unknown"} and out["stated"] == {"a": False}
    assert out["orders_identical"] and out["answers"]["in_order"]["problem"] == "no JSON object in the answer"


def test_domain_step_on_a_planted_world_keeps_internal_labels(tmp_path):
    worlds_step = module("domain_step_on_worlds")
    client = module("harness.client")
    seed = module("seven_groupings").SEEDS[0]

    def model(body):
        shown = listed_columns(body["messages"][1]["content"])
        return {"content": answer({c: ("processing", c == shown[0]) for c in shown})}

    stand_in = client.LLM(
        budget_usd=1.0, ledger_path=str(tmp_path / "ledger.jsonl"), transport=client.MockTransport(model)
    )
    done = worlds_step.run([seed], ["names", "note"], tmp_path / "run", cap=1.0, client=stand_in, log=None)
    labels = worlds_step.load_labels(tmp_path / "run")

    assert done["done"] == 2 and done["stopped"] is None
    record = json.loads((tmp_path / "run" / "records" / str(seed) / "note.json").read_text())
    assert set(record["labels"]["roles"]) == set(module("seven_groupings").GROUP_COLUMNS)
    assert set(labels[seed]) == {"keys", "names", "note"}
    assert set(labels[seed]["names"]["roles"].values()) == {"processing"}
    # the first column of each order is a different one, so no column is stated by both orders
    assert not any(labels[seed]["note"]["stated"].values())
    assert record["problems"] == {"in_order": None, "reversed": None}


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("VERIFIER_SLOW"), reason="about 49 CPU minutes: set VERIFIER_SLOW=1")
def test_domain_evidence_reproduces_the_published_file(tmp_path):
    published = ROOT / "sources" / "verifier_domain_evidence_planted_worlds.json"
    arguments = ["domain_evidence", "--out", str(tmp_path), "--workers", "2", "--compare", str(published)]

    assert module("reproduce").main(arguments) == 0


@pytest.mark.slow
@pytest.mark.skipif(not os.environ.get("VERIFIER_SLOW"), reason="about ten CPU minutes: set VERIFIER_SLOW=1")
def test_fresh_worlds_of_the_base_setting_reproduce_the_published_file(tmp_path):
    published = ROOT / "sources" / "verifier_fresh_worlds.json"
    arguments = ["fresh_worlds", "--out", str(tmp_path), "--settings", "base", "--compare", str(published)]

    assert module("reproduce").main(arguments) == 0
