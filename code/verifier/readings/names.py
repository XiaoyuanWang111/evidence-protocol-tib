"""The published words for the names the code keeps, and the results in the form of sources/verifier_*.json.

The code keeps a name as it ran wherever the name feeds a seeded stream or a hash (a setting, a reading, a grouping
column) or labels the answer key (a class); the published words replace them here, and only here, when a result is
written. The rules carry their published names in the code itself.
"""

from __future__ import annotations

NAMES = {
    # settings of the planted worlds
    ("setting", "default"): "base",
    ("setting", "slope012"): "weaker_artifact",
    ("setting", "slope036"): "stronger_artifact",
    ("setting", "aff1"): "artifact_in_one_batch",
    ("setting", "aff5"): "artifact_in_five_batches",
    ("setting", "multi"): "seven_groupings",
    ("setting", "het25"): "true_effects_vary_by_a_quarter",
    ("setting", "het50"): "true_effects_vary_by_a_half",
    ("setting", "het50s"): "true_effects_vary_strongly",
    ("setting", "between"): "artifact_between_batches",
    # the groupings a rule decides over (readings)
    ("grouping", "main"): "all_groupings",
    ("grouping", "oracle"): "batch_alone",
    ("grouping", "site"): "decoy_grouping",
    ("grouping", "random"): "random_grouping",
    ("grouping", "scan:batch+decoys"): "batch_and_uninformative",
    ("grouping", "scan:batch+plate"): "batch_and_nested",
    ("grouping", "scan:batch+shift"): "batch_and_crossed",
    ("grouping", "only:plate_id"): "nested_alone",
    ("grouping", "only:shift_id"): "crossed_alone",
    ("grouping", "only:operator_id"): "uninformative_3_levels_alone",
    ("grouping", "only:site_id"): "uninformative_5_levels_alone",
    ("grouping", "only:instrument_id"): "uninformative_10_levels_alone",
    ("grouping", "only:lot_id"): "uninformative_20_levels_alone",
    ("grouping", "cost:batch-minus-scan"): "batch_alone_minus_all_groupings",
    # metrics
    ("metric", "artefact_refuted"): "artifact_refuted",
    ("metric", "clean_kept"): "true_kept",
    ("metric", "auc"): "auroc",
    ("metric", "between_refuted"): "between_batch_artifact_refuted",
    ("metric", "auc_between"): "auroc_between_batch_artifact",
    # classes of findings by their cause in a planted world (the answer key's labels)
    ("class", "artefact_false"): "artifact",
    ("class", "clean_true"): "true",
    ("class", "artefact_between"): "between_batch_artifact",
    ("class", "other_false"): "other_false",
    ("class", "other"): "not_scored",
    # status of a finding
    ("status", "evaluated"): "evaluated",
    ("status", "untestable"): "untestable",
    ("status", "gate_fail"): "model_step_failed",
    ("status", "not_evaluated"): "not_evaluated",
    # domain evidence: its settings, evidence conditions, selections and rules
    ("setting", "multi_between"): "seven_groupings_artifact_between_batches",
    ("setting", "multi_subhet"): "true_effects_vary_along_a_substantive_column",
    ("evidence", "none"): "no_evidence",
    ("evidence", "blank"): "names_hidden",
    ("evidence", "names"): "column_names",
    ("evidence", "guide"): "column_descriptions",
    ("evidence", "note"): "descriptions_and_note",
    ("evidence", "wrong_note"): "descriptions_and_wrong_note",
    ("evidence", "wrong_note-minus-note"): "descriptions_and_wrong_note_minus_descriptions_and_note",
    ("selection", "scan"): "every_column",
    ("selection", "roles"): "processing_columns",
    ("selection", "stated"): "noted_columns",
    ("selection", "weighted"): "processing_columns_weighted_to_noted",
    ("selection", "oracle"): "batch_alone",
    ("selection", "oracle_processing"): "planted_processing_columns",
    ("selection", "random_as_roles"): "random_columns_as_many_as_processing",
    ("selection", "random_as_stated"): "random_columns_as_many_as_noted",
    ("domain_rule", "rule"): "rule",
    ("domain_rule", "contrast"): "contrast_rule",
    ("domain_rule", "combined"): "rule_or_contrast",
    ("metric", "varying_kept"): "varying_true_kept",
    ("metric", "other_kept"): "other_true_kept",
    ("count", "artefact_refuted"): "artifact_findings",
    ("count", "between_refuted"): "between_batch_artifact_findings",
    ("count", "clean_kept"): "true_findings",
    ("count", "varying_kept"): "varying_true_findings",
    ("count", "other_kept"): "other_true_findings",
    # the grouping columns by their place in the worlds (slot), the uninformative ones by the role they are given
    ("column", "A"): "batch",
    ("column", "N"): "nested",
    ("column", "X"): "crossed",
    ("column", "D3"): "uninformative_3_levels",
    ("column", "D5"): "uninformative_5_levels",
    ("column", "D10"): "uninformative_10_levels",
    ("column", "D20"): "uninformative_20_levels",
    ("column", "D_technical"): "uninformative_processing",
    ("column", "D_substantive"): "uninformative_substantive",
    ("column", "wrong_column"): "wrong_column",
    # the domain step against the planted roles: per column, and per world
    ("step", "correct"): "labelled_as_planted",
    ("step", "processing"): "labelled_processing",
    ("step", "unknown"): "labelled_unknown",
    ("step", "agree"): "two_orders_agree",
    ("step", "stated"): "noted",
    ("step", "batch_in_roles"): "batch_among_processing_columns",
    ("step", "batch_in_stated"): "batch_among_noted_columns",
    ("step", "roles_size"): "processing_columns_selected",
    ("step", "stated_size"): "noted_columns_selected",
    ("step", "processing_labelled"): "columns_labelled_processing",
    ("step", "no_processing"): "no_column_labelled_processing",
    ("step", "stated_A"): "batch_noted",
    ("step", "stated_wrong"): "wrong_column_noted",
    ("step", "stated_other"): "other_columns_noted",
    ("step", "stated_count"): "columns_noted",
}
ROLES = ("rule", "rule_or_within_level", "contrast_rule", "rule_or_contrast")
CONTRAST_METRICS = ("artefact_refuted", "between_refuted", "clean_kept", "auc", "auc_between")
LIMITS_EXTRA = ("scan:batch+decoys", "scan:batch+plate", "scan:batch+shift", "only:plate_id", "only:lot_id",
                "cost:batch-minus-scan")


def plain(kind: str, name: str) -> str:
    if (kind, name) not in NAMES:
        raise KeyError(f"no published name for {kind} {name!r}")
    return NAMES[(kind, name)]


def internal(kind: str, word: str) -> str:
    """The code's name of a published word (or the word itself when the code uses it)."""
    for (k, name), w in NAMES.items():
        if k == kind and w == word:
            return name
    return word


def iv(triple) -> dict:
    """[estimate, low, high] -> {estimate, interval}."""
    return {"estimate": triple[0], "interval": [triple[1], triple[2]]}


def readings(block: dict, metrics=("artefact_refuted", "clean_kept", "auc")) -> dict:
    return {plain("metric", m): iv(block[m]) for m in metrics if m in block}


def statuses(counts: dict) -> dict:
    out: dict = {}
    for name, n in counts.items():
        p = plain("status", name)
        out[p] = out.get(p, 0) + n
    return out


def fresh_worlds(settings: dict, boot: int) -> dict:
    """The fresh worlds' result ({setting: {worlds, readings}}) as sources/verifier_fresh_worlds.json holds it."""
    out = {}
    for name in ("default", "slope012", "slope036", "aff1", "aff5"):
        if name not in settings:
            continue
        s = settings[name]
        main = s["readings"]["main"]
        out[plain("setting", name)] = {
            "worlds": s["worlds"],
            "artifact_findings": main["n_artefact"],
            "true_findings": main["n_clean"],
            "rule": {plain("grouping", g): readings(s["readings"][g]) for g in ("main", "site", "random")},
        }
    return {"bootstrap_draws": boot, "settings": out}


def limits_from_key(settings: dict, boot: int) -> dict:
    """The limits' result (limits_readout.full_table) as sources/verifier_limits_from_key.json holds it."""
    out = {}
    metrics = ("artefact_refuted", "between_refuted", "clean_kept", "auc", "auc_between")
    for name in ("default", "multi", "slope012", "slope036", "aff1", "aff5", "het25", "het50", "het50s", "between"):
        if name not in settings:
            continue
        s = settings[name]
        main = s["rules"]["rule"]["main"]
        x = {"worlds": s["worlds"], "artifact_findings": main["n_artefact_false"], "true_findings": main["n_clean_true"]}
        if main["n_artefact_between"]:
            x["between_batch_artifact_findings"] = main["n_artefact_between"]
        for rule_name, rr in s["rules"].items():
            groupings = ["main", "oracle", "site", "random"] + (
                [g for g in LIMITS_EXTRA if g in rr] if name == "multi" else [])
            x[rule_name] = {plain("grouping", g): readings(rr[g], metrics) for g in groupings}
        out[plain("setting", name)] = x
    return {"bootstrap_draws": boot, "settings": out}


def contrast_setting(s: dict) -> dict:
    """One setting of the contrast rule's result: every rule on every reading, and the paired differences."""
    first = s["rules"]["rule"]["main"]
    out = {"worlds": s["worlds"], "artifact_findings": first["n_artefact_false"], "true_findings": first["n_clean_true"]}
    if first["n_artefact_between"]:
        out["between_batch_artifact_findings"] = first["n_artefact_between"]
    out["status"] = {plain("class", c): statuses(v) for c, v in s["status_by_class"].items()}
    for role in ROLES:
        rr = s["rules"][role]
        out[role] = {plain("grouping", g): readings(rr[g], CONTRAST_METRICS) for g in rr}
    out["paired"] = {
        p: {plain("grouping", g): readings(c, ("artefact_refuted", "between_refuted", "clean_kept"))
            for g, c in cells.items()}
        for p, cells in s["paired"].items()
    }
    return out


def contrast_rule_from_key(settings: dict, boot: int) -> dict:
    """The contrast rule's result (contrast_readout.full_table) as sources/verifier_contrast_rule_from_key.json
    holds it."""
    return {"bootstrap_draws": boot,
            "settings": {plain("setting", name): contrast_setting(s) for name, s in settings.items()}}


# domain evidence: the random selection a paired difference names ("weighted-minus-random"), and what the step's table
# holds per world that the published file leaves out (answers repaired or failed, and the cost)
DOMAIN_RANDOM_OF = {"roles": "random_as_roles", "stated": "random_as_stated", "weighted": "random_as_roles"}
DOMAIN_STEP_LEFT_OUT = ("repaired_or_failed", "cost_usd")


def domain_pair(pair: str) -> str:
    """A paired difference of two selections: 'weighted-minus-random' -> its published name."""
    a, b = pair.split("-minus-")
    b = DOMAIN_RANDOM_OF[a] if b == "random" else b
    return f"{plain('selection', a)}_minus_{plain('selection', b)}"


def domain_cells(by_rule: dict) -> dict:
    """{rule: {metric: [point, lo, hi, n]}} -> {rule: {metric: {estimate, interval}}}."""
    return {plain("domain_rule", r): {plain("metric", m): iv(c) for m, c in cells.items()} for r, cells in by_rule.items()}


def domain_setting(s: dict) -> dict:
    """One setting of domain_evidence_readout.setting_table in the published form."""
    out = {"worlds": s["worlds"], **{plain("count", m): n for m, n in s["n"].items()},
           "status": {plain("class", c): statuses(v) for c, v in s["status_by_class"].items()}}
    out["shares"] = {plain("evidence", cond): {plain("selection", v): domain_cells(r) for v, r in by_v.items()}
                     for cond, by_v in s["cells"].items()}
    out["paired"] = {plain("evidence", cond): {domain_pair(p): domain_cells(r) for p, r in pairs.items()}
                     for cond, pairs in s["paired"].items() if cond != "across"}
    across: dict = {}
    for p, r in s["paired"].get("across", {}).items():
        sel, conds = p.split(":")
        across.setdefault(plain("evidence", conds), {})[plain("selection", sel)] = domain_cells(r)
    out["paired_across_evidence"] = across
    return out


def domain_step(step: dict) -> dict:
    """domain_evidence_readout.step_table in the published form: per evidence condition, per column (by its place in
    the worlds, the uninformative ones also pooled by the role they are given), the wrong column, and per world."""
    out = {}
    for cond, b in step["conditions"].items():
        columns = {}
        for name, cells in [*b["slots"].items(), *((k, v) for k, v in b["kinds"].items() if k.startswith("D_"))]:
            columns[plain("column", name)] = dict(columns_labelled=next(iter(cells.values()))[3],
                                                  **{plain("step", m): iv(c) for m, c in cells.items()})
        wrong = b["wrong_column"]
        out[plain("evidence", cond)] = {
            "columns": columns,
            plain("column", "wrong_column"): dict(columns_labelled=wrong["correct"][3],
                                                  **{plain("step", m): iv(c) for m, c in wrong.items()}),
            "per_world": {plain("step", m): iv(c) for m, c in b["seeds"].items() if m not in DOMAIN_STEP_LEFT_OUT},
        }
    return {"worlds": step["seeds"], "evidence": out}


def domain_evidence(settings: dict, step: dict, tool: dict | None, boot: int) -> dict:
    """The domain-evidence result (domain_evidence_readout: setting_table per setting, step_table, tool_check) as
    sources/verifier_domain_evidence_planted_worlds.json holds it; the recomputation only over all three settings."""
    out: dict = {"bootstrap_draws": boot}
    if tool is not None:
        out["recomputation"] = {"findings": tool["rows"], "every_column_equal": tool["scan_equal"],
                                "equal_weights_equal": tool["equal_weights_equal"],
                                "column_set_decisions": tool["subsets"],
                                "column_set_decisions_equal": tool["subset_equal"], "exact": tool["exact"]}
    out["settings"] = {plain("setting", name): domain_setting(s) for name, s in settings.items()}
    out["domain_step"] = domain_step(step)
    return out
