"""The sizes the pages print (what each test could show, what an effect worth showing needs, the room left on the
hidden target) equal the readout sources/power_and_headroom.json, and the readout is made again from sources/ alone."""

import json
import pathlib
import shutil
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
NAMES = ("power_and_headroom.json", "power_and_headroom.txt")


def readout():
    return json.loads((ROOT / "sources" / "power_and_headroom.json").read_text(encoding="utf-8"))


def page(*path):
    return ROOT.joinpath(*path).read_text(encoding="utf-8")


def minus(text):
    return text.replace("-", "−")


def two(x):
    return minus(f"{x:.2f}")


def three(x):
    return minus(f"{x:.3f}")


def signed(x, digits=2):
    return minus(f"{x:+.{digits}f}")


def at(reading, effect):
    """The entry of one effect worth showing in a reading."""
    (entry,) = [e for e in reading["effects_worth_showing"] if abs(e["effect"] - effect) < 1e-9]
    return entry


def designs(measure, effect):
    """The rows of the tables of designs for one effect, one per split of the variance, in the readout's order."""
    rows = readout()["runs_per_system_and_task"][measure]["designs"]
    return [row for row in rows if abs(row["effect"] - effect) < 1e-9]


def at_one_run(measure, effect):
    (tasks,) = {row["tasks_needed_at_runs_per_system_and_task"]["1"] for row in designs(measure, effect)}
    return tasks


def interval(reading, digits=2, plus=True):
    form = signed if plus else (two if digits == 2 else three)
    ends = reading["interval"]
    if plus:
        return f"{signed(reading['estimate'], digits)} [{signed(ends[0], digits)}, {signed(ends[1], digits)}]"
    return f"{form(reading['estimate'])} [{form(ends[0])}, {form(ends[1])}]"


def test_readout_is_made_again_from_the_sources_alone(tmp_path):
    for name in ("scripts", "sources"):
        shutil.copytree(ROOT / name, tmp_path / name)
    for name in NAMES:
        (tmp_path / "sources" / name).unlink()

    script = tmp_path / "scripts" / "run_readouts" / "power_and_headroom.py"
    subprocess.run([sys.executable, str(script)], check=True, capture_output=True)

    for name in NAMES:
        assert (tmp_path / "sources" / name).read_bytes() == (ROOT / "sources" / name).read_bytes(), name


def test_values_from_the_log_are_marked_and_equal_the_data():
    out = readout()
    marked = {key for key, x in out["readings"].items() if x["from_the_log"]}
    assert marked == {"sealed_truth_protocol", "sealed_truth_review_round", "first_loops_positive_control"}
    for key in marked:
        assert out["readings"][key]["source"] == "reported from the experiment's log; no readout in this repository"
    # the sealed truth of the first version of the measure, as scripts/build_data.py writes it from the same log
    truth = json.loads(page("data", "fig6_score_and_truth.json"))["truth"][0]
    for key, name in (("sealed_truth_protocol", "protocol"), ("sealed_truth_review_round", "review")):
        x = out["readings"][key]
        assert [x["estimate"], *x["interval"]] == truth[name]
        assert x["units"] == truth["tasks"]
    for key, x in out["readings"].items():
        if key not in marked:
            assert x["source"].startswith("sources/") and not x["from_the_log"], key


def test_room_left_on_the_hidden_target_equals_the_readout():
    h = readout()["headroom"]
    assert h["cards"] == 64 and h["runs_a_task"] == 3
    assert h["most_any_choice_among_the_three_runs_can_reach"] == 10 - 10 * h["cards_no_run_reached"] / h["cards"]
    assert (
        f"Under the official judge one protocol run, averaged over its three seeds, reaches {h['one_run']:.2f} of 10 on "
        f"the hidden target, the best level of each card over three runs "
        f"{h['best_level_of_each_card_over_three_runs']:.2f} (finding 16); {h['cards_no_run_reached']} of the "
        f"{h['cards']} held-out cards were reached by no protocol run, so no choice among those three runs can exceed "
        f"{h['most_any_choice_among_the_three_runs_can_reach']:.2f}."
    ) in page("README.md")
    results = page("docs", "results.md")
    assert f"one protocol run, averaged over the three seeds, reaches {h['one_run']:.2f};" in results
    assert (
        f"the best level of each card over two runs reaches {h['best_level_of_each_card_over_two_runs']:.2f}, "
        f"{signed(h['gain_of_the_best_level_over_two_runs'])} ["
    ) in results
    assert (
        f"and over three runs {h['best_level_of_each_card_over_three_runs']:.2f}, "
        f"{signed(h['gain_of_the_best_level_over_three_runs'])}."
    ) in results


def test_what_the_tests_could_see_on_the_front_page_equals_the_readout():
    out = readout()
    r = out["readings"]
    hidden = r["hidden_target_protocol_minus_baseline"]
    judges = [r[f"hidden_target_protocol_minus_baseline{name}"] for name in ("", "_sonnet", "_haiku")]
    assert all(e["excluded_by_the_interval"] for x in judges for e in x["effects_worth_showing"])
    records = r["records_line_in_real_runs"]
    fixed, library = r["verdicts_against_withheld_laboratories"], r["library_before_the_run"]
    gate = out["other_sizes"]["gate_of_the_loop_on_planted_worlds"]
    lone = out["other_sizes"]["main_phenomena_revision_design"]
    (one_run,) = {row["smallest_effect_shown_on_the_tasks_read_at_one_run"] for row in designs("hidden_target", 1.0)}
    front = page("README.md")
    for sentence in (
        f"The smallest effect a test shows with power 0.80 at the two-sided level 0.05 is "
        f"{out['constants']['multiplier']:.2f} times its standard error;",
        f"On the 32 held-out tasks the hidden-target comparison could show a gain of "
        f"{hidden['smallest_effect_shown']:.2f} points or more. At one run per system and task, a gain of +1.0 needs "
        f"{at_one_run('hidden_target', 1.0)} tasks and +1.5 needs {at_one_run('hidden_target', 1.5)}, and TIB has "
        f"{hidden['units']} held-out tasks,",
        "a gain of +1.0 or more is excluded for this protocol under the official judge, Sonnet and Haiku (upper ends "
        + " and ".join(signed(x["interval"][1]) for x in judges).replace(" and ", ", ", 1)
        + ").",
        f"The records line in real runs read {signed(records['estimate'])} where its test could show "
        f"{records['smallest_effect_shown']:.2f} (finding 10).",
        f"the tests of the verifier's verdicts on {fixed['units']} tables and of the library on {library['units']} "
        f"could show {fixed['smallest_effect_shown_on_the_side_sought']:.2f} and "
        f"{library['smallest_effect_shown_on_the_side_sought']:.2f} (findings 53 and 55); effects of the size they "
        f"read need {at(library, 0.083)['units_needed']} to {at(fixed, 0.073)['units_needed']} tables.",
        f"effects of the size findings 46 and 48 saw need {at(library, 0.153)['units_needed']} to "
        f"{at(fixed, 0.139)['units_needed']} tables, where {fixed['units']} and {library['units']} were read.",
        f"since 32 tasks at one run per system and task can show only about {one_run:.2f} points on the hidden target.",
        f"one run against two protocol runs on the 32 tasks could show "
        f"{lone['smallest_effect_shown_with_no_task_by_system_part']:.2f} to "
        f"{lone['smallest_effect_shown_with_a_task_by_system_part_as_large_as_the_shared_part']:.2f} points, below "
        "the +2.34† it read.",
        f"a final test of about {at(r['loop_final_test_artifact_findings'], 0.133)['units_needed']} worlds for "
        f"finding 36's 0.133, and a gate on truth of about "
        f"{gate['worlds_per_proposal_and_round_a_gate_on_truth_needs']['0.133']} worlds per proposal and round "
        f"(finding 41 ran {r['loop_final_test_artifact_findings']['units']} and {gate['worlds_per_round']}).",
    ):
        assert sentence in front, sentence


def test_table_of_what_the_tests_could_see_equals_the_readout():
    out = readout()
    r = out["readings"]
    hidden, paper = r["hidden_target_protocol_minus_baseline"], r["hidden_target_at_the_paper_settings"]
    protocol, review = r["sealed_truth_protocol"], r["sealed_truth_review_round"]
    records, copies = r["records_line_in_real_runs"], r["kit_written_records_on_copies"]
    blocks, kit = r["value_blocks_revision_hidden_target"], r["kit_records_revision_hidden_target"]
    chosen, guidance = r["run_the_verifier_refutes_least"], r["guidance_before_the_run"]
    final, pairs = r["loop_final_test_artifact_findings"], r["loop_against_withheld_laboratories"]
    fixed, library, control = (
        r["verdicts_against_withheld_laboratories"],
        r["library_before_the_run"],
        r["first_loops_positive_control"],
    )
    gate = out["other_sizes"]["gate_of_the_loop_on_planted_worlds"]
    tables = out["other_sizes"]["final_test_of_the_loop_against_withheld_laboratories"]["tables_needed"]
    first = out["other_sizes"]["first_loops"]

    # the reading column: absent where the interval excludes the effect worth showing, invisible where it holds it
    excluded = {
        key: [e["excluded_by_the_interval"] for e in x["effects_worth_showing"]] for key, x in r.items() if x["units"]
    }
    assert excluded["hidden_target_protocol_minus_baseline"] == [True, True]
    assert excluded["hidden_target_at_the_paper_settings"] == [False, False]
    assert excluded["sealed_truth_protocol"] == [True, False] and excluded["sealed_truth_review_round"] == [False] * 2
    assert excluded["records_line_in_real_runs"] == [False, False]
    for key in ("kit_written_records_on_copies", "value_blocks_revision_hidden_target"):
        assert excluded[key] == [False]
    assert excluded["kit_records_revision_hidden_target"] == [False]
    assert excluded["run_the_verifier_refutes_least"] == [True, False]
    assert excluded["guidance_before_the_run"] == [False] and excluded["loop_final_test_artifact_findings"] == [True]
    assert excluded["loop_against_withheld_laboratories"] == [False, True]
    assert excluded["verdicts_against_withheld_laboratories"] == [False, False]
    assert excluded["library_before_the_run"] == [False, False]
    assert first["sd_of_the_true_effects_below_it"] and gate["proposals_accepted"] == 1

    rows = (
        f"| Hidden target, protocol − baseline (finding 5) | {hidden['units']} tasks | {interval(hidden)} | "
        f"{hidden['smallest_effect_shown']:.2f} | +1.0: {at_one_run('hidden_target', 1.0)} tasks at one run per "
        f"system and task, {at(hidden, 1.0)['units_needed']} at this design; +1.5: "
        f"{at_one_run('hidden_target', 1.5)} and {at(hidden, 1.5)['units_needed']} | +1.0 and +1.5 absent |",
        f"| Hidden target at the paper's context limits (finding 57) | {paper['units']} tasks | {interval(paper)} | "
        f"{paper['smallest_effect_shown']:.2f} | +1.0: {at(paper, 1.0)['units_needed']} tasks; +1.5: "
        f"{at(paper, 1.5)['units_needed']} | invisible |",
        f"| Sealed truth, the protocol (finding 8) | {protocol['units']} tasks | {interval(protocol, 3)}† | "
        f"{protocol['smallest_effect_shown']:.2f}† | +0.10: {at(protocol, 0.10)['units_needed']}† tasks; +0.05: "
        f"{at(protocol, 0.05)['units_needed']}† | +0.10 absent, +0.05 invisible |",
        f"| Sealed truth, the review round (finding 8) | {review['units']} tasks | {interval(review, 3)}† | "
        f"{review['smallest_effect_shown']:.2f}† | +0.10: {at(review, 0.10)['units_needed']}† tasks; +0.05: "
        f"{at(review, 0.05)['units_needed']}† | invisible |",
        f"| Records line in real runs (finding 10) | {records['units']} tasks | {interval(records)} | "
        f"{records['smallest_effect_shown']:.2f} | +2.87: {at_one_run('records_line_in_real_runs', 2.87)} tasks at "
        f"one run per system and task; +5.07: {at_one_run('records_line_in_real_runs', 5.07)} | invisible |",
        f"| Kit-written records on copies (Sonnet) | {copies['units']} runs | {signed(copies['estimate'])} (SE "
        f"{copies['standard_error']:.2f}) | {copies['smallest_effect_shown']:.2f} | +0.5: "
        f"{at(copies, 0.5)['units_needed']} runs | invisible |",
        f"| Value-blocks revision, hidden target (Sonnet) | {blocks['units']} tasks | {signed(blocks['estimate'])} (SE "
        f"{blocks['standard_error']:.2f}) | {blocks['smallest_effect_shown']:.2f} | +1.0: "
        f"{at(blocks, 1.0)['units_needed']} tasks | invisible |",
        f"| Kit-records revision, hidden target (official judge) | {kit['units']} tasks | {signed(kit['estimate'])} "
        f"(SE {kit['standard_error']:.2f}) | {kit['smallest_effect_shown']:.2f} | +1.5: "
        f"{at(kit, 1.5)['units_needed']} tasks | invisible |",
        f"| The run the verifier refutes least (finding 38) | {chosen['units']} tasks | {interval(chosen, 3)} | "
        f"{chosen['smallest_effect_shown']:.2f} | +0.863, half of what the best run holds: "
        f"{at(chosen, 0.863)['units_needed']} tasks; +0.5: {at(chosen, 0.5)['units_needed']} | +0.863 absent, "
        "narrowly; +0.5 invisible |",
        f"| Guidance before the run (finding 34) | {guidance['units']} worlds | {interval(guidance, 3, plus=False)} | "
        f"{guidance['smallest_effect_shown']:.2f} | finding 36's 0.133: {at(guidance, 0.133)['units_needed']} worlds "
        "| invisible |",
        f"| Loop on planted worlds, final test, artifact findings (finding 41) | {final['units']} worlds | "
        f"{interval(final, 3, plus=False)} | {final['smallest_effect_shown']:.3f} | finding 36's 0.133: "
        f"{at(final, 0.133)['units_needed']} worlds | absent |",
        f"| The same loop's gate (finding 41) | {gate['worlds_per_round']} worlds a round | "
        f"{gate['proposals_accepted']} of {gate['proposals']} accepted | a fall of "
        f"{gate['smallest_fall_of_refuted_findings_per_report_accepted_with_power_0_80']:.2f} to "
        f"{gate['smallest_fall_accepted_with_power_0_80_from_the_p_values']:.2f} refuted findings per report | a gate "
        f"on truth at finding 36's 0.133: {gate['worlds_per_proposal_and_round_a_gate_on_truth_needs']['0.133']} "
        "worlds per proposal and round | invisible |",
        f"| Loop against withheld laboratories, hold minus fail (finding 56) | {pairs['units']} tables | "
        f"{interval(pairs, 3, plus=False)} | {pairs['smallest_effect_shown']:.2f} | +0.50: "
        f"{tables['0.5']['if_all_variance_is_between_tables']} to "
        f"{tables['0.5']['if_all_variance_is_within_tables_at_6_worlds_a_table']} tables; +0.25: "
        f"{tables['0.25']['if_all_variance_is_between_tables']} to "
        f"{tables['0.25']['if_all_variance_is_within_tables_at_6_worlds_a_table']} | +0.50 absent, +0.25 invisible |",
        f"| Verdicts against withheld laboratories (finding 53) | {fixed['units']} tables | "
        f"{interval(fixed, 3, plus=False)} | {fixed['smallest_effect_shown_on_the_side_sought']:.2f} | finding 46's "
        f"0.139: {at(fixed, 0.139)['units_needed']} tables; its own 0.073: {at(fixed, 0.073)['units_needed']} | "
        "invisible |",
        f"| Library before the run, findings that fail there (finding 55) | {library['units']} tables | "
        f"{interval(library, 3, plus=False)} | {library['smallest_effect_shown_on_the_side_sought']:.2f} | finding "
        f"48's 0.153: {at(library, 0.153)['units_needed']} tables; its own 0.083: "
        f"{at(library, 0.083)['units_needed']} | invisible |",
        f"| The first loops' proposals, run score | not printed | positive control {signed(control['estimate'])}† "
        f"[{signed(control['interval'][0])}, {signed(control['interval'][1])}]† | "
        f"{control['smallest_effect_shown']:.2f}† | the proposals' true effects had a standard deviation of "
        f"{first['sd_of_the_proposals_true_effects']:.2f}†, below what a test of this size could show | most "
        "proposals invisible |",
    )
    text = page("docs", "what_did_not_work.md")
    for row in rows:
        assert row + "\n" in text, row


def test_sizes_in_the_text_of_what_did_not_work_equal_the_readout():
    out = readout()
    r = out["readings"]
    other = out["other_sizes"]
    judges = [r[f"hidden_target_protocol_minus_baseline{name}"] for name in ("", "_sonnet", "_haiku")]
    final_system, protocol = r["hidden_target_final_system_minus_control"], r["sealed_truth_protocol"]
    assert [e["excluded_by_the_interval"] for e in final_system["effects_worth_showing"]] == [False, True]
    selectors = [
        r[key]
        for key in (
            "model_choice_minus_one_run",
            "shared_results_without_the_prior_art_item_minus_one_run",
            "model_choice_with_abstracts_minus_without_development_judge",
            "model_choice_with_abstracts_minus_without_official_judge",
            "shared_results_ranked_with_abstracts_minus_one_run_development_judge",
            "shared_results_ranked_with_abstracts_minus_one_run_official_judge",
        )
    ]
    assert [at(x, 1.04)["excluded_by_the_interval"] for x in selectors] == [True] * 5 + [False]
    shown = sorted(x["smallest_effect_shown"] for x in selectors)
    needs = sorted(at(x, 1.04)["units_needed"] for x in selectors)
    final, pairs = r["loop_final_test_artifact_findings"], r["loop_against_withheld_laboratories"]
    verdicts, tables = r["verdicts_before_the_final_report"], r["verdicts_before_the_final_report_benchmark_tables"]
    fixed, library = r["verdicts_against_withheld_laboratories"], r["library_before_the_run"]
    chosen, gate = r["run_the_verifier_refutes_least"], other["gate_of_the_loop_on_planted_worlds"]
    rule = other["registered_rule_of_the_records_line_in_real_runs"]
    planned = other["library_before_the_run_at_the_registered_tables"]
    pair_tables = other["final_test_of_the_loop_against_withheld_laboratories"]["tables_needed"]
    bounds = other["verifier_bounds_from_development_cases"]
    lone = other["main_phenomena_revision_design"]

    def runs_needed(measure, effect):
        return [row["runs_per_system_and_task_needed_on_the_tasks_read"] for row in designs(measure, effect)]

    def unlimited(measure, effect):
        return [row["tasks_needed_with_unlimited_runs"] for row in designs(measure, effect)]

    # the three splits of the variance, from the most favourable to more runs to the least (finding 10's bound)
    assert runs_needed("hidden_target", 1.5) == [2, 3, 20] and runs_needed("hidden_target", 1.0) == [4, None, None]
    assert runs_needed("records_line_in_real_runs", 2.87) == [3, 7, None]
    assert runs_needed("records_line_in_real_runs", 5.07) == [1, 1, 1]
    assert at_one_run("records_line_in_real_runs", 5.07) <= 32
    assert round(planned["power"]["0.153"], 1) == 0.5
    assert round(rule["probability_the_rule_passes_at_the_estimate"], 2) == 0.44

    text = page("docs", "what_did_not_work.md")
    for sentence in (
        f"7 or more of 21 by chance has a probability of "
        f"{other['first_loops']['probability_of_as_many_acceptances_by_chance']:.3f}†",
        f"The smallest effect a test shows with power 0.80 at the two-sided level 0.05 is "
        f"{out['constants']['multiplier']:.2f} times its standard error.",
        f"findings 53 and 55 at the sizes their designs drew on (powers {at(fixed, 0.139)['power']:.2f} and "
        f"{at(library, 0.153)['power']:.2f})",
        f"+1.0 and +1.5 are excluded under the official judge (upper end {signed(judges[0]['interval'][1])}), Sonnet "
        f"({signed(judges[1]['interval'][1])}) and Haiku ({signed(judges[2]['interval'][1])}, narrowly for +1.0), "
        f"though the official design could show only {judges[0]['smallest_effect_shown']:.2f}; the final system "
        f"excludes +1.5 (upper end {signed(final_system['interval'][1])}), not +1.0.",
        f"**The protocol's gain on sealed truth of +0.10** (upper end {signed(protocol['interval'][1], 3)}†).",
        f"Excluded for the model's choice ({signed(selectors[0]['interval'][1])}), the shared groups without the "
        f"prior-art item ({signed(selectors[1]['interval'][1])}), abstracts ({signed(selectors[2]['interval'][1])}, "
        f"{signed(selectors[3]['interval'][1])}) and the development reading of finding 21 "
        f"({signed(selectors[4]['interval'][1])}); not for finding 21 under the official judge "
        f"({signed(selectors[5]['interval'][1])}, where the test could show "
        f"{selectors[5]['smallest_effect_shown']:.2f}).",
        f"Finding 41's accepted advice does not lower artifact findings by finding 36's 0.133 (lower end "
        f"{three(final['interval'][0])}); finding 56's average proposal does not raise findings that hold minus those "
        f"that fail by 0.50 (upper end {three(pairs['interval'][1])}), though +0.25 is inside.",
        f"finding 36's fall ({three(-verdicts['estimate'])}) lay below the {verdicts['smallest_effect_shown']:.3f} its "
        f"test could show and was seen with a power of {at(verdicts, 0.133)['power']:.2f}; finding 39's "
        f"({three(-tables['estimate'])}) lay above its {tables['smallest_effect_shown_on_the_side_sought']:.2f} to "
        f"{tables['smallest_effect_shown']:.2f}, with a power of {at(tables, 0.283)['power']:.2f}.",
        f"where its interval implies {at(r['sealed_truth_review_round'], 0.10)['power']:.2f}†; it could show "
        f"{r['sealed_truth_review_round']['smallest_effect_shown']:.2f}†.",
        f"(standard error {r['kit_written_records_on_copies']['standard_error']:.2f}; "
        "`sources/kit_records_on_copies_recheck.txt`). *Size*, on a small effect: the test could show "
        f"{r['kit_written_records_on_copies']['smallest_effect_shown']:.2f}.",
        f"The per-task standard error was {r['records_line_in_real_runs']['standard_error']:.2f} "
        "(`sources/confirmation_scores.txt`)",
        f"at that size the test passes about {rule['probability_the_rule_passes_at_the_estimate']:.0%}",
        f"of the time and could show {r['records_line_in_real_runs']['smallest_effect_shown']:.2f}. *Size*.",
        f"{signed(r['value_blocks_revision_hidden_target']['estimate'])} (standard error "
        f"{r['value_blocks_revision_hidden_target']['standard_error']:.2f}; `sources/value_blocks_screen.log`)",
        f"*Size*: the screen could show {r['value_blocks_revision_hidden_target']['smallest_effect_shown']:.2f}",
        f"{signed(r['kit_records_revision_hidden_target']['estimate'])} (standard error "
        f"{r['kit_records_revision_hidden_target']['standard_error']:.2f}; "
        f"`sources/kit_records_revision_official.txt`) under the official judge on "
        f"{r['kit_records_revision_hidden_target']['units']} tasks, where the test could show "
        f"{r['kit_records_revision_hidden_target']['smallest_effect_shown']:.2f}.",
        f"These tests could show {shown[0]:.2f} to {shown[-1]:.2f}.",
        f"({chosen['units']} tasks could show {chosen['smallest_effect_shown']:.2f}, and",
        f"the gate accepts with power 0.80 only falls of "
        f"{gate['smallest_fall_of_refuted_findings_per_report_accepted_with_power_0_80']:.2f} to "
        f"{gate['smallest_fall_accepted_with_power_0_80_from_the_p_values']:.2f} refuted findings per report, and the "
        f"final test could show {final['smallest_effect_shown']:.3f}.",
        f"over every pair the test could show {pairs['smallest_effect_shown']:.2f}.",
        f"*Size*: {r['guidance_before_the_run']['units']} worlds could show "
        f"{r['guidance_before_the_run']['smallest_effect_shown']:.2f}.",
        f"{library['units']} of the {planned['tables']} tables could be read, and on {library['units']} tables it "
        f"could show {library['smallest_effect_shown_on_the_side_sought']:.2f}.",
        f"*Size*: {fixed['units']} tables could show {fixed['smallest_effect_shown_on_the_side_sought']:.2f}.",
        f"effects of the size findings 46 and 48 saw (0.139 to 0.153) need {at(library, 0.153)['units_needed']} to "
        f"{at(fixed, 0.139)['units_needed']} tables, and the sizes findings 53 and 55 estimated need "
        f"{at(library, 0.083)['units_needed']} to {at(fixed, 0.073)['units_needed']}, against the "
        f"{planned['tables']} tables registered.",
        f"A gain of +1.5 needs {at_one_run('hidden_target', 1.5)} tasks at one run per system and task, or on the 32 "
        f"held-out tasks {runs_needed('hidden_target', 1.5)[0]} to {runs_needed('hidden_target', 1.5)[1]} runs per "
        f"system and task (about {runs_needed('hidden_target', 1.5)[2]} under the smaller estimate of the variation "
        f"between runs, from finding 10); +1.0 needs {at_one_run('hidden_target', 1.0)} tasks at one run, and on 32 "
        f"tasks {runs_needed('hidden_target', 1.0)[0]} or more runs per system and task only in the most favourable "
        f"split of the variance, otherwise {unlimited('hidden_target', 1.0)[1]} to "
        f"{unlimited('hidden_target', 1.0)[2]} tasks.",
        f"One run against two protocol runs on the 32 tasks could show "
        f"{lone['smallest_effect_shown_with_no_task_by_system_part']:.2f} to "
        f"{lone['smallest_effect_shown_with_a_task_by_system_part_as_large_as_the_shared_part']:.2f},",
        f"A selector worth half the oracle's gain (+1.04) needs {needs[0]} to {needs[-1]} tasks; a choice by the "
        f"verifier worth half the best run ({signed(at(chosen, 0.863)['effect'])}) needs "
        f"{at(chosen, 0.863)['units_needed']} tasks with a usable table ({chosen['units']} exist), and +0.5 needs "
        f"{at(chosen, 0.5)['units_needed']}.",
        f"A final test needs {at(final, 0.133)['units_needed']} worlds for finding 36's 0.133, and a gate on truth "
        f"{gate['worlds_per_proposal_and_round_a_gate_on_truth_needs']['0.133']} worlds per proposal and round; the "
        f"loop against withheld laboratories needs {pair_tables['0.5']['if_all_variance_is_between_tables']} to "
        f"{pair_tables['0.5']['if_all_variance_is_within_tables_at_6_worlds_a_table']} tables for +0.50 and "
        f"{pair_tables['0.25']['if_all_variance_is_between_tables']} to "
        f"{pair_tables['0.25']['if_all_variance_is_within_tables_at_6_worlds_a_table']} for +0.25.",
        f"The records line's +2.87 needs {at_one_run('records_line_in_real_runs', 2.87)} tasks at one run per system "
        f"and task, or on 32 tasks {runs_needed('records_line_in_real_runs', 2.87)[0]} to "
        f"{runs_needed('records_line_in_real_runs', 2.87)[1]} runs per system and task (under the variation between "
        "runs that finding 3's third run gives, no number of runs suffices); its copies' +5.07 needs only the 32 tasks "
        "at one run.",
        f"A verifier bound drawn from {bounds['cases'][0]} to {bounds['cases'][1]} development cases has a 95% "
        f"half-width of {bounds['half_width_of_a_95_percent_interval_on_a_share_near_0_5']['2']:.2f} to "
        f"{bounds['half_width_of_a_95_percent_interval_on_a_share_near_0_5']['9']:.2f} on a share near 0.5; ±0.10 "
        f"needs {bounds['cases_needed_for_a_half_width_of']['0.1']} cases and ±0.05 needs "
        f"{bounds['cases_needed_for_a_half_width_of']['0.05']}.",
    ):
        assert sentence in text, sentence
