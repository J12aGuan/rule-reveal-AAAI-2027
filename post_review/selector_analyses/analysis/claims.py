"""Claims ledger for results_note.md (J5).

Every numeric statement in results_note.md is re-read here from its source
file and compared with the value quoted in the note (within the note's
rounding). The output, results/rebuttal_20261027/claims.csv, lists claim id,
task, evidence class, source file, row key, recomputed value, quoted value,
tolerance and pass/fail.
"""
from __future__ import annotations

import io
import json
from pathlib import Path
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "rebuttal_20261027"
J0 = ROOT / "results" / "j0"


def csv(name):
    return pd.read_csv(R / name, float_precision="round_trip")


def cell(frame, **keys):
    row = frame
    for key, value in keys.items():
        row = row[row[key] == value]
    if len(row) != 1:
        raise ValueError(f"expected one row for {keys}, got {len(row)}")
    return row.iloc[0]


def remaining_statements(add, summary, rep):
    """Every other numeric statement in results_note.md, one row each."""
    src = "rebuttal_20261027/cross_selector_summary.csv"
    b8 = summary[(summary.budget == 8) & (summary.population == rep)].pivot_table(index=["domain", "target", "readout"], columns="method", values="mae")
    counts = summary[(summary.budget == 8) & (summary.population == rep) & (summary.method == "rulereveal")].groupby("domain").agent_count.max()
    for domain, quoted in (("subset", 56), ("scheduling", 55)):
        add(f"j1.represented_count.{domain}", "J1", "S", src, f"{domain},represented_family_test", counts[domain], quoted, 0, "represented-family test agents")
    add("j1.b8.rulereveal_below_score_profile_cells", "J1", "A", src, "budget=8,represented", int((b8.rulereveal < b8.score_profile_coreset).sum()), 6, 0,
        "RuleReveal below score-profile in 6 of 8 cells")
    add("j1.b8.score_profile_max_loss", "J1", "A", src, "budget=8,represented", float((b8.rulereveal - b8.score_profile_coreset).max()), .0004, .00005,
        "largest score-profile advantage (subset/matched)")
    geometric = b8[["max_average_regret", "kcenter", "facility_location"]]
    add("j1.b8.rulereveal_below_geometric_cells", "J1", "A", src, "budget=8,represented",
        int(geometric.gt(b8.rulereveal, axis=0).all(axis=1).sum()), 8, 0, "RuleReveal below max-average-regret, k-center and facility location in all 8 cells")
    ratio = geometric.min(axis=1) / b8.rulereveal
    add("j1.b8.geometric_ratio.min", "J1", "A", src, "budget=8,represented", float(ratio.min()), 1.1, .05, "best geometric baseline / RuleReveal, lowest cell")
    add("j1.b8.geometric_ratio.max", "J1", "A", src, "budget=8,represented", float(ratio.max()), 2.5, .05, "best geometric baseline / RuleReveal, highest cell")
    contrasts = csv("agent_contrasts.csv")
    matched = contrasts[(contrasts.budget == 8) & (contrasts.population == rep) & (contrasts.target == "matched_deployment")]
    unweighted = matched[matched.competitor == "unweighted_disagreement"]
    margin = (unweighted.rulereveal_mae - unweighted.competitor_mae).abs()
    for key, value, quoted in (("min", margin.min(), .00011), ("max", margin.max(), .00025)):
        add(f"j1.b8.matched.unweighted_margin.{key}", "J1", "A", "rebuttal_20261027/agent_contrasts.csv", "budget=8,matched,represented,unweighted",
            float(value), quoted, .000005, "matched-target margin over unweighted")
    for key, value, quoted in (("min", unweighted.exact_tie.min(), 18), ("max", unweighted.exact_tie.max(), 35)):
        add(f"j1.b8.matched.unweighted_ties.{key}", "J1", "A", "rebuttal_20261027/agent_contrasts.csv", "budget=8,matched,represented,unweighted",
            int(value), quoted, 0, "agents exactly tied with unweighted")
    for domain, readout, quoted in (("subset", "action_signature", -.0002), ("subset", "score_nn_l1", -.0004),
                                    ("scheduling", "action_signature", .0007), ("scheduling", "score_nn_l1", .0014)):
        row = cell(matched[matched.competitor == "score_profile_coreset"], domain=domain, readout=readout)
        add(f"j1.b8.matched.score_profile_gap.{domain}.{readout}", "J1", "A", "rebuttal_20261027/agent_contrasts.csv", f"{domain},{readout},matched,represented",
            row.competitor_mae - row.rulereveal_mae, quoted, .00005, "score-profile MAE minus RuleReveal MAE, matched targets")
    for domain, quoted in (("subset", .0048), ("scheduling", .0025)):
        add(f"j1.b8.{domain}.shifted.score_profile.action", "J1", "A", src, f"{domain},shifted_deployment,8,score_profile_coreset,action_signature,{rep}",
            b8.loc[(domain, "shifted_deployment", "action_signature"), "score_profile_coreset"], quoted, .00005, "score-profile action MAE under shift")
    flips = pd.read_csv(R / "consistent_tie_sensitivity" / "consistent_tie_ordering_flips.csv", float_precision="round_trip")
    flip = flips[(flips.population == rep) & (flips.domain == "subset") & (flips.target == "matched_deployment")
                 & (flips.readout == "action_signature") & (flips.competitor == "unweighted_disagreement")].iloc[0]
    for key, value, quoted in (("rulereveal", flip.rule_rulereveal, .0028), ("unweighted", flip.rule_competitor, .0026)):
        add(f"j1.consistent_tie.subset_matched.{key}", "J1", "A", "rebuttal_20261027/consistent_tie_sensitivity/consistent_tie_ordering_flips.csv",
            "subset,matched_deployment,action_signature,unweighted", value, quoted, .00005, "example flipped ordering")
    every = summary[(summary.budget == 8) & (summary.readout == "action_signature")]
    pivot = every[every.population == "all_original_test"].pivot_table(index=["domain", "target"], columns="method", values="mae")
    add("j1.b8.all_test.rulereveal_above_unweighted_cells", "J1", "A", src, "budget=8,action,all_original_test",
        int((pivot.rulereveal > pivot.unweighted_disagreement).sum()), 4, 0, "all test agents: RuleReveal above unweighted in all 4 action cells")
    outside = every[(every.population == "original_outside_family_test") & every.method.isin(["rulereveal", "unweighted_disagreement"])].mae
    for key, value, quoted in (("min", outside.min(), .14), ("max", outside.max(), .26)):
        add(f"j1.b8.outside_family_mae.{key}", "J1", "A", src, "budget=8,action,outside-family,rulereveal|unweighted", value, quoted, .005, "outside-family error range")
    ext = csv("external_population_summary.csv")
    ext8 = ext[(ext.budget == 8) & (ext.method != "library_mean")]
    for key, value, quoted in (("min", ext8.mae.min(), .046), ("max", ext8.mae.max(), .22)):
        add(f"j1.external.b8_mae.{key}", "J1", "A", "rebuttal_20261027/external_population_summary.csv", "budget=8,all selectors", value, quoted, .005, "external-algorithm error range")
    cell8 = ext8[(ext8.domain == "subset") & (ext8.target == "matched_deployment")]
    best = cell8.loc[cell8.groupby("readout").mae.idxmin(), "method"]
    add("j1.external.subset_matched.rulereveal_best", "J1", "A", "rebuttal_20261027/external_population_summary.csv", "subset,matched_deployment,8,both readouts",
        "best" if (best == "rulereveal").all() else "not_best", "best", 0, "RuleReveal best on external subset/matched")
    b4 = summary[(summary.budget == 4) & (summary.population == rep) & (summary.domain == "subset") & (summary.target == "matched_deployment")
                 & (summary.readout == "action_signature")].set_index("method").mae
    for method, quoted in (("rulereveal", .0096), ("score_profile_coreset", .0073)):
        add(f"j1.b4.subset.matched.{method}", "J1", "A", src, f"subset,matched_deployment,4,{method},action_signature,{rep}", b4[method], quoted, .00005, "B4 subset/matched")
    b16 = summary[(summary.budget == 16) & (summary.population == rep) & (summary.readout == "action_signature")].pivot_table(
        index=["domain", "target"], columns="method", values="mae")
    add("j1.b16.unweighted_below_rulereveal_cells", "J1", "A", src, "budget=16,action,represented",
        int((b16.unweighted_disagreement < b16.rulereveal).sum()), 3, 0, "B16: unweighted lower in 3 of 4 action cells")
    for method, quoted in (("rulereveal", .00085), ("unweighted_disagreement", .00093)):
        add(f"j1.b16.scheduling.shifted.{method}", "J1", "A", src, f"scheduling,shifted_deployment,16,{method},action_signature,{rep}",
            b16.loc[("scheduling", "shifted_deployment"), method], quoted, .000005, "B16 exception: scheduling/shifted")
    held = pd.read_csv(R / "heldout_tie_sensitivity" / "heldout_tie_summary.csv", float_precision="round_trip")
    add("j1.heldout_only.scheduling.matched.native", "J1", "A", "rebuttal_20261027/heldout_tie_sensitivity/heldout_tie_summary.csv",
        f"scheduling,matched_deployment,rulereveal,action_signature,{rep}",
        cell(held, domain="scheduling", target="matched_deployment", method="rulereveal", readout="action_signature", population=rep).native_x86,
        .0012, .00005, "native action MAE before held-out tie re-resolution")

    split = csv("split_evaluation.csv")
    split = split[(split.fold == "average_of_absolute_errors") & (split.decision_scope == "unconditional") & (split.population == rep)]
    j2 = split.pivot_table(index=["domain", "target", "readout"], columns="method", values="mae")
    for method, readout, quoted in (("score_profile_coreset", "action_signature", .0040), ("score_profile_coreset", "score_nn_l1", .0039),
                                    ("rulereveal", "action_signature", .0048), ("rulereveal", "score_nn_l1", .0050),
                                    ("unweighted_disagreement", "action_signature", .0046)):
        add(f"j2.subset.matched.{method}.{readout}", "J2", "A", "rebuttal_20261027/split_evaluation.csv", f"subset,matched_deployment,{readout},{method},fold-averaged",
            j2.loc[("subset", "matched_deployment", readout), method], quoted, .00005, "J2 subset/matched exception")
    for domain, low, high in (("subset", .0038, .0050), ("scheduling", .0049, .0051)):
        values = j2.loc[domain, "rulereveal"]
        add(f"j2.{domain}.rulereveal.min", "J2", "A", "rebuttal_20261027/split_evaluation.csv", f"{domain},rulereveal,fold-averaged", values.min(), low, .00005, "J2 RuleReveal MAE range")
        add(f"j2.{domain}.rulereveal.max", "J2", "A", "rebuttal_20261027/split_evaluation.csv", f"{domain},rulereveal,fold-averaged", values.max(), high, .00005, "J2 RuleReveal MAE range")
    gap = csv("split_target_sampling_diagnostic.csv")["mean"]
    for key, value, quoted in (("min", gap.min(), .0026), ("max", gap.max(), .0042)):
        add(f"j2.target_sampling_gap.{key}", "J2", "A", "rebuttal_20261027/split_target_sampling_diagnostic.csv", "mean |A-B| reference target difference", value, quoted, .00005,
            "A/B target-sampling diagnostic")

    bank = csv("bank_controls.csv")
    bank = bank[(bank.method == "rulereveal") & (bank.population == rep) & (bank.readout == "action_signature")].set_index(["domain", "target", "bank_restriction"])
    for domain, full, half in (("subset", .0025, .0021), ("scheduling", .0012, .0014)):
        for restriction, quoted in (("full", full), ("matched_origin", half)):
            add(f"j3.bank.{domain}.matched.{restriction}", "J3", "A", "rebuttal_20261027/bank_controls.csv",
                f"{domain},matched_deployment,{restriction},rulereveal,action_signature,{rep}",
                bank.loc[(domain, "matched_deployment", restriction), "mae"], quoted, .00005, "matched-half restriction under matched targets")
    residual = bank.xs("matched_origin", level="bank_restriction").common_normalized_coverable_residual / bank.xs("full", level="bank_restriction").common_normalized_coverable_residual
    for key, value, quoted in (("min", residual.min(), 1.5), ("max", residual.max(), 3.1)):
        add(f"j3.bank.residual_ratio.{key}", "J3", "A", "rebuttal_20261027/bank_controls.csv", "matched_origin/full common-bank residual, all 4 cells",
            value, quoted, .05, "extra common-bank residual ambiguity from the restriction")
    suites = csv("bank_suites.csv")
    suites = suites[(suites.method == "rulereveal") & (suites.budget == 8)].set_index(["domain", "target", "bank_restriction"])
    origins = "|".join(f"{int(suites.loc[(d, t, 'full'), 'selected_standard_origin_count'])}/{int(suites.loc[(d, t, 'full'), 'selected_stress_origin_count'])}"
                       for d, t in (("subset", "matched_deployment"), ("subset", "shifted_deployment"), ("scheduling", "matched_deployment"), ("scheduling", "shifted_deployment")))
    add("j3.bank.full_origin_mix", "J3", "A", "rebuttal_20261027/bank_suites.csv", "full bank, standard/stress origin counts", origins, "4/4|1/7|3/5|3/5", 0, "full-bank origin mix")
    overlap = suites.xs("matched_origin", level="bank_restriction").selected_training_menu_overlap_count
    add("j3.bank.matched_half_training_overlap", "J3", "A", "rebuttal_20261027/bank_suites.csv", "matched_origin, menus overlapping learned-policy training",
        "8_of_8_in_all_cells" if (overlap == 8).all() else "not", "8_of_8_in_all_cells", 0, "matched-half menus all overlap training")
    for folder, label in (("", "action"), ("mixture_regret/", "regret")):
        path = R / folder / "suite_overlap.csv"
        pairs = pd.read_csv(path)
        pairs = pairs[(pairs.comparison_type == "strategies_same_mixture") & (pairs.left_strategy == "matched_weighted") & (pairs.right_strategy == "shifted_weighted")]
        pairs = pairs[pairs.domain == "scheduling"].drop_duplicates(["budget"]).set_index("budget").intersection_count
        quoted = "4|8|13" if label == "action" else "1|2|5"
        add(f"j3.mixture.{label}.scheduling_endpoint_overlap", "J3", "A", f"rebuttal_20261027/{folder}suite_overlap.csv", "scheduling, matched- vs shifted-weighted, B4|B8|B16",
            "|".join(str(int(pairs[b])) for b in (4, 8, 16)), quoted, 0, "shared menus between endpoint-weighted suites")
    grid = csv("mixture_grid.csv")
    grid = grid[(grid.readout == "action_signature") & (grid.population == "all_original_test")].pivot_table(
        index=["domain", "budget", "mixture_lambda"], columns="strategy", values="A")
    below = (grid.mixture_weighted <= grid.matched_weighted) & (grid.mixture_weighted <= grid.shifted_weighted)
    add("j3.mixture.action.mixture_below_endpoints", "J3", "A", "rebuttal_20261027/mixture_grid.csv", "action distance, all domain x budget x lambda",
        f"{int(below.sum())}/{len(below)}", "28/30", 0, "mixture-weighted A <= both endpoint-weighted suites in 28/30 cells")
    add("j3.mixture.action.exceptions", "J3", "A", "rebuttal_20261027/mixture_grid.csv", "cells where mixture A exceeds an endpoint",
        "|".join(f"{d} B{b} {l:g}" for d, b, l in below[~below].index), "subset B4 0.25|subset B4 0.5", 0, "the two exceptions")
    regret = pd.read_csv(R / "mixture_regret" / "mixture_grid.csv", float_precision="round_trip")
    regret = regret[(regret.readout == "action_signature") & (regret.population == "all_original_test")]
    shifted = regret[(regret.domain == "scheduling") & (regret.mixture_lambda == 1.) & (regret.strategy == "shifted_weighted")].wrong_regime_penalty_A
    for key, value, quoted in (("min", shifted.min(), .63), ("max", shifted.max(), 1.04)):
        add(f"j3.mixture.regret.scheduling.shifted_endpoint.{key}", "J3", "A", "rebuttal_20261027/mixture_regret/mixture_grid.csv", "scheduling, lambda=1, shifted-weighted, all budgets",
            value, quoted, .005, "wrong-regime A-ratios of the shifted-weighted suite")
    subset = regret[(regret.domain == "subset") & (((regret.mixture_lambda == 0.) & (regret.strategy == "matched_weighted"))
                                                  | ((regret.mixture_lambda == 1.) & (regret.strategy == "shifted_weighted")))].wrong_regime_penalty_A
    for key, value, quoted in (("min", subset.min(), 1.3), ("max", subset.max(), 46)):
        add(f"j3.mixture.regret.subset_penalty.{key}", "J3", "A", "rebuttal_20261027/mixture_regret/mixture_grid.csv", "subset, endpoint suites, all budgets",
            value, quoted, .05 if key == "min" else .5, "subset regret-distance penalties")
    ledger = {4: 2.415195281471782, 8: 1.7936813243415892, 16: 1.44602129979766}
    endpoint = regret[(regret.domain == "scheduling") & (regret.mixture_lambda == 0.) & (regret.strategy == "matched_weighted")].set_index("budget").wrong_regime_penalty_A
    add("j3.mixture.regret.ledger_difference", "J3", "R", "rebuttal_20261027/mixture_regret/mixture_grid.csv", "scheduling, lambda=0, vs bundle 05 ledger",
        "within_2e-9" if max(abs(endpoint[b] - v) for b, v in ledger.items()) <= 2e-9 else "not", "within_2e-9", 0, "lambda = 0 endpoints equal the ledger to 2e-9")

    for folder, domain, accepted, total, mae in (("", "subset", 58, 60, .0039), ("", "scheduling", 56, 61, .0011)):
        t = csv("threshold_sensitivity.csv")
        row = t[(t.domain == domain) & (t.population == "all_original_test") & (t.tolerance == .05) & (t.minimum_accepted_count == 10)
                & (t.rule == "paper_largest_observed")].iloc[0]
        add(f"j4.core.{domain}.accepted", "J4", "R", "rebuttal_20261027/threshold_sensitivity.csv", f"{domain},all_original_test", f"{int(row.accepted_count)}/{int(row.total_count)}",
            f"{accepted}/{total}", 0, "core accepted count (paper)")
        add(f"j4.core.{domain}.accepted_mae", "J4", "R", "rebuttal_20261027/threshold_sensitivity.csv", f"{domain},all_original_test", row.accepted_mae, mae, .00005, "core accepted MAE (paper)")
    rates, calibration, rules = [], [], True
    for folder in ("", "external_population_j4/", "llm_population_j4/"):
        t = pd.read_csv(R / folder / "threshold_sensitivity.csv", float_precision="round_trip")
        calibration.append(t)
        rules &= bool(pd.read_csv(R / folder / "cutoff_rule_audit.csv").thresholds_equal.all())
        if folder:
            p = t[(t.tolerance == .05) & (t.minimum_accepted_count == 10) & (t.rule == "paper_largest_observed") & t.population.isin(["external_algorithms", "llm"])]
            rates += list(1 - p.coverage)
    calibration = pd.concat(calibration)
    add("j4.calibration.all_accepted", "J4", "A", "rebuttal_20261027/*/threshold_sensitivity.csv", "every rule x tolerance x minimum count",
        "all_56" if (calibration.calibration_accepted_count == 56).all() else "not", "all_56", 0, "all 56 calibration agents accepted")
    add("j4.calibration.max_mae", "J4", "A", "rebuttal_20261027/*/threshold_sensitivity.csv", "every rule x tolerance x minimum count",
        calibration.calibration_accepted_mae.max(), .007, .0005, "calibration MAE at the selected cutoff")
    add("j4.cutoff_grid_invariant", "J4", "A", "rebuttal_20261027/*/threshold_sensitivity.csv", "per domain, all tolerances x minimum counts",
        "one_cutoff_per_domain" if (calibration.groupby("domain").threshold.nunique() == 1).all() else "not", "one_cutoff_per_domain", 0, "cutoff identical across the grid")
    add("j4.default_equals_paper_rule", "J4", "A", "rebuttal_20261027/*/cutoff_rule_audit.csv", "core, external, LLM", "identical" if rules else "not", "identical", 0,
        "default code rule and paper rule give identical cutoffs")
    for key, value, quoted in (("min", min(rates), .375), ("max", max(rates), .93)):
        add(f"j4.abstention_rate.{key}", "J4", "A", "rebuttal_20261027/*/threshold_sensitivity.csv", "external algorithms and LLM", value, quoted, .005, "abstention rate range")
    curve = pd.read_csv(R / "llm_population_j4" / "risk_coverage.csv", float_precision="round_trip")
    curve = curve[(curve.population == "llm") & (curve.state == "numeric_cutoff")].set_index("threshold").accepted_count
    add("j4.llm.risk_coverage", "J4", "A", "rebuttal_20261027/llm_population_j4/risk_coverage.csv", "q = .375|.5|.625|.75",
        "|".join(str(int(curve[q])) for q in (.375, .5, .625, .75)), "3|5|6|17", 0, "LLM acceptance along the descriptive curve")
    original = csv("original_predictions.csv")
    original = original[(original.split == "test") & original.represented_family.astype(str).str.lower().isin(["true", "1"])]
    add("j4.represented_novelty_max", "J4", "A", "rebuttal_20261027/original_predictions.csv", "represented-family test agents, both domains",
        original.novelty_score.max(), .125, 0, "every represented agent has novelty <= .125")
    llm = json.loads((R / "llm_population_status.json").read_text())["paper_reproduction_check"]
    add("j4.llm.median_novelty", "J4", "R", "rebuttal_20261027/llm_population_status.json", "paper_reproduction_check.median_novelty_mismatches_of_8",
        llm["median_novelty_mismatches_of_8"], 6, 0, "LLM median novelty 6/8")
    with zipfile.ZipFile(ROOT / "supplementary" / "reference_artifacts" / "Generated_Input" / "seed_2099_cfg_8f11d6007bac" / "04_llm_derived.zip") as archive:
        agents = pd.read_csv(io.BytesIO(archive.read("matrices/llm_agent_summary.csv")))
    deliberative = agents[agents.agent_id.str.endswith("-deliberative")]
    add("j4.llm.deliberative_fallbacks", "J4", "S", "supplementary/.../04_llm_derived.zip:matrices/llm_agent_summary.csv", "two deliberative configurations",
        "|".join(f"{int(r.fallback_or_unparseable)}/{int(r.n_records)}" for r in deliberative.itertuples()), "863/1000|863/1000", 0,
        "fallback or unparseable responses per deliberative configuration")

    sizes = pd.concat([pd.read_csv(R / f / "threshold_sensitivity.csv") for f in ("external_population_j4", "llm_population_j4")])
    sizes = sizes[sizes.population.isin(["external_algorithms", "llm"])].groupby(["population", "domain"]).total_count.max()
    for population, domain, quoted in (("external_algorithms", "subset", 24), ("external_algorithms", "scheduling", 14), ("llm", "subset", 19)):
        add(f"j4.population_size.{population}.{domain}", "J4", "S", "rebuttal_20261027/*/threshold_sensitivity.csv", f"{domain},{population}",
            sizes[(population, domain)], quoted, 0, "population size")
    orderings = pd.read_csv(R / "consistent_tie_sensitivity" / "consistent_tie_summary.csv")
    orderings = orderings[(orderings.population == rep) & (orderings.method != "rulereveal")]
    add("j1.consistent_tie.orderings", "J1", "A", "rebuttal_20261027/consistent_tie_sensitivity/consistent_tie_summary.csv", "represented, competitors x 2 rules",
        2 * len(orderings), 96, 0, "represented-family orderings examined (two alternative tie rules)")
    candidates = csv("bank_controls.csv")
    add("j3.bank.matched_origin_candidates", "J3", "S", "rebuttal_20261027/bank_controls.csv", "bank_restriction=matched_origin",
        "250" if (candidates[candidates.bank_restriction == "matched_origin"].candidate_count == 250).all() else "not", "250", 0, "matched-origin candidate count")

    diagnosis = json.loads((J0 / "core_tie_diagnosis.json").read_text())
    add("j0.differing_reference_cells", "J0", "R", "j0/core_tie_diagnosis.json", "forensic_expected_package_default_actions",
        len(diagnosis["forensic_expected_package_default_actions"]), 26, 0, "co-optimal reference cells where the macOS realization differs")


def main():
    claims = []

    def add(claim_id, task, evidence, source, key, value, quoted, tolerance, statement):
        value = float(value) if not isinstance(value, str) else value
        ok = (value == quoted) if isinstance(quoted, str) else abs(value - quoted) <= tolerance
        claims.append({"claim_id": claim_id, "task": task, "evidence_class": evidence, "source": source,
                       "row_key": key, "value": value, "note_value": quoted, "tolerance": tolerance,
                       "reproduces_note": bool(ok), "statement": statement,
                       "policy_status": "internal_pending_Park_verification" if evidence == "A" else "reproduction_of_submitted"})

    regen = json.loads((J0 / "regeneration_summary.json").read_text())
    source = "j0/regeneration_summary.json"
    for name in ("seed_scientific_fingerprint", "split_csv_sha256"):
        add(f"j0.{name}_match", "J0", "R", source, f"scientific_fingerprints.{name}",
            "match" if regen["scientific_fingerprints"][name]["match"] else "mismatch", "match", 0, f"{name} equals archive expectation")
    for name in ("03_deployed_algorithm", "04_llm_derived"):
        add(f"j0.{name}_payload_match", "J0", "R", source, f"payload_sha256.{name}",
            "match" if regen["payload_sha256"][name]["match"] else "mismatch", "match", 0, f"{name} payload equals archive expectation")
    add("j0.tie_structure_counts_match", "J0", "R", source, "tie_structure_counts",
        "match" if all(v["match"] for v in regen["tie_structure_counts"].values()) else "mismatch", "match", 0,
        "exact-tie and near-tie counts equal archive expectation (90,313 / 250 / 1,400 / 99)")
    add("j0.witness_binding", "J0", "R", source, "witness_binding", regen["witness_binding"].split(" ")[0], "rejected", 0,
        "witness binding rejects this x86 build (pinned to the macOS tie hash); recorded, not bypassed")
    checks = csv("reproduction_check.csv")
    add("j0.manifest.passed", "J0", "R", "rebuttal_20261027/reproduction_check.csv", "status=passed", int((checks.status == "passed").sum()), 43, 0,
        "J0 manifest checks passed")
    failed = sorted(checks[checks.status != "passed"].check_id)
    add("j0.manifest.not_passed", "J0", "R", "rebuttal_20261027/reproduction_check.csv", "status!=passed", "|".join(failed),
        "|".join(sorted(["artifact.Generated_Input/01_core_matrices.zip.payload_sha256", "scientific.tie_structure_scientific_sha256",
                         "scientific.combined", "historical.witness_binding"])), 0,
        "the only failed checks are the Core payload, tie hash, combined fingerprint and witness binding")
    lanes = json.loads((J0 / "tie_lane_ratios.json").read_text())["lanes"]
    for lane, values in (("native_local_default", (2.020408164102546, 112.25058278752137, 53.18, 233.82)),
                         ("macos_package_default_forensic", (2.0851063840200177, 113.48500000674234, 53.67, 237.46))):
        for key, quoted, tol in zip(("wrong_regime_penalty_scheduling_action_b16", "residual_ratio_scheduling_random", "baseline_ratio_low", "baseline_ratio_high"),
                                    values, (1e-12, 1e-9, .005, .005)):
            add(f"j0.{lane}.{key}", "J0", "R", "j0/tie_lane_ratios.json", f"lanes.{lane}.{key}", lanes[lane][key], quoted, tol,
                "x86 default Core reproduces the historical-witness (paper) value" if lane == "native_local_default"
                else "26-cell macOS lane reproduces the archive's documented current-default value")
    ledger = regen["official_outputs"]["bundle_05_result_manifest_counts"]
    for key, quoted in (("verified_yes", 146), ("verified_no", 0), ("not_recomputable", 6), ("withdrawn", 5)):
        add(f"j0.ledger.{key}", "J0", "R", source, f"official_outputs.bundle_05_result_manifest_counts.{key}", ledger.get(key, 0), quoted, 0,
            "official bundle 05 ledger on this build")
    heldout = json.loads((J0 / "heldout_tie_audit.json").read_text())["domains"]
    for domain, quoted in (("subset", 219), ("scheduling", 15766)):
        d = heldout[domain]
        add(f"j0.heldout_ties.{domain}", "J0", "A", "j0/heldout_tie_audit.json", f"domains.{domain}",
            d["exact_linear_tie_cells"] + d["identical_feature_row_cells"], quoted, 0, "held-out exact-tie cells not covered by tie record/witness")

    summary = csv("cross_selector_summary.csv")
    position = csv("random_draw_position.csv")
    rep = "represented_family_test"
    better = 0
    for domain in ("subset", "scheduling"):
        for target in ("matched_deployment", "shifted_deployment"):
            for readout in ("action_signature", "score_nn_l1"):
                rr = cell(summary, domain=domain, target=target, budget=8, method="rulereveal", readout=readout, population=rep).mae
                uw = cell(summary, domain=domain, target=target, budget=8, method="unweighted_disagreement", readout=readout, population=rep).mae
                better += rr < uw
                add(f"j1.b8.{domain}.{target}.{readout}.random_draws_worse", "J1", "A", "rebuttal_20261027/random_draw_position.csv",
                    f"{domain},{target},8,{readout},{rep}",
                    cell(position, domain=domain, target=target, budget=8, readout=readout, population=rep).draws_with_higher_mae,
                    94, 6, "RuleReveal beats 94-100 of 100 random suites (represented family)")
    add("j1.b8.represented.rulereveal_below_unweighted_cells", "J1", "A", "rebuttal_20261027/cross_selector_summary.csv",
        "budget=8,population=represented_family_test", better, 8, 0, "RuleReveal MAE < unweighted in all 8 represented cells")
    for domain, target, quoted in (("subset", "shifted_deployment", .0027), ("scheduling", "shifted_deployment", .0010),
                                   ("subset", "matched_deployment", .0025), ("scheduling", "matched_deployment", .0012)):
        add(f"j1.b8.{domain}.{target}.rulereveal.action.represented", "J1", "A", "rebuttal_20261027/cross_selector_summary.csv",
            f"{domain},{target},8,rulereveal,action_signature,{rep}",
            cell(summary, domain=domain, target=target, budget=8, method="rulereveal", readout="action_signature", population=rep).mae,
            quoted, .00005, "represented-family RuleReveal action MAE")
    for domain, target, quoted in (("subset", "shifted_deployment", .0045), ("scheduling", "shifted_deployment", .0014)):
        add(f"j1.b8.{domain}.{target}.unweighted.action.represented", "J1", "A", "rebuttal_20261027/cross_selector_summary.csv",
            f"{domain},{target},8,unweighted_disagreement,action_signature,{rep}",
            cell(summary, domain=domain, target=target, budget=8, method="unweighted_disagreement", readout="action_signature", population=rep).mae,
            quoted, .00005, "represented-family unweighted action MAE")
    for method, quoted in (("rulereveal", .0261), ("unweighted_disagreement", .0194)):
        add(f"j1.b8.scheduling.shifted.{method}.action.all", "J1", "A", "rebuttal_20261027/cross_selector_summary.csv",
            f"scheduling,shifted_deployment,8,{method},action_signature,all_original_test",
            cell(summary, domain="scheduling", target="shifted_deployment", budget=8, method=method, readout="action_signature", population="all_original_test").mae,
            quoted, .00005, "adverse all-test cell")
    for domain, target, quoted in (("subset", "matched_deployment", 49),):
        add("j1.b4.subset.matched.action.random_draws_worse", "J1", "A", "rebuttal_20261027/random_draw_position.csv",
            "subset,matched_deployment,4,action_signature,represented", cell(position, domain=domain, target=target, budget=4,
            readout="action_signature", population=rep).draws_with_higher_mae, quoted, 0, "B4 subset/matched: RuleReveal at random median")
    consistent = pd.read_csv(R / "consistent_tie_sensitivity" / "consistent_tie_ordering_flips.csv")
    add("j1.consistent_tie.represented_flips", "J1", "A", "rebuttal_20261027/consistent_tie_sensitivity/consistent_tie_ordering_flips.csv",
        "population=represented_family_test", int((consistent.population == rep).sum()), 5, 0, "represented orderings flipped by consistent alternative ties (of 96)")
    lane = json.loads((R / "tie_lane_sensitivity" / "tie_lane_status.json").read_text())
    add("j1.macos26.max_mae_change", "J1", "A", "rebuttal_20261027/tie_lane_sensitivity/tie_lane_status.json", "max_absolute_mae_change",
        lane["max_absolute_mae_change"], 1.2e-5, 1e-6, "26-cell macOS lane max MAE change")
    held = pd.read_csv(R / "heldout_tie_sensitivity" / "heldout_tie_summary.csv")
    for target, quoted in (("matched_deployment", .0088),):
        add("j1.heldout_only_lex_last.scheduling.matched.rulereveal", "J1", "A", "rebuttal_20261027/heldout_tie_sensitivity/heldout_tie_summary.csv",
            f"scheduling,{target},rulereveal,action_signature,{rep}",
            cell(held, domain="scheduling", target=target, method="rulereveal", readout="action_signature", population=rep).lex_last, quoted, .00005,
            "inconsistent (held-out only) tie re-resolution raises action MAE")
    ext = csv("external_population_summary.csv")
    for target in ("matched_deployment", "shifted_deployment"):
        t = ext[(ext.domain == "scheduling") & (ext.target == target) & (ext.budget == 8) & (ext.readout == "action_signature") & (ext.method != "library_mean")]
        add(f"j1.external.scheduling.{target}.rulereveal_worst", "J1", "A", "rebuttal_20261027/external_population_summary.csv",
            f"scheduling,{target},8,action_signature", "worst" if t.sort_values("mae").iloc[-1].method == "rulereveal" else "not_worst",
            "worst", 0, "RuleReveal worst on external scheduling action")

    split = csv("split_evaluation.csv")
    split = split[(split.fold == "average_of_absolute_errors") & (split.decision_scope == "unconditional") & (split.population == rep)]
    lowest = 0
    for (domain, target, readout), group in split.groupby(["domain", "target", "readout"]):
        lowest += group.sort_values("mae").iloc[0].method == "rulereveal"
    add("j2.represented.rulereveal_lowest_cells", "J2", "A", "rebuttal_20261027/split_evaluation.csv",
        "fold=average,unconditional,represented", lowest, 6, 0, "RuleReveal lowest fold-averaged MAE in 6/8 cells")

    bank = csv("bank_controls.csv")
    for domain, quoted_full, quoted_matched in (("scheduling", .0010, .0021), ("subset", .0027, .0060)):
        for restriction, quoted in (("full", quoted_full), ("matched_origin", quoted_matched)):
            add(f"j3.bank.{domain}.shifted.{restriction}", "J3", "A", "rebuttal_20261027/bank_controls.csv",
                f"{domain},shifted_deployment,{restriction},rulereveal,action_signature,{rep}",
                cell(bank, domain=domain, target="shifted_deployment", bank_restriction=restriction, method="rulereveal",
                     readout="action_signature", population=rep).mae, quoted, .00005, "matched-half restriction under shift")
    mix = csv("mixture_grid.csv")
    for domain, budget, lam, strategy, quoted in (("scheduling", 16, 0., "matched_weighted", 2.0204), ("subset", 8, 0., "matched_weighted", 1.56)):
        add(f"j3.mixture.action.{domain}.b{budget}.penalty", "J3", "R", "rebuttal_20261027/mixture_grid.csv",
            f"{domain},B{budget},lambda={lam},{strategy}", cell(mix, domain=domain, budget=budget, mixture_lambda=lam, strategy=strategy,
            readout="action_signature", population="all_original_test").wrong_regime_penalty_A, quoted, .005, "action wrong-regime penalty (paper value)")
    regret = pd.read_csv(R / "mixture_regret" / "mixture_grid.csv", float_precision="round_trip")
    for budget, quoted in ((4, .634), (16, 1.036)):
        add(f"j3.mixture.regret.scheduling.b{budget}.shifted_endpoint", "J3", "A", "rebuttal_20261027/mixture_regret/mixture_grid.csv",
            f"scheduling,B{budget},lambda=1,shifted_weighted", cell(regret, domain="scheduling", budget=budget, mixture_lambda=1., strategy="shifted_weighted",
            readout="action_signature", population="all_original_test").wrong_regime_penalty_A, quoted, .0005, "regret-distance wrong-regime ratio (neutral/adverse)")
    for budget, quoted in ((4, 2.415195281471782), (8, 1.7936813243415892), (16, 1.44602129979766)):
        add(f"j3.mixture.regret.scheduling.b{budget}.matched_endpoint", "J3", "R", "rebuttal_20261027/mixture_regret/mixture_grid.csv",
            f"scheduling,B{budget},lambda=0,matched_weighted", cell(regret, domain="scheduling", budget=budget, mixture_lambda=0., strategy="matched_weighted",
            readout="action_signature", population="all_original_test").wrong_regime_penalty_A, quoted, 1e-8, "matches bundle 05 ledger regret penalty (float summation order)")

    audit = csv("cutoff_rule_audit.csv")
    for domain, quoted in (("subset", .375), ("scheduling", .25)):
        rows = audit[audit.domain == domain]
        add(f"j4.core.{domain}.cutoff_all_grid", "J4", "R", "rebuttal_20261027/cutoff_rule_audit.csv", f"{domain},all tolerances x min counts",
            rows.paper_threshold.max() if rows.paper_threshold.nunique() == 1 else -1, quoted, 0, "cutoff identical across tolerance/min-count grid")
    for folder, domain, quoted_count, quoted_acc, quoted_rej, pop in (
            ("external_population_j4", "subset", 15, .0476, .111, "external_algorithms"),
            ("external_population_j4", "scheduling", 1, .0075, .203, "external_algorithms"),
            ("llm_population_j4", "subset", 3, .0194, .3376107214699843, "llm")):
        t = pd.read_csv(R / folder / "threshold_sensitivity.csv", float_precision="round_trip")
        row = t[(t.domain == domain) & (t.population == pop) & (t.tolerance == .05) & (t.minimum_accepted_count == 10) & (t.rule == "paper_largest_observed")].iloc[0]
        add(f"j4.{pop}.{domain}.accepted", "J4", "R", f"rebuttal_20261027/{folder}/threshold_sensitivity.csv", f"{domain},{pop},tol=.05,min=10", row.accepted_count, quoted_count, 0, "accepted count (paper)")
        add(f"j4.{pop}.{domain}.accepted_mae", "J4", "R", f"rebuttal_20261027/{folder}/threshold_sensitivity.csv", f"{domain},{pop},tol=.05,min=10", row.accepted_mae, quoted_acc, .0005, "accepted MAE (paper)")
        add(f"j4.{pop}.{domain}.rejected_mae", "J4", "R", f"rebuttal_20261027/{folder}/threshold_sensitivity.csv", f"{domain},{pop},tol=.05,min=10", row.rejected_mae, quoted_rej,
            1e-12 if pop == "llm" else .0005, "rejected MAE (paper)")
    llm = json.loads((R / "llm_population_status.json").read_text())["paper_reproduction_check"]
    add("j4.llm.rejected_mae_if_invalid", "J4", "A", "rebuttal_20261027/llm_population_status.json", "paper_reproduction_check.rejected_mae_primary_4dp",
        llm["rejected_mae_primary_4dp"], .375, .0005, "rejected MAE if fallbacks scored invalid")

    scale = csv("j5_scale_diagnostics.csv")
    for domain, target, radius in (("subset", "matched_deployment", .101), ("subset", "shifted_deployment", .090),
                                   ("scheduling", "matched_deployment", .068), ("scheduling", "shifted_deployment", .086)):
        row = cell(scale, domain=domain, target=target)
        add(f"j5.{domain}.{target}.radius", "J5", "A", "rebuttal_20261027/j5_scale_diagnostics.csv", f"{domain},{target},B8",
            row.diagnostic_radius_rulereveal, radius, .0005, "B8 RuleReveal diagnostic radius")
        add(f"j5.{domain}.{target}.random_draws", "J5", "A", "rebuttal_20261027/j5_scale_diagnostics.csv", f"{domain},{target},B8",
            row.random_draws, 100, 0, "random-suite repetitions per B8 cell")
    for domain, target, empty, residual in (("subset", "matched_deployment", .198, .00014), ("subset", "shifted_deployment", .265, .00013),
                                            ("scheduling", "matched_deployment", .244, .00005), ("scheduling", "shifted_deployment", .303, .00005)):
        row = cell(scale, domain=domain, target=target)
        add(f"j5.{domain}.{target}.A_empty", "J5", "A", "rebuttal_20261027/j5_scale_diagnostics.csv", f"{domain},{target},B8",
            row.A_empty, empty, .0005, "A(empty) under the target's deployment weights")
        add(f"j5.{domain}.{target}.A_rulereveal", "J5", "A", "rebuttal_20261027/j5_scale_diagnostics.csv", f"{domain},{target},B8",
            row.A_rulereveal, residual, .000005, "residual ambiguity A of the B8 RuleReveal suite")
    add("j5.A_full.max", "J5", "A", "rebuttal_20261027/j5_scale_diagnostics.csv", "all cells, B8", scale.A_full.max(), 0, 5e-7, "A(full) below 5e-7")
    add("j5.coverage.min", "J5", "A", "rebuttal_20261027/j5_scale_diagnostics.csv", "all cells, B8",
        "above_99.9pct" if scale.normalized_coverage_rulereveal.min() > .999 else "not", "above_99.9pct", 0, "B8 RuleReveal covers > 99.9% of A(empty)")
    add("j5.priors.uniform", "J5", "S", "rebuttal_20261027/j5_scale_diagnostics.csv", "prior_min, prior_max",
        "uniform_1_over_122" if (abs(scale.prior_min - 1 / 122) < 1e-15).all() and (abs(scale.prior_max - 1 / 122) < 1e-15).all() else "not",
        "uniform_1_over_122", 0, "uniform design priors over the 122 reference agents")
    add("j5.pairs", "J5", "S", "rebuttal_20261027/j5_scale_diagnostics.csv", "pairs", scale.pairs.iloc[0], 7381, 0, "reference pairs")

    remaining_statements(add, summary, rep)

    frame = pd.DataFrame(claims)
    frame.to_csv(R / "claims.csv", index=False, float_format="%.17g", lineterminator="\n")
    print(f"{len(frame)} claims; {int(frame.reproduces_note.sum())} reproduce the note value")
    print(frame[~frame.reproduces_note][["claim_id", "value", "note_value"]].to_string())


if __name__ == "__main__":
    main()
