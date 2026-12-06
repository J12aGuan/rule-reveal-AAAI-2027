"""Observation-level J2 verification independent of the evaluator implementation."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from input_export import load_inputs
from rulereveal.content_freeze import predict_action_signature, predict_score_nearest_neighbour


ROOT = Path(__file__).resolve().parents[1]


def verify(output_dir, *, source_root=ROOT / "supplementary", cache_dir=ROOT / "cache" / "export"):
    output = Path(output_dir)
    predictions = pd.read_csv(output / "split_predictions_long.csv", float_precision="round_trip", keep_default_na=False)
    calibration = pd.read_csv(output / "split_calibration_predictions.csv", float_precision="round_trip", keep_default_na=False)
    suites = pd.read_csv(output / "split_suites.csv", float_precision="round_trip", keep_default_na=False)
    cutoffs = pd.read_csv(output / "split_cutoffs.csv", float_precision="round_trip", keep_default_na=False)
    folds = pd.read_csv(output / "deployment_folds.csv", dtype=str, keep_default_na=False)
    summary = pd.read_csv(output / "split_evaluation.csv", float_precision="round_trip", keep_default_na=False)
    inputs = load_inputs(source_root, cache_dir)
    checks = []

    def check(name, passed, **detail):
        checks.append({"check": name, "passed": bool(passed), **detail})
        if not passed:
            raise AssertionError(f"J2 verification failed: {name}: {detail}")

    check("exact_two_500_template_halves_each_domain", all(
        len(group) == 1000 and group.half.value_counts().to_dict() == {"A": 500, "B": 500}
        and not group.template_id.duplicated().any() for _, group in folds.groupby("domain")))
    context = ["domain", "target", "fold"]
    check("seven_selectors_and_100_random_suites_per_fold", all(
        group.value_counts().to_dict() == {"random": 100, "rulereveal": 1, "unweighted_disagreement": 1,
            "max_average_regret": 1, "kcenter": 1, "facility_location": 1, "score_profile_coreset": 1}
        for _, group in suites.groupby(context).method), contexts=len(suites.groupby(context)))
    check("all_suites_exact_budget8_without_duplicate_menu", all(
        len(ids := json.loads(row.selected_menu_ids)) == 8 and len(set(ids)) == 8 for row in suites.itertuples()))
    check("unique_test_observation_identity", not predictions.duplicated(["suite_id", "readout", "agent_id"]).any())
    check("unique_calibration_observation_identity", not calibration.duplicated(["suite_id", "readout", "agent_id"]).any())
    check("observed_absolute_errors_recompute", np.max(np.abs(predictions.prediction_error - np.abs(predictions.predicted_regret - predictions.actual_regret))) < 1e-15)
    check("full_tie_sets_have_reported_count", all(
        len(row.nearest_reference_tie_ids.split("|")) == row.nearest_reference_tie_count
        for row in predictions.itertuples()))
    check("behavioral_distance_unavailable_is_explicit", set(predictions.deployment_behavioral_distance_status) == {"unavailable_no_deployment_actions"})
    max_target_difference, max_tie_prediction_difference, max_production_difference = 0., 0., 0.
    for key, group in predictions.groupby(context):
        domain, regime, fold = key
        fold = int(fold)
        data = inputs[domain]
        column = "matched_menu_id" if regime == "matched_deployment" else "shifted_menu_id"
        assigned = folds[folds.domain == domain]
        construction_half, evaluation_half = ("A", "B") if fold == 1 else ("B", "A")
        construction_ids = assigned.loc[assigned.half == construction_half, column].tolist()
        evaluation_ids = assigned.loc[assigned.half == evaluation_half, column].tolist()
        raw = data.targets[regime].regrets
        ref_mean = {agent: float(np.asarray(raw.loc[agent, construction_ids], dtype=float).mean()) for agent in data.reference_ids}
        actual_mean = {agent: float(np.asarray(raw.loc[agent, evaluation_ids], dtype=float).mean()) for agent in data.test_ids}
        check(f"{domain}_{regime}_fold{fold}_test_population_complete", set(group.agent_id) == set(data.test_ids)
              and len(group) == 106 * 2 * len(data.test_ids))
        check(f"{domain}_{regime}_fold{fold}_opposite_target_banks", all(
            f"/half_{construction_half}" in value for value in group.construction_target_bank)
              and all(f"/test_half_{evaluation_half}" in value for value in group.evaluation_target_bank))
        for row in group.itertuples():
            tied = row.nearest_reference_tie_ids.split("|")
            prediction = sum(ref_mean[agent] for agent in tied) / len(tied)
            max_tie_prediction_difference = max(max_tie_prediction_difference, abs(prediction - row.predicted_regret))
            max_target_difference = max(max_target_difference, abs(actual_mean[row.agent_id] - row.actual_regret))
        # Independently call the submitted readout implementations for every
        # test agent in the RuleReveal cell of each domain/target/fold.
        chosen = suites[(suites.domain == domain) & (suites.target == regime) & (suites.fold == fold) & (suites.method == "rulereveal")].iloc[0]
        menu_ids = json.loads(chosen.selected_menu_ids)
        reference_actions = {agent: data.candidate_actions.loc[agent, menu_ids].tolist() for agent in data.reference_ids}
        reference_scores = {agent: data.candidate_regrets.loc[agent, menu_ids].tolist() for agent in data.reference_ids}
        observed = group[group.method == "rulereveal"].set_index(["agent_id", "readout"])
        for agent in data.test_ids:
            action_pred, action_ties = predict_action_signature(data.candidate_actions.loc[agent, menu_ids].tolist(), reference_actions, ref_mean)
            score_pred, score_ties = predict_score_nearest_neighbour(data.candidate_regrets.loc[agent, menu_ids].tolist(), reference_scores, ref_mean, norm="l1")
            for readout, expected, ties in (("action_signature", action_pred, action_ties), ("score_nn_l1", score_pred, score_ties)):
                row = observed.loc[(agent, readout)]
                max_production_difference = max(max_production_difference, abs(row.predicted_regret - expected))
                check(f"nearest_ties_{domain}_{regime}_{fold}_{agent}_{readout}", row.nearest_reference_tie_ids == "|".join(ties))
    check("all_actual_targets_recompute_from_evaluation_half", max_target_difference < 1e-15, max_absolute_difference=max_target_difference)
    check("every_prediction_recomputes_from_saved_tie_ids_and_construction_targets", max_tie_prediction_difference < 1e-15, max_absolute_difference=max_tie_prediction_difference)
    check("rulereveal_each_fold_matches_submitted_readout_functions", max_production_difference < 1e-15, max_absolute_difference=max_production_difference)
    indexed_calibration = {key: group for key, group in calibration.groupby(["suite_id", "readout"])}
    for row in cutoffs.itertuples():
        group = indexed_calibration[(row.suite_id, row.readout)].sort_values("agent_id")
        feasible = []
        for threshold in sorted(set(group.novelty_score)):
            accepted = group[group.novelty_score <= threshold]
            if len(accepted) >= 10 and sum(accepted.prediction_error.tolist()) / len(accepted) <= .05:
                feasible.append(threshold)
        expected = max(feasible) if feasible else None
        observed_threshold = None if row.threshold == "" else float(row.threshold)
        check(f"calibration_only_cutoff_{row.suite_id}_{row.readout}", observed_threshold == expected)
    average = predictions.groupby(["domain", "target", "method", "readout", "agent_id", "represented_family", "fold"]).prediction_error.mean().reset_index()
    average = average.groupby(["domain", "target", "method", "readout", "agent_id", "represented_family"]).prediction_error.mean().reset_index()
    maximum_summary_difference = 0.
    for row in summary[summary.fold == "average_of_absolute_errors"].itertuples():
        group = average[(average.domain == row.domain) & (average.target == row.target) & (average.method == row.method) & (average.readout == row.readout)]
        if row.population == "represented_family_test":
            group = group[group.represented_family]
        elif row.population == "original_outside_family_test":
            group = group[~group.represented_family]
        expected = float(group.prediction_error.mean())
        maximum_summary_difference = max(maximum_summary_difference, abs(expected - float(row.mae)))
        check(f"averaged_agent_count_{row.domain}_{row.target}_{row.method}_{row.readout}_{row.population}", row.agent_count == len(group))
    check("headline_averaged_MAEs_recompute_from_observations", maximum_summary_difference < 1e-15, max_absolute_difference=maximum_summary_difference)
    report = {"status": "passed", "independent_coauthor_signoff": "pending", "checks": checks,
        "prediction_rows": len(predictions), "calibration_rows": len(calibration), "suite_count": len(suites),
        "scope": "All predictions checked against saved tie sets and half-bank targets; RuleReveal nearest sets independently checked against submitted readout functions in every fold."}
    (output / "split_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "checks"}, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    args = parser.parse_args()
    verify(args.output_dir)
