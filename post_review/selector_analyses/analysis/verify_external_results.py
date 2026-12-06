"""Verify external observation-level predictions, distances, and core-only cutoffs."""
from __future__ import annotations
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from external_evaluation import load_external_inputs, external_summary
from input_export import load_inputs
from rulereveal.content_freeze import predict_action_signature, predict_score_nearest_neighbour
from rulereveal.novelty import select_abstention_threshold_by_max_mae
from cutoff_audit import select_paper_cutoff


ROOT = Path(__file__).resolve().parents[1]


def verify(output_dir, *, source_root=ROOT / "supplementary"):
    output = Path(output_dir)
    core = load_inputs(source_root, ROOT / "cache" / "export")
    external = load_external_inputs(source_root, ROOT / "cache" / "external", core, progress=lambda line: None)
    predictions = pd.read_csv(output / "external_population_predictions_long.csv", float_precision="round_trip")
    summaries = pd.read_csv(output / "external_population_summary.csv", float_precision="round_trip")
    suites = pd.read_csv(output / "suites.csv", float_precision="round_trip")
    original = pd.read_csv(output / "external_population_original_predictions.csv", float_precision="round_trip")
    core_original = pd.read_csv(output / "original_predictions.csv", float_precision="round_trip")
    sensitivity = pd.read_csv(output / "external_population_j4" / "threshold_sensitivity.csv", float_precision="round_trip")
    checks = []

    def check(name, passed, **details):
        checks.append({"check": name, "passed": bool(passed), **details})
        if not passed:
            raise AssertionError(f"External verification failed: {name}: {details}")

    check("external_population_counts", {domain: len(data.agent_ids) for domain, data in external.items()} == {"subset": 24, "scheduling": 14})
    check("complete_expected_prediction_grid", len(predictions) == 48412, actual=len(predictions), expected=48412)
    check("unique_observation_keys", not predictions.duplicated(["suite_id", "agent_id", "readout"]).any())
    check("external_only_population_label", set(predictions.population) == {"external_algorithms"})
    check("behavioral_distance_available_from_actions", set(predictions.deployment_behavioral_distance_status) == {"computed_from_actions"})
    check("absolute_errors_recompute", float(np.max(np.abs(predictions.absolute_error - abs(predictions.predicted_regret - predictions.actual_regret)))) < 1e-15)
    max_actual, max_prediction, max_distance, max_production = 0., 0., 0., 0.
    for (domain, regime), group in predictions.groupby(["domain", "target"]):
        data, population = core[domain], external[domain]
        reference_mean = {agent: float(data.targets[regime].regrets.loc[agent].to_numpy().mean()) for agent in data.reference_ids}
        actual = {agent: float(population.targets[regime].regrets.loc[agent].to_numpy().mean()) for agent in population.agent_ids}
        reference_actions = population.targets[regime].actions.loc[data.reference_ids].to_numpy()
        distances = {}
        for agent in population.agent_ids:
            agent_actions = population.targets[regime].actions.loc[agent].to_numpy()
            distance = (reference_actions != agent_actions).sum(axis=1) / reference_actions.shape[1]
            distances[agent] = dict(zip(data.reference_ids, distance.tolist()))
        check(f"{domain}_{regime}_all_agents_common_to_all_suites", set(group.agent_id) == set(population.agent_ids)
              and group.groupby(["budget", "method", "draw", "readout"]).agent_id.nunique().eq(len(population.agent_ids)).all())
        for row in group.itertuples():
            ties = row.nearest_reference_tie_ids.split("|")
            predicted = sum(reference_mean[agent] for agent in ties) / len(ties)
            behavior = sum(distances[row.agent_id][agent] for agent in ties) / len(ties)
            max_actual = max(max_actual, abs(actual[row.agent_id] - row.actual_regret))
            max_prediction = max(max_prediction, abs(predicted - row.predicted_regret))
            max_distance = max(max_distance, abs(behavior - row.mean_deployment_behavioral_distance))
        chosen = suites[(suites.domain == domain) & (suites.target == regime) & (suites.budget == 8) & (suites.method == "rulereveal")].iloc[0]
        menu_ids = json.loads(chosen.selected_menu_ids)
        signatures = {agent: population.candidate_actions.loc[agent, menu_ids].tolist() for agent in data.reference_ids}
        reference_scores = {agent: population.candidate_regrets.loc[agent, menu_ids].tolist() for agent in data.reference_ids}
        observed = group[(group.budget == 8) & (group.method == "rulereveal")].set_index(["agent_id", "readout"])
        for agent in population.agent_ids:
            action, action_ties = predict_action_signature(population.candidate_actions.loc[agent, menu_ids].tolist(), signatures, reference_mean)
            scalar, scalar_ties = predict_score_nearest_neighbour(population.candidate_regrets.loc[agent, menu_ids].tolist(), reference_scores, reference_mean, norm="l1")
            for readout, predicted, ties in (("action_signature", action, action_ties), ("score_nn_l1", scalar, scalar_ties)):
                row = observed.loc[(agent, readout)]
                check(f"production_ties_{domain}_{regime}_{agent}_{readout}", row.nearest_reference_tie_ids == "|".join(ties))
                max_production = max(max_production, abs(predicted - row.predicted_regret))
    check("every_actual_recomputes_from_external_target_menus", max_actual < 1e-15, max_difference=max_actual)
    check("every_prediction_recomputes_from_saved_ties", max_prediction < 1e-15, max_difference=max_prediction)
    check("every_behavioral_distance_recomputes_from_observed_actions", max_distance < 1e-15, max_difference=max_distance)
    check("rulereveal_b8_readouts_match_production", max_production < 1e-15, max_difference=max_production)
    reconstructed = external_summary(predictions).set_index(["domain", "target", "budget", "method", "readout"])
    maximum_summary_difference = 0.
    for row in summaries.itertuples():
        key = (row.domain, row.target, row.budget, row.method, row.readout)
        maximum_summary_difference = max(maximum_summary_difference, abs(row.mae - reconstructed.loc[key, "mae"]))
    check("summary_maes_recompute", maximum_summary_difference < 1e-15, max_difference=maximum_summary_difference)
    for row in sensitivity.itertuples():
        calibration = core_original[(core_original.domain == row.domain) & (core_original.split == "calibration") & (core_original.readout == "action_signature")]
        check(f"{row.domain}_calibration_no_external_ids", len(calibration) == 56 and not set(calibration.agent_id) & set(external[row.domain].agent_ids))
        if row.rule == "submitted_default":
            expected_cutoff = select_abstention_threshold_by_max_mae(
                calibration.set_index("agent_id").novelty_score.to_dict(),
                calibration.set_index("agent_id").actual_regret.to_dict(),
                calibration.set_index("agent_id").predicted_regret.to_dict(),
                maximum_calibration_mae=row.tolerance, min_accepted_count=row.minimum_accepted_count)["threshold"]
        else:
            expected_cutoff = select_paper_cutoff(calibration.to_dict("records"), maximum_calibration_mae=row.tolerance,
                min_accepted_count=row.minimum_accepted_count)["threshold"]
        observed_cutoff = None if pd.isna(row.threshold) else row.threshold
        check(f"core_only_cutoff_{row.domain}_{row.rule}_{row.tolerance}_{row.minimum_accepted_count}", observed_cutoff == expected_cutoff)
        test = original[original.domain == row.domain]
        accepted = test.iloc[:0] if observed_cutoff is None else test[test.novelty_score <= observed_cutoff]
        check(f"accepted_ids_{row.domain}_{row.rule}_{row.tolerance}_{row.minimum_accepted_count}", sorted(accepted.agent_id) == json.loads(row.accepted_ids))
        check(f"accepted_count_{row.domain}_{row.rule}_{row.tolerance}_{row.minimum_accepted_count}", len(accepted) == row.accepted_count)
        if len(accepted):
            error = sum(accepted.sort_values("agent_id").prediction_error) / len(accepted)
            check(f"accepted_error_{row.domain}_{row.rule}_{row.tolerance}_{row.minimum_accepted_count}", abs(error - row.accepted_mae) < 1e-15)
        else:
            check(f"empty_acceptance_is_missing_risk_{row.domain}_{row.rule}_{row.tolerance}_{row.minimum_accepted_count}", pd.isna(row.accepted_mae))
    original_counts = sensitivity[(sensitivity.rule == "submitted_default") & (sensitivity.tolerance == .05) & (sensitivity.minimum_accepted_count == 10)]
    reproduced_counts = dict(zip(original_counts.domain, original_counts.accepted_count))
    check("original_external_accepted_counts_reproduced", reproduced_counts == {"subset": 15, "scheduling": 1}, actual=reproduced_counts)
    report = {"status": "passed", "checks": checks, "prediction_rows": len(predictions),
        "external_population_counts": {domain: len(data.agent_ids) for domain, data in external.items()},
        "independent_coauthor_signoff": "pending", "new_evidence_class": "A_internal_pending_policy"}
    (output / "external_population_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "checks"}, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    args = parser.parse_args()
    verify(args.output_dir)
