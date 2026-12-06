"""Independent observation-level verification of an action or regret mixture grid.

Recomputes readout distances/ties, target means, ambiguity/radius, population
summaries, endpoint suite equality, ratios and overlap from saved observations
and frozen inputs. It never changes a scientific result table.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from input_export import load_inputs


def _bool(value):
    return str(value).lower() in {"true", "1"}


class Checks:
    def __init__(self):
        self.counts, self.failures, self.max_absolute_error = {}, [], {}

    def equal(self, category, observed, expected, context=""):
        self.counts[category] = self.counts.get(category, 0) + 1
        if observed != expected and len(self.failures) < 50:
            self.failures.append({"category": category, "context": context,
                                  "observed": str(observed), "expected": str(expected)})

    def close(self, category, observed, expected, context=""):
        if expected is None:
            return self.equal(category, pd.isna(observed), True, context)
        error = abs(float(observed) - float(expected))
        self.max_absolute_error[category] = max(self.max_absolute_error.get(category, 0.), error if math.isfinite(error) else float("inf"))
        self.equal(category, math.isclose(float(observed), float(expected), rel_tol=1e-10, abs_tol=2e-14), True, context)


def _read(path):
    return pd.read_csv(path, float_precision="round_trip", keep_default_na=True)


def _independent_distance(frame, kind):
    array = frame.to_numpy()
    n = len(frame)
    distance = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            value = float(np.mean(array[i] != array[j])) if kind == "action" else float(np.mean(np.abs(array[i].astype(float) - array[j].astype(float))))
            distance[i, j] = distance[j, i] = value
    return distance


def verify(results_dir, *, source_root=SOURCE, expected_distance_type=None):
    output = Path(results_dir)
    names = ["mixture_grid.csv", "mixture_predictions_long.csv", "mixture_suites.csv",
        "suite_overlap.csv", "mixture_template_pairing.csv", "mixture_reference_distances.csv",
        "mixture_target_means.csv", "mixture_controls_status.json"]
    tables = {name: _read(output / name) for name in names if name.endswith(".csv")}
    status = json.loads((output / "mixture_controls_status.json").read_text(encoding="utf-8"))
    kind = status.get("distance_type", "action")
    checks = Checks()
    if expected_distance_type:
        checks.equal("distance_type", kind, expected_distance_type)
    checks.equal("lambdas", status["lambdas"], [0., .25, .5, .75, 1.])
    checks.equal("budgets", status["budgets"], [4, 8, 16])
    inputs = load_inputs(source_root, ROOT / "cache" / "export", progress=lambda message: print(message, flush=True))
    suites = tables["mixture_suites.csv"]
    predictions = tables["mixture_predictions_long.csv"]
    grid = tables["mixture_grid.csv"]
    pairs = tables["mixture_reference_distances.csv"]
    target_means = tables["mixture_target_means.csv"]
    checks.equal("suite_count", len(suites), 120)
    checks.equal("summary_count", len(grid), 720)
    checks.equal("overlap_count", len(tables["suite_overlap.csv"]), 240)
    checks.equal("unique_suite_ids", suites.suite_id.nunique(), len(suites))
    checks.equal("evidence_class", set(grid.evidence_class), {"A"})
    suite_map = {row["suite_id"]: row for row in suites.to_dict("records")}
    ids_map = {suite_id: json.loads(row["selected_menu_ids"]) for suite_id, row in suite_map.items()}
    independent_targets, independent_pairs = {}, {}
    for domain, data in inputs.items():
        reference = data.reference_ids
        raw = {}
        for regime in ("matched_deployment", "shifted_deployment"):
            raw[regime] = data.targets[regime].regrets
        pairing = tables["mixture_template_pairing.csv"]
        pairing = pairing[pairing.domain == domain]
        checks.equal("template_pair_count", len(pairing), 1000, domain)
        for regime, column in (("matched_deployment", "matched_menu_id"), ("shifted_deployment", "shifted_menu_id")):
            observed_map = dict(zip(pairing.template_id, pairing[column]))
            source_map = data.menu_metadata[regime].set_index("base_menu_id").menu_id.to_dict()
            checks.equal("template_pair_identity", observed_map, source_map, domain + regime)
        matched_distance = _independent_distance(data.reference_deployment_actions["matched_deployment"].loc[reference] if kind == "action" else raw["matched_deployment"].loc[reference], kind)
        shifted_distance = _independent_distance(data.reference_deployment_actions["shifted_deployment"].loc[reference] if kind == "action" else raw["shifted_deployment"].loc[reference], kind)
        for lam in status["lambdas"]:
            distance = lam * matched_distance + (1 - lam) * shifted_distance
            independent_pairs[(domain, lam)] = distance
            saved = pairs[(pairs.domain == domain) & (pairs.mixture_lambda == lam)]
            checks.equal("reference_pair_count", len(saved), len(reference) * (len(reference) - 1) // 2, f"{domain}/{lam}")
            indices = {agent: i for i, agent in enumerate(reference)}
            for row in saved.to_dict("records"):
                i, j = indices[row["agent_i"]], indices[row["agent_j"]]
                checks.close("matched_pair_distance", row.get("matched_distance", row.get(f"matched_{kind}_distance")), matched_distance[i, j])
                checks.close("shifted_pair_distance", row.get("shifted_distance", row.get(f"shifted_{kind}_distance")), shifted_distance[i, j])
                checks.close("mixture_pair_distance", row.get("mixture_distance", row.get(f"mixture_{kind}_distance")), distance[i, j])
                checks.close("mixture_pair_weight", row["mixture_pair_weight"], data.priors[i] * data.priors[j] * distance[i, j])
            means = {}
            for agent in reference + data.test_ids:
                matched_mean = float(raw["matched_deployment"].loc[agent].to_numpy(dtype=float).mean())
                shifted_mean = float(raw["shifted_deployment"].loc[agent].to_numpy(dtype=float).mean())
                means[agent] = lam * matched_mean + (1 - lam) * shifted_mean
                saved_target = target_means[(target_means.domain == domain) & (target_means.mixture_lambda == lam) & (target_means.agent_id == agent)]
                checks.equal("target_mean_unique", len(saved_target), 1, agent)
                if len(saved_target) == 1:
                    row = saved_target.iloc[0]
                    checks.close("target_matched_mean", row.matched_target_mean, matched_mean)
                    checks.close("target_shifted_mean", row.shifted_target_mean, shifted_mean)
                    checks.close("target_mixture_mean", row.mixture_target_mean, means[agent])
            independent_targets[(domain, lam)] = means
    diagnostics = {}
    for suite_id, suite in suite_map.items():
        domain, lam, budget = suite["domain"], suite["mixture_lambda"], int(suite["budget"])
        data = inputs[domain]
        selected = ids_map[suite_id]
        checks.equal("budget_length", len(selected), budget, suite_id)
        checks.equal("unique_selected_menus", len(set(selected)), budget, suite_id)
        checks.equal("candidate_pool_membership", set(selected) <= set(data.candidate_actions.columns), True, suite_id)
        reference = data.reference_ids
        actions = data.candidate_actions.loc[reference, selected]
        scores = data.candidate_regrets.loc[reference, selected]
        reference_actions = {agent: actions.loc[agent].tolist() for agent in reference}
        reference_scores = {agent: scores.loc[agent].tolist() for agent in reference}
        means = independent_targets[(domain, lam)]
        cell = predictions[predictions.suite_id == suite_id]
        checks.equal("prediction_count", len(cell), 2 * len(data.test_ids), suite_id)
        checks.equal("prediction_agents", set(cell.agent_id), set(data.test_ids), suite_id)
        checks.equal("prediction_readouts", set(cell.readout), {"action_signature", "score_nn_l1"}, suite_id)
        for agent in data.test_ids:
            action = data.candidate_actions.loc[agent, selected].tolist()
            score = data.candidate_regrets.loc[agent, selected].tolist()
            hamming = {ref: sum(a != b for a, b in zip(action, reference_actions[ref])) / len(selected) for ref in reference}
            q = min(hamming.values())
            for readout in ("action_signature", "score_nn_l1"):
                distances = hamming if readout == "action_signature" else {ref: float(sum(abs(a - b) for a, b in zip(score, reference_scores[ref]))) for ref in reference}
                nearest = min(distances.values())
                tied = sorted(ref for ref in reference if distances[ref] == nearest)
                predicted = sum(means[ref] for ref in tied) / len(tied)
                found = cell[(cell.agent_id == agent) & (cell.readout == readout)]
                checks.equal("unique_prediction", len(found), 1, suite_id + agent + readout)
                if len(found) != 1:
                    continue
                row = found.iloc[0]
                checks.equal("readout_ties", row.nearest_reference_tie_ids.split("|"), tied, suite_id + agent + readout)
                checks.equal("tie_count", int(row.nearest_reference_tie_count), len(tied))
                checks.close("prediction", row.predicted_regret, predicted)
                checks.close("actual_target", row.actual_regret, means[agent])
                checks.close("absolute_error", row.prediction_error, abs(predicted - means[agent]))
                checks.close("novelty", row.novelty_score, q)
                checks.equal("represented_family", _bool(row.represented_family), _bool(data.metadata_by_agent[agent]["represented_family"]))
        pair_saved = pairs[(pairs.domain == domain) & (pairs.mixture_lambda == lam)]
        # Diagnostic calculation consumes the SAVED pair observations, after
        # checking those against independent endpoint source distances above.
        a_empty, a_full, ambiguity, radius = 0., 0., 0., 0.
        all_actions = data.candidate_actions.loc[reference]
        full_signatures = {agent: tuple(all_actions.loc[agent]) for agent in reference}
        signatures = {agent: tuple(reference_actions[agent]) for agent in reference}
        for row in pair_saved.to_dict("records"):
            left, right, weight = row["agent_i"], row["agent_j"], float(row["mixture_pair_weight"])
            distance = row.get("mixture_distance", row.get(f"mixture_{kind}_distance"))
            a_empty += weight
            if full_signatures[left] == full_signatures[right]:
                a_full += weight
            if signatures[left] == signatures[right]:
                ambiguity += weight
                radius = max(radius, distance)
        normalized = (ambiguity - a_full) / (a_empty - a_full) if a_empty > a_full else None
        diagnostic = {"A": ambiguity, "A_empty": a_empty, "A_full": a_full,
                      "diagnostic_radius": radius, "normalized_coverable_residual": normalized}
        diagnostics[suite_id] = diagnostic
        for field, value in diagnostic.items():
            checks.close("suite_" + field, suite[field], value, suite_id)
        if lam in {0., 1.} and suite["strategy"] == "mixture_weighted":
            endpoint = "matched_weighted" if lam == 1 else "shifted_weighted"
            other = suites[(suites.domain == domain) & (suites.mixture_lambda == lam) & (suites.budget == budget) & (suites.strategy == endpoint)].iloc[0]
            checks.equal("endpoint_suite_equality", selected, ids_map[other.suite_id], suite_id)
    base = grid[grid.strategy == "mixture_weighted"].set_index(["domain", "mixture_lambda", "budget", "readout", "population"])
    for row in grid.to_dict("records"):
        suite_id = row["suite_id"]
        cell = predictions[(predictions.suite_id == suite_id) & (predictions.readout == row["readout"])]
        if row["population"] != "all_original_test":
            represented = cell.represented_family.map(_bool)
            cell = cell[represented if row["population"] == "represented_family_test" else ~represented]
        checks.equal("population_count", int(row["agent_count"]), len(cell), suite_id)
        checks.close("population_mae", row["mae"], float(cell.prediction_error.mean()))
        checks.close("population_median", row["median_agent_error"], float(cell.prediction_error.median()))
        for field, value in diagnostics[suite_id].items():
            checks.close("summary_" + field, row[field], value)
        own = base.loc[(row["domain"], row["mixture_lambda"], row["budget"], row["readout"], row["population"])]
        for metric in ("A", "mae"):
            numerator, denominator = row[metric], float(own[metric])
            checks.close(metric + "_ratio_numerator", row[metric + "_ratio_numerator"], numerator)
            checks.close(metric + "_ratio_denominator", row[metric + "_ratio_denominator"], denominator)
            checks.equal(metric + "_zero_flag", _bool(row[metric + "_ratio_zero_denominator"]), denominator == 0)
            checks.close(metric + "_ratio", row[metric + "_ratio_to_mixture_weighted"], None if denominator == 0 else numerator / denominator)
        wrong = (row["mixture_lambda"] == 1 and row["strategy"] == "shifted_weighted") or (row["mixture_lambda"] == 0 and row["strategy"] == "matched_weighted")
        checks.equal("wrong_regime_flag", _bool(row["wrong_regime_endpoint_comparison"]), wrong)
        for metric in ("A", "mae"):
            expected = row[metric + "_ratio_to_mixture_weighted"] if wrong else None
            checks.close("wrong_regime_" + metric, row["wrong_regime_penalty_" + metric], None if expected is None or pd.isna(expected) else expected)
    for row in tables["suite_overlap.csv"].to_dict("records"):
        left, right = set(ids_map[row["left_suite_id"]]), set(ids_map[row["right_suite_id"]])
        checks.equal("overlap_intersection", int(row["intersection_count"]), len(left & right))
        checks.equal("overlap_union", int(row["union_count"]), len(left | right))
        checks.close("overlap_jaccard", row["jaccard"], len(left & right) / len(left | right))
        checks.close("overlap_fraction", row["intersection_over_budget"], len(left & right) / row["budget"])
        checks.equal("overlap_identity", _bool(row["identical_menu_set"]), left == right)
    report = {"schema": "rulereveal-independent-mixture-verification/1", "updated_utc": datetime.now(timezone.utc).isoformat(),
        "distance_type": kind, "status": "passed" if not checks.failures else "failed",
        "checks": checks.counts, "total_checks": sum(checks.counts.values()),
        "max_absolute_error": checks.max_absolute_error, "failures": checks.failures,
        "scientific_result_tables_modified": False, "action_realization": "current_default_generated",
        "historical_witness_used": False, "submitted_input_binding": "consult_parent_J0; verification does not certify historical input binding",
        "file_sha256": {name: hashlib.sha256((output / name).read_bytes()).hexdigest() for name in names}}
    (output / "mixture_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    parser.add_argument("--distance-type", choices=("action", "regret"))
    args = parser.parse_args()
    result = verify(args.results_dir, expected_distance_type=args.distance_type)
    print(json.dumps({key: value for key, value in result.items() if key != "file_sha256"}, indent=2), flush=True)
    if result["status"] != "passed":
        raise SystemExit(1)
