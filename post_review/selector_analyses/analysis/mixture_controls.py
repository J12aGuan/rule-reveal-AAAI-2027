"""J3 action-distance mixture sensitivity on the frozen full candidate bank.

This changes mixture proportions only. It does not vary risk/deadline severity,
claim an archived attribute sweep, or synthesize deployment action responses.
Every numerical output is new internal class A evidence.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from itertools import combinations
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from input_export import load_inputs
from evaluator import TargetBank, CutoffRule, evaluate_suite
from selection import select_suites, suite_diagnostics, _distance
from rulereveal.j2 import compute_regret_distance

LAMBDAS = (0., .25, .5, .75, 1.)
BUDGETS = (4, 8, 16)
REGIMES = ("matched_deployment", "shifted_deployment")
STRATEGIES = ("mixture_weighted", "matched_weighted", "shifted_weighted", "unweighted_disagreement")


def align_paired_targets(data):
    """Align observed per-menu regrets by recorded latent IDs, never position."""
    indexes = {}
    for regime in REGIMES:
        metadata = data.menu_metadata[regime]
        if not {"menu_id", "base_menu_id"} <= set(metadata.columns):
            raise ValueError("Target metadata lacks explicit template identity")
        if metadata.menu_id.duplicated().any() or metadata.base_menu_id.duplicated().any() or metadata.base_menu_id.isna().any() or metadata.base_menu_id.eq("").any():
            raise ValueError("Each deployment template must identify exactly one observed menu")
        indexes[regime] = metadata.set_index("base_menu_id")
    templates = sorted(indexes[REGIMES[0]].index)
    if set(templates) != set(indexes[REGIMES[1]].index):
        raise ValueError("Matched and shifted target template sets differ")
    first = data.targets[REGIMES[0]].regrets
    second = data.targets[REGIMES[1]].regrets
    if set(first.index) != set(second.index):
        raise ValueError("Matched and shifted target agents differ")
    arrays = {}
    paired = []
    for regime in REGIMES:
        menus = indexes[regime].loc[templates, "menu_id"].tolist()
        frame = data.targets[regime].regrets.loc[list(first.index), menus].copy()
        frame.columns = templates
        values = frame.to_numpy(dtype=float)
        if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
            raise ValueError("Mixture inputs require complete normalized observed regrets")
        arrays[regime] = frame
    for template in templates:
        paired.append({"domain": data.domain, "template_id": template,
                       "matched_menu_id": indexes[REGIMES[0]].loc[template, "menu_id"],
                       "shifted_menu_id": indexes[REGIMES[1]].loc[template, "menu_id"],
                       "evidence_class": "A"})
    return arrays, paired


def mixture_target(matched, shifted, mixture_lambda, *, bank_id):
    """Convex combination of paired observed regrets; actions remain absent."""
    if not 0 <= mixture_lambda <= 1 or list(matched.index) != list(shifted.index) or list(matched.columns) != list(shifted.columns):
        raise ValueError("Mixture requires lambda in [0,1] and identical labeled target axes")
    mixed = mixture_lambda * matched + (1 - mixture_lambda) * shifted
    return TargetBank(bank_id, mixed, None)


def safe_ratio(numerator, denominator):
    """Zero denominator is unavailable; keep the actual numerator/denominator."""
    zero = denominator == 0
    return {"value": None if zero else numerator / denominator,
            "numerator": numerator, "denominator": denominator,
            "zero_denominator": zero}


def overlap_record(left, right, *, comparison_type):
    left_ids, right_ids = set(left["selected_menu_ids"]), set(right["selected_menu_ids"])
    intersection = len(left_ids & right_ids)
    union = len(left_ids | right_ids)
    return {"domain": left["domain"], "budget": left["budget"],
        "comparison_type": comparison_type, "left_suite_id": left["suite_id"],
        "right_suite_id": right["suite_id"], "left_strategy": left["strategy"],
        "right_strategy": right["strategy"], "left_lambda": left["mixture_lambda"],
        "right_lambda": right["mixture_lambda"], "intersection_count": intersection,
        "union_count": union, "jaccard": intersection / union if union else None,
        "intersection_over_budget": intersection / left["budget"],
        "identical_menu_set": left_ids == right_ids, "evidence_class": "A"}


def _write(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, float_format="%.17g", lineterminator="\n")
    temporary.replace(path)


def _populations(frame):
    represented = frame.represented_family.map(lambda value: str(value).lower() in {"true", "1"})
    return {"all_original_test": frame, "represented_family_test": frame[represented],
            "original_outside_family_test": frame[~represented]}


def add_ratio_columns(grid):
    """Pair comparator cells with the mixture-weighted suite in the same cell."""
    grid = grid.copy()
    keys = ["domain", "mixture_lambda", "budget", "readout", "population"]
    baseline = grid[grid.strategy == "mixture_weighted"].set_index(keys)
    columns = []
    for record in grid.to_dict("records"):
        own = baseline.loc[tuple(record[key] for key in keys)]
        ratios = {}
        for metric in ("A", "mae"):
            ratio = safe_ratio(float(record[metric]), float(own[metric]))
            ratios.update({f"{metric}_ratio_to_mixture_weighted": ratio["value"],
                f"{metric}_ratio_numerator": ratio["numerator"],
                f"{metric}_ratio_denominator": ratio["denominator"],
                f"{metric}_ratio_zero_denominator": ratio["zero_denominator"]})
        is_wrong_endpoint = (record["mixture_lambda"] == 1 and record["strategy"] == "shifted_weighted") or (record["mixture_lambda"] == 0 and record["strategy"] == "matched_weighted")
        ratios["wrong_regime_endpoint_comparison"] = is_wrong_endpoint
        ratios["wrong_regime_penalty_A"] = ratios["A_ratio_to_mixture_weighted"] if is_wrong_endpoint else None
        ratios["wrong_regime_penalty_mae"] = ratios["mae_ratio_to_mixture_weighted"] if is_wrong_endpoint else None
        columns.append({**record, **ratios})
    return pd.DataFrame(columns)


def run(output_dir, *, source_root=SOURCE, lambdas=LAMBDAS, budgets=BUDGETS,
        distance_type="action"):
    if distance_type not in {"action", "regret"}:
        raise ValueError("distance_type must be action or regret")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(source_root, ROOT / "cache" / "export", progress=lambda message: print(message, flush=True))
    summaries, predictions, suites, overlaps, pair_rows, pairing_rows, target_rows = [], [], [], [], [], [], []
    for domain, data in inputs.items():
        candidates = data.candidate_actions.loc[data.reference_ids]
        if len(candidates.columns) != 500:
            raise ValueError("Mixture grid requires the unchanged full 500-menu bank")
        aligned, pairing = align_paired_targets(data)
        pairing_rows.extend(pairing)
        reference_actions = data.reference_deployment_actions["matched_deployment"].loc[data.reference_ids]
        if distance_type == "action":
            distances = {regime: _distance(data.reference_deployment_actions[regime].loc[data.reference_ids]) for regime in REGIMES}
        else:
            distances = {regime: compute_regret_distance(data.targets[regime].regrets.loc[data.reference_ids].to_numpy(),
                np.full(data.targets[regime].regrets.shape[1], 1 / data.targets[regime].regrets.shape[1])) for regime in REGIMES}
        matched_distance, shifted_distance = (distances[regime] for regime in REGIMES)
        endpoint_choices = {}
        for budget in budgets:
            for regime, distance in (("matched_weighted", matched_distance), ("shifted_weighted", shifted_distance)):
                endpoint_choices[(budget, regime)] = select_suites(
                    candidate_actions=candidates, candidate_regrets=data.candidate_regrets.loc[data.reference_ids],
                    deployment_actions=reference_actions, deployment_regrets=None, priors=data.priors,
                    embeddings=data.candidate_embeddings, budget=budget, task="J3", domain=domain,
                    bank="full", exact_budget=True, methods=("rulereveal",), distance_matrix=distance)[0]
            endpoint_choices[(budget, "unweighted_disagreement")] = select_suites(
                candidate_actions=candidates, candidate_regrets=data.candidate_regrets.loc[data.reference_ids],
                deployment_actions=reference_actions, deployment_regrets=None, priors=data.priors,
                embeddings=data.candidate_embeddings, budget=budget, task="J3", domain=domain,
                bank="full", exact_budget=True, methods=("unweighted_disagreement",))[0]
        for mixture_lambda in lambdas:
            if mixture_lambda not in LAMBDAS:
                raise ValueError("Lambda is outside the prespecified J3 mixture grid")
            token = str(mixture_lambda).replace(".", "p")
            distance = mixture_lambda * matched_distance + (1 - mixture_lambda) * shifted_distance
            target = mixture_target(aligned["matched_deployment"], aligned["shifted_deployment"], mixture_lambda,
                                    bank_id=f"{domain}/mixture_lambda_{token}")
            construction_target = TargetBank(target.bank_id + "/reference", target.regrets.loc[data.reference_ids].copy(), None)
            evaluation_target = TargetBank(target.bank_id + "/test", target.regrets.loc[data.test_ids].copy(), None)
            for agent_id in data.reference_ids + data.test_ids:
                target_rows.append({"domain": domain, "mixture_lambda": mixture_lambda,
                    "agent_id": agent_id, "split": "reference" if agent_id in data.reference_ids else "test",
                    "matched_target_mean": float(aligned["matched_deployment"].loc[agent_id].mean()),
                    "shifted_target_mean": float(aligned["shifted_deployment"].loc[agent_id].mean()),
                    "mixture_target_mean": float(target.regrets.loc[agent_id].mean()), "evidence_class": "A"})
            for i, agent_i in enumerate(data.reference_ids):
                for j in range(i + 1, len(data.reference_ids)):
                    pair_rows.append({"domain": domain, "mixture_lambda": mixture_lambda, "distance_type": distance_type,
                        "agent_i": agent_i, "agent_j": data.reference_ids[j],
                        "matched_distance": matched_distance[i, j], "shifted_distance": shifted_distance[i, j],
                        "mixture_distance": distance[i, j],
                        f"matched_{distance_type}_distance": matched_distance[i, j], f"shifted_{distance_type}_distance": shifted_distance[i, j],
                        f"mixture_{distance_type}_distance": distance[i, j],
                        "mixture_pair_weight": data.priors[i] * data.priors[j] * distance[i, j], "evidence_class": "A"})
            for budget in budgets:
                print(f"J3 mixture {distance_type}/{domain}/lambda={mixture_lambda}/B{budget}", flush=True)
                chosen_mixture = select_suites(candidate_actions=candidates,
                    candidate_regrets=data.candidate_regrets.loc[data.reference_ids], deployment_actions=reference_actions,
                    deployment_regrets=None, priors=data.priors, embeddings=data.candidate_embeddings,
                    budget=budget, task="J3", domain=domain, bank="full", exact_budget=True,
                    methods=("rulereveal",), distance_matrix=distance)[0]
                choices = {"mixture_weighted": chosen_mixture,
                    **{strategy: endpoint_choices[(budget, strategy)] for strategy in STRATEGIES[1:]}}
                local_suites = []
                for strategy, suite in choices.items():
                    common = {"domain": domain, "mixture_lambda": mixture_lambda, "budget": budget, "distance_type": distance_type,
                        "strategy": strategy, "suite_id": f"J3mix_{domain}_L{token}_B{budget}_{strategy}",
                        "evidence_class": "A"}
                    diagnostic = suite_diagnostics(candidates, reference_actions, data.priors,
                        suite.selected_menu_ids, distance_matrix=distance)
                    suite_record = {**common, **asdict(suite), **diagnostic,
                        "construction_distance": f"mixture_{distance_type}" if strategy == "mixture_weighted" else strategy,
                        "evaluation_distance": f"mixture_{distance_type}", "candidate_bank": "full"}
                    suites.append(suite_record)
                    local_suites.append(suite_record)
                    predicted = evaluate_suite(library_ids=data.reference_ids, selected_menu_ids=suite.selected_menu_ids,
                        candidate_actions=data.candidate_actions, candidate_regrets=data.candidate_regrets,
                        construction_targets=construction_target, test_targets=evaluation_target,
                        evaluation_ids=data.test_ids, cutoff_rule=CutoffRule("unconditional", 1.),
                        metadata_by_agent=data.metadata_by_agent)
                    for key, value in common.items():
                        predicted[key] = value
                    predictions.append(predicted)
                    for readout, cell in predicted.groupby("readout", sort=False):
                        for population, group in _populations(cell).items():
                            summaries.append({**common, **diagnostic, "readout": readout,
                                "population": population, "agent_count": len(group),
                                "mae": float(group.prediction_error.mean()) if len(group) else None,
                                "median_agent_error": float(group.prediction_error.median()) if len(group) else None,
                                "padding_count": suite.padding_count,
                                "deployment_behavioral_distance_status": "unavailable_no_test_deployment_actions"})
                for left, right in combinations(local_suites, 2):
                    overlaps.append(overlap_record(left, right, comparison_type="strategies_same_mixture"))
                _write(add_ratio_columns(pd.DataFrame(summaries)), output / "mixture_grid.csv")
                _write(pd.concat(predictions, ignore_index=True), output / "mixture_predictions_long.csv")
                serialized = [{**row, "selected_menu_ids": json.dumps(row["selected_menu_ids"])} for row in suites]
                _write(pd.DataFrame(serialized), output / "mixture_suites.csv")
        for budget in budgets:
            mixture_suites = [suite for suite in suites if suite["domain"] == domain and suite["budget"] == budget and suite["strategy"] == "mixture_weighted"]
            for left, right in combinations(mixture_suites, 2):
                overlaps.append(overlap_record(left, right, comparison_type="mixture_suites_across_lambda"))
        _write(pd.DataFrame(overlaps), output / "suite_overlap.csv")
        _write(pd.DataFrame(pairing_rows), output / "mixture_template_pairing.csv")
        _write(pd.DataFrame(pair_rows), output / "mixture_reference_distances.csv")
        _write(pd.DataFrame(target_rows), output / "mixture_target_means.csv")
    status = {f"J3_{distance_type}_mixture_grid": "complete", "distance_type": distance_type,
        "lambdas": list(lambdas), "budgets": list(budgets),
        "evidence_class": "A_internal_pending_policy", "candidate_bank": "unchanged_full_500",
        "distance_formula": f"lambda*D_matched_{distance_type}+(1-lambda)*D_shifted_{distance_type}",
        "target_formula": "mean(lambda*paired_matched_regret+(1-lambda)*paired_shifted_regret)",
        "strategies": list(STRATEGIES), "new_action_responses_created": False,
        "attribute_shift_severity_sweep": "not_performed", "regret_distance_repeat": "complete" if distance_type == "regret" else "separate_optional_run",
        "action_realization": "current_default_generated", "historical_witness_used": False,
        "submitted_input_binding": "consult_parent_J0_input_manifest_and_reproduction_check; this repeat does not certify historical binding",
        "source_plan_sha256": hashlib.sha256((ROOT / "analysis_plan.json").read_bytes()).hexdigest()}
    (output / "mixture_controls_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--distance-type", choices=("action", "regret"), default="action")
    args = parser.parse_args()
    default_output = ROOT / "results" / "rebuttal_20261027"
    if args.distance_type == "regret":
        default_output = default_output / "mixture_regret"
    print(json.dumps(run(args.output_dir or default_output, distance_type=args.distance_type), indent=2), flush=True)
