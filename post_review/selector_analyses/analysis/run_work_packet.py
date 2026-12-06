"""Observation-level J0/J1/J4 analysis; no uploads or API collection.

Numerical output is internal class A unless an unchanged submitted claim is
individually reproduced and its provenance checks pass.
"""
from __future__ import annotations
import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from evaluator import CutoffRule, evaluate_suite, evaluator_contract
from input_export import load_inputs
from cutoff_audit import audit_predictions


def write_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temporary, index=False, float_format="%.17g", lineterminator="\n")
    temporary.replace(path)


def populations(frame):
    yield "all_original_test", frame
    represented = frame.represented_family.map(lambda v: str(v).lower() in ("true", "1"))
    yield "represented_family_test", frame[represented]
    yield "original_outside_family_test", frame[~represented]


def summarize(predictions):
    records = []
    keys = ["domain", "target", "budget", "method", "readout"]
    for key, cell in predictions.groupby(keys, sort=False, dropna=False):
        for population, group in populations(cell):
            if group.empty:
                continue
            # A random method's primary MAE averages each agent over draws.
            per_agent = group.groupby("agent_id").absolute_error.mean()
            records.append({**dict(zip(keys, key)), "population": population,
                "evidence_class": "A", "agent_count": len(per_agent),
                "suite_count": group.suite_id.nunique(), "mae": float(per_agent.mean()),
                "median_agent_error": float(per_agent.median()),
                "mean_deployment_behavioral_distance": pd.to_numeric(group.get("mean_deployment_behavioral_distance"), errors="coerce").mean() if "mean_deployment_behavioral_distance" in group else None})
    return pd.DataFrame(records)


def paired_differences(predictions):
    keys = ["domain", "target", "budget", "readout", "agent_id", "represented_family"]
    averaged = predictions.groupby(keys + ["method"], sort=False, dropna=False).absolute_error.mean().reset_index()
    records = []
    for competitor in ("unweighted_disagreement", "score_profile_coreset"):
        baseline = averaged[averaged.method == competitor].drop(columns="method").rename(columns={"absolute_error": "competitor_absolute_error"})
        merged = averaged.merge(baseline, on=keys, how="inner", validate="many_to_one")
        merged["paired_error_difference"] = merged.absolute_error - merged.competitor_absolute_error
        # Negative difference favors the named method. Preserve per-agent rows.
        merged["competitor"] = competitor
        records.append(merged)
    long = pd.concat(records, ignore_index=True)
    summary = []
    group_keys = ["domain", "target", "budget", "readout", "method", "competitor"]
    for key, cell in long.groupby(group_keys, sort=False):
        for population, group in populations(cell):
            summary.append({**dict(zip(group_keys, key)), "population": population,
                "evidence_class": "A", "agent_count": len(group),
                "mean_paired_error_difference": group.paired_error_difference.mean(),
                "median_paired_error_difference": group.paired_error_difference.median(),
                "difference_sign": "method_minus_competitor;negative_favors_method"})
    return long, pd.DataFrame(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", default="8,4,16")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    (ROOT / "evaluator_contract.json").write_text(json.dumps(evaluator_contract(), indent=2), encoding="utf-8")
    inputs = load_inputs(SOURCE, ROOT / "cache" / "export", progress=lambda message: print(message, flush=True))
    (output / "input_export_manifest.json").write_text(json.dumps({domain: data.export_manifest for domain, data in inputs.items()}, indent=2), encoding="utf-8")
    from selection import select_suites, suite_diagnostics
    predictions, suites, diagnostic_rows, original = [], [], [], []
    budgets = [int(value) for value in args.budgets.split(",")]
    for budget in budgets:
        for domain, data in inputs.items():
            for target_name, target in data.targets.items():
                print(f"J1 {domain}/{target_name}/B{budget}: select and evaluate", flush=True)
                candidates = data.candidate_actions.loc[data.reference_ids]
                selections = select_suites(
                    candidate_actions=candidates,
                    candidate_regrets=data.candidate_regrets.loc[data.reference_ids],
                    deployment_actions=data.reference_deployment_actions[target_name].loc[data.reference_ids],
                    deployment_regrets=target.regrets.loc[data.reference_ids],
                    priors=data.priors, embeddings=data.candidate_embeddings,
                    budget=budget, task="J1", domain=domain, bank="candidate", exact_budget=True)
                for selected in selections:
                    suite = asdict(selected)
                    # Mixed None/uint64 values otherwise coerce to float64 in
                    # pandas and lose seed bits before CSV serialization.
                    suite["seed"] = "" if selected.seed is None else str(selected.seed)
                    method, draw = suite["method"], suite["draw"]
                    suite_id = f"J1_{domain}_{target_name}_B{budget}_{method}_{draw}"
                    menus = suite["selected_menu_ids"]
                    common = {"domain": domain, "target": target_name, "budget": budget, "method": method, "draw": draw, "suite_id": suite_id}
                    result = evaluate_suite(library_ids=data.reference_ids, selected_menu_ids=menus,
                        candidate_actions=data.candidate_actions, candidate_regrets=data.candidate_regrets,
                        construction_targets=target, test_targets=target, evaluation_ids=data.test_ids,
                        cutoff_rule=CutoffRule("unconditional", 1.0), metadata_by_agent=data.metadata_by_agent)
                    for key, value in common.items():
                        result[key] = value
                    result["absolute_error"] = result.prediction_error
                    predictions.append(result)
                    suites.append({**common, **{key: json.dumps(value) if isinstance(value, list) else value for key, value in suite.items()}, "evidence_class": "A"})
                    diagnostic_rows.append({**common, **suite_diagnostics(candidates, data.reference_deployment_actions[target_name].loc[data.reference_ids], data.priors, menus), "evidence_class": "A"})
                    if budget == 8 and target_name == "matched_deployment" and method == "rulereveal":
                        count = len(menus) - suite["padding_count"]
                        old_menus = menus[:count]
                        old = evaluate_suite(library_ids=data.reference_ids, selected_menu_ids=old_menus,
                            candidate_actions=data.candidate_actions, candidate_regrets=data.candidate_regrets,
                            construction_targets=target, test_targets=target,
                            evaluation_ids=data.calibration_ids + data.test_ids,
                            cutoff_rule=CutoffRule("unconditional_original_recipe", 1.0),
                            metadata_by_agent=data.metadata_by_agent,
                            readouts=("action_signature", "score_nn_l1", "library_mean"))
                        old["domain"], old["target"], old["budget"] = domain, target_name, len(old_menus)
                        old["absolute_error"] = old.prediction_error
                        old["evidence_class"] = "R_candidate_pending_input_binding"
                        original.append(old)
                # Null is evaluated once per library/target, at the primary budget.
                if budget == 8:
                    null = evaluate_suite(library_ids=data.reference_ids,
                        selected_menu_ids=list(candidates.columns[:1]), candidate_actions=data.candidate_actions,
                        candidate_regrets=data.candidate_regrets, construction_targets=target, test_targets=target,
                        evaluation_ids=data.test_ids, cutoff_rule=CutoffRule("unconditional", 1.0),
                        metadata_by_agent=data.metadata_by_agent, readouts=("library_mean",))
                    null["domain"], null["target"], null["budget"], null["method"] = domain, target_name, 0, "library_mean"
                    null["absolute_error"] = null.prediction_error
                    null["draw"], null["suite_id"] = 0, f"null_{domain}_{target_name}"
                    predictions.append(null)
                # Checkpoint completed cells; never label a partially run grid complete.
                write_csv(pd.concat(predictions, ignore_index=True), output / "predictions_long.csv")
                write_csv(pd.DataFrame(suites), output / "suites.csv")
                write_csv(pd.DataFrame(diagnostic_rows), output / "suite_diagnostics.csv")
                write_csv(summarize(pd.concat(predictions, ignore_index=True)), output / "cross_selector_summary.csv")
    full = pd.concat(predictions, ignore_index=True)
    paired_long, paired_summary = paired_differences(full[full.method != "library_mean"])
    write_csv(paired_long, output / "paired_differences_long.csv")
    write_csv(paired_summary, output / "paired_differences.csv")
    random = full[full.method == "random"]
    random_summaries = []
    for key, cell in random.groupby(["domain", "target", "budget", "draw", "readout"]):
        for population, group in populations(cell):
            random_summaries.append({**dict(zip(["domain", "target", "budget", "draw", "readout"], key)), "population": population, "agent_count": len(group), "mae": group.absolute_error.mean()})
    write_csv(pd.DataFrame(random_summaries), output / "random_draw_distribution.csv")
    old = pd.concat(original, ignore_index=True)
    write_csv(old, output / "original_predictions.csv")
    audit_predictions(old[old.readout == "action_signature"].to_dict("records"), output, source_root=SOURCE)
    measurements = []
    for domain in inputs:
        sub = old[(old.domain == domain) & (old.split == "test") & old.represented_family.map(lambda x: str(x).lower() in ("true", "1"))]
        for readout, suffix in (("action_signature", "action_mae"), ("score_nn_l1", "score_mae")):
            measurements.append({"check_id": f"original.{domain}.matched.b8.{suffix}", "actual": float(sub[sub.readout == readout].absolute_error.mean()), "evidence_path": (output / "original_predictions.csv").resolve().relative_to(ROOT).as_posix(), "row_key": f"domain={domain},split=test,represented_family=True,readout={readout}"})
    cutoff_table = pd.read_csv(output / "cutoff_rule_audit.csv", float_precision="round_trip")
    for domain in inputs:
        row = cutoff_table[(cutoff_table.domain == domain) & (cutoff_table.tolerance == .05) & (cutoff_table.minimum_accepted_count == 10)].iloc[0]
        measurements.append({"check_id": f"original.{domain}.matched.b8.cutoff", "actual": None if pd.isna(row.default_threshold) else float(row.default_threshold), "evidence_path": (output / "cutoff_rule_audit.csv").resolve().relative_to(ROOT).as_posix(), "row_key": f"domain={domain},tolerance=0.05,minimum_accepted_count=10"})
    (output / "measured_checks.json").write_text(json.dumps({"checks": measurements}, indent=2), encoding="utf-8")
    status = {"schema": "rulereveal-work-status/1", "updated_utc": datetime.now(timezone.utc).isoformat(), "J1": "core_grid_complete", "J4": "core_cutoff_audit_complete", "budgets": budgets, "scope": "this step only; J2-J5 write their own *_status.json", "new_results": "A_internal_pending_policy", "test_prediction_rows": len(full), "selected_suites": len(suites), "source_plan_sha256": hashlib.sha256((ROOT / "analysis_plan.json").read_bytes()).hexdigest()}
    (output / "status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2), flush=True)


if __name__ == "__main__":
    main()
