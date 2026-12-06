"""J2 sample-separated reanalysis of previously observed deployment templates.

The assignment is saved from template IDs before loading target outcomes. Each
fold selects using one half's reference action distances and predicts using its
reference target means. Calibration also sees that construction half only;
test errors and evaluation diagnostic distances use the other half. This is a
reanalysis of observed data, not fresh untouched deployment validation.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from .input_export import RUN_ID, load_inputs
    from .evaluator import CutoffRule, TargetBank, evaluate_suite
    from .cutoff_audit import select_paper_cutoff
    from .selection import select_suites, stable_seed, suite_diagnostics
    from .run_work_packet import populations, write_csv, paired_differences
except ImportError:
    from input_export import RUN_ID, load_inputs
    from evaluator import CutoffRule, TargetBank, evaluate_suite
    from cutoff_audit import select_paper_cutoff
    from selection import select_suites, stable_seed, suite_diagnostics
    from run_work_packet import populations, write_csv, paired_differences


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
REGIMES = ("matched_deployment", "shifted_deployment")


def make_deployment_folds(metadata_by_domain, *, expected_templates=1000):
    """Pair by recorded base_menu_id, sort once, permute once per domain.

    No regret/action arrays are accepted by this function. Both regimes retain
    exactly the same half assignment for each latent template.
    """
    records = []
    for domain, banks in metadata_by_domain.items():
        indexed = {}
        for regime in REGIMES:
            frame = banks[regime]
            if frame.base_menu_id.eq("").any() or frame.base_menu_id.isna().any() or frame.base_menu_id.duplicated().any():
                raise ValueError(f"{domain}/{regime}: latent template IDs must be nonempty and unique")
            if frame.menu_id.duplicated().any():
                raise ValueError(f"{domain}/{regime}: duplicate deployment menu IDs")
            indexed[regime] = frame.set_index("base_menu_id")
        templates = sorted(indexed[REGIMES[0]].index)
        if set(templates) != set(indexed[REGIMES[1]].index):
            raise ValueError(f"{domain}: matched/shifted latent template sets differ")
        if len(templates) != expected_templates or len(templates) % 2:
            raise ValueError(f"{domain}: expected {expected_templates} even-numbered latent templates; found {len(templates)}")
        seed = stable_seed("J2", domain, "deployment", 0)
        permuted = np.random.default_rng(seed).permutation(templates).tolist()
        half_a = set(permuted[:len(templates) // 2])
        positions = {template: position for position, template in enumerate(permuted)}
        for template in templates:
            records.append({
                "domain": domain, "template_id": template,
                "half": "A" if template in half_a else "B",
                "permutation_position": positions[template], "task_seed": str(seed),
                "matched_menu_id": indexed["matched_deployment"].loc[template, "menu_id"],
                "shifted_menu_id": indexed["shifted_deployment"].loc[template, "menu_id"],
                "evidence_class": "A",
            })
    return pd.DataFrame(records)


def save_folds_before_outcomes(folds, output_dir):
    path = Path(output_dir) / "deployment_folds.csv"
    if path.is_file():
        saved = pd.read_csv(path, dtype=str, keep_default_na=False)
        proposed = folds.astype(str)
        if list(saved.columns) != list(proposed.columns) or saved.to_dict("records") != proposed.to_dict("records"):
            raise ValueError("Existing frozen deployment assignment differs; refusing to replace it")
    else:
        write_csv(folds, path)
    return path


def fold_target_banks(data, regime, folds, fold):
    """Return strictly scoped construction/calibration/test banks and ref actions."""
    if fold not in (1, 2):
        raise ValueError("fold must be 1 or 2")
    construction_half, evaluation_half = ("A", "B") if fold == 1 else ("B", "A")
    menu_field = "matched_menu_id" if regime == "matched_deployment" else "shifted_menu_id"
    domain_folds = folds[folds.domain == data.domain]
    construction_menus = domain_folds.loc[domain_folds.half == construction_half, menu_field].tolist()
    evaluation_menus = domain_folds.loc[domain_folds.half == evaluation_half, menu_field].tolist()
    if set(construction_menus) & set(evaluation_menus):
        raise ValueError("Construction and evaluation deployment menus overlap")
    target = data.targets[regime]
    construction = TargetBank(
        f"{target.bank_id}/half_{construction_half}",
        target.regrets.loc[data.reference_ids + data.calibration_ids, construction_menus].copy(), None,
    )
    calibration = TargetBank(
        f"{target.bank_id}/calibration_half_{construction_half}",
        construction.regrets.loc[data.calibration_ids].copy(), None,
    )
    evaluation = TargetBank(
        f"{target.bank_id}/test_half_{evaluation_half}",
        target.regrets.loc[data.test_ids, evaluation_menus].copy(), None,
    )
    reference_actions = data.reference_deployment_actions[regime]
    return construction, calibration, evaluation, reference_actions.loc[data.reference_ids, construction_menus].copy(), reference_actions.loc[data.reference_ids, evaluation_menus].copy()


def _fold_summary(predictions):
    records = []
    keys = ["domain", "target", "fold", "budget", "method", "readout"]
    for key, cell in predictions.groupby(keys, sort=False):
        common = dict(zip(keys, key))
        for population, group in populations(cell):
            per_agent = group.groupby("agent_id").absolute_error.mean()
            if group.empty:
                continue
            records.append({**common, "population": population, "decision_scope": "unconditional",
                "agent_count": len(per_agent), "observation_count": len(group), "suite_count": group.suite_id.nunique(),
                "mae": float(per_agent.mean()), "median_agent_error": float(per_agent.median()), "evidence_class": "A"})
            for decision in ("accept", "abstain"):
                selected = group[group.decision == decision]
                records.append({**common, "population": population, "decision_scope": decision,
                    "agent_count": selected.agent_id.nunique(), "observation_count": len(selected), "suite_count": group.suite_id.nunique(),
                    "coverage_over_agent_draw_observations": len(selected) / len(group),
                    "mae": float(selected.absolute_error.mean()) if len(selected) else None,
                    "median_agent_error": None,
                    "aggregation": "conditional observed agent-draw errors within fold; never presented as guaranteed risk",
                    "accepted_error_gt_005_count": int((selected.absolute_error > .05).sum()) if decision == "accept" else None,
                    "evidence_class": "A"})
    # First average random draws within each fold and agent, then average the two
    # absolute errors per agent. Predictions are never averaged before scoring.
    identity = ["domain", "target", "budget", "method", "readout", "agent_id", "represented_family"]
    per_fold = predictions.groupby(identity + ["fold"], sort=False).absolute_error.mean().reset_index()
    counts = per_fold.groupby(identity, sort=False).fold.nunique()
    if not counts.eq(2).all():
        raise ValueError("Cannot report fold average before every agent has both folds")
    average = per_fold.groupby(identity, sort=False).absolute_error.mean().reset_index()
    for key, cell in average.groupby(["domain", "target", "budget", "method", "readout"], sort=False):
        common = dict(zip(["domain", "target", "budget", "method", "readout"], key))
        for population, group in populations(cell):
            if group.empty:
                continue
            records.append({**common, "fold": "average_of_absolute_errors", "population": population,
                "decision_scope": "unconditional", "agent_count": len(group),
                "mae": float(group.absolute_error.mean()), "median_agent_error": float(group.absolute_error.median()),
                "aggregation": "average draw errors per fold/agent, then two fold errors per agent, then agents", "evidence_class": "A"})
    return pd.DataFrame(records), average


def run_split(inputs, output_dir, folds, *, progress=print):
    """Run the prespecified B8 grid; assignments must already be written."""
    output = Path(output_dir)
    save_folds_before_outcomes(folds, output)
    all_predictions, calibrations, suites, cutoffs, diagnostics, sampling = [], [], [], [], [], []
    for domain, data in inputs.items():
        for regime in REGIMES:
            bank = data.targets[regime]
            field = "matched_menu_id" if regime == "matched_deployment" else "shifted_menu_id"
            domain_folds = folds[folds.domain == domain]
            a_ids = domain_folds.loc[domain_folds.half == "A", field].tolist()
            b_ids = domain_folds.loc[domain_folds.half == "B", field].tolist()
            a_mean = bank.regrets.loc[data.reference_ids, a_ids].mean(axis=1)
            b_mean = bank.regrets.loc[data.reference_ids, b_ids].mean(axis=1)
            for agent in data.reference_ids:
                sampling.append({"domain": domain, "target": regime, "agent_id": agent,
                    "half_A_target_mean": a_mean[agent], "half_B_target_mean": b_mean[agent],
                    "absolute_target_mean_difference": abs(a_mean[agent] - b_mean[agent]), "evidence_class": "A"})
            for fold in (1, 2):
                progress(f"J2 {domain}/{regime}/fold{fold}: select using construction half only")
                construction, calibration_target, evaluation, construction_actions, evaluation_actions = fold_target_banks(data, regime, folds, fold)
                selections = select_suites(
                    candidate_actions=data.candidate_actions.loc[data.reference_ids],
                    candidate_regrets=data.candidate_regrets.loc[data.reference_ids],
                    deployment_actions=construction_actions,
                    deployment_regrets=construction.regrets.loc[data.reference_ids],
                    priors=data.priors, embeddings=data.candidate_embeddings,
                    budget=8, task="J2", domain=domain, bank="candidate", exact_budget=True,
                )
                for selected in selections:
                    suite = asdict(selected)
                    suite["seed"] = "" if selected.seed is None else str(selected.seed)
                    method, draw, menus = suite["method"], suite["draw"], suite["selected_menu_ids"]
                    suite_id = f"J2_{domain}_{regime}_fold{fold}_B8_{method}_{draw}"
                    common = {"domain": domain, "target": regime, "fold": fold, "budget": 8,
                        "method": method, "draw": draw, "suite_id": suite_id, "evidence_class": "A"}
                    calibration_records = evaluate_suite(
                        library_ids=data.reference_ids, selected_menu_ids=menus,
                        candidate_actions=data.candidate_actions, candidate_regrets=data.candidate_regrets,
                        construction_targets=construction, test_targets=calibration_target,
                        evaluation_ids=data.calibration_ids, cutoff_rule=CutoffRule("calibration_unconditional", 1.0),
                        metadata_by_agent=data.metadata_by_agent,
                    )
                    for key, value in common.items():
                        calibration_records[key] = value
                    calibration_records["absolute_error"] = calibration_records.prediction_error
                    calibrations.append(calibration_records)
                    for readout, records in calibration_records.groupby("readout", sort=False):
                        calibrated = select_paper_cutoff(records.to_dict("records"), maximum_calibration_mae=.05, min_accepted_count=10)
                        cutoffs.append({**common, "readout": readout,
                            **{key: json.dumps(value) if isinstance(value, list) else value for key, value in calibrated.items()}})
                        prediction = evaluate_suite(
                            library_ids=data.reference_ids, selected_menu_ids=menus,
                            candidate_actions=data.candidate_actions, candidate_regrets=data.candidate_regrets,
                            construction_targets=construction, test_targets=evaluation,
                            evaluation_ids=data.test_ids,
                            cutoff_rule=CutoffRule("paper_largest_observed", calibrated["threshold"], "construction_half_calibration_only"),
                            metadata_by_agent=data.metadata_by_agent, readouts=(readout,),
                        )
                        for key, value in common.items():
                            prediction[key] = value
                        prediction["absolute_error"] = prediction.prediction_error
                        all_predictions.append(prediction)
                    suites.append({**common, **{key: json.dumps(value) if isinstance(value, list) else value for key, value in suite.items()}})
                    construction_diagnostic = suite_diagnostics(data.candidate_actions.loc[data.reference_ids], construction_actions, data.priors, menus)
                    evaluation_diagnostic = suite_diagnostics(data.candidate_actions.loc[data.reference_ids], evaluation_actions, data.priors, menus)
                    diagnostics.append({**common,
                        **{f"construction_{key}": value for key, value in construction_diagnostic.items()},
                        **{f"evaluation_{key}": value for key, value in evaluation_diagnostic.items()},
                        "test_behavioral_distance_status": "unavailable_no_heldout_deployment_actions"})
                write_csv(pd.concat(all_predictions, ignore_index=True), output / "split_predictions_long.csv")
                write_csv(pd.concat(calibrations, ignore_index=True), output / "split_calibration_predictions.csv")
                write_csv(pd.DataFrame(suites), output / "split_suites.csv")
                write_csv(pd.DataFrame(cutoffs), output / "split_cutoffs.csv")
                write_csv(pd.DataFrame(diagnostics), output / "split_suite_diagnostics.csv")
    predictions = pd.concat(all_predictions, ignore_index=True)
    summary, averaged = _fold_summary(predictions)
    write_csv(summary, output / "split_evaluation.csv")
    write_csv(averaged, output / "split_agent_average_errors.csv")
    sampling_frame = pd.DataFrame(sampling)
    write_csv(sampling_frame, output / "split_target_sampling_per_reference.csv")
    sampling_summary = sampling_frame.groupby(["domain", "target"]).absolute_target_mean_difference.agg(["count", "mean", "median", "max"]).reset_index()
    write_csv(sampling_summary, output / "split_target_sampling_diagnostic.csv")
    paired_long, paired_summary = paired_differences(predictions)
    paired_long["fold"] = paired_summary["fold"] = "average_of_absolute_errors"
    paired_longs, paired_summaries = [paired_long], [paired_summary]
    for fold in (1, 2):
        long, contrast = paired_differences(predictions[predictions.fold == fold])
        long["fold"], contrast["fold"] = fold, fold
        paired_longs.append(long)
        paired_summaries.append(contrast)
    write_csv(pd.concat(paired_longs, ignore_index=True), output / "split_paired_differences_long.csv")
    write_csv(pd.concat(paired_summaries, ignore_index=True), output / "split_paired_differences.csv")
    status = {"J2": "complete_core_seven_selector_b8_two_fold_reanalysis", "evidence_class": "A",
        "policy": "internal_pending_Park_verification", "suite_count": len(suites), "prediction_rows": len(predictions),
        "fold_assignment_sha256": hashlib.sha256((output / "deployment_folds.csv").read_bytes()).hexdigest(),
        "construction": "reference action pair distances/reference target means/calibration targets from construction half only",
        "evaluation": "test target means/evaluation reference pair distances from opposite half only",
        "averaging": "per-agent absolute errors averaged across two folds before population aggregation",
        "scope": "previously observed deployment template split; not fresh untouched deployment validation",
        "behavioral_distance": "unavailable for heldout agents without deployment actions"}
    (output / "split_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    progress(json.dumps(status))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache" / "export")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    args = parser.parse_args()
    seed = args.source_root / "benchmark_pipeline" / "data" / "generated" / "runs" / RUN_ID
    # Read template IDs first and freeze their assignment before loading any
    # Core regret outcomes. Pairing never relies on row ordering.
    metadata = {domain: {regime: pd.read_csv(seed / regime / domain / "menus.csv", keep_default_na=False)
                         for regime in REGIMES} for domain in ("subset", "scheduling")}
    folds = make_deployment_folds(metadata)
    save_folds_before_outcomes(folds, args.output_dir)
    inputs = load_inputs(args.source_root, args.cache_dir, progress=lambda line: print(line, flush=True))
    run_split(inputs, args.output_dir, folds, progress=lambda line: print(line, flush=True))


if __name__ == "__main__":
    main()
