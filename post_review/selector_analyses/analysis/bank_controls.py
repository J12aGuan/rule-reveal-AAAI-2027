"""J3 candidate-bank restriction only; mixture/attribute sweeps remain pending.

All new outputs are internal A evidence. Candidate origins come from the
frozen candidate_condition metadata; training overlap is separately recorded.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from input_export import load_inputs
from evaluator import evaluate_suite, CutoffRule
from selection import select_suites, suite_diagnostics


def candidate_restrictions(metadata, candidate_ids):
    """Identify origins from metadata and fail on an unexpected submitted bank."""
    required = {"menu_id", "candidate_condition"}
    if not required <= set(metadata.columns) or metadata.menu_id.duplicated().any():
        raise ValueError("Candidate metadata must uniquely identify menu_id and candidate_condition")
    metadata = metadata.set_index("menu_id").loc[list(candidate_ids)]
    conditions = metadata.candidate_condition.to_dict()
    if set(conditions.values()) != {"standard", "stress"}:
        raise ValueError("Expected explicit standard/stress candidate-origin metadata")
    matched = [menu for menu in candidate_ids if conditions[menu] == "standard"]
    shifted = [menu for menu in candidate_ids if conditions[menu] == "stress"]
    if len(candidate_ids) != 500 or len(matched) != 250 or len(shifted) != 250:
        raise ValueError("Submitted candidate bank must have 500=250+250 menus")
    return {"full": list(candidate_ids), "matched_origin": matched, "shifted_origin": shifted}, conditions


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


def run(output_dir, *, source_root=SOURCE):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(source_root, ROOT / "cache" / "export", progress=lambda message: print(message, flush=True))
    summaries, predictions, suites = [], [], []
    for domain, data in inputs.items():
        candidate_ids = list(data.candidate_actions.columns)
        restrictions, conditions = candidate_restrictions(data.menu_metadata["candidate"], candidate_ids)
        # core_export.py trains on cand[:n_menus//2]. Verify this independently
        # against metadata instead of using position to classify menu origin.
        train_ids = set(candidate_ids[:len(candidate_ids) // 2])
        if any(conditions[menu] != "standard" for menu in train_ids):
            raise ValueError("Learned-policy training recipe/order no longer matches frozen metadata")
        for target_name, target in data.targets.items():
            reference_deployment = data.reference_deployment_actions[target_name].loc[data.reference_ids]
            for restriction, ids in restrictions.items():
                print(f"J3 {domain}/{target_name}/{restriction}/B8", flush=True)
                candidates = data.candidate_actions.loc[data.reference_ids, ids]
                choices = select_suites(candidate_actions=candidates,
                    candidate_regrets=data.candidate_regrets.loc[data.reference_ids, ids],
                    deployment_actions=reference_deployment,
                    deployment_regrets=target.regrets.loc[data.reference_ids],
                    priors=data.priors, embeddings=data.candidate_embeddings, budget=8,
                    task="J3", domain=domain, bank=restriction, exact_budget=True,
                    methods=("rulereveal", "unweighted_disagreement", "random"))
                per_suite, diagnostics = [], []
                for suite in choices:
                    suite_id = f"J3_{domain}_{target_name}_{restriction}_B8_{suite.method}_{suite.draw}"
                    common = {"domain": domain, "target": target_name, "bank_restriction": restriction,
                        "budget": 8, "method": suite.method, "draw": suite.draw,
                        "suite_id": suite_id, "evidence_class": "A"}
                    composition = {"selected_standard_origin_count": sum(conditions[m] == "standard" for m in suite.selected_menu_ids),
                        "selected_stress_origin_count": sum(conditions[m] == "stress" for m in suite.selected_menu_ids),
                        "selected_training_menu_overlap_count": sum(m in train_ids for m in suite.selected_menu_ids),
                        "restriction_training_menu_overlap_count": len(set(ids) & train_ids),
                        "learned_policy_training_overlap_present": bool(set(suite.selected_menu_ids) & train_ids),
                        "training_overlap_resolved_by_restriction": False,
                        "training_overlap_scope": "direct menu overlap only; restricting candidates does not remove learned-policy fitting history",
                        "training_recipe": "agent_runner/scripts/core_export.py:train_learned_agents(cand[:n_menus//2],w_true)"}
                    diagnostic = suite_diagnostics(candidates, reference_deployment, data.priors, suite.selected_menu_ids)
                    # Full-bank A_full is the common comparison normalizer, while
                    # restricted-bank A_full reports the attainable restriction.
                    common_diag = suite_diagnostics(data.candidate_actions.loc[data.reference_ids], reference_deployment, data.priors, suite.selected_menu_ids)
                    diagnostic["restricted_bank_A_full"] = diagnostic["A_full"]
                    diagnostic["common_full_bank_A_full"] = common_diag["A_full"]
                    diagnostic["common_normalized_coverable_residual"] = common_diag["normalized_coverable_residual"]
                    serialized_suite = asdict(suite)
                    serialized_suite["seed"] = "" if suite.seed is None else str(suite.seed)
                    row = {**common, **serialized_suite, **composition, **diagnostic}
                    row["selected_menu_ids"] = json.dumps(row["selected_menu_ids"])
                    suites.append(row)
                    diagnostics.append(row)
                    predicted = evaluate_suite(library_ids=data.reference_ids, selected_menu_ids=suite.selected_menu_ids,
                        candidate_actions=data.candidate_actions, candidate_regrets=data.candidate_regrets,
                        construction_targets=target, test_targets=target, evaluation_ids=data.test_ids,
                        cutoff_rule=CutoffRule("unconditional", 1.), metadata_by_agent=data.metadata_by_agent)
                    for key, value in {**common, **composition}.items():
                        predicted[key] = value
                    predictions.append(predicted)
                    per_suite.append(predicted)
                combined = pd.concat(per_suite, ignore_index=True)
                diagnostic_frame = pd.DataFrame(diagnostics)
                for (method, readout), cell in combined.groupby(["method", "readout"], sort=False):
                    diag = diagnostic_frame[diagnostic_frame.method == method]
                    for population, agents in _populations(cell).items():
                        per_agent = agents.groupby("agent_id").prediction_error.mean()
                        summaries.append({"domain": domain, "target": target_name,
                            "bank_restriction": restriction, "candidate_count": len(ids), "budget": 8,
                            "method": method, "readout": readout, "population": population,
                            "evidence_class": "A", "agent_count": len(per_agent),
                            "random_draw_count": 100 if method == "random" else 0,
                            "suite_count": cell.suite_id.nunique(),
                            "mae": per_agent.mean(), "median_agent_error": per_agent.median(),
                            **{field: diag[field].mean() for field in ("A", "A_empty", "restricted_bank_A_full",
                                "common_full_bank_A_full", "common_normalized_coverable_residual", "diagnostic_radius",
                                "selected_standard_origin_count", "selected_stress_origin_count", "selected_training_menu_overlap_count")},
                            "restriction_training_menu_overlap_count": len(set(ids) & train_ids),
                            "training_overlap_resolved_by_restriction": False})
                _write(pd.DataFrame(summaries), output / "bank_controls.csv")
                _write(pd.concat(predictions, ignore_index=True), output / "bank_predictions_long.csv")
                _write(pd.DataFrame(suites), output / "bank_suites.csv")
    status = {"J3_candidate_restriction": "core_grid_complete", "mixture_grid": "separate step; see mixture_controls_status.json",
        "underlying_attribute_shift_sweep": "not_run: no archived sweep in the source", "evidence_class": "A_internal_pending_policy",
        "learned_training_recipe": "first half of candidate bank, verified standard origin via metadata",
        "source_origin_mapping": "standard=matched_origin;stress=shifted_origin;verified frozen YAML risk/deadline ranges"}
    (output / "bank_controls_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    args = parser.parse_args()
    print(json.dumps(run(args.output_dir), indent=2), flush=True)
