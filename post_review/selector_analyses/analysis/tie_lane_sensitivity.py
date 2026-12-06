"""J0/J1 tie-realization sensitivity for the scheduling cross-selector grid.

Two lanes over identical regrets, IDs, priors and seeds:

- ``native_x86``: the unmodified local Core. On x86 this float-argmax
  realization equals the preserved historical witness at all 90,313 exact-tie
  cells and reproduces the paper's three tie-sensitive ratios bit-exactly.
- ``macos_package_default_forensic``: the same Core with the 26 reference-agent
  scheduling cells replaced by the co-optimal actions recovered in
  ``core_tie_diagnosis.json`` (they reproduce the archive's expected tie
  checksum). These are legitimate alternative tie resolutions, not a regenerated
  macOS build; held-out agents' cells are unchanged.

Regret targets are tie-invariant, so only selection and signatures can move.
Nothing in the production store is modified. Output is internal class A.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from evaluator import CutoffRule, evaluate_suite  # noqa: E402
from input_export import load_inputs  # noqa: E402
from run_work_packet import summarize, write_csv  # noqa: E402
from selection import select_suites, suite_diagnostics  # noqa: E402

DIAGNOSIS = ROOT / "results" / "j0" / "core_tie_diagnosis.json"


def overlay(data, cells):
    candidate = data.candidate_actions.copy()
    deployment = {bank: frame.copy() for bank, frame in data.reference_deployment_actions.items()}
    for cell in cells:
        frame = candidate if cell["bank"] == "candidate" else deployment[cell["bank"]]
        current = frame.at[cell["agent_id"], cell["menu_id"]]
        if current != cell["local_native_action"]:
            raise ValueError(f"local action differs from diagnosis record at {cell}")
        frame.at[cell["agent_id"], cell["menu_id"]] = cell["expected_package_default_action_forensic"]
    return candidate, deployment


def run_lane(lane, data, candidate_actions, deployment_actions, budgets):
    predictions, suites = [], []
    for budget in budgets:
        for target_name, target in data.targets.items():
            print(f"{lane} scheduling/{target_name}/B{budget}", flush=True)
            references = candidate_actions.loc[data.reference_ids]
            selections = select_suites(candidate_actions=references,
                candidate_regrets=data.candidate_regrets.loc[data.reference_ids],
                deployment_actions=deployment_actions[target_name].loc[data.reference_ids],
                deployment_regrets=target.regrets.loc[data.reference_ids], priors=data.priors,
                embeddings=data.candidate_embeddings, budget=budget, task="J1", domain="scheduling",
                bank="candidate", exact_budget=True)
            for selected in selections:
                common = {"lane": lane, "domain": "scheduling", "target": target_name, "budget": budget,
                          "method": selected.method, "draw": selected.draw,
                          "suite_id": f"{lane}_{target_name}_B{budget}_{selected.method}_{selected.draw}"}
                result = evaluate_suite(library_ids=data.reference_ids, selected_menu_ids=selected.selected_menu_ids,
                    candidate_actions=candidate_actions, candidate_regrets=data.candidate_regrets,
                    construction_targets=target, test_targets=target, evaluation_ids=data.test_ids,
                    cutoff_rule=CutoffRule("unconditional", 1.0), metadata_by_agent=data.metadata_by_agent)
                for key, value in common.items():
                    result[key] = value
                result["absolute_error"] = result.prediction_error
                predictions.append(result)
                if selected.method != "random":
                    suites.append({**common, "selected_menu_ids": json.dumps(selected.selected_menu_ids),
                        "padding_count": selected.padding_count,
                        **suite_diagnostics(references, deployment_actions[target_name].loc[data.reference_ids],
                                            data.priors, selected.selected_menu_ids)})
    return pd.concat(predictions, ignore_index=True), pd.DataFrame(suites)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--budgets", default="8")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027" / "tie_lane_sensitivity")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    budgets = [int(value) for value in args.budgets.split(",")]
    data = load_inputs(SOURCE, ROOT / "cache" / "export", progress=lambda message: print(message, flush=True))["scheduling"]
    cells = json.loads(DIAGNOSIS.read_text(encoding="utf-8"))["forensic_expected_package_default_actions"]
    if len(cells) != 26:
        raise ValueError("expected the 26 documented tie cells")
    lanes = {"native_x86": (data.candidate_actions, data.reference_deployment_actions),
             "macos_package_default_forensic": overlay(data, cells)}
    predictions, suites, summaries = [], [], []
    for lane, (candidate, deployment) in lanes.items():
        lane_predictions, lane_suites = run_lane(lane, data, candidate, deployment, budgets)
        summary = summarize(lane_predictions)
        summary.insert(0, "lane", lane)
        predictions.append(lane_predictions)
        suites.append(lane_suites)
        summaries.append(summary)
    summary = pd.concat(summaries, ignore_index=True)
    keys = ["domain", "target", "budget", "method", "readout", "population"]
    wide = summary.pivot_table(index=keys, columns="lane", values="mae").reset_index()
    wide["absolute_mae_change"] = (wide.macos_package_default_forensic - wide.native_x86).abs()
    suite_frame = pd.concat(suites, ignore_index=True)
    same = (suite_frame.pivot_table(index=["target", "budget", "method"], columns="lane",
                                    values="selected_menu_ids", aggfunc="first").reset_index())
    same["identical_suite"] = same.native_x86 == same.macos_package_default_forensic
    write_csv(pd.concat(predictions, ignore_index=True), output / "tie_lane_predictions_long.csv")
    write_csv(suite_frame, output / "tie_lane_suites.csv")
    write_csv(wide, output / "tie_lane_summary.csv")
    write_csv(same, output / "tie_lane_suite_identity.csv")
    status = {"schema": "rulereveal-tie-lane-sensitivity/1", "domain": "scheduling", "budgets": budgets,
              "overlay_cells": len(cells), "evidence_class": "A_internal_pending_policy",
              "max_absolute_mae_change": float(wide.absolute_mae_change.max()),
              "identical_deterministic_suites": int(same.identical_suite.sum()),
              "deterministic_suites": int(len(same))}
    (output / "tie_lane_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
