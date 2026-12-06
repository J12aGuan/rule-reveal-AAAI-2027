"""Independent re-implementation of Nicholas's N1 and N2 on the common evaluator.

Uses Nicholas's frozen masks (N1 library_masks.csv, N2 library_size_masks.csv)
but none of his code: suites come from ``selection.select_suites`` (production
j3.rulereveal_greedy / j5.unweighted_disagreement, exact-budget padding),
predictions from ``evaluator.evaluate_suite`` (canonical-scorer candidate
regrets), diagnostics from ``selection.suite_diagnostics``. Priors are the
submitted priors restricted to the retained library and renormalized. The
cutoff is the paper rule on action novelty: the largest observed calibration
novelty with >= 10 accepted and accepted MAE <= .05; none means abstain-all;
fewer than 10 calibration agents means insufficient calibration roster.

Also recomputes the N2 proximity table and the Proposition 6 check
(error <= regret-distance radius of the official B8 suite + kappa, kappa =
per-menu regret distance to the signature-nearest reference, min over ties).
All outputs are internal class A.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from evaluator import CutoffRule, evaluate_suite  # noqa: E402
from input_export import load_inputs  # noqa: E402
from run_work_packet import write_csv  # noqa: E402
from selection import select_suites, suite_diagnostics  # noqa: E402
from rulereveal.j2 import compute_regret_distance  # noqa: E402

REGIMES = {"matched": "matched_deployment", "shifted": "shifted_deployment"}
SELECTORS = {"rulereveal": "rulereveal_direct", "unweighted_disagreement": "unweighted_disagreement"}
READOUTS = {"action_signature": "action", "score_nn_l1": "score"}


def paper_cutoff(calibration):
    if len(calibration) < 10:
        return None, "insufficient_calibration_roster"
    feasible = [q for q in sorted(calibration.novelty_score.unique())
                if (calibration.novelty_score <= q).sum() >= 10
                and calibration[calibration.novelty_score <= q].prediction_error.mean() <= .05]
    return (max(feasible), "ok") if feasible else (None, "abstain_all_no_feasible_cutoff")


def selective(frame, tau):
    accepted = frame.iloc[0:0] if tau is None else frame[frame.novelty_score <= tau]
    return len(accepted), (float(accepted.prediction_error.mean()) if len(accepted) else np.nan)


def condition(data, regime, library, calibration, test_focus, budget=8):
    target = data.targets[REGIMES[regime]]
    priors = pd.Series(data.priors, index=data.reference_ids).loc[library]
    priors = (priors / priors.sum()).to_numpy()
    candidates = data.candidate_actions.loc[library]
    deployment = data.reference_deployment_actions[REGIMES[regime]].loc[library]
    suites = select_suites(candidate_actions=candidates, candidate_regrets=data.candidate_regrets.loc[library],
        deployment_actions=deployment, deployment_regrets=target.regrets.loc[library], priors=priors,
        embeddings=data.candidate_embeddings, budget=budget, task="NV", domain=data.domain, bank="candidate",
        exact_budget=True, methods=tuple(SELECTORS))
    full = data.reference_ids
    out = []
    for suite in suites:
        within = suite_diagnostics(candidates, deployment, priors, suite.selected_menu_ids)
        audit = suite_diagnostics(data.candidate_actions.loc[full], data.reference_deployment_actions[REGIMES[regime]].loc[full],
                                  data.priors, suite.selected_menu_ids)
        evaluated = evaluate_suite(library_ids=library, selected_menu_ids=suite.selected_menu_ids,
            candidate_actions=data.candidate_actions, candidate_regrets=data.candidate_regrets,
            construction_targets=target, test_targets=target, evaluation_ids=list(calibration) + data.test_ids,
            cutoff_rule=CutoffRule("unconditional", 1.0), metadata_by_agent=data.metadata_by_agent,
            readouts=tuple(READOUTS))
        for readout, rows in evaluated.groupby("readout"):
            cal = rows[rows.agent_id.isin(calibration)]
            test = rows[rows.agent_id.isin(data.test_ids)]
            tau, status = paper_cutoff(cal)
            out.append({"selector": SELECTORS[suite.method], "readout": READOUTS[readout], "suite": "|".join(suite.selected_menu_ids),
                        "selected_count": len(suite.selected_menu_ids) - suite.padding_count, "padding_count": suite.padding_count,
                        "tau": tau, "calibration_status": status, "test": test,
                        "A_S_within": within["A"], "radius_within": within["diagnostic_radius"],
                        "A_S_audit122": audit["A"], "radius_audit122": audit["diagnostic_radius"]})
    return out


def run_n1(inputs, masks_path, output):
    masks = pd.read_csv(masks_path)
    registry = pd.read_csv(Path(masks_path).parents[1] / "N0" / "family_registry.csv")
    rows = []
    for mask in masks.itertuples():
        data = inputs[mask.domain]
        library = mask.library.split("|")
        calibration = [] if pd.isna(mask.calibration) else mask.calibration.split("|")
        family_type, family = mask.fold.split(":", 1)
        column = "broad_family" if family_type == "broad" else "original_family"
        members = set(registry[(registry.domain == mask.domain) & (registry[column] == family) & (registry.split == "test")].agent_id)
        for result in condition(data, mask.regime, library, calibration, members):
            test = result.pop("test")
            focus = test[test.agent_id.isin(members)]
            accepted, accepted_mae = selective(focus, result["tau"])
            pool_accepted, pool_mae = selective(test, result["tau"])
            rows.append({"domain": mask.domain, "regime": mask.regime, "fold_type": mask.fold_type, "fold": mask.fold,
                         "condition": mask.condition, **result, "library_size": len(library), "calibration_n": len(calibration),
                         "n_test_family": len(focus), "mae_family": focus.prediction_error.mean(),
                         "median_novelty_family": float((focus.novelty_score * 8).median()),
                         "mae_full_test_pool": test.prediction_error.mean(),
                         "accepted_family": accepted, "accepted_mae_family": accepted_mae,
                         "accepted_pool": pool_accepted, "accepted_mae_pool": pool_mae})
        print(f"N1 {mask.domain} {mask.regime} {mask.fold} {mask.condition}", flush=True)
    frame = pd.DataFrame(rows)
    write_csv(frame, output / "n1_independent.csv")
    return frame


def run_n2(inputs, masks_path, output):
    masks = pd.read_csv(masks_path)
    rows = []
    for mask in masks.itertuples():
        data = inputs[mask.domain]
        library = mask.library.split("|")
        represented = {a for a, m in data.metadata_by_agent.items() if str(m["represented_family"]).lower() == "true"}
        for regime in REGIMES:
            for result in condition(data, regime, library, data.calibration_ids, set()):
                test = result.pop("test")
                rep = test[test.agent_id.isin(represented)]
                accepted, accepted_mae = selective(test, result["tau"])
                rows.append({"domain": mask.domain, "regime": regime, "L": mask.L, "replicate": mask.replicate, **result,
                             "mae_rep": rep.prediction_error.mean(), "mae_all": test.prediction_error.mean(),
                             "mae_out": test[~test.agent_id.isin(represented)].prediction_error.mean(),
                             "accepted": accepted, "accepted_mae": accepted_mae})
        print(f"N2 {mask.domain} L={mask.L} r={mask.replicate}", flush=True)
    frame = pd.DataFrame(rows)
    write_csv(frame, output / "n2_independent.csv")
    return frame


def run_proximity(inputs, output):
    suites = pd.read_csv(ROOT / "results" / "rebuttal_20261027" / "suites.csv")
    rows = []
    for domain, data in inputs.items():
        represented = [a for a in data.test_ids if str(data.metadata_by_agent[a]["represented_family"]).lower() == "true"]
        for regime, target_name in REGIMES.items():
            target = data.targets[target_name]
            suite = json.loads(suites[(suites.domain == domain) & (suites.target == target_name) & (suites.budget == 8)
                                      & (suites.method == "rulereveal")].iloc[0].selected_menu_ids)
            reference_regrets = target.regrets.loc[data.reference_ids].to_numpy(float)
            distance = compute_regret_distance(reference_regrets, np.full(reference_regrets.shape[1], 1 / reference_regrets.shape[1]))
            eps_regret = suite_diagnostics(data.candidate_actions.loc[data.reference_ids],
                data.reference_deployment_actions[target_name].loc[data.reference_ids], data.priors, suite,
                distance_matrix=distance)["diagnostic_radius"]
            predictions = evaluate_suite(library_ids=data.reference_ids, selected_menu_ids=suite,
                candidate_actions=data.candidate_actions, candidate_regrets=data.candidate_regrets,
                construction_targets=target, test_targets=target, evaluation_ids=represented,
                cutoff_rule=CutoffRule("unconditional", 1.0), readouts=("action_signature",))
            for row in predictions.itertuples():
                own = target.regrets.loc[row.agent_id].to_numpy(float)
                per_reference = pd.Series(np.abs(reference_regrets - own).mean(axis=1), index=data.reference_ids)
                tied = row.nearest_reference_tie_ids.split("|")
                kappa = float(per_reference.loc[tied].min())
                rows.append({"domain": domain, "regime": regime, "agent_id": row.agent_id, "novelty_mismatches": row.novelty_score * len(suite),
                             "nearest_signature_refs": row.nearest_reference_tie_ids, "dmin_reg": float(per_reference.min()),
                             "dmin_ref": per_reference.idxmin(), "kappa_tie_mean": float(per_reference.loc[tied].mean()),
                             "kappa_min_over_tied": kappa, "error": row.prediction_error, "eps_regret_radius": eps_regret,
                             "prop6_bound": eps_regret + kappa, "within_bound": row.prediction_error <= eps_regret + kappa + 1e-12})
    frame = pd.DataFrame(rows)
    write_csv(frame, output / "proximity_independent.csv")
    return frame


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nicholas", type=Path, required=True, help="path to nicholas_packet/")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "nicholas_verification")
    parser.add_argument("--parts", default="prox,n1,n2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    inputs = load_inputs(SOURCE, ROOT / "cache" / "export")
    parts = args.parts.split(",")
    if "prox" in parts:
        run_proximity(inputs, args.output_dir)
    if "n1" in parts:
        run_n1(inputs, args.nicholas / "N1" / "library_masks.csv", args.output_dir)
    if "n2" in parts:
        run_n2(inputs, args.nicholas / "N2" / "library_size_masks.csv", args.output_dir)


if __name__ == "__main__":
    main()
