"""Analysis for the deployed-algorithm out-of-library case study: regret,
novelty, and selective prediction for a population of deployed
optimization algorithms evaluated against seed-2099's frozen reference
library, selected menus, and primary abstention threshold.

Reuses every scientific primitive unchanged -- never a second
implementation:
  - regret: rulereveal.oracle.enumerate_feasible_subset_actions /
    enumerate_feasible_schedules + summarize_oracle + normalized_and_raw_
    regret (the SAME authoritative oracle utilities/formula the core
    matrices use, and the same one rulereveal.demo_matrices uses for its
    own synthetic agents).
  - novelty/prediction/abstention: rulereveal.novelty.compute_novelty_
    scores / compute_predictions, applied against the frozen reference
    signatures and the already-frozen primary threshold -- never
    recalibrated using deployed-algorithm data.

An agent's action that is not among that menu's actual enumerated
feasible actions (violates capacity/max-selected/etc., beyond the format/
reference checks in rulereveal.deployed_algorithm_ingestion) is recorded
as INVALID and assigned the maximum normalized regret (1.0) for that
menu -- the same convention the paper's own LLM protocol uses for an
infeasible action, applied here for consistency across both out-of-
library case studies. It is never silently repaired or dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rulereveal.oracle import (
    enumerate_feasible_schedules,
    enumerate_feasible_subset_actions,
    normalized_and_raw_regret,
    summarize_oracle,
)


@dataclass(frozen=True)
class MenuActionScore:
    menu_id: str
    status: str  # "valid" | "invalid_infeasible"
    normalized_regret: float
    raw_regret: float | None


def _subset_menu_utility_lookup(menu_row: pd.Series, item_rows: pd.DataFrame, comp_rows: pd.DataFrame | None) -> tuple[dict[str, float], float, float]:
    item_rows = item_rows.sort_values("item_index", kind="mergesort")
    item_ids = item_rows["item_id"].tolist()
    bonus_lookup: dict[tuple[str, str], float] = {}
    if comp_rows is not None:
        for _, r in comp_rows.iterrows():
            bonus_lookup[(r["item_id_1"], r["item_id_2"])] = float(r["bonus"])
    feasible = enumerate_feasible_subset_actions(
        item_ids, item_rows["reward"].tolist(), item_rows["cost"].tolist(), item_rows["risk"].tolist(), item_rows["category"].tolist(),
        float(menu_row["capacity"]), int(menu_row["max_selected"]),
        float(menu_row["risk_coefficient"]), float(menu_row["category_overlap_penalty"]), bonus_lookup,
    )
    summary = summarize_oracle(feasible)
    return {f.action_id: f.utility for f in feasible}, summary.best_feasible_utility, summary.worst_feasible_utility


def _scheduling_menu_utility_lookup(menu_row: pd.Series, job_rows: pd.DataFrame) -> tuple[dict[str, float], float, float]:
    job_rows = job_rows.sort_values("job_index", kind="mergesort")
    feasible = enumerate_feasible_schedules(
        job_rows["job_id"].tolist(), job_rows["reward"].tolist(), job_rows["processing_time"].tolist(),
        job_rows["setup_family"].tolist(), job_rows["deadline"].tolist(), job_rows["lateness_penalty"].tolist(),
        float(menu_row["time_capacity"]), int(menu_row["max_selected_jobs"]),
        float(menu_row["setup_switch_time"]), float(menu_row["setup_switch_penalty"]), float(menu_row["completion_time_coefficient"]),
    )
    summary = summarize_oracle(feasible)
    return {f.action_id: f.utility for f in feasible}, summary.best_feasible_utility, summary.worst_feasible_utility


def load_bank_frames(bank_dir: Path, domain: str):
    """menus.csv + item/job choice frame + complementarities (subset only)
    for one bank directory -- shared by every caller that scores actions
    against a bank (rulereveal.llm_case_study_bundle's quantitative
    evaluation and evaluate_deployed_algorithm_population below), so the
    bank-file layout is read in exactly one place.
    """
    menus_df = pd.read_csv(bank_dir / "menus.csv", keep_default_na=False)
    if domain == "subset":
        choice_df = pd.read_csv(bank_dir / "items.csv")
        comps_path = bank_dir / "complementarities.csv"
        comps_df = pd.read_csv(comps_path) if comps_path.exists() else None
    else:
        choice_df = pd.read_csv(bank_dir / "jobs.csv")
        comps_df = None
    return menus_df, choice_df, comps_df


def score_actions_on_bank(
    domain: str, menus_df: pd.DataFrame, choice_df: pd.DataFrame, comps_df: pd.DataFrame | None,
    actions_by_menu: dict[str, str],
) -> dict[str, MenuActionScore]:
    """For one bank (candidate/matched_deployment/shifted_deployment),
    given that bank's own menus.csv/items.csv-or-jobs.csv/
    complementarities.csv and one agent's chosen action per menu_id,
    independently recompute each menu's oracle utilities and score the
    given action against them -- reusing the exact per-menu enumeration
    rulereveal.demo_matrices already uses for its own synthetic agents,
    so no second regret formula ever exists in this codebase.
    """
    choice_by_menu = dict(tuple(choice_df.groupby("menu_id")))
    comps_by_menu = dict(tuple(comps_df.groupby("menu_id"))) if comps_df is not None and not comps_df.empty else {}
    menu_row_by_id = menus_df.set_index("menu_id")

    scores: dict[str, MenuActionScore] = {}
    for menu_id, action_id in actions_by_menu.items():
        menu_row = menu_row_by_id.loc[menu_id]
        if domain == "subset":
            utility_by_action, best, worst = _subset_menu_utility_lookup(menu_row, choice_by_menu[menu_id], comps_by_menu.get(menu_id))
        else:
            utility_by_action, best, worst = _scheduling_menu_utility_lookup(menu_row, choice_by_menu[menu_id])

        if action_id not in utility_by_action:
            scores[menu_id] = MenuActionScore(menu_id=menu_id, status="invalid_infeasible", normalized_regret=1.0, raw_regret=None)
            continue
        normalized, raw = normalized_and_raw_regret(utility_by_action[action_id], best, worst)
        scores[menu_id] = MenuActionScore(menu_id=menu_id, status="valid", normalized_regret=normalized, raw_regret=raw)
    return scores


def mean_deployment_regret(scores_by_menu: dict[str, MenuActionScore]) -> float:
    """Mean normalized regret over a full deployment bank -- invalid/
    infeasible menus contribute their assigned regret of 1.0, exactly
    like any other menu (never excluded from the mean, since silently
    dropping the worst outcomes would understate error)."""
    if not scores_by_menu:
        raise ValueError("cannot average regret over zero menus")
    return sum(s.normalized_regret for s in scores_by_menu.values()) / len(scores_by_menu)


@dataclass(frozen=True)
class DeployedAlgorithmRecord:
    algorithm_agent_id: str
    domain: str
    represented_family: bool
    novelty_score: float
    nearest_reference_agent_id: str
    nearest_reference_tie_count: int
    predicted_regret: float
    actual_regret: float
    prediction_error: float
    decision: str  # "accept" | "abstain"
    num_invalid_menus_matched: int
    num_invalid_menus_shifted: int
    signature_free_baseline_prediction: float
    signature_free_baseline_error: float
    nearest_reference_tie_ids: tuple[str, ...] = ()  # the FULL tied set, not just the lexicographic winner + a count


def evaluate_deployed_algorithm(
    *,
    algorithm_agent_id: str,
    domain: str,
    selected_menu_signature: list[str],
    reference_signatures: dict[str, list[str]],
    reference_mean_regret_matched: dict[str, float],
    reference_mean_regret_shifted: dict[str, float],
    matched_scores: dict[str, MenuActionScore],
    shifted_scores: dict[str, MenuActionScore],
    frozen_threshold: float | None,
    frozen_threshold_status: str,
    deployment_condition_for_actual_regret: str = "matched_deployment",
) -> DeployedAlgorithmRecord:
    """Full per-agent evaluation: novelty against the frozen reference
    signatures (candidate-bank selected menus only), predicted regret
    (mean of tied-nearest references, the confirmed rule), actual regret
    (this agent's own mean regret on the named deployment bank), and an
    accept/abstain decision under the ALREADY-FROZEN primary threshold
    (never recalibrated). represented_family is always False (out-of-
    library population, enforced upstream by rulereveal.
    deployed_algorithm_ingestion). Reuses rulereveal.novelty.
    compute_predictions unchanged (the public tied-nearest-reference
    prediction rule) rather than re-deriving tie-breaking logic here.
    """
    from rulereveal.novelty import compute_predictions

    reference_mean_regret = reference_mean_regret_matched if deployment_condition_for_actual_regret == "matched_deployment" else reference_mean_regret_shifted
    actual_regret = mean_deployment_regret(matched_scores if deployment_condition_for_actual_regret == "matched_deployment" else shifted_scores)

    predictions = compute_predictions(
        evaluation_signatures={algorithm_agent_id: selected_menu_signature},
        reference_signatures=reference_signatures,
        reference_mean_deployment_regret=reference_mean_regret,
        evaluation_actual_mean_deployment_regret={algorithm_agent_id: actual_regret},
        domain=domain,
        split_by_agent={algorithm_agent_id: "test"},
        represented_family_by_agent={algorithm_agent_id: False},
    )
    prediction = predictions[0]

    if frozen_threshold_status == "abstain_all" or frozen_threshold is None:
        decision = "abstain"
    else:
        decision = "accept" if prediction.novelty_score <= frozen_threshold else "abstain"

    return DeployedAlgorithmRecord(
        algorithm_agent_id=algorithm_agent_id, domain=domain, represented_family=False,
        novelty_score=prediction.novelty_score, nearest_reference_agent_id=prediction.nearest_reference_agent_id,
        nearest_reference_tie_count=prediction.nearest_reference_tie_count,
        nearest_reference_tie_ids=prediction.nearest_reference_tie_ids,
        predicted_regret=prediction.predicted_regret, actual_regret=prediction.actual_regret,
        prediction_error=prediction.prediction_error, decision=decision,
        signature_free_baseline_prediction=prediction.signature_free_baseline_prediction,
        signature_free_baseline_error=prediction.signature_free_baseline_error,
        num_invalid_menus_matched=sum(1 for s in matched_scores.values() if s.status != "valid"),
        num_invalid_menus_shifted=sum(1 for s in shifted_scores.values() if s.status != "valid"),
    )


def evaluate_deployed_algorithm_population(
    *,
    bundle_dir: Path,
    menu_run_dir: Path,
    matrix_run_dir: Path,
    domain: str,
    selected_menu_ids: list[str],
    frozen_threshold: float | None,
    frozen_threshold_status: str,
) -> list[DeployedAlgorithmRecord]:
    """Evaluate every registered deployed-algorithm agent for one domain
    from an already-published deployed-algorithm bundle directory
    (deployed_algorithm_registry.csv + {domain}/candidate_actions.csv +
    {domain}/matched_deployment_actions.csv + {domain}/
    shifted_deployment_actions.csv -- the exact layout
    deployed_algorithm_ingestion.deployed_algorithm_bundle_paths defines),
    reusing score_actions_on_bank + evaluate_deployed_algorithm unchanged
    -- the same machinery rulereveal.llm_case_study_bundle.
    build_demo_llm_quantitative_evaluation uses for its own out-of-library
    population. Returns an empty list (never fabricated rows) if the
    bundle has no registered agent for this domain.
    """
    registry_path = bundle_dir / "deployed_algorithm_registry.csv"
    if not registry_path.is_file():
        return []
    registry_df = pd.read_csv(registry_path, keep_default_na=False)
    registry_df = registry_df[registry_df["domain"] == domain]
    if registry_df.empty:
        return []

    domain_dir = bundle_dir / domain
    candidate_actions = pd.read_csv(domain_dir / "candidate_actions.csv").set_index("algorithm_agent_id")
    matched_actions = pd.read_csv(domain_dir / "matched_deployment_actions.csv").set_index("algorithm_agent_id")
    shifted_actions = pd.read_csv(domain_dir / "shifted_deployment_actions.csv").set_index("algorithm_agent_id")

    matched_menus, matched_choice, matched_comps = load_bank_frames(menu_run_dir / "matched_deployment" / domain, domain)
    shifted_menus, shifted_choice, shifted_comps = load_bank_frames(menu_run_dir / "shifted_deployment" / domain, domain)

    ref_candidate_actions = pd.read_csv(matrix_run_dir / domain / "candidate" / "actions.csv").set_index("agent_id")
    matched_regret_df = pd.read_csv(matrix_run_dir / domain / "matched_deployment" / "regret.csv").set_index("agent_id")
    shifted_regret_df = pd.read_csv(matrix_run_dir / domain / "shifted_deployment" / "regret.csv").set_index("agent_id")
    reference_signatures = {
        agent: ref_candidate_actions.loc[agent, selected_menu_ids].tolist()
        for agent in ref_candidate_actions.index if set(selected_menu_ids).issubset(set(ref_candidate_actions.columns))
    }
    reference_mean_regret_matched = {a: float(matched_regret_df.loc[a].mean()) for a in matched_regret_df.index}
    reference_mean_regret_shifted = {a: float(shifted_regret_df.loc[a].mean()) for a in shifted_regret_df.index}

    records: list[DeployedAlgorithmRecord] = []
    for algorithm_agent_id in registry_df["algorithm_agent_id"]:
        if algorithm_agent_id not in candidate_actions.index:
            continue
        selected_menu_signature = candidate_actions.loc[algorithm_agent_id, selected_menu_ids].tolist()
        matched_actions_by_menu = matched_actions.loc[algorithm_agent_id].to_dict()
        shifted_actions_by_menu = shifted_actions.loc[algorithm_agent_id].to_dict()
        matched_scores = score_actions_on_bank(domain, matched_menus, matched_choice, matched_comps, matched_actions_by_menu)
        shifted_scores = score_actions_on_bank(domain, shifted_menus, shifted_choice, shifted_comps, shifted_actions_by_menu)
        records.append(evaluate_deployed_algorithm(
            algorithm_agent_id=algorithm_agent_id, domain=domain,
            selected_menu_signature=selected_menu_signature, reference_signatures=reference_signatures,
            reference_mean_regret_matched=reference_mean_regret_matched,
            reference_mean_regret_shifted=reference_mean_regret_shifted,
            matched_scores=matched_scores, shifted_scores=shifted_scores,
            frozen_threshold=frozen_threshold, frozen_threshold_status=frozen_threshold_status,
        ))
    return records


def summarize_deployed_algorithm_population(records: list[DeployedAlgorithmRecord]) -> dict[str, Any]:
    """Population-level summary for Table 1 / Figure 2a: count, novelty
    distribution/median, flagged (abstained) count/percentage, and MAE for
    the accepted and flagged groups separately, plus the nearest-signature
    prediction's aggregate MAE against the signature-free (reference-
    library-mean) baseline's own aggregate MAE and the improvement of the
    former over the latter. AUROC/AUPRC for this population's own
    represented-family classification is computed separately by the
    caller (rulereveal.classification_metrics.
    compute_family_novelty_classification_report, one population at a
    time -- never pooled across populations here or by any caller).
    """
    if not records:
        return {
            "count": 0, "median_novelty": None, "flagged_count": 0, "flagged_percentage": 0.0,
            "accepted_mae": None, "flagged_mae": None, "nearest_signature_mae": None,
            "signature_free_baseline_mae": None, "mae_improvement_over_baseline": None,
        }
    novelties = sorted(r.novelty_score for r in records)
    n = len(novelties)
    median = novelties[n // 2] if n % 2 == 1 else (novelties[n // 2 - 1] + novelties[n // 2]) / 2.0
    accepted = [r for r in records if r.decision == "accept"]
    flagged = [r for r in records if r.decision == "abstain"]
    nearest_signature_mae = sum(r.prediction_error for r in records) / n
    signature_free_baseline_mae = sum(r.signature_free_baseline_error for r in records) / n
    return {
        "count": n,
        "median_novelty": median,
        "flagged_count": len(flagged),
        "flagged_percentage": len(flagged) / n * 100.0,
        # signature_free_baseline_mae - nearest_signature_mae: a POSITIVE
        # value means the real, signature-based nearest-reference
        # prediction improves over the null (reference-library-mean)
        # baseline -- see rulereveal.novelty.PredictionRecord's
        # signature_free_baseline_error field for the per-agent values
        # these aggregates are computed from.
        "nearest_signature_mae": nearest_signature_mae,
        "signature_free_baseline_mae": signature_free_baseline_mae,
        "mae_improvement_over_baseline": signature_free_baseline_mae - nearest_signature_mae,
        "accepted_count": len(accepted),
        "accepted_mae": (sum(r.prediction_error for r in accepted) / len(accepted)) if accepted else None,
        "flagged_mae": (sum(r.prediction_error for r in flagged) / len(flagged)) if flagged else None,
    }
