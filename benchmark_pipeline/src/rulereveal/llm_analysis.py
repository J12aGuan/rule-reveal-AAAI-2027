"""LLM case-study analysis: regret, novelty, and selective prediction for
out-of-library language-model agents, evaluated against seed-2099's
frozen reference library, selected menus, and primary abstention
threshold.

Reuses rulereveal.deployed_algorithm_analysis's evaluation machinery
UNCHANGED (score_actions_on_bank/mean_deployment_regret for the
authoritative oracle regret formula, evaluate_deployed_algorithm for the
novelty/prediction/abstention shape) -- an LLM agent and a deployed-
algorithm agent are evaluated identically once their per-menu canonical
actions are known, so there is exactly one evaluation implementation for
both out-of-library case studies, never two.

Structural leakage guarantee: this module never imports rulereveal.j2,
rulereveal.j3, or rulereveal.novelty's threshold-SELECTION functions
(select_abstention_threshold/select_abstention_threshold_by_max_mae) --
only rulereveal.novelty.compute_predictions (via deployed_algorithm_
analysis), which reads an ALREADY-FROZEN threshold value and never
recomputes one. There is no code path in this module that could feed an
LLM agent's data into reference-library selection, pair-weight
estimation, or threshold calibration.
"""

from __future__ import annotations

from rulereveal.deployed_algorithm_analysis import (
    DeployedAlgorithmRecord,
    MenuActionScore,
    evaluate_deployed_algorithm,
    mean_deployment_regret,
    score_actions_on_bank,
    summarize_deployed_algorithm_population,
)
from rulereveal.llm_ingestion import ProcessedCall

# A sentinel action ID that is never a valid canonical action for any real
# menu -- guarantees an INVALID call is scored as infeasible (regret 1.0,
# the maximum of the normalized scale) by score_actions_on_bank, exactly
# matching the paper's own documented invalid-action convention, without
# ever inventing a second regret value for "invalid."
INVALID_ACTION_SENTINEL = "llm:INVALID_ACTION_SENTINEL"

LLMAgentRecord = DeployedAlgorithmRecord  # identical shape; re-exported under the LLM-specific name for clarity at call sites.


def actions_by_menu_for_scoring(processed_calls_by_menu: dict[str, ProcessedCall]) -> dict[str, str]:
    """Map each menu_id to its scoring-ready action: the parsed canonical
    action for a valid call, or the INVALID_ACTION_SENTINEL for an
    INVALID call (never the raw unparsed text, never a repaired action --
    repairs belong only to the sensitivity analysis, see rulereveal.
    llm_ingestion.attempt_deterministic_repair).
    """
    return {
        menu_id: (call.canonical_action_id if call.status == "valid" else INVALID_ACTION_SENTINEL)
        for menu_id, call in processed_calls_by_menu.items()
    }


def evaluate_llm_agent(
    *,
    agent_id: str,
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
) -> LLMAgentRecord:
    """Identical evaluation to rulereveal.deployed_algorithm_analysis.
    evaluate_deployed_algorithm -- see that function's docstring for the
    full contract (novelty against frozen reference signatures, predicted
    regret via the tied-nearest-reference rule, actual regret from this
    agent's own scored deployment-bank actions, accept/abstain under the
    ALREADY-FROZEN threshold, never recalibrated).
    """
    return evaluate_deployed_algorithm(
        algorithm_agent_id=agent_id, domain=domain, selected_menu_signature=selected_menu_signature,
        reference_signatures=reference_signatures,
        reference_mean_regret_matched=reference_mean_regret_matched, reference_mean_regret_shifted=reference_mean_regret_shifted,
        matched_scores=matched_scores, shifted_scores=shifted_scores,
        frozen_threshold=frozen_threshold, frozen_threshold_status=frozen_threshold_status,
        deployment_condition_for_actual_regret=deployment_condition_for_actual_regret,
    )
