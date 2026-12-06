"""Canonical exporter for 04_llm_case_study_seed2099.zip.

Depends on: valid, externally-sourced core matrices; a READY
02_main_results bundle (frozen selected-menu identity + frozen primary
abstention threshold); and independently supplied LLM call outputs (never
a provider API call). See rulereveal.bundle_readiness.BUNDLE_DEPENDENCIES.

The exact upstream identity chain (selected-menu result ID + checksum,
calibration-analysis ID, frozen-threshold ID) must always be explicitly
recorded -- never inferred as "the latest" main-results output. Actual
file assembly from real saved artifacts is wired in alongside the other
two bundles' server integration; this module supplies the LLM-Case-
Study-specific required components and the identity-chain recording
check.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from rulereveal.bundle_readiness import RequiredComponent
from rulereveal.deployed_algorithm_analysis import load_bank_frames, score_actions_on_bank
from rulereveal.llm_analysis import INVALID_ACTION_SENTINEL, evaluate_llm_agent
from rulereveal.llm_ingestion import (
    LLM_BUNDLE_RESPONSES_FILE,
    MIN_STABILITY_REPETITIONS,
    compute_repetition_stability,
    process_llm_call_attempts,
)
from rulereveal.llm_schemas import response_checksum_for
from rulereveal.novelty import risk_coverage_curve
from rulereveal.schemas import BANKS, DOMAINS

RAW_RESPONSE_MANIFEST_FILE = "raw_response_manifest.json"
_ATTEMPT_KEY_COLS = ("agent_id", "domain", "menu_id", "repetition", "attempt_number")

RISK_COVERAGE_THRESHOLDS = [round(0.1 * i, 2) for i in range(11)]  # 0.0, 0.1, ..., 1.0


@dataclass(frozen=True)
class UpstreamMainResultsIdentity:
    """The exact frozen identity chain this bundle depends on -- every
    field must be explicitly supplied by the caller (never defaulted to
    "latest" or inferred)."""

    result_id: str | None
    selected_menu_checksum: str | None
    calibration_analysis_id: str | None
    frozen_threshold_id: str | None

    def fully_recorded(self) -> bool:
        return all([self.result_id, self.selected_menu_checksum, self.calibration_analysis_id, self.frozen_threshold_id])

    def missing_fields(self) -> list[str]:
        fields = {
            "result_id": self.result_id, "selected_menu_checksum": self.selected_menu_checksum,
            "calibration_analysis_id": self.calibration_analysis_id, "frozen_threshold_id": self.frozen_threshold_id,
        }
        return sorted(name for name, value in fields.items() if not value)


def required_llm_case_study_components(
    *,
    upstream_main_results_ready: bool,
    upstream_main_results_detail: str = "",
    upstream_identity: UpstreamMainResultsIdentity | None,
    registry_validated: bool,
    registry_detail: str = "",
    stability_screening_complete: bool,
    stability_detail: str = "",
    final_evaluation_complete: bool,
    final_evaluation_detail: str = "",
    quantitative_evaluation_complete: bool = False,
    quantitative_evaluation_detail: str = "",
) -> list[RequiredComponent]:
    """Evaluate every LLM-Case-Study-specific required component. Each
    flag is supplied by the caller, which owns the underlying computation
    (rulereveal.llm_ingestion / .llm_analysis) -- this function only
    aggregates presence/absence, including the explicit identity-chain
    check (never inferred as "latest").

    quantitative_evaluation_complete mirrors required_demo_llm_case_study_
    components' same-named parameter: a SEPARATE, stricter component from
    final_evaluation_complete (the oracle-match-only check), requiring
    real matched/shifted regret-novelty-selective-risk evaluation to have
    actually run for at least one agent.
    """
    if upstream_identity is None:
        identity_present, identity_detail = False, "no upstream Main Results identity has been recorded yet"
    else:
        identity_present = upstream_identity.fully_recorded()
        identity_detail = "" if identity_present else f"missing field(s): {upstream_identity.missing_fields()}"

    return [
        RequiredComponent("upstream Main Results bundle is ready (frozen menus + threshold)", present=upstream_main_results_ready, detail=upstream_main_results_detail),
        RequiredComponent("exact upstream identity chain explicitly recorded (never 'latest')", present=identity_present, detail=identity_detail),
        RequiredComponent("model-prompt registry validated", present=registry_validated, detail=registry_detail),
        RequiredComponent("repeated-decision stability screening complete", present=stability_screening_complete, detail=stability_detail),
        RequiredComponent("final evaluation of passing agents complete", present=final_evaluation_complete, detail=final_evaluation_detail),
        RequiredComponent("quantitative regret/novelty/selective-risk evaluation complete", present=quantitative_evaluation_complete, detail=quantitative_evaluation_detail),
    ]


def required_demo_llm_case_study_components(
    *,
    upstream_main_results_demo_ready: bool,
    upstream_main_results_demo_detail: str = "",
    registry_validated: bool,
    registry_detail: str = "",
    stability_screening_complete: bool,
    stability_detail: str = "",
    final_evaluation_complete: bool,
    final_evaluation_detail: str = "",
    quantitative_evaluation_complete: bool = False,
    quantitative_evaluation_detail: str = "",
) -> list[RequiredComponent]:
    """Demo-track required components, per the Demo completion spec: "demo
    LLM input published; consistency screening and analysis completed;
    required case-study tables, figures, and audit records generated."
    Deliberately excludes the exact-upstream-identity-chain requirement
    (an Official-track paper-rigor concept, see
    required_llm_case_study_components) -- the Demo track chains to the
    DEMO Main Results readiness instead of Official.

    quantitative_evaluation_complete is a SEPARATE, stricter component from
    final_evaluation_complete (the oracle-match-only check): it requires
    real regret/novelty/selective-risk evaluation
    (build_demo_llm_quantitative_evaluation) to have actually run for at
    least one agent, catching a bundle whose oracle-match check trivially
    passes on demo data but whose upstream Main Results identity (selected
    menus + frozen threshold) was never supplied.
    """
    return [
        RequiredComponent(
            "upstream Demo Main Results bundle is ready", present=upstream_main_results_demo_ready,
            detail=upstream_main_results_demo_detail,
        ),
        RequiredComponent("demo LLM input published and validated", present=registry_validated, detail=registry_detail),
        RequiredComponent("repeated-decision consistency screening complete", present=stability_screening_complete, detail=stability_detail),
        RequiredComponent("final evaluation of passing agents complete", present=final_evaluation_complete, detail=final_evaluation_detail),
        RequiredComponent(
            "quantitative regret/novelty/selective-risk evaluation complete",
            present=quantitative_evaluation_complete, detail=quantitative_evaluation_detail,
        ),
    ]


# =============================================================================
# Demo-track consistency screening + oracle-match evaluation.
#
# Both computations here are bounded, deterministic LOOKUPS over already-
# collected/already-generated data -- never a live LLM API call, never a
# RuleReveal selection re-run:
#   - stability screening re-parses already-supplied response text
#     (rulereveal.llm_ingestion.process_llm_call/compute_repetition_
#     stability -- the exact same functions validate_staged_llm_bundle
#     already calls on every readiness check) -- a validation-weight
#     operation, not a scientific recompute.
#   - "final evaluation" compares each stable agent's chosen action
#     against that menu's oracle_action_id, already precomputed and
#     recorded in menu_summary.csv at generation time (rulereveal.oracle) --
#     a single string-equality lookup per (agent, menu), never a fresh
#     enumeration/optimization. This is a simplified oracle-MATCH check
#     (not a quantitative regret score), an intentional scope choice for
#     the Demo track -- always explicitly labeled as such.
# =============================================================================


def load_oracle_action_id_by_domain_and_menu(menu_run_dir: Path) -> dict[str, dict[str, str]]:
    """{domain: {menu_id: oracle_action_id}} read from every bank's already-
    generated menu_summary.csv -- never recomputed here (see rulereveal.
    oracle, the one place oracle_action_id is ever computed, at menu-
    generation time)."""
    result: dict[str, dict[str, str]] = {}
    for domain in DOMAINS:
        by_menu: dict[str, str] = {}
        for bank in BANKS:
            summary_path = menu_run_dir / bank / domain / "menu_summary.csv"
            if not summary_path.is_file():
                continue
            df = pd.read_csv(summary_path, keep_default_na=False)
            for _, row in df.iterrows():
                if row.get("oracle_action_id"):
                    by_menu[row["menu_id"]] = row["oracle_action_id"]
        result[domain] = by_menu
    return result


def build_demo_llm_quantitative_evaluation(
    *,
    llm_bundle_dir: Path,
    menu_run_dir: Path,
    matrix_run_dir: Path,
    domain: str,
    selected_menu_ids: list[str],
    stable_canonical_action: dict[tuple[str, str, str], str],
    final_agent_ids: set[str],
    frozen_threshold_matched: float | None,
    frozen_threshold_status_matched: str,
    frozen_threshold_shifted: float | None = None,
    frozen_threshold_status_shifted: str = "unavailable",
) -> dict[str, Any]:
    """Real quantitative regret, novelty, and selective-risk evaluation for
    every FINAL-status LLM agent that screened stable, evaluated across the
    full final selected-menu set (not a single menu) -- reusing
    rulereveal.llm_analysis.evaluate_llm_agent (identical machinery to the
    deployed-algorithm case study) rather than the oracle-match-only check
    build_demo_llm_case_study_analysis previously shipped as the entire
    "final evaluation".

    Matched and shifted actual regret are each computed from that agent's
    OWN stable canonical actions on menus belonging to the REAL matched_
    deployment / shifted_deployment banks respectively (never the
    candidate/selected-menu scores duplicated into both fields, and never
    each other's values). An agent with no recorded stable actions on one
    of the two deployment banks is EXCLUDED from quantitative evaluation
    (see "blocked_agents" in the returned dict) rather than silently
    scored with fabricated or duplicated evidence.

    frozen_threshold_matched/frozen_threshold_shifted are each that
    regime's OWN separately-frozen primary threshold -- never the same
    value applied to both decisions. An agent whose novelty score sits
    between the two (e.g. novelty exactly at the shifted threshold but
    above the matched one) can legitimately abstain under matched and be
    accepted under shifted; collapsing both regimes onto one threshold
    value was a real prior defect this signature fixes.
    """
    candidate_dir = menu_run_dir / "candidate" / domain
    menus_df, choice_df, comps_df = load_bank_frames(candidate_dir, domain)
    menus_df = menus_df[menus_df["menu_id"].isin(selected_menu_ids)]
    choice_df = choice_df[choice_df["menu_id"].isin(selected_menu_ids)]
    if comps_df is not None and not comps_df.empty:
        comps_df = comps_df[comps_df["menu_id"].isin(selected_menu_ids)]

    matched_menus_df, matched_choice_df, matched_comps_df = load_bank_frames(menu_run_dir / "matched_deployment" / domain, domain)
    shifted_menus_df, shifted_choice_df, shifted_comps_df = load_bank_frames(menu_run_dir / "shifted_deployment" / domain, domain)
    matched_bank_menu_ids = set(matched_menus_df["menu_id"])
    shifted_bank_menu_ids = set(shifted_menus_df["menu_id"])

    candidate_actions = pd.read_csv(matrix_run_dir / domain / "candidate" / "actions.csv").set_index("agent_id")
    matched_regret_df = pd.read_csv(matrix_run_dir / domain / "matched_deployment" / "regret.csv").set_index("agent_id")
    shifted_regret_df = pd.read_csv(matrix_run_dir / domain / "shifted_deployment" / "regret.csv").set_index("agent_id")
    reference_signatures = {
        agent: candidate_actions.loc[agent, selected_menu_ids].tolist()
        for agent in candidate_actions.index if set(selected_menu_ids).issubset(set(candidate_actions.columns))
    }
    reference_mean_regret_matched = {a: float(matched_regret_df.loc[a].mean()) for a in matched_regret_df.index}
    reference_mean_regret_shifted = {a: float(shifted_regret_df.loc[a].mean()) for a in shifted_regret_df.index}

    per_agent_records: list[dict[str, Any]] = []
    blocked_agents: list[dict[str, Any]] = []
    novelty_by_agent: dict[str, float] = {}
    prediction_error_by_agent: dict[str, float] = {}
    prediction_error_shifted_by_agent: dict[str, float] = {}
    for agent_id in sorted(final_agent_ids):
        actions_by_menu = {
            m: stable_canonical_action.get((agent_id, domain, m), INVALID_ACTION_SENTINEL) for m in selected_menu_ids
        }
        num_evaluated_menus = sum(1 for m in selected_menu_ids if (agent_id, domain, m) in stable_canonical_action)
        if num_evaluated_menus == 0:
            continue
        selected_menu_signature = [actions_by_menu[m] for m in selected_menu_ids]

        # Real, independently-recorded deployment evidence for THIS agent --
        # whichever matched_deployment/shifted_deployment bank menu_ids it
        # has a stable canonical action for (never the candidate/selected
        # menus, never shared between the two regimes).
        matched_actions_by_menu = {
            m: action for (a, d, m), action in stable_canonical_action.items()
            if a == agent_id and d == domain and m in matched_bank_menu_ids
        }
        shifted_actions_by_menu = {
            m: action for (a, d, m), action in stable_canonical_action.items()
            if a == agent_id and d == domain and m in shifted_bank_menu_ids
        }
        if not matched_actions_by_menu or not shifted_actions_by_menu:
            missing = "matched-deployment" if not matched_actions_by_menu else "shifted-deployment"
            blocked_agents.append({
                "agent_id": agent_id, "domain": domain,
                "reason": (
                    f"no stable {missing} evidence recorded for this agent -- quantitative regret cannot be "
                    "computed for a regime with zero recorded menu responses (never fabricated or duplicated "
                    "from the other regime)"
                ),
            })
            continue

        matched_scores = score_actions_on_bank(domain, matched_menus_df, matched_choice_df, matched_comps_df, matched_actions_by_menu)
        shifted_scores = score_actions_on_bank(domain, shifted_menus_df, shifted_choice_df, shifted_comps_df, shifted_actions_by_menu)

        # Two independent evaluations -- one per regime -- each applying
        # THAT regime's own reference mean regret AND that regime's own
        # separately-frozen threshold (never the same threshold value
        # applied to both decisions -- an agent can legitimately abstain
        # under the matched threshold and be accepted under the shifted
        # one, or vice versa). Novelty/nearest-reference are regime-
        # independent (derived only from the selected-menu signature), so
        # they are read once from the matched-condition call and are
        # identical in both.
        matched_record = evaluate_llm_agent(
            agent_id=agent_id, domain=domain, selected_menu_signature=selected_menu_signature,
            reference_signatures=reference_signatures,
            reference_mean_regret_matched=reference_mean_regret_matched,
            reference_mean_regret_shifted=reference_mean_regret_shifted,
            matched_scores=matched_scores, shifted_scores=shifted_scores,
            frozen_threshold=frozen_threshold_matched, frozen_threshold_status=frozen_threshold_status_matched,
            deployment_condition_for_actual_regret="matched_deployment",
        )
        shifted_record = evaluate_llm_agent(
            agent_id=agent_id, domain=domain, selected_menu_signature=selected_menu_signature,
            reference_signatures=reference_signatures,
            reference_mean_regret_matched=reference_mean_regret_matched,
            reference_mean_regret_shifted=reference_mean_regret_shifted,
            matched_scores=matched_scores, shifted_scores=shifted_scores,
            frozen_threshold=frozen_threshold_shifted, frozen_threshold_status=frozen_threshold_status_shifted,
            deployment_condition_for_actual_regret="shifted_deployment",
        )

        # Population-level NOVELTY/PREDICTION-ERROR rollups (Figure 2/Table 1)
        # stay on the matched regime, consistent with every other population
        # in the same figure (deployed algorithms, in-library/outside-family
        # test agents), which are also matched-regime-only today -- the
        # shifted-regime numbers are still fully computed and packaged below
        # for per-agent audit AND their own separate risk-coverage curve,
        # just not double-counted into the matched-regime cross-population
        # rollup.
        novelty_by_agent[agent_id] = matched_record.novelty_score
        prediction_error_by_agent[agent_id] = matched_record.prediction_error
        prediction_error_shifted_by_agent[agent_id] = shifted_record.prediction_error
        per_agent_records.append({
            "agent_id": matched_record.algorithm_agent_id, "domain": matched_record.domain,
            "represented_family": False, "selected_menu_signature": selected_menu_signature,
            "num_selected_menus_evaluated": num_evaluated_menus, "num_selected_menus_total": len(selected_menu_ids),
            "num_matched_deployment_menus_evaluated": len(matched_actions_by_menu),
            "num_shifted_deployment_menus_evaluated": len(shifted_actions_by_menu),
            "novelty_score": matched_record.novelty_score, "nearest_reference_agent_id": matched_record.nearest_reference_agent_id,
            "nearest_reference_tie_count": matched_record.nearest_reference_tie_count,
            "nearest_reference_tie_ids": list(matched_record.nearest_reference_tie_ids),
            "nearest_reference_tie_ids_shifted": list(shifted_record.nearest_reference_tie_ids),
            "frozen_threshold_matched": frozen_threshold_matched, "frozen_threshold_shifted": frozen_threshold_shifted,
            "predicted_regret_matched": matched_record.predicted_regret, "actual_regret_matched": matched_record.actual_regret,
            "prediction_error_matched": matched_record.prediction_error, "decision_matched": matched_record.decision,
            "predicted_regret_shifted": shifted_record.predicted_regret, "actual_regret_shifted": shifted_record.actual_regret,
            "prediction_error_shifted": shifted_record.prediction_error, "decision_shifted": shifted_record.decision,
            "signature_free_baseline_prediction_matched": matched_record.signature_free_baseline_prediction,
            "signature_free_baseline_error_matched": matched_record.signature_free_baseline_error,
            "signature_free_baseline_prediction_shifted": shifted_record.signature_free_baseline_prediction,
            "signature_free_baseline_error_shifted": shifted_record.signature_free_baseline_error,
            # Backward-compatible aliases (matched regime, the same fields this
            # bundle shipped before matched/shifted were computed separately).
            "predicted_regret": matched_record.predicted_regret, "actual_regret": matched_record.actual_regret,
            "prediction_error": matched_record.prediction_error, "decision": matched_record.decision,
            "signature_free_baseline_prediction": matched_record.signature_free_baseline_prediction,
            "signature_free_baseline_error": matched_record.signature_free_baseline_error,
            "num_invalid_menus_matched": matched_record.num_invalid_menus_matched,
            "num_invalid_menus_shifted": shifted_record.num_invalid_menus_shifted,
            "num_invalid_menus": matched_record.num_invalid_menus_matched,
        })

    risk_coverage_rows_matched = (
        risk_coverage_curve(novelty_by_agent, prediction_error_by_agent, RISK_COVERAGE_THRESHOLDS)
        if novelty_by_agent else []
    )
    risk_coverage_rows_shifted = (
        risk_coverage_curve(novelty_by_agent, prediction_error_shifted_by_agent, RISK_COVERAGE_THRESHOLDS)
        if novelty_by_agent else []
    )

    return {
        "method": "quantitative regret/novelty/selective-risk via rulereveal.llm_analysis.evaluate_llm_agent "
                  "(identical machinery to the deployed-algorithm out-of-library case study), with matched and "
                  "shifted actual regret AND their own separately-frozen thresholds each computed from that "
                  "regime's own real deployment-bank evidence",
        "selected_menu_ids": list(selected_menu_ids),
        "frozen_threshold_matched": frozen_threshold_matched, "frozen_threshold_status_matched": frozen_threshold_status_matched,
        "frozen_threshold_shifted": frozen_threshold_shifted, "frozen_threshold_status_shifted": frozen_threshold_status_shifted,
        # Backward-compatible aliases (matched regime).
        "frozen_threshold": frozen_threshold_matched, "frozen_threshold_status": frozen_threshold_status_matched,
        "per_agent": per_agent_records,
        "num_evaluated_agents": len(per_agent_records),
        "blocked_agents": blocked_agents,
        "risk_coverage_matched": {"thresholds": RISK_COVERAGE_THRESHOLDS, "rows": risk_coverage_rows_matched},
        "risk_coverage_shifted": {"thresholds": RISK_COVERAGE_THRESHOLDS, "rows": risk_coverage_rows_shifted},
        # Backward-compatible alias (matched regime).
        "risk_coverage": {"thresholds": RISK_COVERAGE_THRESHOLDS, "rows": risk_coverage_rows_matched},
    }


def build_demo_llm_case_study_analysis(
    llm_bundle_dir: Path,
    *,
    oracle_action_id_by_domain_and_menu: dict[str, dict[str, str]],
    valid_choice_ids_by_domain_and_menu: dict[str, dict[str, set[str]]] | None = None,
    min_repetitions: int = MIN_STABILITY_REPETITIONS,
    menu_run_dir: Path | None = None,
    matrix_run_dir: Path | None = None,
    domain: str = "subset",
    selected_menu_ids: list[str] | None = None,
    final_agent_ids: set[str] | None = None,
    frozen_threshold_matched: float | None = None,
    frozen_threshold_status_matched: str = "unavailable",
    frozen_threshold_shifted: float | None = None,
    frozen_threshold_status_shifted: str = "unavailable",
) -> dict[str, Any]:
    """Compute repeated-decision stability screening, then a simplified
    oracle-match "final evaluation" for every agent/menu that screened
    stable, from an already-published LLM case-study bundle directory
    (llm_bundle_dir/llm_responses.csv). Pure function over already-
    collected data -- makes no provider API call, runs no RuleReveal
    selection. Returns a plain dict, ready to be embedded in a Demo bundle
    manifest or written to disk by the caller (never persisted by this
    function itself).
    """
    responses_path = llm_bundle_dir / LLM_BUNDLE_RESPONSES_FILE
    responses_df = pd.read_csv(responses_path, keep_default_na=False)

    per_agent_menu: list[dict[str, Any]] = []
    insufficient: list[dict[str, Any]] = []
    stable_canonical_action: dict[tuple[str, str, str], str] = {}
    # Every ATTEMPT's own independently-computed parse/feasibility outcome
    # (rulereveal.llm_ingestion.AttemptRecord) -- never collapsed into the
    # aggregate canonical_action alone, so a reader can audit exactly which
    # attempt failed, why, whether it was a retry, and whether a later
    # attempt superseded it, rather than only a pass/fail count.
    attempt_records: list[dict[str, Any]] = []

    group_cols = ["agent_id", "domain", "menu_id"]
    for (agent_id, domain, menu_id), group in responses_df.groupby(group_cols, sort=True):
        valid_choice_ids = (valid_choice_ids_by_domain_and_menu or {}).get(domain, {}).get(menu_id)
        canonical_actions: list[str | None] = []
        # One repetition = one or two ATTEMPT rows (original + the one
        # allowed format-only retry) -- group by repetition, sort each
        # repetition's own attempts by attempt_number, never by row order.
        for repetition, rep_group in group.groupby("repetition", sort=True):
            rep_group = rep_group.sort_values("attempt_number", kind="mergesort")
            attempts = [text or None for text in rep_group["raw_response_text"].tolist()]
            outcome, rep_attempt_records = process_llm_call_attempts(
                agent_id=agent_id, domain=domain, menu_id=menu_id, repetition=int(repetition),
                attempts=attempts, valid_choice_ids=valid_choice_ids,
            )
            attempt_records.extend(asdict(r) for r in rep_attempt_records)
            canonical_actions.append(outcome.canonical_action_id)

        if len(canonical_actions) < min_repetitions:
            insufficient.append({
                "agent_id": agent_id, "domain": domain, "menu_id": menu_id,
                "num_repetitions": len(canonical_actions),
            })
            continue

        stability = compute_repetition_stability(agent_id, menu_id, canonical_actions)
        per_agent_menu.append({
            "agent_id": stability.agent_id, "domain": domain, "menu_id": stability.menu_id,
            "num_repetitions": stability.num_repetitions, "distinct_signatures": stability.distinct_signatures,
            "is_stable": stability.is_stable,
        })
        if stability.is_stable and stability.canonical_actions[0] is not None:
            stable_canonical_action[(agent_id, domain, menu_id)] = stability.canonical_actions[0]

    num_stable = sum(1 for r in per_agent_menu if r["is_stable"])
    num_unstable = sum(1 for r in per_agent_menu if not r["is_stable"])

    final_evaluation_rows: list[dict[str, Any]] = []
    for (agent_id, domain, menu_id), chosen_action_id in sorted(stable_canonical_action.items()):
        oracle_action_id = oracle_action_id_by_domain_and_menu.get(domain, {}).get(menu_id)
        final_evaluation_rows.append({
            "agent_id": agent_id, "domain": domain, "menu_id": menu_id,
            "chosen_action_id": chosen_action_id, "oracle_action_id": oracle_action_id,
            "oracle_match": (oracle_action_id is not None and chosen_action_id == oracle_action_id),
        })
    num_evaluated = len(final_evaluation_rows)
    num_oracle_match = sum(1 for r in final_evaluation_rows if r["oracle_match"])

    invalid_attempt_records = [r for r in attempt_records if r["final_outcome"] == "INVALID"]
    result: dict[str, Any] = {
        "stability_screening": {
            "per_agent_menu": per_agent_menu,
            "insufficient_repetitions": insufficient,
            "num_stable": num_stable, "num_unstable": num_unstable,
            "num_insufficient_repetitions": len(insufficient),
        },
        "final_evaluation": {
            "method": "oracle_match (a cheap supplementary check: does the stable consensus action equal that "
                      "menu's already-recorded oracle_action_id -- not a substitute for quantitative_evaluation "
                      "below, which carries the real regret/novelty/selective-risk numbers)",
            "per_stable_agent_menu": final_evaluation_rows,
            "num_evaluated": num_evaluated, "num_oracle_match": num_oracle_match,
            "oracle_match_rate": (num_oracle_match / num_evaluated) if num_evaluated else None,
        },
        # Full per-attempt failure-handling audit trail (rulereveal.
        # llm_ingestion.process_llm_call_attempts's own AttemptRecord per
        # attempt -- parse_status, feasibility_status, failure_reason,
        # retry_reason, final_outcome VALID/INVALID/superseded, and the
        # sensitivity-only repaired_action_id fallback), never collapsed
        # into an aggregate count alone. invalid_attempts is the exact
        # subset with final_outcome="INVALID" -- the precise menu IDs and
        # causes behind any num_invalid_menus_* count reported elsewhere.
        "attempt_records": {
            "all_attempts": attempt_records,
            "invalid_attempts": invalid_attempt_records,
            "num_attempts": len(attempt_records),
            "num_invalid_attempts": len(invalid_attempt_records),
            "num_retries": sum(1 for r in attempt_records if r["attempt_number"] > 1),
        },
    }

    # Real quantitative regret/novelty/selective-risk evaluation, across
    # the full final selected-menu set -- only when the caller supplies
    # the upstream Main Results identity (selected menus + frozen
    # threshold) this requires. Never fabricated when absent.
    if menu_run_dir is not None and matrix_run_dir is not None and selected_menu_ids:
        if final_agent_ids is None:
            registry_path = llm_bundle_dir / "model_prompt_registry.csv"
            registry_df = pd.read_csv(registry_path)
            final_agent_ids = set(registry_df.loc[registry_df["status"] == "final", "agent_id"])
        result["quantitative_evaluation"] = build_demo_llm_quantitative_evaluation(
            llm_bundle_dir=llm_bundle_dir, menu_run_dir=menu_run_dir, matrix_run_dir=matrix_run_dir,
            domain=domain, selected_menu_ids=selected_menu_ids, stable_canonical_action=stable_canonical_action,
            final_agent_ids=final_agent_ids,
            frozen_threshold_matched=frozen_threshold_matched, frozen_threshold_status_matched=frozen_threshold_status_matched,
            frozen_threshold_shifted=frozen_threshold_shifted, frozen_threshold_status_shifted=frozen_threshold_status_shifted,
        )
    else:
        result["quantitative_evaluation"] = {
            "method": "unavailable -- requires the upstream Main Results identity (selected menus + frozen threshold)",
            "per_agent": [], "num_evaluated_agents": 0,
        }
    return result


def build_pre_parsed_llm_case_study_analysis(
    llm_bundle_dir: Path,
    *,
    oracle_action_id_by_domain_and_menu: dict[str, dict[str, str]],
    menu_run_dir: Path | None = None,
    matrix_run_dir: Path | None = None,
    domain: str = "subset",
    selected_menu_ids: list[str] | None = None,
    final_agent_ids: set[str] | None = None,
    frozen_threshold_matched: float | None = None,
    frozen_threshold_status_matched: str = "unavailable",
    frozen_threshold_shifted: float | None = None,
    frozen_threshold_status_shifted: str = "unavailable",
) -> dict[str, Any]:
    """Pre-parsed counterpart to build_demo_llm_case_study_analysis: the
    identical stability_screening/final_evaluation/quantitative_evaluation
    output shape, but derived from an already-parsed LLM bundle
    (rulereveal.llm_ingestion's LLM_PRE_PARSED_INGESTION_MODE -- see
    llm_repetitions.csv/llm_repetition_stability.csv/matrices/llm/) instead
    of raw_response_text (never captured for this ingestion mode by
    design). No parsing/retry protocol runs here at all.

    Screening uses llm_repetitions.csv (the 20-screening-menu, 2-repetition
    consistency dataset) to derive per-(agent,menu) stability directly from
    already-parsed actions -- never raw text. Quantitative evaluation reuses
    build_demo_llm_quantitative_evaluation UNCHANGED: that function only
    ever consumed a resolved canonical action per (agent, menu), so it needs
    no modification for this ingestion mode. Its stable_canonical_action
    input is sourced from matrices/llm/<domain>/<bank>/actions.csv -- the
    verified, FULL-bank action matrices for FINAL-status agents (candidate/
    selected menus AND the complete matched/shifted deployment banks), the
    bundle's own declared source of truth for those agents' actions, not
    limited to the 20 screening menus.
    """
    from rulereveal.llm_ingestion import LLM_REPETITIONS_FILE, LLM_REPETITION_STABILITY_FILE

    registry_df = pd.read_csv(llm_bundle_dir / "model_prompt_registry.csv")
    repetitions_df = pd.read_csv(llm_bundle_dir / LLM_REPETITIONS_FILE, keep_default_na=False)
    stability_df = pd.read_csv(llm_bundle_dir / LLM_REPETITION_STABILITY_FILE)

    per_agent_menu: list[dict[str, Any]] = []
    screening_stable_action: dict[tuple[str, str, str], str] = {}
    for (agent_id, domain_val, menu_id), group in repetitions_df.groupby(["agent_id", "domain", "menu_id"], sort=True):
        canonical_actions = group["action"].tolist()
        distinct = len(set(canonical_actions))
        is_stable = distinct == 1
        per_agent_menu.append({
            "agent_id": agent_id, "domain": domain_val, "menu_id": menu_id,
            "num_repetitions": len(canonical_actions), "distinct_signatures": distinct, "is_stable": is_stable,
        })
        if is_stable:
            screening_stable_action[(agent_id, domain_val, menu_id)] = canonical_actions[0]

    num_stable = sum(1 for r in per_agent_menu if r["is_stable"])
    num_unstable = sum(1 for r in per_agent_menu if not r["is_stable"])

    final_evaluation_rows: list[dict[str, Any]] = []
    for (agent_id, domain_val, menu_id), chosen_action_id in sorted(screening_stable_action.items()):
        oracle_action_id = oracle_action_id_by_domain_and_menu.get(domain_val, {}).get(menu_id)
        final_evaluation_rows.append({
            "agent_id": agent_id, "domain": domain_val, "menu_id": menu_id,
            "chosen_action_id": chosen_action_id, "oracle_action_id": oracle_action_id,
            "oracle_match": (oracle_action_id is not None and chosen_action_id == oracle_action_id),
        })
    num_evaluated = len(final_evaluation_rows)
    num_oracle_match = sum(1 for r in final_evaluation_rows if r["oracle_match"])

    result: dict[str, Any] = {
        "ingestion_mode": "pre_parsed",
        "stability_screening": {
            "per_agent_menu": per_agent_menu,
            # The bundle's own declared per-agent consistency-gate result
            # (independently reconciled against these same parsed actions at
            # ingestion time -- see rulereveal.llm_ingestion.
            # recompute_repetition_stability_from_actions), exposed alongside
            # the per-(agent,menu) breakdown, never in place of it.
            "agent_level_stability": stability_df.to_dict("records"),
            "num_stable": num_stable, "num_unstable": num_unstable,
            "num_insufficient_repetitions": 0, "insufficient_repetitions": [],
        },
        "final_evaluation": {
            "method": "oracle_match (a cheap supplementary check: does the stable consensus action equal that "
                      "menu's already-recorded oracle_action_id -- not a substitute for quantitative_evaluation "
                      "below, which carries the real regret/novelty/selective-risk numbers)",
            "per_stable_agent_menu": final_evaluation_rows,
            "num_evaluated": num_evaluated, "num_oracle_match": num_oracle_match,
            "oracle_match_rate": (num_oracle_match / num_evaluated) if num_evaluated else None,
        },
        "attempt_records": {
            "all_attempts": [], "invalid_attempts": [], "num_attempts": 0, "num_invalid_attempts": 0, "num_retries": 0,
            "note": "not applicable in pre-parsed ingestion mode -- no per-attempt raw-text records were captured "
                    "for this bundle (a declared schema gap); see llm_repetitions.csv's own flags/outcome_status "
                    "columns for the equivalent per-decision audit trail.",
        },
    }

    if menu_run_dir is not None and matrix_run_dir is not None and selected_menu_ids:
        if final_agent_ids is None:
            final_agent_ids = set(registry_df.loc[registry_df["status"] == "final", "agent_id"])

        # The verified matrices are the source of truth for FINAL agents'
        # actions across the full candidate/matched/shifted banks (not
        # limited to the 20 screening menus) -- required by
        # build_demo_llm_quantitative_evaluation to score the selected
        # menus AND the complete deployment banks.
        stable_canonical_action: dict[tuple[str, str, str], str] = dict(screening_stable_action)
        for bank in ("candidate", "matched_deployment", "shifted_deployment"):
            actions_path = llm_bundle_dir / "matrices" / "llm" / domain / bank / "actions.csv"
            if not actions_path.is_file():
                continue
            actions_df = pd.read_csv(actions_path, index_col=0)
            for agent_id in actions_df.index:
                if agent_id not in final_agent_ids:
                    continue
                for menu_id, action_id in actions_df.loc[agent_id].items():
                    stable_canonical_action[(agent_id, domain, menu_id)] = action_id

        result["quantitative_evaluation"] = build_demo_llm_quantitative_evaluation(
            llm_bundle_dir=llm_bundle_dir, menu_run_dir=menu_run_dir, matrix_run_dir=matrix_run_dir,
            domain=domain, selected_menu_ids=selected_menu_ids, stable_canonical_action=stable_canonical_action,
            final_agent_ids=final_agent_ids,
            frozen_threshold_matched=frozen_threshold_matched, frozen_threshold_status_matched=frozen_threshold_status_matched,
            frozen_threshold_shifted=frozen_threshold_shifted, frozen_threshold_status_shifted=frozen_threshold_status_shifted,
        )
    else:
        result["quantitative_evaluation"] = {
            "method": "unavailable -- requires the upstream Main Results identity (selected menus + frozen threshold)",
            "per_agent": [], "num_evaluated_agents": 0,
        }
    return result


def build_raw_response_manifest(llm_bundle_dir: Path, attempt_records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per captured LLM response attempt, mapping it to its
    response ID/hash, model-prompt agent, menu, repetition, attempt/retry/
    supersession relationship, parse/feasibility/final outcome, whether it
    is the final attempt, and penalty fields -- the Source of Truth
    Section 8 "raw-response manifest" requirement, satisfied here by
    JOINING two already-published files (api_call_metadata.csv for
    response_id/response_checksum/returned_model_id/token+cost metadata;
    attempt_records, this bundle's own already-computed rulereveal.
    llm_ingestion.AttemptRecord list, for parse/feasibility/final_outcome/
    penalty) rather than a second, possibly-diverging computation.
    api_call_metadata.csv, llm_responses.csv, and the attempt-record audit
    trail each individually satisfy only PART of the required mapping
    (see this module's own docstring history / the audit that found this
    gap) -- no single existing file states retry/supersession relationship
    AND response_id/hash AND final_outcome together.

    Every response_checksum is INDEPENDENTLY reverified here against the
    actual captured raw_response_text via
    rulereveal.llm_schemas.response_checksum_for (the one canonical
    hashing method) -- never merely copied from api_call_metadata.csv.
    Raises ValueError on any mismatch (a real ingestion-integrity defect,
    never silently repaired or dropped) or on any attempt present in one
    of the two sources but not the other (an orphaned/missing capture).
    """
    responses_df = pd.read_csv(llm_bundle_dir / LLM_BUNDLE_RESPONSES_FILE, keep_default_na=False)
    metadata_df = pd.read_csv(llm_bundle_dir / "api_call_metadata.csv", keep_default_na=False)

    raw_text_by_key = {
        tuple(row[c] for c in _ATTEMPT_KEY_COLS): row["raw_response_text"] for _, row in responses_df.iterrows()
    }
    metadata_by_key = {tuple(row[c] for c in _ATTEMPT_KEY_COLS): row for _, row in metadata_df.iterrows()}

    attempt_keys = {tuple(r[c] for c in _ATTEMPT_KEY_COLS) for r in attempt_records}
    missing_metadata = attempt_keys - set(metadata_by_key)
    missing_attempts = set(metadata_by_key) - attempt_keys
    if missing_metadata:
        raise ValueError(f"attempt record(s) with no matching api_call_metadata.csv row: {sorted(missing_metadata)[:5]}")
    if missing_attempts:
        raise ValueError(f"api_call_metadata.csv row(s) with no matching captured attempt record: {sorted(missing_attempts)[:5]}")

    # Group by (agent, domain, menu, repetition) -- never across
    # repetitions -- to derive retry/supersession relationships: at most
    # two attempts per group (the original + the one allowed format-only
    # retry, per Source of Truth Section 8), the higher attempt_number
    # (when present) is always the "primary"/final one, and the lower one
    # is "superseded_by" it.
    groups: dict[tuple, list[dict[str, Any]]] = {}
    for r in attempt_records:
        group_key = (r["agent_id"], r["domain"], r["menu_id"], r["repetition"])
        groups.setdefault(group_key, []).append(r)

    manifest: list[dict[str, Any]] = []
    for r in attempt_records:
        key = tuple(r[c] for c in _ATTEMPT_KEY_COLS)
        meta = metadata_by_key[key]
        raw_text = raw_text_by_key.get(key)
        expected_checksum = response_checksum_for(raw_text)
        if expected_checksum != meta["response_checksum"]:
            raise ValueError(
                f"response_checksum mismatch for {key}: api_call_metadata.csv says {meta['response_checksum']!r}, "
                f"recomputed sha256(raw_response_text) is {expected_checksum!r}"
            )

        group = sorted(groups[(r["agent_id"], r["domain"], r["menu_id"], r["repetition"])], key=lambda a: a["attempt_number"])
        final_attempt_number = next((a["attempt_number"] for a in group if a["analysis_scope"] == "primary"), None)
        is_final_attempt = r["analysis_scope"] == "primary"
        supersession_relationship = (
            None if is_final_attempt or final_attempt_number is None else f"superseded_by_attempt_{final_attempt_number}"
        )
        retry_relationship = "original" if r["attempt_number"] == 1 else f"retry_of_attempt_{r['attempt_number'] - 1}"

        manifest.append({
            "response_id": meta["raw_response_id"],
            "response_checksum": expected_checksum,
            "response_hash_verified": True,
            "agent_id": r["agent_id"], "domain": r["domain"], "menu_id": r["menu_id"],
            "repetition": r["repetition"], "attempt_number": r["attempt_number"],
            "requested_model_id": meta["requested_model_id"], "returned_model_id": meta["returned_model_id"],
            "retry_relationship": retry_relationship, "retry_reason": r["retry_reason"],
            "supersession_relationship": supersession_relationship,
            "parse_status": r["parse_status"], "feasibility_status": r["feasibility_status"],
            "final_outcome": r["final_outcome"], "is_final_attempt": is_final_attempt,
            "penalty_applicable": r["penalty_applicable"], "penalty_applied": r["penalty_applied"],
            "penalty_value": r["penalty_value"],
            "prompt_tokens": meta["prompt_tokens"], "completion_tokens": meta["completion_tokens"],
            "cost": meta["cost"], "currency": meta["currency"], "provider_call_id": meta["provider_call_id"],
        })
    return sorted(manifest, key=lambda m: (m["agent_id"], m["domain"], m["menu_id"], m["repetition"], m["attempt_number"]))
