"""Generator for batching-and-scheduling menu banks.

Each menu presents a small set of jobs with reward, processing time, setup
family, deadline, and lateness penalty. A future agent will choose a subset
of jobs, order them, and stay within a time capacity that includes
setup-switch time between jobs of different families. This module produces
the menus (jobs) and, via rulereveal.oracle, the oracle/feasibility
diagnostics used to accept or reject each generated menu.

Two kinds of banks come out of this module:

- candidate: 250 standard + 250 stress menus (candidate_condition field).
- matched_deployment / shifted_deployment: 1,000 paired menus each, sharing
  a base_menu_id and differing only in job deadlines (see
  generate_paired_deployment_scheduling_banks and
  docs/MENU_BANK_DESIGN.md's paired-deployment design).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from rulereveal.generators.common import (
    GenerationAttemptResult,
    derive_seed,
    format_menu_id,
    format_rejected_menu_id,
    format_row_id,
    format_template_id,
    generate_with_oracle_filter,
    make_rng,
    percentile_preserving_remap,
)
from rulereveal.oracle import enumerate_feasible_schedules, reject_for_oracle_ties, summarize_oracle
from rulereveal.schemas import SchedulingDeploymentTemplateDistribution, SchedulingDistribution

DOMAIN = "scheduling"
JOB_ID_PREFIX = "J"


def _assign_setup_families(rng: np.random.Generator, num_jobs: int, num_families: int) -> list[str]:
    """Assign each job a setup family, guaranteeing every family is used at
    least once and (since num_jobs > num_families by construction) at least
    one family ends up with two or more jobs.
    """
    labels = [f"FAM{i + 1}" for i in range(num_families)]
    assignment = list(labels)
    remaining = num_jobs - num_families
    if remaining > 0:
        extra = rng.integers(0, num_families, size=remaining)
        assignment.extend(labels[i] for i in extra)
    rng.shuffle(assignment)
    return assignment


def _structural_rejection_reason(
    processing_times: np.ndarray, capacity: int, max_selected_jobs: int, num_jobs: int
) -> str:
    feasible_singletons = int(np.sum(processing_times <= capacity))
    if feasible_singletons < 2:
        return "insufficient_feasible_singletons"
    cardinality_infeasible = num_jobs > max_selected_jobs
    capacity_infeasible = processing_times.sum() > capacity
    if not (cardinality_infeasible or capacity_infeasible):
        return "no_infeasible_combination"
    return ""


def _draw_shared_menu_fields(
    rng: np.random.Generator, dist: SchedulingDistribution | SchedulingDeploymentTemplateDistribution
) -> dict[str, Any]:
    """Draw every field shared between a candidate menu and a deployment
    template's matched/shifted pair (everything except deadline).
    """
    num_jobs = int(rng.integers(dist.jobs_per_menu[0], dist.jobs_per_menu[1] + 1))
    num_families_sample = int(rng.integers(dist.number_of_setup_families[0], dist.number_of_setup_families[1] + 1))
    num_families = max(2, min(num_families_sample, num_jobs - 1))

    time_capacity = int(rng.integers(dist.time_capacity_range[0], dist.time_capacity_range[1] + 1))

    rewards = rng.integers(dist.reward_range[0], dist.reward_range[1] + 1, size=num_jobs)
    raw_processing_times = rng.integers(dist.processing_time_range[0], dist.processing_time_range[1] + 1, size=num_jobs)
    processing_upper = min(dist.processing_time_range[1], time_capacity)
    processing_times = np.clip(raw_processing_times, dist.processing_time_range[0], processing_upper)
    lateness_penalties = rng.integers(dist.lateness_penalty_range[0], dist.lateness_penalty_range[1] + 1, size=num_jobs)
    setup_families = _assign_setup_families(rng, num_jobs, num_families)
    deadline_percentiles = rng.uniform(0.0, 1.0, size=num_jobs)

    job_ids = [format_row_id(JOB_ID_PREFIX, i + 1) for i in range(num_jobs)]

    return {
        "num_jobs": num_jobs,
        "num_families": num_families,
        "time_capacity": time_capacity,
        "rewards": rewards,
        "processing_times": processing_times,
        "lateness_penalties": lateness_penalties,
        "setup_families": setup_families,
        "job_ids": job_ids,
        "deadline_percentiles": deadline_percentiles,
    }


def _remap_deadlines(percentiles: np.ndarray, target_range: tuple[int, int]) -> np.ndarray:
    raw = np.array([percentile_preserving_remap(p, target_range) for p in percentiles])
    return np.clip(np.round(raw), target_range[0], target_range[1]).astype(int)


def _build_rows(
    menu_id: str, base_menu_id: str, candidate_condition: str, bank: str, bank_menu_index: int,
    generation_seed: int, generator_version: str, shared: dict[str, Any], deadlines: np.ndarray,
    time_capacity: int, max_selected_jobs: int, setup_switch_time: int, setup_switch_penalty: float,
    completion_time_coefficient: float, shift_variable: str,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    job_ids = shared["job_ids"]
    num_jobs = shared["num_jobs"]
    job_rows = [
        {
            "menu_id": menu_id,
            "job_id": job_ids[i],
            "job_index": i + 1,
            "reward": int(shared["rewards"][i]),
            "processing_time": int(shared["processing_times"][i]),
            "setup_family": shared["setup_families"][i],
            "deadline": int(deadlines[i]),
            "lateness_penalty": int(shared["lateness_penalties"][i]),
        }
        for i in range(num_jobs)
    ]

    menu_row = {
        "menu_id": menu_id,
        "domain": DOMAIN,
        "bank": bank,
        "bank_menu_index": bank_menu_index,
        "base_menu_id": base_menu_id,
        "candidate_condition": candidate_condition,
        "generation_seed": generation_seed,
        "generator_version": generator_version,
        "num_jobs": num_jobs,
        "time_capacity": time_capacity,
        "max_selected_jobs": max_selected_jobs,
        "num_setup_families": shared["num_families"],
        "setup_switch_time": setup_switch_time,
        "setup_switch_penalty": setup_switch_penalty,
        "completion_time_coefficient": completion_time_coefficient,
        "shift_variable": shift_variable,
    }
    return menu_row, job_rows


def _oracle_reject_reason(
    job_ids: list[str], rewards: np.ndarray, processing_times: np.ndarray, setup_families: list[str],
    deadlines: np.ndarray, lateness_penalties: np.ndarray, time_capacity: int, max_selected_jobs: int,
    setup_switch_time: int, setup_switch_penalty: float, completion_time_coefficient: float,
    min_feasible_actions: int, tie_count_threshold: int, tie_fraction_threshold: float,
):
    actions = enumerate_feasible_schedules(
        job_ids, list(rewards), list(processing_times), setup_families, list(deadlines),
        list(lateness_penalties), time_capacity, max_selected_jobs, setup_switch_time,
        setup_switch_penalty, completion_time_coefficient,
    )
    summary = summarize_oracle(actions)

    if summary.feasible_action_count < min_feasible_actions:
        return summary, "insufficient_feasible_actions"
    if summary.utility_range <= 0:
        return summary, "zero_utility_variation"
    if reject_for_oracle_ties(summary.oracle_tie_count, summary.feasible_action_count, tie_count_threshold, tie_fraction_threshold):
        return summary, "oracle_tie_filter"
    return summary, ""


def _summary_row(domain, bank, menu_id, base_menu_id, candidate_condition, summary, reason, generator_version):
    return {
        "domain": domain, "bank": bank, "menu_id": menu_id, "base_menu_id": base_menu_id,
        "candidate_condition": candidate_condition,
        "feasible_action_count": summary.feasible_action_count if summary else 0,
        "oracle_action_id": summary.oracle_action_id if summary else "",
        "oracle_action_size": summary.oracle_action_size if summary else 0,
        "best_feasible_utility": summary.best_feasible_utility if summary else 0.0,
        "worst_feasible_utility": summary.worst_feasible_utility if summary else 0.0,
        "utility_range": summary.utility_range if summary else 0.0,
        "oracle_tie_count": summary.oracle_tie_count if summary else 0,
        "oracle_tie_fraction": summary.oracle_tie_fraction if summary else 0.0,
        "accepted": reason == "",
        "rejection_reason": reason,
        "generator_version": generator_version,
    }


def generate_candidate_scheduling_bank(
    standard_dist: SchedulingDistribution, stress_dist: SchedulingDistribution,
    num_standard: int, num_stress: int, root_seed: int, generator_version: str,
    oracle_tie_count_threshold: int, oracle_tie_fraction_threshold: float,
    min_feasible_actions: int, max_generation_attempts_per_menu: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Generate the candidate scheduling bank: num_standard menus under
    standard_dist followed by num_stress menus under stress_dist.

    Returns (menus_df, jobs_df, menu_summary_df, generation_seed).
    """
    generation_seed = derive_seed(root_seed, DOMAIN, "candidate")
    rng = make_rng(generation_seed)

    menu_rows, job_rows, summary_rows = [], [], []
    bank_menu_index = 0
    attempt_counter = 0

    for condition, dist, count in (("standard", standard_dist, num_standard), ("stress", stress_dist, num_stress)):
        for _ in range(count):
            bank_menu_index += 1

            def attempt_fn(condition=condition, dist=dist, bank_menu_index=bank_menu_index) -> GenerationAttemptResult:
                nonlocal attempt_counter
                attempt_counter += 1
                shared = _draw_shared_menu_fields(rng, dist)
                capacity = shared["time_capacity"]
                if dist.processing_time_range[0] > capacity:
                    reason = "processing_time_exceeds_capacity"
                else:
                    reason = _structural_rejection_reason(
                        shared["processing_times"], capacity, dist.max_selected_jobs, shared["num_jobs"]
                    )
                deadlines = _remap_deadlines(shared["deadline_percentiles"], dist.deadline_range)

                # Placeholder ID while the accept/reject decision (structural
                # AND oracle) is still pending -- see the equivalent comment
                # in generate_candidate_subset_bank for why the final
                # menu_id must not be assigned any earlier.
                menu_row, jobs = _build_rows(
                    "PENDING", "", condition, "candidate", bank_menu_index, generation_seed, generator_version,
                    shared, deadlines, capacity, dist.max_selected_jobs, dist.setup_switch_time,
                    dist.setup_switch_penalty, dist.completion_time_coefficient, dist.shift_variable,
                )

                summary = None
                if not reason:
                    summary, reason = _oracle_reject_reason(
                        shared["job_ids"], shared["rewards"], shared["processing_times"], shared["setup_families"],
                        deadlines, shared["lateness_penalties"], capacity, dist.max_selected_jobs,
                        dist.setup_switch_time, dist.setup_switch_penalty, dist.completion_time_coefficient,
                        min_feasible_actions, oracle_tie_count_threshold, oracle_tie_fraction_threshold,
                    )

                menu_id = (
                    format_menu_id(DOMAIN, "candidate", bank_menu_index)
                    if not reason
                    else format_rejected_menu_id(DOMAIN, "candidate", attempt_counter)
                )
                menu_row["menu_id"] = menu_id
                for row in jobs:
                    row["menu_id"] = menu_id

                summary_row = _summary_row(DOMAIN, "candidate", menu_id, "", condition, summary, reason, generator_version)
                return GenerationAttemptResult(accepted=reason == "", rejection_reason=reason, summary_row=summary_row, payload=(menu_row, jobs))

            accepted, attempts = generate_with_oracle_filter(
                attempt_fn, max_generation_attempts_per_menu,
                f"scheduling/candidate menu {bank_menu_index} ({condition})",
            )
            summary_rows.extend(a.summary_row for a in attempts)
            menu_row, jobs = accepted.payload
            menu_rows.append(menu_row)
            job_rows.extend(jobs)

    menus_df = pd.DataFrame(menu_rows)
    jobs_df = pd.DataFrame(job_rows)
    summary_df = pd.DataFrame(summary_rows)
    return menus_df, jobs_df, summary_df, generation_seed


def generate_paired_deployment_scheduling_banks(
    dist: SchedulingDeploymentTemplateDistribution, num_templates: int, root_seed: int, generator_version: str,
    oracle_tie_count_threshold: int, oracle_tie_fraction_threshold: float,
    min_feasible_actions: int, max_generation_attempts_per_menu: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int, int]:
    """Generate num_templates paired matched/shifted scheduling deployment menus.

    Every field is shared between the matched and shifted version of a
    template except deadline (drawn once as a percentile per job, then
    mapped independently into dist.matched_deadline_range /
    dist.shifted_deadline_range).

    Returns (matched_menus_df, matched_jobs_df, shifted_menus_df,
    shifted_jobs_df, menu_summary_df, matched_generation_seed,
    shifted_generation_seed).
    """
    generation_seed = derive_seed(root_seed, DOMAIN, "deployment_template")
    rng = make_rng(generation_seed)

    matched_rows, matched_jobs = [], []
    shifted_rows, shifted_jobs = [], []
    summary_rows = []
    attempt_counter = 0

    for template_index in range(1, num_templates + 1):

        def attempt_fn(template_index=template_index) -> GenerationAttemptResult:
            nonlocal attempt_counter
            attempt_counter += 1
            shared = _draw_shared_menu_fields(rng, dist)
            capacity = shared["time_capacity"]
            base_menu_id = format_template_id(DOMAIN, template_index)

            if dist.processing_time_range[0] > capacity:
                reason = "processing_time_exceeds_capacity"
            else:
                reason = _structural_rejection_reason(
                    shared["processing_times"], capacity, dist.max_selected_jobs, shared["num_jobs"]
                )

            matched_deadlines = _remap_deadlines(shared["deadline_percentiles"], dist.matched_deadline_range)
            shifted_deadlines = _remap_deadlines(shared["deadline_percentiles"], dist.shifted_deadline_range)

            # Placeholder IDs while the accept/reject decision (structural
            # AND oracle, for both matched and shifted) is still pending --
            # see the equivalent comment in generate_candidate_subset_bank
            # for why the final menu_id must not be assigned any earlier.
            matched_menu_row, m_jobs = _build_rows(
                "PENDING", base_menu_id, "", "matched_deployment", template_index, generation_seed,
                generator_version, shared, matched_deadlines, capacity, dist.max_selected_jobs,
                dist.setup_switch_time, dist.setup_switch_penalty, dist.completion_time_coefficient, "none",
            )
            shifted_menu_row, s_jobs = _build_rows(
                "PENDING", base_menu_id, "", "shifted_deployment", template_index, generation_seed,
                generator_version, shared, shifted_deadlines, capacity, dist.max_selected_jobs,
                dist.setup_switch_time, dist.setup_switch_penalty, dist.completion_time_coefficient, "deadline",
            )

            matched_summary = shifted_summary = None
            if not reason:
                matched_summary, reason_m = _oracle_reject_reason(
                    shared["job_ids"], shared["rewards"], shared["processing_times"], shared["setup_families"],
                    matched_deadlines, shared["lateness_penalties"], capacity, dist.max_selected_jobs,
                    dist.setup_switch_time, dist.setup_switch_penalty, dist.completion_time_coefficient,
                    min_feasible_actions, oracle_tie_count_threshold, oracle_tie_fraction_threshold,
                )
                shifted_summary, reason_s = _oracle_reject_reason(
                    shared["job_ids"], shared["rewards"], shared["processing_times"], shared["setup_families"],
                    shifted_deadlines, shared["lateness_penalties"], capacity, dist.max_selected_jobs,
                    dist.setup_switch_time, dist.setup_switch_penalty, dist.completion_time_coefficient,
                    min_feasible_actions, oracle_tie_count_threshold, oracle_tie_fraction_threshold,
                )
                reason = reason_m or reason_s

            if reason:
                matched_menu_id = format_rejected_menu_id(DOMAIN, "matched_deployment", attempt_counter)
                shifted_menu_id = format_rejected_menu_id(DOMAIN, "shifted_deployment", attempt_counter)
            else:
                matched_menu_id = format_menu_id(DOMAIN, "matched_deployment", template_index)
                shifted_menu_id = format_menu_id(DOMAIN, "shifted_deployment", template_index)
            matched_menu_row["menu_id"] = matched_menu_id
            shifted_menu_row["menu_id"] = shifted_menu_id
            for row in m_jobs:
                row["menu_id"] = matched_menu_id
            for row in s_jobs:
                row["menu_id"] = shifted_menu_id

            summary_row_pair = [
                _summary_row(DOMAIN, "matched_deployment", matched_menu_id, base_menu_id, "", matched_summary, reason, generator_version),
                _summary_row(DOMAIN, "shifted_deployment", shifted_menu_id, base_menu_id, "", shifted_summary, reason, generator_version),
            ]
            return GenerationAttemptResult(
                accepted=reason == "", rejection_reason=reason, summary_row=summary_row_pair,
                payload=(matched_menu_row, m_jobs, shifted_menu_row, s_jobs),
            )

        accepted, attempts = generate_with_oracle_filter(
            attempt_fn, max_generation_attempts_per_menu, f"scheduling deployment template {template_index}",
        )
        for a in attempts:
            summary_rows.extend(a.summary_row)
        m_row, m_jb, s_row, s_jb = accepted.payload
        matched_rows.append(m_row)
        matched_jobs.extend(m_jb)
        shifted_rows.append(s_row)
        shifted_jobs.extend(s_jb)

    matched_menus_df = pd.DataFrame(matched_rows)
    matched_jobs_df = pd.DataFrame(matched_jobs)
    shifted_menus_df = pd.DataFrame(shifted_rows)
    shifted_jobs_df = pd.DataFrame(shifted_jobs)
    summary_df = pd.DataFrame(summary_rows)
    return (
        matched_menus_df, matched_jobs_df, shifted_menus_df, shifted_jobs_df,
        summary_df, generation_seed, generation_seed,
    )
