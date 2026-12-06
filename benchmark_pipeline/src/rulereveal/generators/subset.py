"""Generator for resource-constrained subset-selection menu banks.

Each menu presents a small set of items with reward, cost, risk, and
category. A future agent will choose a subset of items subject to a
capacity and a maximum-selected-items limit. This module produces the
menus (items + complementarity pairs) and, via rulereveal.oracle, the
oracle/feasibility diagnostics used to accept or reject each generated
menu -- it does not enumerate subsets for any purpose other than that
diagnostic (a future exact evaluator enumerates actions itself, using the
same shared rulereveal.oracle module so it can never drift from what this
generator considered optimal).

Two kinds of banks come out of this module:

- candidate: 250 standard + 250 stress menus (candidate_condition field),
  independently generated (see generate_candidate_subset_bank).
- matched_deployment / shifted_deployment: 1,000 paired menus each, sharing
  a base_menu_id and differing only in item risk (see
  generate_paired_deployment_subset_banks and
  docs/MENU_BANK_DESIGN.md's paired-deployment design).
"""

from __future__ import annotations

import itertools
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
    round_stable,
)
from rulereveal.oracle import enumerate_feasible_subset_actions, reject_for_oracle_ties, summarize_oracle
from rulereveal.schemas import SubsetDeploymentTemplateDistribution, SubsetDistribution

DOMAIN = "subset"
ITEM_ID_PREFIX = "I"
RISK_DECIMALS = 2


def _assign_categories(rng: np.random.Generator, num_items: int, num_categories: int) -> list[str]:
    """Assign each item a category label, guaranteeing every category is used
    at least once and (since num_items > num_categories by construction) at
    least one category ends up with two or more items.
    """
    labels = [f"CAT{i + 1}" for i in range(num_categories)]
    assignment = list(labels)
    remaining = num_items - num_categories
    if remaining > 0:
        extra = rng.integers(0, num_categories, size=remaining)
        assignment.extend(labels[i] for i in extra)
    rng.shuffle(assignment)
    return assignment


def _structural_rejection_reason(costs: np.ndarray, capacity: int, max_selected: int, num_items: int) -> str:
    """Check the two required feasibility properties for a generated menu.

    Returns "" if both hold, else a short machine-readable rejection reason
    (never raises -- structural failure is handled as a rejected generation
    attempt, retried with a fresh draw, not a hard configuration error).
    """
    feasible_singletons = int(np.sum(costs <= capacity))
    if feasible_singletons < 2:
        return "insufficient_feasible_singletons"
    has_cardinality_infeasibility = num_items > max_selected
    has_capacity_infeasibility = False
    if not has_cardinality_infeasibility:
        for size in range(1, min(num_items, max_selected) + 1):
            for combo in itertools.combinations(range(num_items), size):
                if costs[list(combo)].sum() > capacity:
                    has_capacity_infeasibility = True
                    break
            if has_capacity_infeasibility:
                break
    if not (has_cardinality_infeasibility or has_capacity_infeasibility):
        return "no_infeasible_combination"
    return ""


def _draw_shared_menu_fields(rng: np.random.Generator, dist: SubsetDistribution | SubsetDeploymentTemplateDistribution) -> dict[str, Any]:
    """Draw every field shared between a candidate menu and a deployment
    template's matched/shifted pair (everything except risk).
    """
    num_items = int(rng.integers(dist.items_per_menu[0], dist.items_per_menu[1] + 1))
    num_categories_sample = int(rng.integers(dist.number_of_categories[0], dist.number_of_categories[1] + 1))
    num_categories = max(2, min(num_categories_sample, num_items - 1))

    capacity = int(rng.integers(dist.capacity_range[0], dist.capacity_range[1] + 1))

    rewards = rng.integers(dist.reward_range[0], dist.reward_range[1] + 1, size=num_items)
    raw_costs = rng.integers(dist.cost_range[0], dist.cost_range[1] + 1, size=num_items)
    cost_upper = min(dist.cost_range[1], capacity)
    costs = np.clip(raw_costs, dist.cost_range[0], cost_upper)
    categories = _assign_categories(rng, num_items, num_categories)

    item_ids = [format_row_id(ITEM_ID_PREFIX, i + 1) for i in range(num_items)]

    num_pairs_sample = int(
        rng.integers(dist.complementarity_pairs_per_menu[0], dist.complementarity_pairs_per_menu[1] + 1)
    )
    all_pairs = list(itertools.combinations(range(num_items), 2))
    num_pairs = min(num_pairs_sample, len(all_pairs))
    chosen = rng.choice(len(all_pairs), size=num_pairs, replace=False) if num_pairs > 0 else np.array([], dtype=int)
    bonuses = (
        rng.integers(dist.complementarity_bonus_range[0], dist.complementarity_bonus_range[1] + 1, size=num_pairs)
        if num_pairs > 0
        else np.array([], dtype=int)
    )
    risk_percentiles = rng.uniform(0.0, 1.0, size=num_items)

    return {
        "num_items": num_items,
        "num_categories": num_categories,
        "capacity": capacity,
        "rewards": rewards,
        "costs": costs,
        "categories": categories,
        "item_ids": item_ids,
        "all_pairs": all_pairs,
        "chosen_pair_indices": chosen,
        "bonuses": bonuses,
        "num_pairs": num_pairs,
        "risk_percentiles": risk_percentiles,
    }


def _build_rows(
    menu_id: str, base_menu_id: str, candidate_condition: str, bank: str, bank_menu_index: int,
    generation_seed: int, generator_version: str, shared: dict[str, Any], risks: np.ndarray,
    capacity: int, max_selected: int, risk_coefficient: float, category_overlap_penalty: float,
    shift_variable: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    item_ids = shared["item_ids"]
    num_items = shared["num_items"]
    item_rows = [
        {
            "menu_id": menu_id,
            "item_id": item_ids[i],
            "item_index": i + 1,
            "reward": int(shared["rewards"][i]),
            "cost": int(shared["costs"][i]),
            "risk": round_stable(risks[i], RISK_DECIMALS),
            "category": shared["categories"][i],
        }
        for i in range(num_items)
    ]

    comp_rows = []
    for k, pair_idx in enumerate(shared["chosen_pair_indices"]):
        a, b = shared["all_pairs"][pair_idx]
        id_a, id_b = item_ids[a], item_ids[b]
        id_lo, id_hi = (id_a, id_b) if id_a < id_b else (id_b, id_a)
        comp_rows.append(
            {"menu_id": menu_id, "item_id_1": id_lo, "item_id_2": id_hi, "bonus": int(shared["bonuses"][k])}
        )

    menu_row = {
        "menu_id": menu_id,
        "domain": DOMAIN,
        "bank": bank,
        "bank_menu_index": bank_menu_index,
        "base_menu_id": base_menu_id,
        "candidate_condition": candidate_condition,
        "generation_seed": generation_seed,
        "generator_version": generator_version,
        "num_items": num_items,
        "capacity": capacity,
        "max_selected": max_selected,
        "risk_coefficient": risk_coefficient,
        "category_overlap_penalty": category_overlap_penalty,
        "num_categories": shared["num_categories"],
        "num_complementarity_pairs": shared["num_pairs"],
        "shift_variable": shift_variable,
    }
    return menu_row, item_rows, comp_rows


def _oracle_reject_reason(
    item_ids: list[str], rewards: np.ndarray, costs: np.ndarray, risks: np.ndarray, categories: list[str],
    capacity: int, max_selected: int, risk_coefficient: float, category_overlap_penalty: float,
    comp_rows: list[dict[str, Any]], min_feasible_actions: int, tie_count_threshold: int, tie_fraction_threshold: float,
):
    bonus_map = {(r["item_id_1"], r["item_id_2"]): r["bonus"] for r in comp_rows}
    actions = enumerate_feasible_subset_actions(
        item_ids, list(rewards), list(costs), list(risks), categories, capacity, max_selected,
        risk_coefficient, category_overlap_penalty, bonus_map,
    )
    summary = summarize_oracle(actions)

    if summary.feasible_action_count < min_feasible_actions:
        return summary, "insufficient_feasible_actions"
    if summary.utility_range <= 0:
        return summary, "zero_utility_variation"
    if reject_for_oracle_ties(summary.oracle_tie_count, summary.feasible_action_count, tie_count_threshold, tie_fraction_threshold):
        return summary, "oracle_tie_filter"
    return summary, ""


def generate_candidate_subset_bank(
    standard_dist: SubsetDistribution, stress_dist: SubsetDistribution,
    num_standard: int, num_stress: int, root_seed: int, generator_version: str,
    oracle_tie_count_threshold: int, oracle_tie_fraction_threshold: float,
    min_feasible_actions: int, max_generation_attempts_per_menu: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:
    """Generate the candidate subset bank: num_standard menus under
    standard_dist followed by num_stress menus under stress_dist, sharing
    one bank_menu_index sequence (1..num_standard+num_stress) and one RNG
    stream.

    Returns (menus_df, items_df, complementarities_df, menu_summary_df,
    generation_seed). menu_summary_df includes rejected attempts (never
    published in the other three DataFrames).
    """
    generation_seed = derive_seed(root_seed, DOMAIN, "candidate")
    rng = make_rng(generation_seed)

    menu_rows, item_rows, comp_rows, summary_rows = [], [], [], []
    bank_menu_index = 0
    attempt_counter = 0

    for condition, dist, count in (("standard", standard_dist, num_standard), ("stress", stress_dist, num_stress)):
        for _ in range(count):
            bank_menu_index += 1

            def attempt_fn(condition=condition, dist=dist, bank_menu_index=bank_menu_index) -> GenerationAttemptResult:
                nonlocal attempt_counter
                attempt_counter += 1
                shared = _draw_shared_menu_fields(rng, dist)
                capacity = shared["capacity"]
                if dist.cost_range[0] > capacity:
                    reason = "cost_range_exceeds_capacity"
                else:
                    reason = _structural_rejection_reason(shared["costs"], capacity, dist.max_selected, shared["num_items"])
                risks = np.array(
                    [round_stable(percentile_preserving_remap(p, dist.risk_range), RISK_DECIMALS) for p in shared["risk_percentiles"]]
                )

                # Build rows under a placeholder ID first -- the oracle check
                # (below) can still reject this attempt, and the final
                # accepted-format menu_id must never be assigned until the
                # accept/reject decision (structural AND oracle) is final,
                # or a rejected attempt could be mislabeled with an ID that a
                # later accepted attempt at this same bank_menu_index also
                # uses (see menu_summary.csv's uniqueness requirement).
                menu_row, items, comps = _build_rows(
                    "PENDING", "", condition, "candidate", bank_menu_index, generation_seed, generator_version,
                    shared, risks, capacity, dist.max_selected, dist.risk_coefficient, dist.category_overlap_penalty,
                    dist.shift_variable,
                )

                summary = None
                if not reason:
                    summary, reason = _oracle_reject_reason(
                        shared["item_ids"], shared["rewards"], shared["costs"], risks, shared["categories"],
                        capacity, dist.max_selected, dist.risk_coefficient, dist.category_overlap_penalty, comps,
                        min_feasible_actions, oracle_tie_count_threshold, oracle_tie_fraction_threshold,
                    )

                menu_id = (
                    format_menu_id(DOMAIN, "candidate", bank_menu_index)
                    if not reason
                    else format_rejected_menu_id(DOMAIN, "candidate", attempt_counter)
                )
                menu_row["menu_id"] = menu_id
                for row in items:
                    row["menu_id"] = menu_id
                for row in comps:
                    row["menu_id"] = menu_id

                summary_row = {
                    "domain": DOMAIN, "bank": "candidate", "menu_id": menu_id, "base_menu_id": "",
                    "candidate_condition": condition,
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
                return GenerationAttemptResult(accepted=reason == "", rejection_reason=reason, summary_row=summary_row, payload=(menu_row, items, comps))

            accepted, attempts = generate_with_oracle_filter(
                attempt_fn, max_generation_attempts_per_menu,
                f"subset/candidate menu {bank_menu_index} ({condition})",
            )
            summary_rows.extend(a.summary_row for a in attempts)
            menu_row, items, comps = accepted.payload
            menu_rows.append(menu_row)
            item_rows.extend(items)
            comp_rows.extend(comps)

    menus_df = pd.DataFrame(menu_rows)
    items_df = pd.DataFrame(item_rows)
    comps_df = pd.DataFrame(comp_rows, columns=["menu_id", "item_id_1", "item_id_2", "bonus"])
    summary_df = pd.DataFrame(summary_rows)
    return menus_df, items_df, comps_df, summary_df, generation_seed


def generate_paired_deployment_subset_banks(
    dist: SubsetDeploymentTemplateDistribution, num_templates: int, root_seed: int, generator_version: str,
    oracle_tie_count_threshold: int, oracle_tie_fraction_threshold: float,
    min_feasible_actions: int, max_generation_attempts_per_menu: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, int, int]:
    """Generate num_templates paired matched/shifted deployment menus.

    Every field is shared between the matched and shifted version of a
    template except risk (drawn once as a percentile per item, then mapped
    independently into dist.matched_risk_range / dist.shifted_risk_range --
    see rulereveal.generators.common.percentile_preserving_remap). A
    template is rejected (and retried with a fresh draw) if either its
    matched or shifted version would fail the structural or oracle
    acceptance criteria.

    Returns (matched_menus_df, matched_items_df, matched_comps_df,
    shifted_menus_df, shifted_items_df, shifted_comps_df, menu_summary_df,
    matched_generation_seed, shifted_generation_seed). The two generation
    seeds are recorded for provenance/manifest purposes even though a single
    shared RNG stream (derived from a distinct "deployment_template" part)
    drives both versions together.
    """
    generation_seed = derive_seed(root_seed, DOMAIN, "deployment_template")
    rng = make_rng(generation_seed)

    matched_rows, matched_items, matched_comps = [], [], []
    shifted_rows, shifted_items, shifted_comps = [], [], []
    summary_rows = []
    attempt_counter = 0

    for template_index in range(1, num_templates + 1):

        def attempt_fn(template_index=template_index) -> GenerationAttemptResult:
            nonlocal attempt_counter
            attempt_counter += 1
            shared = _draw_shared_menu_fields(rng, dist)
            capacity = shared["capacity"]
            base_menu_id = format_template_id(DOMAIN, template_index)

            if dist.cost_range[0] > capacity:
                reason = "cost_range_exceeds_capacity"
            else:
                reason = _structural_rejection_reason(shared["costs"], capacity, dist.max_selected, shared["num_items"])

            matched_risks = np.array(
                [round_stable(percentile_preserving_remap(p, dist.matched_risk_range), RISK_DECIMALS) for p in shared["risk_percentiles"]]
            )
            shifted_risks = np.array(
                [round_stable(percentile_preserving_remap(p, dist.shifted_risk_range), RISK_DECIMALS) for p in shared["risk_percentiles"]]
            )

            # Placeholder IDs while the accept/reject decision (structural
            # AND oracle, for both matched and shifted) is still pending --
            # see the equivalent comment in generate_candidate_subset_bank
            # for why the final menu_id must not be assigned any earlier.
            matched_menu_row, m_items, m_comps = _build_rows(
                "PENDING", base_menu_id, "", "matched_deployment", template_index, generation_seed,
                generator_version, shared, matched_risks, capacity, dist.max_selected, dist.risk_coefficient,
                dist.category_overlap_penalty, "none",
            )
            shifted_menu_row, s_items, s_comps = _build_rows(
                "PENDING", base_menu_id, "", "shifted_deployment", template_index, generation_seed,
                generator_version, shared, shifted_risks, capacity, dist.max_selected, dist.risk_coefficient,
                dist.category_overlap_penalty, "risk",
            )

            matched_summary = shifted_summary = None
            if not reason:
                matched_summary, reason_m = _oracle_reject_reason(
                    shared["item_ids"], shared["rewards"], shared["costs"], matched_risks, shared["categories"],
                    capacity, dist.max_selected, dist.risk_coefficient, dist.category_overlap_penalty, m_comps,
                    min_feasible_actions, oracle_tie_count_threshold, oracle_tie_fraction_threshold,
                )
                shifted_summary, reason_s = _oracle_reject_reason(
                    shared["item_ids"], shared["rewards"], shared["costs"], shifted_risks, shared["categories"],
                    capacity, dist.max_selected, dist.risk_coefficient, dist.category_overlap_penalty, s_comps,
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
            for row in m_items:
                row["menu_id"] = matched_menu_id
            for row in s_items:
                row["menu_id"] = shifted_menu_id
            for row in m_comps:
                row["menu_id"] = matched_menu_id
            for row in s_comps:
                row["menu_id"] = shifted_menu_id

            def _summary_row(bank, menu_id, summary, r):
                return {
                    "domain": DOMAIN, "bank": bank, "menu_id": menu_id, "base_menu_id": base_menu_id,
                    "candidate_condition": "",
                    "feasible_action_count": summary.feasible_action_count if summary else 0,
                    "oracle_action_id": summary.oracle_action_id if summary else "",
                    "oracle_action_size": summary.oracle_action_size if summary else 0,
                    "best_feasible_utility": summary.best_feasible_utility if summary else 0.0,
                    "worst_feasible_utility": summary.worst_feasible_utility if summary else 0.0,
                    "utility_range": summary.utility_range if summary else 0.0,
                    "oracle_tie_count": summary.oracle_tie_count if summary else 0,
                    "oracle_tie_fraction": summary.oracle_tie_fraction if summary else 0.0,
                    "accepted": r == "",
                    "rejection_reason": r,
                    "generator_version": generator_version,
                }

            summary_row_pair = [
                _summary_row("matched_deployment", matched_menu_id, matched_summary, reason),
                _summary_row("shifted_deployment", shifted_menu_id, shifted_summary, reason),
            ]
            return GenerationAttemptResult(
                accepted=reason == "", rejection_reason=reason, summary_row=summary_row_pair,
                payload=(matched_menu_row, m_items, m_comps, shifted_menu_row, s_items, s_comps),
            )

        accepted, attempts = generate_with_oracle_filter(
            attempt_fn, max_generation_attempts_per_menu, f"subset deployment template {template_index}",
        )
        for a in attempts:
            summary_rows.extend(a.summary_row)
        m_row, m_it, m_cp, s_row, s_it, s_cp = accepted.payload
        matched_rows.append(m_row)
        matched_items.extend(m_it)
        matched_comps.extend(m_cp)
        shifted_rows.append(s_row)
        shifted_items.extend(s_it)
        shifted_comps.extend(s_cp)

    matched_menus_df = pd.DataFrame(matched_rows)
    matched_items_df = pd.DataFrame(matched_items)
    matched_comps_df = pd.DataFrame(matched_comps, columns=["menu_id", "item_id_1", "item_id_2", "bonus"])
    shifted_menus_df = pd.DataFrame(shifted_rows)
    shifted_items_df = pd.DataFrame(shifted_items)
    shifted_comps_df = pd.DataFrame(shifted_comps, columns=["menu_id", "item_id_1", "item_id_2", "bonus"])
    summary_df = pd.DataFrame(summary_rows)
    return (
        matched_menus_df, matched_items_df, matched_comps_df,
        shifted_menus_df, shifted_items_df, shifted_comps_df,
        summary_df, generation_seed, generation_seed,
    )
