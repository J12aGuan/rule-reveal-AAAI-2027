"""Shared canonical feasibility/utility/oracle enumeration for one menu.

This is the single implementation of "what are the feasible actions on this
menu, and what utility does each get" used by:

- the menu-bank generators (to enforce feasibility guarantees, apply the
  oracle-tie rejection filter, and write menu_summary.csv), and
- (in the future) the matrix producer's exact-regret evaluator, which must compute
  regret against the *same* best/worst feasible utility this module would
  compute -- so it imports this module rather than re-deriving the utility
  formulas, preventing drift between "what the generator thinks is optimal"
  and "what the evaluator thinks is optimal".

Utility formulas match docs/MENU_BANK_DESIGN.md section 5 exactly. This
module only enumerates and scores actions for one already-generated menu; it
never generates menu content itself (see rulereveal.generators.*) and never
touches deployment/candidate distinctions (a menu is just its rows).

Menu sizes here are always small (<=8 items/jobs, max_selected small), so
brute-force enumeration is deliberate and exact -- there is no
approximation, sampling, or heuristic search anywhere in this module.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

from rulereveal.action_canonicalization import (
    RESERVED_EMPTY_ACTION_IDS,
    canonicalize_scheduling_action,
    canonicalize_subset_action,
)

# Utility-comparison tolerance: inputs are integers or values rounded to a
# small fixed number of decimals (see generators.common.round_stable), and
# utility is a sum/difference of a bounded number of such terms, so two
# "equal" utilities can differ only by floating-point round-off, never by a
# meaningful amount. This tolerance is for float comparison only, never used
# to fuzzily accept a materially different value.
UTILITY_TIE_TOLERANCE = 1e-6

# Sentinel action IDs for the empty (zero-item) action, which is a feasible
# action per docs/MENU_BANK_DESIGN.md ("empty subset/schedule technically
# valid"). These are the same reserved strings action_canonicalization's
# validate_canonical_action accepts (RESERVED_EMPTY_ACTION_IDS) -- a real
# agent may legitimately choose them, and they are a valid, exported
# the matrix producer-facing action, not merely an internal oracle bookkeeping value.
EMPTY_SUBSET_ACTION_ID = RESERVED_EMPTY_ACTION_IDS["subset"]
EMPTY_SCHEDULE_ACTION_ID = RESERVED_EMPTY_ACTION_IDS["scheduling"]


@dataclass(frozen=True)
class FeasibleAction:
    """One feasible action for one menu: its canonical ID, size, and utility."""

    action_id: str
    size: int
    utility: float


@dataclass(frozen=True)
class OracleSummary:
    """The ten oracle/feasibility fields recorded per menu in menu_summary.csv."""

    feasible_action_count: int
    oracle_action_id: str
    oracle_action_size: int
    best_feasible_utility: float
    worst_feasible_utility: float
    utility_range: float
    oracle_tie_count: int
    oracle_tie_fraction: float


def _subset_utility(
    selected_idx: tuple[int, ...],
    rewards: list[float],
    risks: list[float],
    categories: list[str],
    risk_coefficient: float,
    category_overlap_penalty: float,
    complementarity_bonus: dict[tuple[str, str], float],
    item_ids: list[str],
) -> float:
    total_reward = sum(rewards[i] for i in selected_idx)
    total_risk = sum(risks[i] for i in selected_idx)

    total_bonus = 0.0
    selected_ids = [item_ids[i] for i in selected_idx]
    for id_a, id_b in itertools.combinations(sorted(selected_ids), 2):
        total_bonus += complementarity_bonus.get((id_a, id_b), 0.0)

    cat_counts: dict[str, int] = {}
    for i in selected_idx:
        cat_counts[categories[i]] = cat_counts.get(categories[i], 0) + 1
    total_overlap = sum(max(0, count - 1) for count in cat_counts.values())

    return (
        total_reward
        + total_bonus
        - risk_coefficient * total_risk
        - category_overlap_penalty * total_overlap
    )


def enumerate_feasible_subset_actions(
    item_ids: list[str],
    rewards: list[float],
    costs: list[float],
    risks: list[float],
    categories: list[str],
    capacity: float,
    max_selected: int,
    risk_coefficient: float,
    category_overlap_penalty: float,
    complementarity_bonus: dict[tuple[str, str], float],
) -> list[FeasibleAction]:
    """Enumerate every feasible subset action for one subset menu, with utility.

    complementarity_bonus maps (item_id_1, item_id_2) with item_id_1 <
    item_id_2 (canonical pair order, matching complementarities.csv) to its
    bonus. Includes the empty selection (utility 0, EMPTY_SUBSET_ACTION_ID)
    as a feasible action, matching "empty subset technically valid" in
    docs/MENU_BANK_DESIGN.md. Feasible: total cost <= capacity, size <=
    max_selected, no repeated item (enumeration never repeats an item by
    construction).
    """
    n = len(item_ids)
    results: list[FeasibleAction] = [FeasibleAction(EMPTY_SUBSET_ACTION_ID, 0, 0.0)]

    for size in range(1, min(n, max_selected) + 1):
        for combo in itertools.combinations(range(n), size):
            if sum(costs[i] for i in combo) > capacity:
                continue
            utility = _subset_utility(
                combo, rewards, risks, categories, risk_coefficient,
                category_overlap_penalty, complementarity_bonus, item_ids,
            )
            action_id = canonicalize_subset_action([item_ids[i] for i in combo])
            results.append(FeasibleAction(action_id, size, utility))

    return results


def _schedule_utility(
    order_idx: tuple[int, ...],
    rewards: list[float],
    processing_times: list[float],
    setup_families: list[str],
    deadlines: list[float],
    lateness_penalties: list[float],
    setup_switch_time: float,
    setup_switch_penalty: float,
    completion_time_coefficient: float,
) -> tuple[float, float]:
    """Returns (utility, total_time_including_setup_switches)."""
    total_reward = 0.0
    total_lateness_cost = 0.0
    total_completion_time = 0.0
    num_switches = 0
    elapsed = 0.0
    prev_family: str | None = None

    for i in order_idx:
        if prev_family is not None and setup_families[i] != prev_family:
            elapsed += setup_switch_time
            num_switches += 1
        elapsed += processing_times[i]
        prev_family = setup_families[i]

        total_reward += rewards[i]
        lateness = max(0.0, elapsed - deadlines[i])
        total_lateness_cost += lateness * lateness_penalties[i]
        total_completion_time += elapsed

    utility = (
        total_reward
        - total_lateness_cost
        - setup_switch_penalty * num_switches
        - completion_time_coefficient * total_completion_time
    )
    return utility, elapsed


def enumerate_feasible_schedules(
    job_ids: list[str],
    rewards: list[float],
    processing_times: list[float],
    setup_families: list[str],
    deadlines: list[float],
    lateness_penalties: list[float],
    time_capacity: float,
    max_selected_jobs: int,
    setup_switch_time: float,
    setup_switch_penalty: float,
    completion_time_coefficient: float,
) -> list[FeasibleAction]:
    """Enumerate every feasible schedule for one scheduling menu, with utility.

    A "schedule" is an ordered sequence of jobs (order matters: it changes
    setup-switch count and completion times, hence lateness and utility).
    Includes the empty schedule (utility 0, EMPTY_SCHEDULE_ACTION_ID) as a
    feasible action. Feasible: no repeated job (enumeration never repeats a
    job by construction), size <= max_selected_jobs, total processing time
    plus setup-switch time <= time_capacity (evaluated per ordering, since
    the number of setup switches -- and hence total time -- depends on
    order).
    """
    n = len(job_ids)
    results: list[FeasibleAction] = [FeasibleAction(EMPTY_SCHEDULE_ACTION_ID, 0, 0.0)]

    for size in range(1, min(n, max_selected_jobs) + 1):
        for combo in itertools.combinations(range(n), size):
            for order in itertools.permutations(combo):
                utility, total_time = _schedule_utility(
                    order, rewards, processing_times, setup_families, deadlines,
                    lateness_penalties, setup_switch_time, setup_switch_penalty,
                    completion_time_coefficient,
                )
                if total_time > time_capacity:
                    continue
                action_id = canonicalize_scheduling_action([job_ids[i] for i in order])
                results.append(FeasibleAction(action_id, size, utility))

    return results


def summarize_oracle(feasible_actions: list[FeasibleAction]) -> OracleSummary:
    """Reduce a list of feasible actions to the ten oracle/menu-summary fields.

    Ties are actions within UTILITY_TIE_TOLERANCE of the best utility.
    oracle_action_id is the lexicographically smallest canonical ID among
    tied best actions (a deterministic, reproducible tie-break -- not a
    claim that ties are otherwise meaningfully different).
    """
    if not feasible_actions:
        raise ValueError("cannot summarize an oracle over zero feasible actions")

    utilities = [a.utility for a in feasible_actions]
    best = max(utilities)
    worst = min(utilities)

    tied = sorted(
        (a for a in feasible_actions if abs(a.utility - best) <= UTILITY_TIE_TOLERANCE),
        key=lambda a: a.action_id,
    )
    oracle_action = tied[0]

    return OracleSummary(
        feasible_action_count=len(feasible_actions),
        oracle_action_id=oracle_action.action_id,
        oracle_action_size=oracle_action.size,
        best_feasible_utility=best,
        worst_feasible_utility=worst,
        utility_range=best - worst,
        oracle_tie_count=len(tied),
        oracle_tie_fraction=len(tied) / len(feasible_actions),
    )


def normalized_and_raw_regret(chosen_utility: float, best_feasible_utility: float, worst_feasible_utility: float) -> tuple[float, float]:
    """THE single authoritative oracle-relative-regret formula (see
    docs/MENU_BANK_DESIGN.md section 7 / docs/J2_DATA_CONTRACT.md):

        raw_regret = best_feasible_utility - chosen_utility
        normalized_regret = raw_regret / (best_feasible_utility - worst_feasible_utility)

    normalized_regret is 0 when that denominator is ~0 (a degenerate menu
    where every feasible action has identical utility), and is clamped to
    [0, 1] to absorb floating-point round-off at the boundaries; raw_regret
    is clamped to be nonnegative for the same reason. Both are rounded to 6
    decimals for stable, reproducible output.

    This is the ONE implementation every caller computing regret for an
    agent NOT already supplied by the matrix producer must use -- rulereveal.
    demo_matrices (synthetic/demo agents), rulereveal.deployed_algorithm_
    analysis (the out-of-library deployed-algorithm case study), and
    rulereveal.llm_analysis (the out-of-library LLM case study) all import
    this function rather than each re-deriving the formula, so "the same
    authoritative oracle utilities/formula as the core matrices" is true by
    construction, not by convention. the matrix producer's own real regret.csv is
    never recomputed by this function -- it is only cross-checked against
    it (see rulereveal.j2_data.validate_raw_regret_consistency), using
    this same formula, at a fixed numeric tolerance.
    """
    raw_regret = best_feasible_utility - chosen_utility
    denom = best_feasible_utility - worst_feasible_utility
    normalized = 0.0 if abs(denom) < 1e-9 else raw_regret / denom
    normalized = min(1.0, max(0.0, normalized))
    raw_regret = max(0.0, raw_regret)
    return round(float(normalized), 6), round(float(raw_regret), 6)


def reject_for_oracle_ties(
    oracle_tie_count: int, feasible_action_count: int,
    tie_count_threshold: int = 5, tie_fraction_threshold: float = 0.20,
) -> bool:
    """The reproducible oracle-tie rejection rule from the menu-bank spec.

    True iff oracle_tie_count > tie_count_threshold AND
    oracle_tie_count / feasible_action_count > tie_fraction_threshold.
    Both thresholds are configurable (see SubsetDistribution/
    SchedulingDistribution's oracle_tie_count_threshold /
    oracle_tie_fraction_threshold fields) so they can be tuned once via
    simulation without editing code.
    """
    if feasible_action_count == 0:
        return False
    return (
        oracle_tie_count > tie_count_threshold
        and (oracle_tie_count / feasible_action_count) > tie_fraction_threshold
    )
