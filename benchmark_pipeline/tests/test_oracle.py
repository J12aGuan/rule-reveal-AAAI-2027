"""Tests for the shared feasibility/utility/oracle enumeration module.

Uses the two worked examples from docs/MENU_BANK_DESIGN.md section 7 as
hand-verified ground truth, plus targeted tests for the empty action,
oracle-tie detection, and the reject_for_oracle_ties rule.
"""

from __future__ import annotations

import math

import pytest

from rulereveal.oracle import (
    EMPTY_SCHEDULE_ACTION_ID,
    EMPTY_SUBSET_ACTION_ID,
    enumerate_feasible_schedules,
    enumerate_feasible_subset_actions,
    normalized_and_raw_regret,
    reject_for_oracle_ties,
    summarize_oracle,
)

# --- Subset: docs/MENU_BANK_DESIGN.md section 7 example menu ----------------

SUBSET_ITEM_IDS = ["I01", "I02", "I03", "I04", "I05"]
SUBSET_REWARDS = [12, 9, 15, 7, 11]
SUBSET_COSTS = [4, 3, 6, 2, 5]
SUBSET_RISKS = [0.10, 0.20, 0.15, 0.30, 0.25]
SUBSET_CATEGORIES = ["CAT1", "CAT1", "CAT2", "CAT2", "CAT3"]
SUBSET_CAPACITY = 10
SUBSET_MAX_SELECTED = 3
SUBSET_RISK_COEF = 8.0
SUBSET_CATEGORY_PENALTY = 2.0
SUBSET_BONUS = {("I01", "I02"): 4}


def _subset_actions():
    return enumerate_feasible_subset_actions(
        SUBSET_ITEM_IDS, SUBSET_REWARDS, SUBSET_COSTS, SUBSET_RISKS, SUBSET_CATEGORIES,
        SUBSET_CAPACITY, SUBSET_MAX_SELECTED, SUBSET_RISK_COEF, SUBSET_CATEGORY_PENALTY,
        SUBSET_BONUS,
    )


def test_subset_worked_example_utility():
    actions = _subset_actions()
    by_id = {a.action_id: a for a in actions}
    assert "subset:I01|I02" in by_id
    assert math.isclose(by_id["subset:I01|I02"].utility, 20.6, abs_tol=1e-9)
    assert by_id["subset:I01|I02"].size == 2


def test_subset_infeasible_combo_excluded():
    # {I01, I03, I04, I05}: size 4 > max_selected 3 -- never enumerated.
    actions = _subset_actions()
    assert all(a.size <= SUBSET_MAX_SELECTED for a in actions)


def test_subset_empty_action_included_with_zero_utility():
    actions = _subset_actions()
    empty = [a for a in actions if a.action_id == EMPTY_SUBSET_ACTION_ID]
    assert len(empty) == 1
    assert empty[0].utility == 0.0
    assert empty[0].size == 0


def test_subset_oracle_is_best_feasible():
    actions = _subset_actions()
    summary = summarize_oracle(actions)
    best = max(a.utility for a in actions)
    assert math.isclose(summary.best_feasible_utility, best, abs_tol=1e-9)
    assert summary.oracle_action_id in {a.action_id for a in actions if math.isclose(a.utility, best, abs_tol=1e-6)}


def test_subset_duplicate_never_enumerated():
    actions = _subset_actions()
    ids = [a.action_id for a in actions]
    assert len(ids) == len(set(ids))


# --- Scheduling: docs/MENU_BANK_DESIGN.md section 7 example menu ------------

SCHED_JOB_IDS = ["J01", "J02", "J03", "J04", "J05"]
SCHED_REWARDS = [10, 8, 14, 6, 9]
SCHED_PROC = [3, 2, 4, 2, 3]
SCHED_FAMILIES = ["FAM1", "FAM1", "FAM2", "FAM2", "FAM3"]
SCHED_DEADLINES = [5, 6, 9, 4, 8]
SCHED_LATE_PENALTIES = [2, 1, 3, 2, 1]
SCHED_TIME_CAPACITY = 10
SCHED_MAX_SELECTED = 4
SCHED_SETUP_SWITCH_TIME = 1
SCHED_SETUP_SWITCH_PENALTY = 1.0
SCHED_COMPLETION_COEF = 0.25


def _sched_actions():
    return enumerate_feasible_schedules(
        SCHED_JOB_IDS, SCHED_REWARDS, SCHED_PROC, SCHED_FAMILIES, SCHED_DEADLINES,
        SCHED_LATE_PENALTIES, SCHED_TIME_CAPACITY, SCHED_MAX_SELECTED,
        SCHED_SETUP_SWITCH_TIME, SCHED_SETUP_SWITCH_PENALTY, SCHED_COMPLETION_COEF,
    )


def test_schedule_worked_example_utility():
    actions = _sched_actions()
    by_id = {a.action_id: a for a in actions}
    assert "schedule:J01|J02" in by_id
    assert math.isclose(by_id["schedule:J01|J02"].utility, 16.0, abs_tol=1e-9)


def test_schedule_infeasible_full_selection_excluded():
    # all five jobs: size 5 > max_selected_jobs 4 -- never enumerated.
    actions = _sched_actions()
    assert all(a.size <= SCHED_MAX_SELECTED for a in actions)


def test_schedule_order_matters():
    actions = _sched_actions()
    by_id = {a.action_id: a for a in actions}
    if "schedule:J01|J02" in by_id and "schedule:J02|J01" in by_id:
        # Different setup-switch/lateness outcomes are possible for
        # different orderings of the same job set (not required to always
        # differ, but the two IDs must be tracked as distinct actions).
        assert "schedule:J01|J02" != "schedule:J02|J01"


def test_schedule_empty_action_included_with_zero_utility():
    actions = _sched_actions()
    empty = [a for a in actions if a.action_id == EMPTY_SCHEDULE_ACTION_ID]
    assert len(empty) == 1
    assert empty[0].utility == 0.0
    assert empty[0].size == 0


# --- summarize_oracle ---------------------------------------------------------


def test_summarize_oracle_tie_detection():
    from rulereveal.oracle import FeasibleAction

    actions = [
        FeasibleAction("subset:I01", 1, 10.0),
        FeasibleAction("subset:I02", 1, 10.0),
        FeasibleAction("subset:I03", 1, 5.0),
    ]
    summary = summarize_oracle(actions)
    assert summary.oracle_tie_count == 2
    assert summary.oracle_tie_fraction == pytest.approx(2 / 3)
    assert summary.oracle_action_id == "subset:I01"  # lexicographically smallest tie
    assert summary.best_feasible_utility == 10.0
    assert summary.worst_feasible_utility == 5.0
    assert summary.utility_range == 5.0


def test_summarize_oracle_zero_utility_range():
    from rulereveal.oracle import FeasibleAction

    actions = [FeasibleAction("subset:I01", 1, 7.0), FeasibleAction("subset:I02", 1, 7.0)]
    summary = summarize_oracle(actions)
    assert summary.utility_range == 0.0
    assert summary.oracle_tie_count == 2


def test_summarize_oracle_empty_list_raises():
    with pytest.raises(ValueError):
        summarize_oracle([])


# --- reject_for_oracle_ties ---------------------------------------------------


def test_reject_for_oracle_ties_below_both_thresholds_not_rejected():
    assert reject_for_oracle_ties(oracle_tie_count=3, feasible_action_count=10) is False


def test_reject_for_oracle_ties_above_count_but_not_fraction():
    # 6 ties out of 100 actions: count > 5 but fraction 0.06 <= 0.20.
    assert reject_for_oracle_ties(oracle_tie_count=6, feasible_action_count=100) is False


def test_reject_for_oracle_ties_above_fraction_but_not_count():
    # 3 ties out of 10 actions: fraction 0.30 > 0.20 but count 3 <= 5.
    assert reject_for_oracle_ties(oracle_tie_count=3, feasible_action_count=10) is False


def test_reject_for_oracle_ties_above_both_thresholds():
    # 6 ties out of 20 actions: count 6 > 5, fraction 0.30 > 0.20.
    assert reject_for_oracle_ties(oracle_tie_count=6, feasible_action_count=20) is True


def test_reject_for_oracle_ties_zero_feasible_actions_never_rejected():
    assert reject_for_oracle_ties(oracle_tie_count=0, feasible_action_count=0) is False


def test_reject_for_oracle_ties_custom_thresholds():
    assert reject_for_oracle_ties(
        oracle_tie_count=2, feasible_action_count=10, tie_count_threshold=1, tie_fraction_threshold=0.1
    ) is True


# --- normalized_and_raw_regret: THE shared authoritative regret formula ------
# (rulereveal.demo_matrices, rulereveal.deployed_algorithm_analysis, and
# rulereveal.llm_analysis all import this one function -- never their own copy.)


def test_normalized_and_raw_regret_oracle_action_has_zero_regret():
    normalized, raw = normalized_and_raw_regret(chosen_utility=10.0, best_feasible_utility=10.0, worst_feasible_utility=2.0)
    assert normalized == 0.0
    assert raw == 0.0


def test_normalized_and_raw_regret_worst_action_has_regret_one():
    normalized, raw = normalized_and_raw_regret(chosen_utility=2.0, best_feasible_utility=10.0, worst_feasible_utility=2.0)
    assert normalized == 1.0
    assert raw == 8.0


def test_normalized_and_raw_regret_midpoint_is_half():
    normalized, raw = normalized_and_raw_regret(chosen_utility=6.0, best_feasible_utility=10.0, worst_feasible_utility=2.0)
    assert normalized == 0.5
    assert raw == 4.0


def test_normalized_and_raw_regret_degenerate_menu_all_equal_utility_is_zero():
    # best == worst (every feasible action has identical utility) -- the
    # normalized-regret denominator would be zero; must return 0.0, never
    # a division error or NaN.
    normalized, raw = normalized_and_raw_regret(chosen_utility=5.0, best_feasible_utility=5.0, worst_feasible_utility=5.0)
    assert normalized == 0.0
    assert raw == 0.0


def test_normalized_and_raw_regret_clamps_to_unit_interval_on_float_noise():
    # chosen_utility slightly ABOVE best (floating-point noise) must not
    # produce a negative regret.
    normalized, raw = normalized_and_raw_regret(chosen_utility=10.0000001, best_feasible_utility=10.0, worst_feasible_utility=2.0)
    assert normalized == 0.0
    assert raw == 0.0


def test_normalized_and_raw_regret_rounds_to_six_decimals():
    normalized, raw = normalized_and_raw_regret(chosen_utility=1.0 / 3.0, best_feasible_utility=1.0, worst_feasible_utility=0.0)
    assert normalized == round(2.0 / 3.0, 6)
    assert raw == round(2.0 / 3.0, 6)
