"""Tests for rulereveal.scaling_study: the direct-vs-lazy RuleReveal
runtime/scaling comparison (Work Packet J6).
"""

from __future__ import annotations

import numpy as np
import pytest

from rulereveal.scaling_study import (
    BUDGETS,
    CANDIDATE_MENU_COUNTS,
    REFERENCE_AGENT_COUNTS,
    compact_main_paper_table,
    run_one_scaling_point,
    run_scaling_study,
)


def _toy_candidate_actions(num_agents=20, num_menus=40, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, 5, size=(num_agents, num_menus)).astype(float)


def test_run_one_scaling_point_direct_and_lazy_agree_on_the_selected_suite():
    actions = _toy_candidate_actions()
    point = run_one_scaling_point(actions, num_reference_agents=10, num_candidate_menus=20, budget=4, seed=1)
    assert point.direct_selected_menu_indices == point.lazy_selected_menu_indices
    assert point.objective_agreement is True


def test_run_one_scaling_point_records_required_fields():
    actions = _toy_candidate_actions()
    point = run_one_scaling_point(actions, num_reference_agents=10, num_candidate_menus=20, budget=4, seed=2)
    assert point.direct_wall_clock_seconds >= 0.0
    assert point.lazy_wall_clock_seconds >= 0.0
    assert point.direct_marginal_evaluations > 0
    assert point.lazy_marginal_evaluations > 0
    # Direct greedy evaluates EVERY remaining candidate at every step --
    # lazy is an acceleration, so it must never evaluate MORE than direct.
    assert point.lazy_marginal_evaluations <= point.direct_marginal_evaluations
    assert len(point.subsample_id) == 16
    assert len(point.agent_indices) == 10
    assert len(point.menu_indices) == 20


def test_deterministic_subsample_id_is_reproducible():
    actions = _toy_candidate_actions()
    a = run_one_scaling_point(actions, num_reference_agents=10, num_candidate_menus=20, budget=4, seed=7)
    b = run_one_scaling_point(actions, num_reference_agents=10, num_candidate_menus=20, budget=4, seed=7)
    assert a.subsample_id == b.subsample_id
    assert a.agent_indices == b.agent_indices
    assert a.menu_indices == b.menu_indices
    assert a.direct_selected_menu_indices == b.direct_selected_menu_indices


def test_different_seeds_give_different_subsamples():
    actions = _toy_candidate_actions()
    a = run_one_scaling_point(actions, num_reference_agents=10, num_candidate_menus=20, budget=4, seed=1)
    b = run_one_scaling_point(actions, num_reference_agents=10, num_candidate_menus=20, budget=4, seed=99)
    assert a.subsample_id != b.subsample_id


def test_direct_marginal_evaluations_matches_closed_form_sum():
    """Direct greedy evaluates every remaining candidate at every step it
    actually runs: one pass per selected menu, plus one final pass if it
    stopped early on zero marginal gain (the pass that DISCOVERED there
    was nothing left worth selecting) rather than exhausting the budget."""
    actions = _toy_candidate_actions(num_agents=15, num_menus=30)
    num_menus, budget = 20, 4
    point = run_one_scaling_point(actions, num_reference_agents=8, num_candidate_menus=num_menus, budget=budget, seed=3)
    num_selected = len(point.direct_selected_menu_indices)
    extra_pass = 1 if num_selected < budget else 0
    expected = sum(num_menus - i for i in range(num_selected + extra_pass))
    assert point.direct_marginal_evaluations == expected


def test_run_scaling_study_covers_the_full_grid_by_default():
    actions = _toy_candidate_actions(num_agents=130, num_menus=60)
    result = run_scaling_study(
        actions, reference_agent_counts=(5, 10), candidate_menu_counts=(10, 20), budgets=(2, 3), seed=0,
    )
    assert len(result.grid) == 2 * 2 * 2
    assert result.hardware
    assert result.software_environment.get("python_version")


def test_scaling_grid_module_defaults_match_work_packet_j6():
    assert REFERENCE_AGENT_COUNTS == (32, 64, 122)
    assert CANDIDATE_MENU_COUNTS == (100, 250, 500)
    assert BUDGETS == (4, 8, 16)


def test_compact_main_paper_table_uses_only_the_largest_agent_count():
    actions = _toy_candidate_actions(num_agents=130, num_menus=60)
    result = run_scaling_study(
        actions, reference_agent_counts=(5, 10), candidate_menu_counts=(10, 20), budgets=(2,), seed=0,
    )
    table = compact_main_paper_table(result)
    # 2 menu counts x 1 budget, at the single largest agent count (10).
    assert len(table) == 2
    assert all(row["num_candidate_menus"] in (10, 20) for row in table)
    # Every cell at agent_count=5 must be excluded from the compact table
    # (still present in result.grid for the supplement, never discarded).
    assert len(result.grid) == 2 * 2 * 1
    assert len(table) < len(result.grid)
