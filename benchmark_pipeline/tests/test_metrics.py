"""Tests for rulereveal.metrics: budget-curve construction, plateauing,
redundancy/Jaccard diagnostics, display-point filtering, and bootstrap CIs.
"""

from __future__ import annotations

import pytest

from rulereveal.metrics import (
    DEFAULT_DISPLAY_POINTS,
    average_pairwise_jaccard,
    bootstrap_confidence_interval,
    build_budget_curve,
    display_rows,
    jaccard,
    popcount,
    provisional_weighted_redundancy,
    total_positive_weight,
    unweighted_positive_pair_coverage,
    weighted_coverage_of_bitset,
)


# --- Basic primitives -----------------------------------------------------------


def test_popcount():
    assert popcount(0) == 0
    assert popcount(0b101) == 2
    assert popcount((1 << 100) - 1) == 100


def test_weighted_coverage_of_bitset():
    assert weighted_coverage_of_bitset(0b101, [2.0, 3.0, 5.0]) == pytest.approx(7.0)
    assert weighted_coverage_of_bitset(0, [2.0, 3.0]) == 0.0


def test_total_positive_weight_ignores_nonpositive():
    assert total_positive_weight([1.0, -2.0, 0.0, 3.0]) == pytest.approx(4.0)


def test_unweighted_positive_pair_coverage_ignores_zero_and_negative_weight_bits():
    # bits 0,1,2 set; weight[1] is 0, weight[2] is negative -- only bit 0 counts.
    assert unweighted_positive_pair_coverage(0b111, [5.0, 0.0, -1.0]) == 1


def test_jaccard_identical_and_disjoint_and_empty():
    assert jaccard(0b101, 0b101) == pytest.approx(1.0)
    assert jaccard(0b001, 0b010) == pytest.approx(0.0)
    assert jaccard(0, 0) == 0.0


def test_average_pairwise_jaccard_fewer_than_two_is_zero():
    assert average_pairwise_jaccard([]) == 0.0
    assert average_pairwise_jaccard([0b101]) == 0.0


def test_average_pairwise_jaccard_three_menus():
    # (0b11,0b10): 1/2; (0b11,0b01): 1/2; (0b10,0b01): 0/2=0 -> mean = (0.5+0.5+0)/3
    result = average_pairwise_jaccard([0b11, 0b10, 0b01])
    assert result == pytest.approx((0.5 + 0.5 + 0.0) / 3)


def test_provisional_weighted_redundancy_zero_denominator():
    assert provisional_weighted_redundancy(0.0, 0.0) == 0.0


def test_provisional_weighted_redundancy_no_overlap_is_zero():
    # union weight equals individual sum -> no redundancy.
    assert provisional_weighted_redundancy(10.0, 10.0) == pytest.approx(0.0)


def test_provisional_weighted_redundancy_full_overlap():
    # Two identical menus each covering weight 5: individual sum 10, union 5 -> redundancy 0.5.
    assert provisional_weighted_redundancy(5.0, 10.0) == pytest.approx(0.5)


# --- build_budget_curve -----------------------------------------------------------


def test_budget_curve_zero_budget_row_is_empty():
    coverage = [0b01, 0b10]
    weights = [1.0, 1.0]
    rows = build_budget_curve([0, 1], coverage, weights, budget_max=3)
    row0 = rows[0]
    assert row0.budget == 0
    assert row0.menu_index is None
    assert row0.weighted_pair_coverage == 0.0
    assert row0.residual_weighted_ambiguity == pytest.approx(2.0)


def test_budget_curve_full_coverage_and_length():
    coverage = [0b01, 0b10]
    weights = [1.0, 1.0]
    rows = build_budget_curve([0, 1], coverage, weights, budget_max=5)
    assert len(rows) == 6  # budgets 0..5 inclusive
    assert rows[2].weighted_pair_coverage == pytest.approx(2.0)
    assert rows[2].residual_weighted_ambiguity == pytest.approx(0.0)


def test_budget_curve_plateaus_after_order_exhausted():
    coverage = [0b01, 0b10]
    weights = [1.0, 1.0]
    rows = build_budget_curve([0, 1], coverage, weights, budget_max=5)
    # Budgets 3, 4, 5 must repeat budget 2's covered state, with no new menu.
    for b in (3, 4, 5):
        assert rows[b].menu_index is None
        assert rows[b].menu_id is None
        assert rows[b].weighted_pair_coverage == pytest.approx(rows[2].weighted_pair_coverage)
        assert rows[b].residual_weighted_ambiguity == pytest.approx(rows[2].residual_weighted_ambiguity)


def test_budget_curve_uses_menu_ids_when_given():
    coverage = [0b01, 0b10]
    weights = [1.0, 1.0]
    rows = build_budget_curve([1, 0], coverage, weights, budget_max=2, menu_ids=["MENU-A", "MENU-B"])
    assert rows[1].menu_id == "MENU-B"
    assert rows[2].menu_id == "MENU-A"


def test_budget_curve_uses_str_index_as_menu_id_when_none_given():
    coverage = [0b01]
    weights = [1.0]
    rows = build_budget_curve([0], coverage, weights, budget_max=1)
    assert rows[1].menu_id == "0"


def test_budget_curve_cumulative_matches_incremental_union():
    coverage = [0b001, 0b011, 0b111]
    weights = [1.0, 1.0, 1.0]
    rows = build_budget_curve([0, 1, 2], coverage, weights, budget_max=3)
    assert rows[1].weighted_pair_coverage == pytest.approx(1.0)
    assert rows[2].weighted_pair_coverage == pytest.approx(2.0)  # 0b001 | 0b011 = 0b011
    assert rows[3].weighted_pair_coverage == pytest.approx(3.0)  # union of all three = 0b111


def test_budget_curve_empty_order_all_rows_empty():
    coverage = [0b01, 0b10]
    weights = [1.0, 1.0]
    rows = build_budget_curve([], coverage, weights, budget_max=3)
    assert all(r.menu_index is None for r in rows)
    assert all(r.weighted_pair_coverage == 0.0 for r in rows)


def test_budget_curve_redundancy_with_duplicate_coverage():
    coverage = [0b111, 0b111]
    weights = [1.0, 1.0, 1.0]
    rows = build_budget_curve([0, 1], coverage, weights, budget_max=2)
    # Second (duplicate) menu contributes zero new weighted coverage but
    # doubles the individual-sum denominator -> redundancy 0.5.
    assert rows[2].provisional_weighted_redundancy == pytest.approx(0.5)


def test_budget_curve_average_pairwise_jaccard_grows_with_selection():
    coverage = [0b0011, 0b0110]
    weights = [1.0, 1.0, 1.0, 1.0]
    rows = build_budget_curve([0, 1], coverage, weights, budget_max=2)
    assert rows[1].average_pairwise_jaccard == 0.0  # only one menu selected
    assert rows[2].average_pairwise_jaccard == pytest.approx(jaccard(0b0011, 0b0110))


# --- display_rows -----------------------------------------------------------------


def test_display_rows_default_points():
    coverage = [0b1] * 60
    weights = [1.0]
    rows = build_budget_curve(list(range(50)), coverage, weights, budget_max=50)
    displayed = display_rows(rows)
    assert [r.budget for r in displayed] == list(DEFAULT_DISPLAY_POINTS)


def test_display_rows_custom_points_subset():
    coverage = [0b1] * 10
    weights = [1.0]
    rows = build_budget_curve(list(range(10)), coverage, weights, budget_max=10)
    displayed = display_rows(rows, display_points=(0, 5, 10))
    assert [r.budget for r in displayed] == [0, 5, 10]


def test_display_rows_never_recomputes_just_filters():
    coverage = [0b1] * 10
    weights = [1.0]
    rows = build_budget_curve(list(range(10)), coverage, weights, budget_max=10)
    full_by_budget = {r.budget: r for r in rows}
    displayed = display_rows(rows, display_points=(3, 7))
    for row in displayed:
        assert row is full_by_budget[row.budget]  # identical objects, not recomputed


# --- bootstrap_confidence_interval -------------------------------------------------


def test_bootstrap_ci_empty_returns_zeros():
    assert bootstrap_confidence_interval([]) == (0.0, 0.0, 0.0)


def test_bootstrap_ci_single_value_returns_that_value():
    mean, lo, hi = bootstrap_confidence_interval([4.2])
    assert mean == lo == hi == pytest.approx(4.2)


def test_bootstrap_ci_deterministic_given_seed():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    a = bootstrap_confidence_interval(values, num_resamples=200, seed=42)
    b = bootstrap_confidence_interval(values, num_resamples=200, seed=42)
    assert a == b


def test_bootstrap_ci_different_seeds_can_differ():
    values = [1.0, 2.0, 3.0, 100.0, 5.0]
    a = bootstrap_confidence_interval(values, num_resamples=200, seed=1)
    b = bootstrap_confidence_interval(values, num_resamples=200, seed=2)
    assert a != b


def test_bootstrap_ci_interval_contains_mean():
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    mean, lo, hi = bootstrap_confidence_interval(values, num_resamples=500, seed=0)
    assert lo <= mean <= hi
    assert mean == pytest.approx(3.0)


def test_bootstrap_ci_constant_values_zero_width():
    mean, lo, hi = bootstrap_confidence_interval([7.0, 7.0, 7.0, 7.0], num_resamples=200, seed=0)
    assert mean == lo == hi == pytest.approx(7.0)
