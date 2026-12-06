"""Tests for rulereveal.cross_regime_analysis: cross-evaluating a suite
selected under one deployment regime against the other regime's target
weights ("wrong-regime penalty"), a computation the existing pipeline
does not otherwise perform.
"""

from __future__ import annotations

import math

from rulereveal.cross_regime_analysis import (
    evaluate_cross_regime,
    evaluate_suite_under_weights,
    selected_menu_overlap_jaccard,
    standard_stress_composition,
    wrong_regime_penalty_ratio,
)

# 4 pairs (bit 0..3), 3 candidate menus:
#   menu 0 separates pairs {0, 1}
#   menu 1 separates pairs {2, 3}
#   menu 2 separates pairs {0, 2}
COVERAGE = [0b0011, 0b1100, 0b0101]
MENU_IDS = ["M0", "M1", "M2"]

# Matched regime cares only about pairs 0,1 (weight 1 each); shifted regime
# cares only about pairs 2,3 (weight 1 each) -- so the "correct" suite for
# matched is menu 0, and for shifted is menu 1.
MATCHED_WEIGHTS = [1.0, 1.0, 0.0, 0.0]
SHIFTED_WEIGHTS = [0.0, 0.0, 1.0, 1.0]


def test_evaluate_suite_under_weights_full_coverage_has_zero_residual():
    result = evaluate_suite_under_weights(COVERAGE, MATCHED_WEIGHTS, [0])  # menu 0 covers pairs 0,1 exactly
    assert result.weighted_pair_coverage == 2.0
    assert result.residual_weighted_ambiguity == 0.0
    assert result.normalized_weighted_coverage == 1.0


def test_evaluate_suite_under_weights_wrong_menu_leaves_residual():
    result = evaluate_suite_under_weights(COVERAGE, MATCHED_WEIGHTS, [1])  # menu 1 covers pairs 2,3 -- irrelevant to matched weights
    assert result.weighted_pair_coverage == 0.0
    assert result.residual_weighted_ambiguity == 2.0
    assert result.normalized_weighted_coverage == 0.0


def test_wrong_regime_penalty_ratio_greater_than_one_when_wrong_suite_worse():
    ratio = wrong_regime_penalty_ratio(residual_wrong_regime_suite=2.0, residual_correct_regime_suite=0.0)
    assert ratio == float("inf")


def test_wrong_regime_penalty_ratio_is_one_when_both_zero():
    assert wrong_regime_penalty_ratio(0.0, 0.0) == 1.0


def test_wrong_regime_penalty_ratio_basic_arithmetic():
    assert wrong_regime_penalty_ratio(4.0, 2.0) == 2.0


def test_selected_menu_overlap_jaccard_disjoint_and_identical():
    assert selected_menu_overlap_jaccard(["M0"], ["M1"]) == 0.0
    assert selected_menu_overlap_jaccard(["M0", "M1"], ["M0", "M1"]) == 1.0
    assert selected_menu_overlap_jaccard([], []) == 0.0


def test_selected_menu_overlap_jaccard_partial():
    assert selected_menu_overlap_jaccard(["M0", "M1"], ["M1", "M2"]) == 1.0 / 3.0


def test_standard_stress_composition_counts_and_unknown_bucket():
    condition_map = {"M0": "standard", "M1": "stress"}
    counts = standard_stress_composition(["M0", "M1", "M2"], condition_map)
    assert counts == {"standard": 1, "stress": 1, "unknown": 1}


def test_evaluate_cross_regime_end_to_end_matched_and_shifted_suites_disjoint():
    # Matched-regime selection picks menu 0 (fully covers matched-relevant
    # pairs); shifted-regime selection picks menu 1 (fully covers shifted-
    # relevant pairs). Cross-evaluating each under the other's weights
    # should show a real wrong-regime penalty in both directions.
    result = evaluate_cross_regime(
        domain="subset", distance_type="action", budget=1, coverage=COVERAGE,
        matched_weights=MATCHED_WEIGHTS, shifted_weights=SHIFTED_WEIGHTS,
        matched_suite_menu_indices=[0], matched_suite_menu_ids=["M0"],
        shifted_suite_menu_indices=[1], shifted_suite_menu_ids=["M1"],
        candidate_condition_by_menu_id={"M0": "standard", "M1": "stress"},
    )
    assert result["matched_suite_under_matched_weights"].residual_weighted_ambiguity == 0.0
    assert result["shifted_suite_under_shifted_weights"].residual_weighted_ambiguity == 0.0
    # Matched suite evaluated under shifted weights: menu 0 covers pairs {0,1}, irrelevant to shifted weights -> full residual.
    assert result["matched_suite_under_shifted_weights"].residual_weighted_ambiguity == 2.0
    assert result["shifted_suite_under_matched_weights"].residual_weighted_ambiguity == 2.0
    assert result["wrong_regime_penalty_ratio_shifted_target"] == math.inf
    assert result["wrong_regime_penalty_ratio_matched_target"] == math.inf
    assert result["selected_menu_overlap_jaccard"] == 0.0
    assert result["matched_suite_standard_stress_composition"] == {"standard": 1, "stress": 0, "unknown": 0}
    assert result["shifted_suite_standard_stress_composition"] == {"standard": 0, "stress": 1, "unknown": 0}


def test_evaluate_cross_regime_same_suite_both_regimes_gives_ratio_one():
    # If the same suite happens to be optimal for both regimes, cross-
    # evaluation should show no penalty at all.
    result = evaluate_cross_regime(
        domain="subset", distance_type="action", budget=2, coverage=COVERAGE,
        matched_weights=[1.0, 1.0, 1.0, 1.0], shifted_weights=[1.0, 1.0, 1.0, 1.0],
        matched_suite_menu_indices=[0, 1], matched_suite_menu_ids=["M0", "M1"],
        shifted_suite_menu_indices=[0, 1], shifted_suite_menu_ids=["M0", "M1"],
        candidate_condition_by_menu_id={},
    )
    assert result["wrong_regime_penalty_ratio_shifted_target"] == 1.0
    assert result["wrong_regime_penalty_ratio_matched_target"] == 1.0
    assert result["selected_menu_overlap_jaccard"] == 1.0
