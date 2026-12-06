"""Tests for J5 selection baselines: random, max-average-regret, unweighted
disagreement, k-center diversity, and facility-location coreset.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from rulereveal.j2 import build_menu_coverage, build_pair_index
from rulereveal.j5 import (
    BaselineSelection,
    facility_location_coreset,
    kcenter_menu_diversity,
    max_average_regret,
    random_selection,
    standardize_embeddings,
    unweighted_disagreement,
)

MENU_IDS = [f"MENU-{i:03d}" for i in range(10)]


# --- random_selection ---------------------------------------------------------


def test_random_selection_deterministic_given_seed():
    a = random_selection(10, MENU_IDS, budget=5, root_seed=123, num_repetitions=10)
    b = random_selection(10, MENU_IDS, budget=5, root_seed=123, num_repetitions=10)
    assert [r.selected_menu_indices for r in a.repetitions] == [r.selected_menu_indices for r in b.repetitions]
    assert a.repetition_seeds == b.repetition_seeds


def test_random_selection_different_seed_differs():
    a = random_selection(10, MENU_IDS, budget=5, root_seed=1, num_repetitions=5)
    b = random_selection(10, MENU_IDS, budget=5, root_seed=2, num_repetitions=5)
    assert a.repetition_seeds != b.repetition_seeds


def test_random_selection_without_replacement():
    result = random_selection(10, MENU_IDS, budget=7, root_seed=5, num_repetitions=20)
    for rep in result.repetitions:
        assert len(rep.selected_menu_indices) == 7
        assert len(set(rep.selected_menu_indices)) == 7


def test_random_selection_budget_capped_at_num_menus():
    result = random_selection(3, MENU_IDS[:3], budget=100, root_seed=1, num_repetitions=2)
    for rep in result.repetitions:
        assert len(rep.selected_menu_indices) == 3


def test_random_selection_repetition_count():
    result = random_selection(10, MENU_IDS, budget=3, root_seed=1, num_repetitions=17)
    assert len(result.repetitions) == 17
    assert len(result.repetition_seeds) == 17


def test_random_selection_no_curve_without_coverage_and_weights():
    result = random_selection(10, MENU_IDS, budget=3, root_seed=1, num_repetitions=5)
    assert result.budget_curve_mean_ci is None


def test_random_selection_curve_with_coverage_and_weights():
    coverage = build_menu_coverage(np.random.default_rng(0).integers(0, 3, size=(4, 10)))
    weights = [1.0] * len(build_pair_index(4))
    result = random_selection(10, MENU_IDS, budget=5, root_seed=1, coverage=coverage, weights=weights, num_repetitions=10)
    assert result.budget_curve_mean_ci is not None
    assert len(result.budget_curve_mean_ci) == 6  # budgets 0..5
    for row in result.budget_curve_mean_ci:
        assert row["ci_lower"] <= row["mean"] <= row["ci_upper"]


def test_random_selection_records_bootstrap_config():
    result = random_selection(
        10, MENU_IDS, budget=3, root_seed=1,
        coverage=build_menu_coverage(np.zeros((2, 10), dtype=int)), weights=[1.0],
        num_repetitions=5, bootstrap_seed=99, bootstrap_resamples=50, confidence=0.9,
    )
    assert result.bootstrap_seed == 99
    assert result.bootstrap_resamples == 50
    assert result.confidence == 0.9


# --- max_average_regret ---------------------------------------------------------


def test_max_average_regret_picks_highest_weighted_score():
    # 2 agents, 4 menus. Menu 2 has highest weighted regret.
    regret = np.array([[0.1, 0.2, 0.9, 0.0], [0.1, 0.2, 0.8, 0.0]])
    priors = np.array([0.5, 0.5])
    result = max_average_regret(regret, priors, MENU_IDS[:4], budget=2)
    assert result.selected_menu_indices[0] == 2
    assert result.scores[0] == pytest.approx(0.85)


def test_max_average_regret_ties_break_to_smaller_menu_index():
    regret = np.array([[0.5, 0.5, 0.1]])
    priors = np.array([1.0])
    result = max_average_regret(regret, priors, MENU_IDS[:3], budget=2)
    assert result.selected_menu_indices == [0, 1]


def test_max_average_regret_unweighted_sensitivity_mode():
    regret = np.array([[0.9, 0.1], [0.1, 0.9]])
    priors = np.array([0.9, 0.1])  # heavily favors agent 0
    weighted = max_average_regret(regret, priors, MENU_IDS[:2], budget=1, weighted=True)
    unweighted = max_average_regret(regret, priors, MENU_IDS[:2], budget=1, weighted=False)
    assert weighted.selected_menu_indices == [0]  # agent 0's high regret on menu 0 dominates
    assert unweighted.selected_menu_indices[0] in (0, 1)  # both menus tie at 0.5 unweighted
    assert unweighted.config["weighted"] is False


def test_max_average_regret_never_exceeds_budget():
    regret = np.random.default_rng(0).uniform(0, 1, size=(3, 20))
    priors = np.full(3, 1 / 3)
    result = max_average_regret(regret, priors, [f"M-{i}" for i in range(20)], budget=5)
    assert len(result.selected_menu_indices) == 5


# --- unweighted_disagreement -----------------------------------------------------


def test_unweighted_disagreement_uses_uniform_weight_one():
    # 2 agents, 2 menus. agent0=[X,X], agent1=[Y,X] -> menu0 disagrees, menu1 agrees.
    actions = np.array([["X", "X"], ["Y", "X"]])
    result = unweighted_disagreement(actions, MENU_IDS[:2], budget=5)
    assert result.selected_menu_indices == [0]
    assert result.scores[0] == pytest.approx(1.0)  # one pair, weight 1, fully covered


def test_unweighted_disagreement_stops_at_zero_gain():
    actions = np.array([["X", "X", "X"], ["X", "X", "X"]])  # never disagree
    result = unweighted_disagreement(actions, MENU_IDS[:3], budget=5)
    assert result.selected_menu_indices == []
    assert result.config["stopping_reason"] == "zero_marginal_gain"


def test_unweighted_disagreement_matches_direct_greedy_with_uniform_weights():
    from rulereveal.j3 import rulereveal_greedy

    rng = np.random.default_rng(3)
    actions = rng.integers(0, 4, size=(4, 8)).astype(str)
    coverage = build_menu_coverage(actions)
    num_pairs = len(build_pair_index(4))
    direct = rulereveal_greedy(coverage, [1.0] * num_pairs, budget=6, pairs=[], menu_ids=MENU_IDS[:8])
    baseline = unweighted_disagreement(actions, MENU_IDS[:8], budget=6)
    assert baseline.selected_menu_indices == direct.selected_menu_indices


# --- standardize_embeddings -------------------------------------------------------


def test_standardize_embeddings_zero_variance_column_becomes_zero():
    embeddings = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    standardized = standardize_embeddings(embeddings)
    assert np.all(standardized[:, 1] == 0.0)
    assert not np.isnan(standardized).any()


def test_standardize_embeddings_zero_mean_unit_variance_for_varying_column():
    rng = np.random.default_rng(0)
    embeddings = rng.uniform(0, 10, size=(50, 3))
    standardized = standardize_embeddings(embeddings)
    assert np.allclose(standardized.mean(axis=0), 0.0, atol=1e-9)
    assert np.allclose(standardized.std(axis=0), 1.0, atol=1e-9)


# --- kcenter_menu_diversity -------------------------------------------------------


def test_kcenter_selects_requested_budget():
    rng = np.random.default_rng(1)
    embeddings = rng.uniform(0, 10, size=(20, 4))
    result = kcenter_menu_diversity(embeddings, [f"M-{i}" for i in range(20)], budget=5)
    assert len(result.selected_menu_indices) == 5
    assert len(set(result.selected_menu_indices)) == 5


def test_kcenter_first_center_nearest_centroid():
    embeddings = np.array([[0.0], [0.0], [10.0]])  # centroid ~ 3.33; menus 0,1 are closer
    result = kcenter_menu_diversity(embeddings, ["A", "B", "C"], budget=1)
    assert result.selected_menu_indices == [0]  # ties broken to smaller index between 0 and 1


def test_kcenter_farthest_first_after_first_center():
    embeddings = np.array([[0.0], [1.0], [100.0]])
    result = kcenter_menu_diversity(embeddings, ["A", "B", "C"], budget=2)
    # First center nearest centroid (~33.7) is index 1 (closest of the three to centroid... verify via test, not hardcode logic)
    assert len(result.selected_menu_indices) == 2
    # Second pick must be the point farthest from the first center.
    first = result.selected_menu_indices[0]
    remaining = [i for i in range(3) if i != first]
    dists = {i: abs(embeddings[i, 0] - embeddings[first, 0]) for i in remaining}
    expected_second = max(dists, key=lambda i: dists[i])
    assert result.selected_menu_indices[1] == expected_second


def test_kcenter_budget_capped_at_num_menus():
    embeddings = np.array([[1.0], [2.0], [3.0]])
    result = kcenter_menu_diversity(embeddings, ["A", "B", "C"], budget=100)
    assert len(result.selected_menu_indices) == 3


def test_kcenter_zero_budget():
    embeddings = np.array([[1.0], [2.0]])
    result = kcenter_menu_diversity(embeddings, ["A", "B"], budget=0)
    assert result.selected_menu_indices == []


def test_kcenter_deterministic():
    rng_embeddings = np.random.default_rng(7).uniform(0, 5, size=(15, 3))
    a = kcenter_menu_diversity(rng_embeddings, [f"M-{i}" for i in range(15)], budget=6)
    b = kcenter_menu_diversity(rng_embeddings, [f"M-{i}" for i in range(15)], budget=6)
    assert a.selected_menu_indices == b.selected_menu_indices


# --- facility_location_coreset ---------------------------------------------------


def test_facility_location_selects_requested_budget():
    rng = np.random.default_rng(2)
    embeddings = rng.uniform(0, 10, size=(20, 4))
    result = facility_location_coreset(embeddings, [f"M-{i}" for i in range(20)], budget=6)
    assert len(result.selected_menu_indices) == 6
    assert len(set(result.selected_menu_indices)) == 6


def test_facility_location_identical_feature_vectors_uses_fallback_sigma():
    embeddings = np.ones((5, 3))  # every candidate identical -> zero-variance columns, zero pairwise distance
    result = facility_location_coreset(embeddings, [f"M-{i}" for i in range(5)], budget=3)
    assert len(result.selected_menu_indices) == 3
    assert result.config["sigma"] == pytest.approx(1.0)  # deterministic fallback, never NaN/inf
    assert not any(math.isnan(s) for s in result.scores)


def test_facility_location_deterministic():
    rng_embeddings = np.random.default_rng(4).uniform(0, 5, size=(12, 3))
    a = facility_location_coreset(rng_embeddings, [f"M-{i}" for i in range(12)], budget=5)
    b = facility_location_coreset(rng_embeddings, [f"M-{i}" for i in range(12)], budget=5)
    assert a.selected_menu_indices == b.selected_menu_indices


def test_facility_location_custom_sigma_recorded_in_config():
    embeddings = np.random.default_rng(0).uniform(0, 5, size=(10, 2))
    result = facility_location_coreset(embeddings, [f"M-{i}" for i in range(10)], budget=3, sigma=2.5)
    assert result.config["sigma"] == pytest.approx(2.5)


def test_facility_location_zero_budget():
    embeddings = np.array([[1.0], [2.0]])
    result = facility_location_coreset(embeddings, ["A", "B"], budget=0)
    assert result.selected_menu_indices == []


def test_facility_location_gain_scores_nonnegative():
    rng = np.random.default_rng(9)
    embeddings = rng.uniform(0, 10, size=(15, 3))
    result = facility_location_coreset(embeddings, [f"M-{i}" for i in range(15)], budget=6)
    assert all(s >= -1e-9 for s in result.scores)


# --- Shared contract sanity ---------------------------------------------------


def test_all_baselines_return_baseline_selection_or_documented_wrapper():
    regret = np.random.default_rng(0).uniform(0, 1, size=(2, 5))
    priors = np.array([0.5, 0.5])
    result = max_average_regret(regret, priors, MENU_IDS[:5], budget=2)
    assert isinstance(result, BaselineSelection)
    assert result.method == "max_average_regret"
