"""Tests for rulereveal.j4: J4A score_profile_coreset (+ held-out
deployment-regret prediction) and J4B same_evidence_ridge_predictor.
"""

from __future__ import annotations

import numpy as np
import pytest

from rulereveal.j4 import (
    RIDGE_ALPHA_GRID,
    held_out_deployment_regret_mae,
    same_evidence_ridge_predictor,
    score_profile_coreset,
)


# --- J4A: score_profile_coreset ---------------------------------------------


def _toy_candidate_regret(num_agents=6, num_menus=10, seed=0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random((num_agents, num_menus))


def test_score_profile_coreset_method_name_is_literal_never_irt():
    regret = _toy_candidate_regret()
    menu_ids = [f"M{i}" for i in range(regret.shape[1])]
    result = score_profile_coreset(regret, menu_ids, budget=3)
    assert result.method == "score_profile_coreset"
    assert "irt" not in result.method.lower()


def test_score_profile_coreset_selects_exactly_budget_menus():
    regret = _toy_candidate_regret(num_menus=12)
    menu_ids = [f"M{i}" for i in range(regret.shape[1])]
    result = score_profile_coreset(regret, menu_ids, budget=4)
    assert len(result.selected_menu_indices) == 4
    assert len(result.selected_menu_ids) == 4
    assert len(set(result.selected_menu_indices)) == 4  # no duplicates


def test_score_profile_coreset_cluster_size_weights_sum_to_full_bank():
    regret = _toy_candidate_regret(num_menus=10)
    menu_ids = [f"M{i}" for i in range(regret.shape[1])]
    result = score_profile_coreset(regret, menu_ids, budget=3)
    assert sum(result.cluster_size_weights.values()) == regret.shape[1]
    assert set(result.cluster_size_weights) == set(result.selected_menu_ids)
    assert len(result.cluster_assignment) == regret.shape[1]


def test_score_profile_coreset_diagnostic_radius_is_at_least_the_mean_reconstruction_error():
    regret = _toy_candidate_regret(num_menus=15)
    menu_ids = [f"M{i}" for i in range(regret.shape[1])]
    result = score_profile_coreset(regret, menu_ids, budget=5)
    assert result.diagnostic_radius >= result.full_bank_reconstruction_error
    assert result.full_bank_reconstruction_error >= 0.0


def test_score_profile_coreset_full_budget_has_zero_reconstruction_error():
    regret = _toy_candidate_regret(num_menus=6)
    menu_ids = [f"M{i}" for i in range(regret.shape[1])]
    result = score_profile_coreset(regret, menu_ids, budget=6)
    assert result.full_bank_reconstruction_error == pytest.approx(0.0, abs=1e-9)
    assert result.diagnostic_radius == pytest.approx(0.0, abs=1e-9)


def test_score_profile_coreset_is_deterministic():
    regret = _toy_candidate_regret(num_menus=10)
    menu_ids = [f"M{i}" for i in range(regret.shape[1])]
    a = score_profile_coreset(regret, menu_ids, budget=4)
    b = score_profile_coreset(regret, menu_ids, budget=4)
    assert a.selected_menu_indices == b.selected_menu_indices
    assert a.full_bank_reconstruction_error == b.full_bank_reconstruction_error


def test_held_out_deployment_regret_mae_is_near_zero_when_deployment_menu_matches_a_medoid():
    regret = _toy_candidate_regret(num_agents=5, num_menus=8)
    menu_ids = [f"M{i}" for i in range(regret.shape[1])]
    coreset = score_profile_coreset(regret, menu_ids, budget=3)
    # A deployment bank whose one menu is an EXACT copy of the first
    # selected medoid's own regret column -- its nearest exemplar is
    # itself, so the prediction error must be ~0.
    medoid_col = regret[:, coreset.selected_menu_indices[0]]
    deployment_regret = medoid_col.reshape(-1, 1)
    mae = held_out_deployment_regret_mae(coreset, regret, deployment_regret)
    assert mae == pytest.approx(0.0, abs=1e-9)


def test_held_out_deployment_regret_mae_is_nonnegative_for_arbitrary_deployment_menus():
    regret = _toy_candidate_regret(num_agents=5, num_menus=8)
    menu_ids = [f"M{i}" for i in range(regret.shape[1])]
    coreset = score_profile_coreset(regret, menu_ids, budget=3)
    rng = np.random.default_rng(1)
    deployment_regret = rng.random((5, 20))
    mae = held_out_deployment_regret_mae(coreset, regret, deployment_regret)
    assert mae >= 0.0


# --- J4B: same_evidence_ridge_predictor --------------------------------------


def _linear_calibration_set(num_agents=12, num_features=8, seed=0, noise=0.0):
    rng = np.random.default_rng(seed)
    true_coef = rng.normal(size=num_features)
    agent_ids = [f"A{i}" for i in range(num_agents)]
    features = {a: rng.random(num_features).tolist() for a in agent_ids}
    targets = {
        a: float(np.dot(true_coef, features[a]) + (rng.normal(scale=noise) if noise else 0.0))
        for a in agent_ids
    }
    return agent_ids, features, targets


def test_ridge_predictor_recovers_near_zero_mae_on_a_noiseless_linear_relationship():
    agent_ids, features, targets = _linear_calibration_set(num_agents=15, noise=0.0)
    menu_ids = [f"M{i}" for i in range(8)]
    result = same_evidence_ridge_predictor(features, targets, menu_ids)
    assert result.method == "same_evidence_ridge_predictor"
    assert result.overall_mae < 0.2  # small regularization bias only, no noise
    assert result.alpha in result.alpha_grid
    assert set(result.calibration_agent_ids) == set(agent_ids)
    assert result.dropped_agent_ids == []


def test_ridge_predictor_freezes_protocol_before_test_evaluation():
    agent_ids, features, targets = _linear_calibration_set(num_agents=12)
    menu_ids = [f"M{i}" for i in range(8)]
    result = same_evidence_ridge_predictor(features, targets, menu_ids)
    # The protocol fields are the SAME module-level constants regardless
    # of this call's data -- never tuned per-call, never influenced by any
    # test/external outcome (which this function never even receives).
    assert result.alpha_grid == RIDGE_ALPHA_GRID
    assert result.standardize is True
    assert result.fit_intercept is True
    assert result.cv_unit == "agent"
    assert result.tie_break == "smallest_alpha"
    assert result.missing_value_rule == "drop_agent"
    assert len(result.cv_mae_by_alpha) == len(RIDGE_ALPHA_GRID)


def test_ridge_predictor_drops_agents_with_missing_values():
    agent_ids, features, targets = _linear_calibration_set(num_agents=10)
    features["A0"][3] = float("nan")
    result = same_evidence_ridge_predictor(features, targets, [f"M{i}" for i in range(8)])
    assert "A0" in result.dropped_agent_ids
    assert "A0" not in result.calibration_agent_ids


def test_ridge_predictor_reports_represented_family_mae_separately():
    agent_ids, features, targets = _linear_calibration_set(num_agents=12)
    represented = {a: (i % 2 == 0) for i, a in enumerate(agent_ids)}
    result = same_evidence_ridge_predictor(features, targets, [f"M{i}" for i in range(8)], represented_family_by_agent=represented)
    assert result.represented_family_mae is not None
    assert result.non_represented_family_mae is not None
    assert result.represented_family_mae >= 0.0
    assert result.non_represented_family_mae >= 0.0


def test_ridge_predictor_requires_at_least_three_complete_agents():
    with pytest.raises(ValueError, match="at least 3"):
        same_evidence_ridge_predictor(
            {"A0": [1.0] * 8, "A1": [2.0] * 8}, {"A0": 1.0, "A1": 2.0}, [f"M{i}" for i in range(8)],
        )
