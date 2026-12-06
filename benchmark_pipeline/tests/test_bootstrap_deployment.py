"""Tests for rulereveal.bootstrap_deployment: the deployment-bank
bootstrap (menus, not agents, are the resampling unit), using the small
deterministic toy deployment bank from tests/toy_bootstrap_fixtures.py.
"""

from __future__ import annotations

import numpy as np
import pytest

from rulereveal.bootstrap_deployment import (
    PAPER_SCALE_MIN_REPETITIONS,
    SMOKE_TEST_DEFAULT_REPETITIONS,
    recompute_distance_and_pair_weights,
    resample_deployment_menu_indices,
    run_bootstrap_repetitions,
    run_one_bootstrap_repetition,
)
from rulereveal.j2 import build_menu_coverage, build_pair_weights, compute_action_distance
from tests.toy_bootstrap_fixtures import build_toy_deployment_bank


def _bank_to_arrays(bank):
    actions = np.array([bank.actions[a] for a in bank.agent_ids])
    regret = np.array([bank.regret[a] for a in bank.agent_ids])
    return actions, regret


@pytest.fixture()
def scenario():
    candidate_bank = build_toy_deployment_bank(num_agents=5, num_menus=6, seed=100)
    deployment_bank = build_toy_deployment_bank(num_agents=5, num_menus=16, seed=1)
    candidate_actions, _ = _bank_to_arrays(candidate_bank)
    deploy_actions, deploy_regret = _bank_to_arrays(deployment_bank)
    candidate_coverage = build_menu_coverage(candidate_actions)
    agent_prior = np.array(list(candidate_bank.priors.values()))

    full_sample_weights = np.full(16, 1.0 / 16)
    full_sample_distance = compute_action_distance(deploy_actions, full_sample_weights)
    full_sample_pair_weight = build_pair_weights(full_sample_distance, agent_prior, mode="graded")

    from rulereveal.j2 import build_pair_index
    from rulereveal.j3 import rulereveal_greedy

    pairs = build_pair_index(5)
    full_sample_weights_vector = [float(full_sample_pair_weight[i, j]) for i, j in pairs]
    full_sample_greedy = rulereveal_greedy(candidate_coverage, full_sample_weights_vector, budget=3, pairs=pairs, menu_ids=candidate_bank.menu_ids)

    from rulereveal.cross_regime_analysis import evaluate_suite_under_weights

    full_sample_eval = evaluate_suite_under_weights(candidate_coverage, full_sample_weights_vector, full_sample_greedy.selected_menu_indices)

    return {
        "candidate_coverage": candidate_coverage, "candidate_menu_ids": candidate_bank.menu_ids,
        "deploy_actions": deploy_actions, "deploy_regret": deploy_regret, "agent_prior": agent_prior,
        "full_sample_distance": full_sample_distance, "full_sample_pair_weights": full_sample_pair_weight,
        "full_sample_selected_menu_ids": full_sample_greedy.selected_menu_ids,
        "full_sample_selected_menu_indices": full_sample_greedy.selected_menu_indices,
        "full_sample_objective_normalized_coverage": full_sample_eval.normalized_weighted_coverage,
    }


def test_resample_deployment_menu_indices_deterministic_and_in_range():
    a = resample_deployment_menu_indices(16, resample_seed=5)
    b = resample_deployment_menu_indices(16, resample_seed=5)
    assert a == b
    assert len(a) == 16
    assert all(0 <= i < 16 for i in a)


def test_resample_indices_index_into_menu_space_not_agent_space(scenario):
    # The sampling unit is a DEPLOYMENT MENU index (0..num_menus-1), never
    # an agent index -- confirm the resample never exceeds the deployment
    # bank's menu count, independent of agent count.
    indices = resample_deployment_menu_indices(scenario["deploy_actions"].shape[1], resample_seed=1)
    assert max(indices) < scenario["deploy_actions"].shape[1]
    assert scenario["deploy_actions"].shape[0] == 5  # 5 agents, distinct from 16 menus


def test_recompute_distance_and_pair_weights_action_type(scenario):
    sampled = resample_deployment_menu_indices(16, resample_seed=1)
    distance, pair_weight = recompute_distance_and_pair_weights(
        deploy_actions=scenario["deploy_actions"], deploy_regret=None, sampled_indices=sampled,
        agent_prior=scenario["agent_prior"], distance_type="action", mode="graded", epsilon=None,
    )
    assert distance.shape == (5, 5)
    assert pair_weight.shape == (5, 5)
    assert (distance >= 0).all()


def test_recompute_distance_and_pair_weights_requires_matching_data():
    with pytest.raises(ValueError, match="deploy_actions"):
        recompute_distance_and_pair_weights(
            deploy_actions=None, deploy_regret=None, sampled_indices=[0, 1], agent_prior=np.array([0.5, 0.5]),
            distance_type="action", mode="graded", epsilon=None,
        )


def test_run_one_bootstrap_repetition_is_deterministic_given_seed(scenario):
    r1 = run_one_bootstrap_repetition(distance_type="action", mode="graded", epsilon=None, budget=3, resample_seed=42, **scenario)
    r2 = run_one_bootstrap_repetition(distance_type="action", mode="graded", epsilon=None, budget=3, resample_seed=42, **scenario)
    assert r1.sampled_menu_indices == r2.sampled_menu_indices
    assert r1.selected_menu_ids == r2.selected_menu_ids
    assert r1.achieved_population_objective == r2.achieved_population_objective


def test_run_one_bootstrap_repetition_differs_across_seeds(scenario):
    r1 = run_one_bootstrap_repetition(distance_type="action", mode="graded", epsilon=None, budget=3, resample_seed=1, **scenario)
    r2 = run_one_bootstrap_repetition(distance_type="action", mode="graded", epsilon=None, budget=3, resample_seed=2, **scenario)
    assert r1.sampled_menu_indices != r2.sampled_menu_indices


def test_run_one_bootstrap_repetition_records_required_fields(scenario):
    r = run_one_bootstrap_repetition(distance_type="action", mode="graded", epsilon=None, budget=3, resample_seed=7, **scenario)
    assert r.resample_seed == 7
    assert len(r.sampled_menu_indices) == 16
    assert r.max_pairwise_distance_error >= 0.0
    assert 0.0 <= r.jaccard_overlap_with_full_sample <= 1.0
    assert r.runtime_seconds >= 0.0
    assert sum(r.sampled_menu_counts.values()) == 16
    # Work Packet J3 per-repetition fields.
    num_agents = scenario["full_sample_distance"].shape[0]
    assert len(r.pair_distance_estimates) == num_agents * (num_agents - 1) // 2
    assert all(d >= 0.0 for d in r.pair_distance_estimates)
    assert 0.0 <= r.rulereveal_objective_under_resampled_weights <= 1.0 + 1e-9
    assert 0.0 <= r.full_sample_suite_value_under_resampled_weights <= 1.0 + 1e-9
    assert set(r.per_menu_selection_indicator) == set(r.selected_menu_ids) | set(scenario["full_sample_selected_menu_ids"])
    assert all(v in (0, 1) for v in r.per_menu_selection_indicator.values())
    assert all(r.per_menu_selection_indicator[m] == 1 for m in r.selected_menu_ids)


def test_run_bootstrap_repetitions_smoke_default_is_not_paper(scenario):
    summary = run_bootstrap_repetitions(distance_type="action", mode="graded", epsilon=None, budget=3, base_seed=1, **scenario)
    assert summary.num_repetitions == SMOKE_TEST_DEFAULT_REPETITIONS
    assert summary.paper_run is False
    assert len(summary.repetitions) == SMOKE_TEST_DEFAULT_REPETITIONS


def test_run_bootstrap_repetitions_explicit_paper_run_flag(scenario):
    summary = run_bootstrap_repetitions(
        distance_type="action", mode="graded", epsilon=None, budget=3, base_seed=1,
        num_repetitions=PAPER_SCALE_MIN_REPETITIONS, paper_run=True, **scenario,
    )
    assert summary.paper_run is True
    assert summary.num_repetitions == PAPER_SCALE_MIN_REPETITIONS
    interval = summary.percentile_interval_95_achieved_population_objective
    assert interval is not None and interval[0] <= interval[1]
    assert summary.standard_error_achieved_population_objective >= 0.0


def test_run_bootstrap_repetitions_paper_run_below_500_raises(scenario):
    with pytest.raises(ValueError, match="500"):
        run_bootstrap_repetitions(
            distance_type="action", mode="graded", epsilon=None, budget=3, base_seed=1,
            num_repetitions=50, paper_run=True, **scenario,
        )


# --- Performance-only changes: lazy greedy + vectorized pair-flattening --------
# Must produce BIT-FOR-BIT identical results to the unoptimized path -- these
# are speed changes only, never a change to which suite is selected or which
# values are reported.


def test_precomputed_pair_index_arrays_give_identical_result_to_computing_them_locally(scenario):
    from rulereveal.bootstrap_deployment import _pair_index_arrays
    from rulereveal.j2 import build_pair_index

    without_hint = run_one_bootstrap_repetition(distance_type="action", mode="graded", epsilon=None, budget=3, resample_seed=11, **scenario)
    num_agents = scenario["full_sample_distance"].shape[0]
    pairs = build_pair_index(num_agents)
    pairs_i, pairs_j = _pair_index_arrays(pairs)
    with_hint = run_one_bootstrap_repetition(
        distance_type="action", mode="graded", epsilon=None, budget=3, resample_seed=11,
        pairs=pairs, pairs_i=pairs_i, pairs_j=pairs_j, **scenario,
    )
    assert with_hint.pair_distance_estimates == without_hint.pair_distance_estimates
    assert with_hint.selected_menu_ids == without_hint.selected_menu_ids
    assert with_hint.rulereveal_objective_under_resampled_weights == without_hint.rulereveal_objective_under_resampled_weights
    assert with_hint.full_sample_suite_value_under_resampled_weights == without_hint.full_sample_suite_value_under_resampled_weights
    assert with_hint.achieved_population_objective == without_hint.achieved_population_objective


def test_pair_index_arrays_match_python_loop_flattening():
    from rulereveal.bootstrap_deployment import _pair_index_arrays
    from rulereveal.j2 import build_pair_index

    rng = np.random.default_rng(0)
    n = 6
    matrix = rng.random((n, n))
    pairs = build_pair_index(n)
    pairs_i, pairs_j = _pair_index_arrays(pairs)
    vectorized = matrix[pairs_i, pairs_j].tolist()
    looped = [float(matrix[i, j]) for i, j in pairs]
    assert vectorized == looped


def test_run_bootstrap_repetitions_is_reproducible_from_base_seed(scenario):
    a = run_bootstrap_repetitions(distance_type="action", mode="graded", epsilon=None, budget=3, base_seed=99, num_repetitions=5, **scenario)
    b = run_bootstrap_repetitions(distance_type="action", mode="graded", epsilon=None, budget=3, base_seed=99, num_repetitions=5, **scenario)
    assert [r.sampled_menu_indices for r in a.repetitions] == [r.sampled_menu_indices for r in b.repetitions]


def test_bootstrap_run_summary_aggregates(scenario):
    summary = run_bootstrap_repetitions(distance_type="action", mode="graded", epsilon=None, budget=3, base_seed=1, num_repetitions=10, **scenario)
    assert summary.max_pairwise_distance_error >= 0.0
    # Pre-existing floating-point note (unrelated to bundle-provenance work):
    # a mean over several individually-clamped [0, 1] values can overshoot
    # 1.0 by a couple ULPs from summation rounding -- tiny slack absorbs
    # that without weakening the real [0, 1] range check.
    assert -1e-9 <= summary.mean_achieved_population_objective <= 1.0 + 1e-9
    assert summary.objective_stability >= 0.0
    assert 0.0 <= summary.mean_jaccard_overlap_with_full_sample <= 1.0
    assert summary.total_runtime_seconds >= 0.0
    freq = summary.menu_selection_frequency
    assert all(0 < count <= 10 for count in freq.values())


def test_bootstrap_run_summary_zero_repetitions_has_safe_defaults(scenario):
    summary = run_bootstrap_repetitions(distance_type="action", mode="graded", epsilon=None, budget=3, base_seed=1, num_repetitions=0, **scenario)
    assert summary.max_pairwise_distance_error == 0.0
    assert summary.mean_achieved_population_objective == 0.0
    assert summary.objective_stability == 0.0
