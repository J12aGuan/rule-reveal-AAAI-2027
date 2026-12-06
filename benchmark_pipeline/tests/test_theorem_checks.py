"""Tests for rulereveal.theorem_checks: computational checks (never
proofs) of the paper's analytical constructions and finite-sample
statements.
"""

from __future__ import annotations

from rulereveal.theorem_checks import (
    THEOREM_CHECKS_IMPLEMENTATION_VERSION,
    concentration_bound_simulation,
    conditional_out_of_library_bound_check,
    empirical_robustness_guarantee_check,
    hardness_reduction_construction_check,
    pairwise_characterization_check,
    score_equivalence_construction_check,
)


def test_score_equivalence_construction_passes_for_various_budgets():
    for budget in (1, 5, 10):
        result = score_equivalence_construction_check(budget=budget)
        assert result.passed is True
        assert result.observed_result["identical_test_regret"] is True
        assert result.observed_result["signatures_differ_every_menu"] is True
        assert result.observed_result["deployment_regret_difference"] == 1.0


def test_score_equivalence_construction_rejects_invalid_cost():
    import pytest

    with pytest.raises(ValueError, match="cost"):
        score_equivalence_construction_check(budget=5, cost=1.5)


def test_score_equivalence_construction_result_is_labeled_computational_check():
    result = score_equivalence_construction_check(budget=3)
    assert "computational check" in result.label
    assert result.implementation_version == THEOREM_CHECKS_IMPLEMENTATION_VERSION


def test_pairwise_characterization_check_no_violations_small_instance():
    result = pairwise_characterization_check(num_agents=4, num_menus=8, epsilon=0.3, seed=1)
    assert result.passed is True
    assert result.observed_result["violations"] == 0
    assert result.observed_result["configurations_checked"] == 2 ** 8


def test_pairwise_characterization_check_rejects_too_many_menus():
    import pytest

    with pytest.raises(ValueError, match="num_menus"):
        pairwise_characterization_check(num_agents=4, num_menus=20, epsilon=0.3, seed=1)


def test_pairwise_characterization_check_deterministic_given_seed():
    a = pairwise_characterization_check(num_agents=4, num_menus=8, epsilon=0.3, seed=7)
    b = pairwise_characterization_check(num_agents=4, num_menus=8, epsilon=0.3, seed=7)
    assert a.observed_result == b.observed_result


def test_concentration_bound_simulation_no_violations_at_reasonable_sample_size():
    result = concentration_bound_simulation(num_agents=6, num_menus_sampled=200, delta=0.05, num_trials=100, seed=1)
    assert result.passed is True
    assert result.observed_result["violation_rate"] <= 0.05 + 0.02


def test_concentration_bound_simulation_reports_eta_and_max_deviation():
    result = concentration_bound_simulation(num_agents=5, num_menus_sampled=100, delta=0.1, num_trials=50, seed=2)
    assert result.observed_result["eta"] > 0
    assert result.observed_result["max_deviation_observed"] >= 0


def test_empirical_robustness_guarantee_check_no_violations():
    result = empirical_robustness_guarantee_check(num_agents=5, num_menus=6, budget=2, delta=0.05, num_trials=30, seed=1)
    assert result.passed is True
    assert result.observed_result["violations"] == 0
    assert result.observed_result["min_ratio_observed"] >= (1 - 1 / 2.718281828) - 1e-6


def test_conditional_out_of_library_bound_check_no_violations():
    result = conditional_out_of_library_bound_check(num_trials=200, epsilon=0.1, kappa=0.05, seed=1)
    assert result.passed is True
    assert result.observed_result["violations"] == 0
    assert result.observed_result["max_observed_distance"] <= 0.1 + 0.05 + 1e-9


def test_hardness_reduction_construction_check_all_conditions_hold():
    result = hardness_reduction_construction_check()
    assert result.passed is True
    observed = result.observed_result
    assert observed["covers_match_construction"] is True
    assert observed["objective_matches_for_every_combo"] is True
    assert observed["objective_mismatches"] == []
    assert observed["optimal_budgeted_value_matches"] is True
    assert observed["full_separation_iff_full_set_cover"] is True
    assert observed["separation_mismatches"] == []
    assert observed["min_separating_menus_equals_min_set_cover_size"] is True
    assert observed["uses_only_deterministic_agents_and_binary_action_menus"] is True
    # Independently known for this fixed instance (hand-verified): a
    # 5-cycle of 2-element sets over weights [3, 1, 2, 4, 1.5] needs at
    # least 3 sets for full coverage, and budget=2 is best served by the
    # sets covering {0,2,3,4} (weight 10.5), not the two individually
    # heaviest-looking sets.
    assert observed["min_set_cover_size"] == 3
    assert observed["real_exhaustive_optimal_value"] == 10.5


def test_hardness_reduction_construction_check_is_deterministic_across_budgets():
    for budget in (1, 2, 3, 4, 5):
        result = hardness_reduction_construction_check(budget=budget)
        assert result.passed is True, (budget, result.observed_result)
        # Repeat call must be byte-identical (no hidden randomness).
        again = hardness_reduction_construction_check(budget=budget)
        assert result.observed_result == again.observed_result


def test_hardness_reduction_construction_check_rejects_out_of_range_budget():
    import pytest

    with pytest.raises(ValueError):
        hardness_reduction_construction_check(budget=0)
    with pytest.raises(ValueError):
        hardness_reduction_construction_check(budget=6)


def test_all_checks_expose_parameters_seed_and_tolerance():
    result = score_equivalence_construction_check(budget=4)
    assert result.parameters == {"budget": 4, "cost": 0.5}
    assert result.seed is None  # deterministic construction, no randomness
    assert result.tolerance >= 0

    result2 = conditional_out_of_library_bound_check(num_trials=10, epsilon=0.1, kappa=0.05, seed=3)
    assert result2.seed == 3
    assert result2.parameters["num_trials"] == 10
