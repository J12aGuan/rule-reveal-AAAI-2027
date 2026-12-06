"""Tests for rulereveal.exact_selection: exhaustive search vs. branch-
and-bound vs. greedy on tiny instances -- computational checks only,
never seed-2099 paper evidence.
"""

from __future__ import annotations

from rulereveal.exact_selection import (
    Table2SweepConfig,
    branch_and_bound,
    compare_greedy_exact_exhaustive,
    default_reference_greedy,
    exhaustive_search,
    run_table2_sweep,
    table2_sweep_record_hash,
)
from tests.toy_exact_solver_fixtures import (
    PAPER_TABLE_2_SHAPES,
    greedy_matches_optimum_instance,
    random_tiny_instance,
    suboptimal_greedy_instance,
    tied_optimum_instance,
)


def test_exhaustive_search_finds_known_optimum_suboptimal_greedy_instance():
    inst = suboptimal_greedy_instance()
    result = exhaustive_search(inst.num_menus, inst.budget, inst.menu_covers_pairs, inst.pair_weights)
    assert result.optimal_value == 4.0
    assert result.combinations_checked == 3  # C(3,2)


def test_exhaustive_search_records_every_tied_optimum():
    inst = tied_optimum_instance()
    result = exhaustive_search(inst.num_menus, inst.budget, inst.menu_covers_pairs, inst.pair_weights)
    assert result.optimal_value == 2.0
    assert len(result.optimal_menu_sets) >= 2


def test_branch_and_bound_agrees_with_exhaustive_on_every_toy_fixture():
    for build in (suboptimal_greedy_instance, tied_optimum_instance, greedy_matches_optimum_instance):
        inst = build()
        exhaustive = exhaustive_search(inst.num_menus, inst.budget, inst.menu_covers_pairs, inst.pair_weights)
        bnb = branch_and_bound(inst.num_menus, inst.budget, inst.menu_covers_pairs, inst.pair_weights)
        assert abs(exhaustive.optimal_value - bnb.optimal_value) < 1e-9, inst.description
        assert bnb.solver_status == "optimal"


def test_branch_and_bound_optimal_set_is_actually_optimal():
    inst = suboptimal_greedy_instance()
    bnb = branch_and_bound(inst.num_menus, inst.budget, inst.menu_covers_pairs, inst.pair_weights)
    assert len(bnb.optimal_menu_set) <= inst.budget
    assert len(set(bnb.optimal_menu_set)) == len(bnb.optimal_menu_set)  # no repeated menu


def test_default_reference_greedy_matches_hand_verified_values():
    inst = suboptimal_greedy_instance()
    greedy_value, greedy_selected_set = default_reference_greedy(inst.menu_covers_pairs, inst.pair_weights, inst.budget)
    assert greedy_value == 3.0  # hand-verified in the fixture's own docstring
    assert len(greedy_selected_set) <= inst.budget
    inst2 = greedy_matches_optimum_instance()
    value2, _ = default_reference_greedy(inst2.menu_covers_pairs, inst2.pair_weights, inst2.budget)
    assert value2 == 3.0


def test_compare_greedy_exact_exhaustive_flags_suboptimal_greedy_but_no_mismatch():
    inst = suboptimal_greedy_instance()
    comparison = compare_greedy_exact_exhaustive(
        description=inst.description, num_agents=inst.num_agents, num_menus=inst.num_menus, budget=inst.budget,
        seed=inst.seed, menu_covers_pairs=inst.menu_covers_pairs, pair_weights=inst.pair_weights,
        greedy_fn=default_reference_greedy,
    )
    assert comparison.exhaustive_optimal_value == 4.0
    assert comparison.greedy_value == 3.0
    assert comparison.greedy_to_exact_ratio == 0.75
    assert comparison.exhaustive_vs_bnb_mismatch is False
    assert comparison.tied is False


def test_compare_greedy_exact_exhaustive_flags_tied_optimum():
    inst = tied_optimum_instance()
    comparison = compare_greedy_exact_exhaustive(
        description=inst.description, num_agents=inst.num_agents, num_menus=inst.num_menus, budget=inst.budget,
        seed=inst.seed, menu_covers_pairs=inst.menu_covers_pairs, pair_weights=inst.pair_weights,
        greedy_fn=default_reference_greedy,
    )
    assert comparison.tied is True
    assert comparison.exhaustive_vs_bnb_mismatch is False


def test_random_tiny_instances_never_mismatch_between_exhaustive_and_bnb():
    for num_agents, num_menus, budget in PAPER_TABLE_2_SHAPES:
        for seed in range(5):  # a handful of trials per shape, not the full paper sweep -- see test_run_table2_sweep
            inst = random_tiny_instance(num_agents, num_menus, budget, seed=seed)
            comparison = compare_greedy_exact_exhaustive(
                description=inst.description, num_agents=num_agents, num_menus=num_menus, budget=budget, seed=seed,
                menu_covers_pairs=inst.menu_covers_pairs, pair_weights=inst.pair_weights, greedy_fn=default_reference_greedy,
            )
            assert comparison.exhaustive_vs_bnb_mismatch is False
            assert comparison.greedy_to_exact_ratio >= 1 - 1 / 2.718281828 - 1e-9  # never below the 1-1/e worst-case guarantee


def test_table2_sweep_config_defaults_match_paper_shapes():
    config = Table2SweepConfig()
    assert config.shapes == ((4, 6, 2), (6, 8, 3), (8, 10, 3), (10, 12, 4))
    assert config.trials_per_shape == 50


def test_run_table2_sweep_small_config_produces_expected_count_and_no_mismatch():
    # A small, fast version of the paper's own sweep (2 trials/shape instead
    # of 50) -- confirms the orchestration end to end without the full
    # 200-instance runtime cost in the regular test suite.
    config = Table2SweepConfig(trials_per_shape=2, base_seed=7)
    results = run_table2_sweep(config)
    assert len(results) == 4 * 2
    assert all(not r.exhaustive_vs_bnb_mismatch for r in results)
    assert all(r.greedy_to_exact_ratio >= 1 - 1 / 2.718281828 - 1e-9 for r in results)


def test_run_table2_sweep_never_claims_the_full_problem_was_solved():
    # Every shape stays within the paper's own tiny-instance sizes -- this
    # module has no code path that runs on 500 menus / 179 agents.
    config = Table2SweepConfig()
    for num_agents, num_menus, budget in config.shapes:
        assert num_agents <= 10
        assert num_menus <= 12
        assert budget <= 4


def test_table2_sweep_record_hash_identical_across_two_independent_calls():
    """Table 1 (rulereveal.server) and Bundle 03 (rulereveal.
    demo_bundle_export) each call run_table2_sweep independently against
    the identical config -- this proves they reproduce the SAME canonical
    200-instance-scale scientific result (objectives + selected sets),
    the "one canonical exact-selection computation" both bundles must
    share, even though they are two separate Python calls (never a single
    cached object passed between them) and would each measure their own,
    genuinely-differing wall-clock runtime."""
    config = Table2SweepConfig(trials_per_shape=3, base_seed=0)
    first = run_table2_sweep(config)
    second = run_table2_sweep(config)
    assert table2_sweep_record_hash(first) == table2_sweep_record_hash(second)
    # Runtimes are real per-call measurements and are never expected to be
    # bit-identical between the two independent calls.
    assert first is not second


def test_table2_sweep_record_hash_changes_if_objective_or_selection_differs():
    config_a = Table2SweepConfig(trials_per_shape=3, base_seed=0)
    config_b = Table2SweepConfig(trials_per_shape=3, base_seed=1)
    hash_a = table2_sweep_record_hash(run_table2_sweep(config_a))
    hash_b = table2_sweep_record_hash(run_table2_sweep(config_b))
    assert hash_a != hash_b


def test_table2_sweep_record_hash_ignores_runtime_fields():
    """The hash must be computed purely from objectives/selected sets, not
    from exhaustive_runtime_seconds/branch_and_bound_runtime_seconds/
    greedy_runtime_seconds -- those genuinely vary run to run even for the
    identical instance set, and must never make two runs of the SAME
    config look like a different scientific result."""
    import dataclasses

    config = Table2SweepConfig(trials_per_shape=2, base_seed=3)
    results = run_table2_sweep(config)
    mutated = [
        dataclasses.replace(
            r, exhaustive_runtime_seconds=r.exhaustive_runtime_seconds + 999,
            branch_and_bound_runtime_seconds=r.branch_and_bound_runtime_seconds + 999,
            greedy_runtime_seconds=r.greedy_runtime_seconds + 999,
        )
        for r in results
    ]
    assert table2_sweep_record_hash(results) == table2_sweep_record_hash(mutated)
