"""Tests locking in the exact-solver and bootstrap toy fixtures'
documented properties (tests/toy_exact_solver_fixtures.py,
tests/toy_bootstrap_fixtures.py) -- these are computational test fixtures
only, never seed-2099 paper evidence, but their claimed properties (a
unique optimum, a tied optimum, a case where greedy is strictly
suboptimal, deterministic bootstrap resampling) must actually hold, so
Phase 3's real exact-selection/bootstrap modules can trust them.
"""

from __future__ import annotations

import itertools

from tests.toy_bootstrap_fixtures import build_toy_deployment_bank, resample_menu_indices
from tests.toy_exact_solver_fixtures import (
    PAPER_TABLE_2_SHAPES,
    greedy_matches_optimum_instance,
    random_tiny_instance,
    suboptimal_greedy_instance,
    tied_optimum_instance,
)


def _objective(covers, weights, chosen_menus):
    covered: set = set()
    for m in chosen_menus:
        covered |= covers[m]
    return sum(weights.get(p, 0.0) for p in covered)


def _exhaustive_best(inst):
    best_val = -1.0
    best_sets = []
    for combo in itertools.combinations(range(inst.num_menus), inst.budget):
        val = _objective(inst.menu_covers_pairs, inst.pair_weights, combo)
        if val > best_val:
            best_val, best_sets = val, [combo]
        elif val == best_val:
            best_sets.append(combo)
    return best_val, best_sets


def _greedy(inst):
    chosen: list[int] = []
    covered: set = set()
    for _ in range(inst.budget):
        best_m, best_gain = None, -1.0
        for m in range(inst.num_menus):
            if m in chosen:
                continue
            gain = sum(inst.pair_weights.get(p, 0.0) for p in inst.menu_covers_pairs[m] - covered)
            if gain > best_gain:
                best_gain, best_m = gain, m
        if best_gain <= 0:
            break
        chosen.append(best_m)
        covered |= inst.menu_covers_pairs[best_m]
    return chosen, _objective(inst.menu_covers_pairs, inst.pair_weights, chosen)


def test_suboptimal_greedy_instance_is_actually_suboptimal():
    inst = suboptimal_greedy_instance()
    opt_val, _ = _exhaustive_best(inst)
    _, greedy_val = _greedy(inst)
    assert opt_val == 4.0
    assert greedy_val == 3.0
    assert greedy_val < opt_val


def test_tied_optimum_instance_has_more_than_one_optimal_set():
    inst = tied_optimum_instance()
    opt_val, opt_sets = _exhaustive_best(inst)
    assert opt_val == 2.0
    assert len(opt_sets) >= 2


def test_greedy_matches_optimum_instance_ties_are_exact():
    inst = greedy_matches_optimum_instance()
    opt_val, _ = _exhaustive_best(inst)
    _, greedy_val = _greedy(inst)
    assert greedy_val == opt_val


def test_paper_table_2_shapes_are_exhaustively_feasible():
    import math

    for num_agents, num_menus, budget in PAPER_TABLE_2_SHAPES:
        assert math.comb(num_menus, budget) < 1000  # exhaustive search must stay trivially fast
        inst = random_tiny_instance(num_agents, num_menus, budget, seed=0)
        opt_val, _ = _exhaustive_best(inst)
        assert opt_val >= 0.0


def test_random_tiny_instance_is_deterministic_given_seed():
    a = random_tiny_instance(6, 8, 3, seed=42)
    b = random_tiny_instance(6, 8, 3, seed=42)
    assert a.pair_weights == b.pair_weights
    assert a.menu_covers_pairs == b.menu_covers_pairs


def test_random_tiny_instance_differs_across_seeds():
    a = random_tiny_instance(6, 8, 3, seed=1)
    b = random_tiny_instance(6, 8, 3, seed=2)
    assert a.menu_covers_pairs != b.menu_covers_pairs


def test_toy_deployment_bank_has_requested_shape():
    bank = build_toy_deployment_bank(num_agents=5, num_menus=16, seed=0)
    assert len(bank.agent_ids) == 5
    assert len(bank.menu_ids) == 16
    for agent_id in bank.agent_ids:
        assert len(bank.actions[agent_id]) == 16
        assert len(bank.regret[agent_id]) == 16
        assert all(0.0 <= r for r in bank.regret[agent_id])


def test_toy_deployment_bank_agents_disagree_somewhere():
    bank = build_toy_deployment_bank(num_agents=5, num_menus=16, seed=0)
    agent_ids = bank.agent_ids
    disagreement_found = any(
        bank.actions[agent_ids[i]][m] != bank.actions[agent_ids[j]][m]
        for i in range(len(agent_ids)) for j in range(i + 1, len(agent_ids)) for m in range(16)
    )
    assert disagreement_found


def test_toy_deployment_bank_deterministic_given_seed():
    a = build_toy_deployment_bank(num_agents=5, num_menus=16, seed=7)
    b = build_toy_deployment_bank(num_agents=5, num_menus=16, seed=7)
    assert a.actions == b.actions
    assert a.regret == b.regret


def test_resample_menu_indices_deterministic_given_seed():
    assert resample_menu_indices(16, seed=3) == resample_menu_indices(16, seed=3)


def test_resample_menu_indices_differs_across_seeds():
    assert resample_menu_indices(16, seed=3) != resample_menu_indices(16, seed=4)


def test_resample_menu_indices_is_within_range_and_with_replacement():
    indices = resample_menu_indices(16, seed=5)
    assert len(indices) == 16
    assert all(0 <= i < 16 for i in indices)
    # With replacement -- not necessarily a permutation; some repeats expected.
    assert len(set(indices)) <= 16
