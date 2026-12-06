"""Tests for src/rulereveal/j2.py: distances, pair weights, pair-index
ordering, and candidate-menu coverage bitsets. All hand-computable, small,
synthetic arrays -- no the matrix producer data or menu-bank generation involved.
"""

from __future__ import annotations

import numpy as np
import pytest

from rulereveal.j2 import (
    build_menu_coverage,
    build_pair_index,
    build_pair_weights,
    compute_action_distance,
    compute_regret_distance,
)

# --- compute_action_distance --------------------------------------------------


def test_action_distance_hand_computed_example():
    # 3 agents, 4 menus. Agents 0 and 1 disagree on menus 0 and 2 (weight 0.25 each);
    # agents 0 and 2 disagree on every menu; agents 1 and 2 disagree on menus 1,2,3.
    actions = np.array(
        [
            [1, 1, 1, 1],
            [2, 1, 2, 1],
            [1, 2, 2, 2],
        ]
    )
    weights = np.array([0.25, 0.25, 0.25, 0.25])
    distance = compute_action_distance(actions, weights)
    assert distance[0, 1] == pytest.approx(0.5)  # menus 0, 2 differ
    assert distance[0, 2] == pytest.approx(0.75)  # menus 1, 2, 3 differ
    assert distance[1, 2] == pytest.approx(0.75)  # menus 1, 2, 3 differ


def test_action_distance_is_symmetric_with_zero_diagonal():
    rng = np.random.default_rng(0)
    actions = rng.integers(0, 3, size=(5, 6))
    weights = np.full(6, 1 / 6)
    distance = compute_action_distance(actions, weights)
    assert np.allclose(distance, distance.T)
    assert np.allclose(np.diag(distance), 0.0)
    assert (distance >= 0).all() and (distance <= 1.0 + 1e-9).all()


def test_action_distance_custom_weights_differ_from_uniform():
    actions = np.array([[1, 2], [2, 2]])
    uniform = compute_action_distance(actions, np.array([0.5, 0.5]))
    custom = compute_action_distance(actions, np.array([0.9, 0.1]))
    assert uniform[0, 1] == pytest.approx(0.5)
    assert custom[0, 1] == pytest.approx(0.9)


# --- compute_regret_distance --------------------------------------------------


def test_regret_distance_hand_computed_example():
    regret = np.array(
        [
            [0.1, 0.2, 0.3],
            [0.4, 0.2, 0.9],
        ]
    )
    weights = np.array([0.5, 0.25, 0.25])
    distance = compute_regret_distance(regret, weights)
    expected = 0.5 * abs(0.1 - 0.4) + 0.25 * abs(0.2 - 0.2) + 0.25 * abs(0.3 - 0.9)
    assert distance[0, 1] == pytest.approx(expected)
    assert distance[1, 0] == pytest.approx(expected)


def test_regret_distance_is_symmetric_with_zero_diagonal_and_bounded():
    rng = np.random.default_rng(1)
    regret = rng.uniform(0, 1, size=(4, 5))
    weights = np.full(5, 0.2)
    distance = compute_regret_distance(regret, weights)
    assert np.allclose(distance, distance.T)
    assert np.allclose(np.diag(distance), 0.0)
    assert (distance >= 0).all() and (distance <= 1.0 + 1e-9).all()


def test_regret_distance_custom_weights_differ_from_uniform():
    regret = np.array([[0.0, 1.0], [1.0, 1.0]])
    uniform = compute_regret_distance(regret, np.array([0.5, 0.5]))
    custom = compute_regret_distance(regret, np.array([0.9, 0.1]))
    assert uniform[0, 1] == pytest.approx(0.5)
    assert custom[0, 1] == pytest.approx(0.9)


# --- build_pair_weights ---------------------------------------------------------


def test_graded_pair_weights_hand_computed():
    distance = np.array([[0.0, 0.4], [0.4, 0.0]])
    prior = np.array([0.3, 0.7])
    pair_weights = build_pair_weights(distance, prior, mode="graded")
    expected = 0.3 * 0.7 * 0.4
    assert pair_weights[0, 1] == pytest.approx(expected)
    assert pair_weights[1, 0] == pytest.approx(expected)
    assert pair_weights[0, 0] == 0.0 and pair_weights[1, 1] == 0.0


def test_threshold_pair_weights_hand_computed():
    distance = np.array([[0.0, 0.5, 0.2], [0.5, 0.0, 0.05], [0.2, 0.05, 0.0]])
    prior = np.array([0.2, 0.3, 0.5])
    pair_weights = build_pair_weights(distance, prior, mode="threshold", epsilon=0.2)
    # 0.5 > 0.2 -> included; 0.2 > 0.2 is False (strict) -> excluded; 0.05 > 0.2 -> excluded.
    assert pair_weights[0, 1] == pytest.approx(0.2 * 0.3)
    assert pair_weights[0, 2] == 0.0
    assert pair_weights[1, 2] == 0.0


def test_threshold_uses_strict_greater_than_not_greater_equal():
    distance = np.array([[0.0, 0.2], [0.2, 0.0]])
    prior = np.array([0.5, 0.5])
    pair_weights = build_pair_weights(distance, prior, mode="threshold", epsilon=0.2)
    assert pair_weights[0, 1] == 0.0  # distance == epsilon must NOT count


def test_threshold_mode_requires_epsilon():
    distance = np.zeros((2, 2))
    prior = np.array([0.5, 0.5])
    with pytest.raises(ValueError, match="epsilon is required"):
        build_pair_weights(distance, prior, mode="threshold")


def test_threshold_epsilon_out_of_range_rejected():
    distance = np.zeros((2, 2))
    prior = np.array([0.5, 0.5])
    with pytest.raises(ValueError, match="between 0 and 1"):
        build_pair_weights(distance, prior, mode="threshold", epsilon=1.5)
    with pytest.raises(ValueError, match="between 0 and 1"):
        build_pair_weights(distance, prior, mode="threshold", epsilon=-0.1)


def test_graded_mode_rejects_explicit_epsilon():
    distance = np.zeros((2, 2))
    prior = np.array([0.5, 0.5])
    with pytest.raises(ValueError, match="graded mode never uses epsilon"):
        build_pair_weights(distance, prior, mode="graded", epsilon=0.1)


def test_pair_weights_reject_negative_prior():
    distance = np.zeros((2, 2))
    with pytest.raises(ValueError, match="nonnegative"):
        build_pair_weights(distance, np.array([-0.1, 1.1]), mode="graded")


def test_pair_weights_reject_prior_not_summing_to_one():
    distance = np.zeros((2, 2))
    with pytest.raises(ValueError, match="sum to 1"):
        build_pair_weights(distance, np.array([0.3, 0.3]), mode="graded")


def test_pair_weights_symmetric_nonnegative_zero_diagonal():
    rng = np.random.default_rng(2)
    n = 6
    raw = rng.uniform(0, 1, size=(n, n))
    distance = (raw + raw.T) / 2
    np.fill_diagonal(distance, 0.0)
    prior = rng.uniform(0.1, 1.0, size=n)
    prior = prior / prior.sum()
    pair_weights = build_pair_weights(distance, prior, mode="graded")
    assert np.allclose(pair_weights, pair_weights.T)
    assert (pair_weights >= 0).all()
    assert np.allclose(np.diag(pair_weights), 0.0)


def test_mode_must_be_graded_or_threshold():
    distance = np.zeros((2, 2))
    prior = np.array([0.5, 0.5])
    with pytest.raises(ValueError, match="mode must be one of"):
        build_pair_weights(distance, prior, mode="bogus")


# --- build_pair_index ------------------------------------------------------------


def test_pair_index_is_deterministic_and_ordered():
    pairs = build_pair_index(4)
    assert pairs == [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]


def test_pair_index_length_matches_combinations():
    for n in (2, 3, 5, 8):
        pairs = build_pair_index(n)
        assert len(pairs) == n * (n - 1) // 2
        assert len(set(pairs)) == len(pairs)


# --- build_menu_coverage ------------------------------------------------------


def test_menu_coverage_hand_computed_example():
    # 3 agents -> pairs (0,1)=bit0, (0,2)=bit1, (1,2)=bit2 (build_pair_index order).
    # Menu 0: all three actions equal -> no pair separated -> bitset 0.
    # Menu 1: agent 0 differs from 1 and 2, agents 1 and 2 agree -> bits 0,1 set -> 0b011 = 3.
    actions = np.array(
        [
            [1, 5],
            [1, 9],
            [1, 9],
        ]
    )
    coverage = build_menu_coverage(actions)
    assert coverage == [0, 3]


def test_identical_agents_are_never_separated():
    actions = np.array([[1, 2, 3], [1, 2, 3]])  # two identical agents
    coverage = build_menu_coverage(actions)
    assert coverage == [0, 0, 0]


def test_unique_actions_separate_expected_pairs():
    # 4 agents, all-different actions on one menu -> every pair separated -> full bitset.
    actions = np.array([[1], [2], [3], [4]])
    coverage = build_menu_coverage(actions)
    num_pairs = 4 * 3 // 2
    assert coverage == [(1 << num_pairs) - 1]


def test_menu_coverage_returns_plain_python_ints():
    actions = np.array([[1, 2], [2, 2]])
    coverage = build_menu_coverage(actions)
    assert all(isinstance(bitset, int) for bitset in coverage)


def test_menu_coverage_serialization_round_trips_without_pickle():
    actions = np.array([[1, 2, 1], [2, 2, 1], [1, 1, 2]])
    coverage = build_menu_coverage(actions)
    serialized = [str(bitset) for bitset in coverage]  # what menu_coverage.csv stores
    reconstructed = [int(s) for s in serialized]
    assert reconstructed == coverage


def test_menu_coverage_handles_large_agent_counts_without_precision_loss():
    # 65 agents -> 2080 pairs, comfortably exceeding a 64-bit integer's bit width.
    num_agents = 65
    actions = np.arange(num_agents).reshape(-1, 1)  # every agent distinct on this one menu
    coverage = build_menu_coverage(actions)
    num_pairs = num_agents * (num_agents - 1) // 2
    assert coverage[0] == (1 << num_pairs) - 1
    assert coverage[0].bit_length() == num_pairs
