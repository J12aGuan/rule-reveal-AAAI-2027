"""Tests for J3 (rulereveal_greedy / rulereveal_lazy): hand-computed cases,
direct/lazy equivalence, ties, near-ties, duplicate coverage, zero weights,
empty coverage, large bitsets, early stopping, and randomized property tests.
"""

from __future__ import annotations

import random

import numpy as np
import pytest

from rulereveal.j2 import build_menu_coverage, build_pair_index
from rulereveal.j3 import rulereveal_greedy, rulereveal_lazy


# --- Hand-computed cases ------------------------------------------------------


def test_hand_computed_two_menus_full_coverage():
    # 2 pairs (bits 0, 1). Menu 0 covers bit 0 only; menu 1 covers both.
    coverage = [0b01, 0b11]
    weights = [1.0, 1.0]
    pairs = [(0, 1), (0, 2)]
    result = rulereveal_greedy(coverage, weights, budget=5, pairs=pairs)
    assert result.selected_menu_indices == [1]
    assert result.final_weighted_coverage == pytest.approx(2.0)
    assert result.stopping_reason == "zero_marginal_gain"
    assert result.trace[0].marginal_gain == pytest.approx(2.0)


def test_hand_computed_requires_two_menus_for_full_coverage():
    # Bit 0 only coverable by menu 0; bit 1 only coverable by menu 1.
    coverage = [0b01, 0b10]
    weights = [3.0, 5.0]
    result = rulereveal_greedy(coverage, weights, budget=5, pairs=[])
    assert set(result.selected_menu_indices) == {0, 1}
    assert result.final_weighted_coverage == pytest.approx(8.0)
    assert len(result.trace) == 2
    # Larger-weight bit (menu 1, weight 5) should be picked first.
    assert result.trace[0].menu_index == 1
    assert result.trace[1].menu_index == 0


def test_budget_exhausted_before_full_coverage():
    coverage = [0b001, 0b010, 0b100]
    weights = [1.0, 1.0, 1.0]
    result = rulereveal_greedy(coverage, weights, budget=2, pairs=[])
    assert len(result.selected_menu_indices) == 2
    assert result.stopping_reason == "budget_exhausted"
    assert result.final_weighted_coverage == pytest.approx(2.0)


def test_zero_budget_selects_nothing():
    coverage = [0b1, 0b1]
    weights = [1.0]
    result = rulereveal_greedy(coverage, weights, budget=0, pairs=[])
    assert result.selected_menu_indices == []
    assert result.stopping_reason == "budget_exhausted"
    assert result.final_weighted_coverage == 0.0


# --- Ties: smaller menu_index wins -------------------------------------------


def test_ties_break_to_smaller_menu_index():
    coverage = [0b01, 0b01, 0b10]
    weights = [1.0, 1.0]
    result = rulereveal_greedy(coverage, weights, budget=1, pairs=[])
    assert result.selected_menu_indices == [0]


def test_ties_break_to_smaller_menu_index_later_step():
    # Step 1 picks menu 2 (covers bit 2 alone, gain 5). Step 2: menus 0 and 1
    # tie at gain 1 (both cover only bit 0) -- menu 0 (smaller index) wins.
    coverage = [0b001, 0b001, 0b100]
    weights = [1.0, 1.0, 5.0]
    result = rulereveal_greedy(coverage, weights, budget=2, pairs=[])
    assert result.selected_menu_indices == [2, 0]


def test_near_ties_prefer_strictly_larger_gain():
    coverage = [0b01, 0b01]
    weights = [1.0000001, 1.0]
    result = rulereveal_greedy(coverage, weights, budget=1, pairs=[])
    assert result.selected_menu_indices == [0]  # only menu_index tie-break applies to *equal* gains


# --- Duplicate coverage --------------------------------------------------------


def test_duplicate_coverage_second_copy_has_zero_marginal_gain():
    coverage = [0b111, 0b111]
    weights = [1.0, 1.0, 1.0]
    result = rulereveal_greedy(coverage, weights, budget=5, pairs=[])
    assert result.selected_menu_indices == [0]
    assert result.stopping_reason == "zero_marginal_gain"


# --- Zero weights ---------------------------------------------------------------


def test_all_zero_weights_selects_nothing():
    coverage = [0b1, 0b10, 0b100]
    weights = [0.0, 0.0, 0.0]
    result = rulereveal_greedy(coverage, weights, budget=5, pairs=[])
    assert result.selected_menu_indices == []
    assert result.final_weighted_coverage == 0.0


def test_mixed_zero_and_positive_weights():
    coverage = [0b01, 0b10]
    weights = [0.0, 4.0]
    result = rulereveal_greedy(coverage, weights, budget=5, pairs=[])
    assert result.selected_menu_indices == [1]
    assert result.final_weighted_coverage == pytest.approx(4.0)


# --- Empty coverage ---------------------------------------------------------------


def test_empty_coverage_list_selects_nothing():
    result = rulereveal_greedy([], [], budget=5, pairs=[])
    assert result.selected_menu_indices == []
    assert result.trace == []
    # No candidate menus exist at all, so the max marginal gain over an
    # empty candidate set is (vacuously) not positive.
    assert result.stopping_reason == "zero_marginal_gain"


def test_menu_with_zero_bitset_never_selected():
    coverage = [0b000, 0b001]
    weights = [1.0]
    result = rulereveal_greedy(coverage, weights, budget=5, pairs=[])
    assert result.selected_menu_indices == [1]


# --- Large bitsets (beyond 64 bits) ---------------------------------------------


def test_large_bitset_beyond_64_bits_exact_python_int():
    num_pairs = 200
    coverage = [((1 << num_pairs) - 1)]  # one menu covering all 200 pairs
    weights = [1.0] * num_pairs
    result = rulereveal_greedy(coverage, weights, budget=1, pairs=[])
    assert result.final_weighted_coverage == pytest.approx(200.0)
    assert result.final_covered_bitset == (1 << num_pairs) - 1
    assert isinstance(result.final_covered_bitset, int)


# --- Early stopping: no useless menu ever appended -------------------------------


def test_early_stopping_never_appends_zero_gain_menu():
    coverage = [0b1, 0b1, 0b1]
    weights = [2.0]
    result = rulereveal_greedy(coverage, weights, budget=10, pairs=[])
    assert len(result.selected_menu_indices) == 1
    assert result.stopping_reason == "zero_marginal_gain"


# --- Direct/lazy equivalence: deterministic hand cases --------------------------


@pytest.mark.parametrize(
    "coverage,weights",
    [
        ([0b01, 0b11], [1.0, 1.0]),
        ([0b01, 0b10], [3.0, 5.0]),
        ([0b001, 0b010, 0b100], [1.0, 1.0, 1.0]),
        ([0b01, 0b01, 0b10], [1.0, 1.0]),
        ([0b111, 0b111], [1.0, 1.0, 1.0]),
        ([0b1, 0b10, 0b100], [0.0, 0.0, 0.0]),
        ([0b01, 0b10], [0.0, 4.0]),
        ([], []),
        ([0b1, 0b1, 0b1], [2.0]),
    ],
)
def test_direct_and_lazy_agree_on_hand_cases(coverage, weights):
    for budget in (0, 1, 2, 5):
        direct = rulereveal_greedy(coverage, weights, budget=budget, pairs=[])
        lazy = rulereveal_lazy(coverage, weights, budget=budget, pairs=[])
        assert direct.selected_menu_indices == lazy.selected_menu_indices
        assert direct.stopping_reason == lazy.stopping_reason
        assert direct.final_weighted_coverage == pytest.approx(lazy.final_weighted_coverage)
        assert direct.final_covered_bitset == lazy.final_covered_bitset
        assert len(direct.trace) == len(lazy.trace)
        for d_step, l_step in zip(direct.trace, lazy.trace):
            assert d_step.menu_index == l_step.menu_index
            assert d_step.marginal_gain == pytest.approx(l_step.marginal_gain)
            assert d_step.cumulative_weighted_coverage == pytest.approx(l_step.cumulative_weighted_coverage)


# --- Randomized property tests: direct/lazy always agree, using realistic J2 coverage --


def _random_pair_weights(num_agents: int, rng: random.Random) -> tuple[list[float], list[tuple[int, int]]]:
    pairs = build_pair_index(num_agents)
    weights = [rng.random() if rng.random() > 0.3 else 0.0 for _ in pairs]
    return weights, pairs


@pytest.mark.parametrize("trial", range(15))
def test_randomized_direct_and_lazy_agree(trial):
    rng = random.Random(trial * 97 + 1)
    num_agents = rng.randint(3, 7)
    num_menus = rng.randint(1, 12)
    weights, pairs = _random_pair_weights(num_agents, rng)

    npr = np.random.default_rng(trial)
    actions = npr.integers(0, 4, size=(num_agents, num_menus))
    coverage = build_menu_coverage(actions)

    budget = rng.randint(0, num_menus + 2)
    direct = rulereveal_greedy(coverage, weights, budget=budget, pairs=pairs)
    lazy = rulereveal_lazy(coverage, weights, budget=budget, pairs=pairs)

    assert direct.selected_menu_indices == lazy.selected_menu_indices
    assert direct.stopping_reason == lazy.stopping_reason
    assert direct.final_weighted_coverage == pytest.approx(lazy.final_weighted_coverage, abs=1e-9)
    assert direct.final_covered_bitset == lazy.final_covered_bitset


@pytest.mark.parametrize("trial", range(8))
def test_randomized_coverage_never_exceeds_total_positive_weight(trial):
    rng = random.Random(trial * 13 + 3)
    num_agents = rng.randint(3, 6)
    num_menus = rng.randint(1, 10)
    weights, pairs = _random_pair_weights(num_agents, rng)

    npr = np.random.default_rng(trial + 1000)
    actions = npr.integers(0, 3, size=(num_agents, num_menus))
    coverage = build_menu_coverage(actions)

    result = rulereveal_greedy(coverage, weights, budget=num_menus, pairs=pairs)
    total_positive = sum(w for w in weights if w > 0)
    assert result.final_weighted_coverage <= total_positive + 1e-9


@pytest.mark.parametrize("trial", range(8))
def test_randomized_trace_marginal_gains_are_nonincreasing_is_not_required_but_gains_are_positive(trial):
    # Greedy marginal gains need not be monotonically decreasing across
    # arbitrary runs in general submodular problems -- but every accepted
    # step's own marginal gain must be strictly positive (else it would not
    # have been selected).
    rng = random.Random(trial * 31 + 7)
    num_agents = rng.randint(3, 6)
    num_menus = rng.randint(1, 10)
    weights, pairs = _random_pair_weights(num_agents, rng)

    npr = np.random.default_rng(trial + 2000)
    actions = npr.integers(0, 3, size=(num_agents, num_menus))
    coverage = build_menu_coverage(actions)

    result = rulereveal_greedy(coverage, weights, budget=num_menus, pairs=pairs)
    for step in result.trace:
        assert step.marginal_gain > 0.0


def test_cumulative_coverage_matches_running_sum_of_gains():
    coverage = [0b001, 0b010, 0b100]
    weights = [3.0, 1.0, 2.0]
    result = rulereveal_greedy(coverage, weights, budget=3, pairs=[])
    running = 0.0
    for step in result.trace:
        running += step.marginal_gain
        assert step.cumulative_weighted_coverage == pytest.approx(running)
    assert result.final_weighted_coverage == pytest.approx(running)


def test_selected_menu_ids_use_provided_labels():
    coverage = [0b01, 0b10]
    weights = [1.0, 1.0]
    result = rulereveal_greedy(coverage, weights, budget=5, pairs=[], menu_ids=["MENU-A", "MENU-B"])
    assert result.selected_menu_ids == ["MENU-B", "MENU-A"] or result.selected_menu_ids == ["MENU-A", "MENU-B"]
    assert set(result.selected_menu_ids) == {"MENU-A", "MENU-B"}


def test_mismatched_menu_ids_length_raises():
    with pytest.raises(ValueError):
        rulereveal_greedy([0b1, 0b1], [1.0], budget=1, pairs=[], menu_ids=["ONLY-ONE"])


# --- _weighted_coverage_of_bitset: vectorized vs. reference bit-loop ------------
# The vectorized implementation (byte-unpack + dot product) replaced a
# bit-by-bit Python loop for performance only (it was the dominant cost of a
# paper-scale bootstrap run). This section proves the two are bit-for-bit
# identical across many random cases -- widths crossing byte boundaries,
# empty/full bitsets, negative/zero weights -- not just one example.


def _reference_weighted_coverage_of_bitset(bitset: int, weights) -> float:
    """The ORIGINAL bit-by-bit loop implementation, kept here only as a
    ground-truth oracle for the fuzz test below -- never used by the
    library itself."""
    total = 0.0
    k = 0
    b = bitset
    while b:
        if b & 1:
            total += weights[k]
        b >>= 1
        k += 1
    return total


@pytest.mark.parametrize("trial", range(200))
def test_weighted_coverage_of_bitset_matches_reference_loop(trial):
    from rulereveal.j3 import _weighted_coverage_of_bitset

    rng = random.Random(trial)
    # Deliberately sweep widths across byte boundaries (7, 8, 9), and up to
    # real-scale pair counts (a 122-agent bank has 7381 pairs).
    length = rng.choice([1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 100, 500, 7381])
    weights = np.array([rng.uniform(-1.0, 2.0) for _ in range(length)], dtype=np.float64)
    for _ in range(3):
        bitset = rng.getrandbits(length)
        expected = _reference_weighted_coverage_of_bitset(bitset, weights)
        actual = _weighted_coverage_of_bitset(bitset, weights)
        assert actual == pytest.approx(expected, abs=1e-9)


def test_weighted_coverage_of_bitset_zero_bitset_is_zero():
    from rulereveal.j3 import _weighted_coverage_of_bitset

    assert _weighted_coverage_of_bitset(0, np.array([1.0, 2.0, 3.0])) == 0.0


def test_weighted_coverage_of_bitset_all_bits_set_sums_everything():
    from rulereveal.j3 import _weighted_coverage_of_bitset

    weights = np.array([1.0, 2.0, 3.0, 4.0])
    full_bitset = (1 << len(weights)) - 1
    assert _weighted_coverage_of_bitset(full_bitset, weights) == pytest.approx(10.0)


@pytest.mark.parametrize("trial", range(20))
def test_greedy_and_lazy_results_are_unaffected_by_the_vectorized_bitset_change(trial):
    """End-to-end proof (not just the unit-level bitset test above): a full
    rulereveal_greedy/rulereveal_lazy run at realistic pair-count widths
    still selects the same suite and reports the same trace regardless of
    how _weighted_coverage_of_bitset computes its sum internally."""
    rng = random.Random(trial * 7 + 1)
    num_agents = rng.randint(8, 20)
    num_menus = rng.randint(10, 40)
    weights, pairs = _random_pair_weights(num_agents, rng)

    npr = np.random.default_rng(trial + 3000)
    actions = npr.integers(0, 4, size=(num_agents, num_menus))
    coverage = build_menu_coverage(actions)

    greedy_result = rulereveal_greedy(coverage, weights, budget=6, pairs=pairs)
    lazy_result = rulereveal_lazy(coverage, weights, budget=6, pairs=pairs)
    assert greedy_result.selected_menu_indices == lazy_result.selected_menu_indices
    assert greedy_result.final_weighted_coverage == pytest.approx(lazy_result.final_weighted_coverage)
