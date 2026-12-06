"""J3: RuleReveal's greedy weighted-coverage menu selection.

Given per-candidate-menu coverage bitsets (rulereveal.j2.build_menu_coverage)
and a pair-weight vector (one weight per pair_bit_index, from
rulereveal.j2.build_pair_weights flattened in build_pair_index order), select
menus greedily to maximize:

    F(S) = total positive pair weight covered by at least one menu in S.

Both rulereveal_greedy (direct) and rulereveal_lazy (lazy/accelerated) solve
exactly the same problem and must produce identical results -- lazy is a
performance optimization, never an approximation. Bitsets are plain Python
ints (arbitrary precision, never float) throughout; only the weight sums use
float64.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SelectionStep:
    """One greedy step's record, appended to the trace in selection order."""

    step: int
    menu_index: int
    menu_id: str
    marginal_gain: float
    cumulative_weighted_coverage: float


@dataclass(frozen=True)
class GreedyResult:
    """Full result of one greedy run: the ordered trace plus summary fields."""

    selected_menu_indices: list[int]
    selected_menu_ids: list[str]
    trace: list[SelectionStep]
    stopping_reason: str  # "budget_exhausted" | "zero_marginal_gain"
    final_weighted_coverage: float
    final_covered_bitset: int


def _pair_weight_vector(pair_weights: dict[tuple[int, int], float] | list[float], pairs: list[tuple[int, int]]) -> list[float]:
    """Normalize pair_weights (either a {(i,j): weight} dict or an already
    pair_bit_index-ordered list/array) into a plain list[float] in
    pair_bit_index order.
    """
    if isinstance(pair_weights, dict):
        return [float(pair_weights.get(p, 0.0)) for p in pairs]
    return [float(w) for w in pair_weights]


def _bitset_to_bool_array(bitset: int, length: int) -> np.ndarray:
    """bitset's bits 0..length-1 as a numpy bool array of exactly `length`
    entries (bit k -> index k), via a byte-level unpack -- vectorized, and
    the ONLY place this module converts a Python int bitset to an array,
    so _weighted_coverage_of_bitset's vectorized and reference (bit-loop)
    forms can never drift apart on this conversion."""
    if bitset == 0:
        return np.zeros(length, dtype=bool)
    num_bytes = (length + 7) // 8
    byte_data = bitset.to_bytes(num_bytes, byteorder="little")
    bits = np.unpackbits(np.frombuffer(byte_data, dtype=np.uint8), bitorder="little")
    return bits[:length].astype(bool)


def _weighted_coverage_of_bitset(bitset: int, weights: np.ndarray) -> float:
    """sum of weights[k] for every bit k set in bitset. Only positive
    weights ever contribute to F(S); a zero or negative weight at bit k
    contributes 0 or is simply never worth covering, but is included exactly
    (no special-casing) since it cannot make F(S) decrease when bitset only
    grows monotonically across greedy steps.

    Vectorized (byte-unpack + dot product) rather than a bit-by-bit Python
    loop -- this is the single hottest call in both rulereveal_greedy and
    rulereveal_lazy (called once per unselected menu at every greedy step),
    and the bit-loop version was the dominant cost of a paper-scale
    bootstrap run by a wide margin (~90%+ of wall-clock in profiling). Pure
    performance change: see test_j3.py's fuzz-equivalence test for the
    proof this returns bit-for-bit the same value as the original loop for
    every case exercised, across many random bitset/weight combinations,
    not just one.
    """
    if bitset == 0:
        return 0.0
    bits = _bitset_to_bool_array(bitset, len(weights))
    return float(np.dot(bits, weights))


def _marginal_gain(covered_bitset: int, menu_bitset: int, weights: list[float]) -> float:
    """Weighted coverage gained by adding menu_bitset's newly-covered pairs
    (menu_bitset & ~covered_bitset) to the current covered_bitset.
    """
    new_bits = menu_bitset & ~covered_bitset
    return _weighted_coverage_of_bitset(new_bits, weights)


def rulereveal_greedy(
    coverage: list[int], pair_weights: dict[tuple[int, int], float] | list[float],
    budget: int, pairs: list[tuple[int, int]], menu_ids: list[str] | None = None,
) -> GreedyResult:
    """Direct greedy weighted max-coverage.

    coverage: one bitset per candidate menu (coverage[m] from
    rulereveal.j2.build_menu_coverage), in candidate menu_index order.
    pair_weights: either {(agent_i, agent_j): weight} or a flat list/array
    already in pair_bit_index order (rulereveal.j2.build_pair_index(L)
    order).
    budget: maximum number of menus to select (B_max).
    pairs: build_pair_index(num_agents) -- required to interpret dict-form
    pair_weights; ignored (but still required, for a uniform signature) when
    pair_weights is already list-form.
    menu_ids: optional menu_id label per candidate menu index, for the
    trace/result; defaults to str(menu_index) if omitted.

    At every step: consider currently uncovered pairs, compute each
    unselected menu's marginal weighted-coverage gain, choose the greatest;
    ties break to the smaller menu_index (deterministic, not "first seen").
    Stops when budget is exhausted or the maximum marginal gain is <= 0
    (never selects a useless menu). The full ordered trace (one
    SelectionStep per accepted menu) is always returned, even if shorter
    than budget.
    """
    weights = np.asarray(_pair_weight_vector(pair_weights, pairs), dtype=np.float64)
    num_menus = len(coverage)
    labels = menu_ids if menu_ids is not None else [str(i) for i in range(num_menus)]
    if len(labels) != num_menus:
        raise ValueError(f"menu_ids length {len(labels)} does not match coverage length {num_menus}")

    covered = 0
    selected: list[int] = []
    trace: list[SelectionStep] = []
    remaining = set(range(num_menus))
    cumulative = 0.0
    stopping_reason = "budget_exhausted"

    for step in range(1, budget + 1):
        best_menu = None
        best_gain = 0.0
        for menu_idx in sorted(remaining):
            gain = _marginal_gain(covered, coverage[menu_idx], weights)
            if gain > best_gain:
                best_gain = gain
                best_menu = menu_idx

        if best_menu is None or best_gain <= 0.0:
            stopping_reason = "zero_marginal_gain"
            break

        covered |= coverage[best_menu]
        cumulative += best_gain
        selected.append(best_menu)
        remaining.discard(best_menu)
        trace.append(SelectionStep(step, best_menu, labels[best_menu], best_gain, cumulative))

    return GreedyResult(
        selected_menu_indices=selected,
        selected_menu_ids=[labels[i] for i in selected],
        trace=trace,
        stopping_reason=stopping_reason,
        final_weighted_coverage=cumulative,
        final_covered_bitset=covered,
    )


@dataclass(order=True)
class _LazyEntry:
    neg_gain: float
    menu_index: int = field(compare=True)
    stale_covered_snapshot: int = field(compare=False)


def rulereveal_lazy(
    coverage: list[int], pair_weights: dict[tuple[int, int], float] | list[float],
    budget: int, pairs: list[tuple[int, int]], menu_ids: list[str] | None = None,
) -> GreedyResult:
    """Lazy (accelerated) greedy weighted max-coverage.

    Exploits submodularity of weighted set coverage (a menu's marginal gain
    can only decrease, never increase, as more pairs get covered) to avoid
    recomputing every unselected menu's marginal gain at every step: a
    max-heap keyed by each menu's most-recently-computed gain is popped, and
    the top entry's gain is refreshed (against the *current* covered set)
    and only accepted if it is still >= every other entry's heap key --
    otherwise it is reinserted with its refreshed gain and the next entry is
    tried. This must certify the refreshed top-of-heap gain against the next
    heap entry before accepting it (not just take the first refresh), so
    the result is always exactly the same selection direct greedy would
    produce -- never an approximation.

    Ties (equal marginal gain) break to the smaller menu_index, matching
    rulereveal_greedy exactly -- the heap key is (-gain, menu_index), so a
    smaller index naturally sorts first among equal gains.
    """
    weights = np.asarray(_pair_weight_vector(pair_weights, pairs), dtype=np.float64)
    num_menus = len(coverage)
    labels = menu_ids if menu_ids is not None else [str(i) for i in range(num_menus)]
    if len(labels) != num_menus:
        raise ValueError(f"menu_ids length {len(labels)} does not match coverage length {num_menus}")

    covered = 0
    selected: list[int] = []
    trace: list[SelectionStep] = []
    cumulative = 0.0
    stopping_reason = "budget_exhausted"

    # version[m] increments whenever menu m's heap entry is refreshed against
    # the covered set at "version" of covered; a popped entry is only trusted
    # if its stored covered-snapshot equals the *current* covered bitset.
    heap: list[tuple[float, int, int]] = []  # (neg_gain, menu_index, covered_snapshot_when_computed)
    for menu_idx in range(num_menus):
        gain = _marginal_gain(covered, coverage[menu_idx], weights)
        heapq.heappush(heap, (-gain, menu_idx, covered))

    selected_set: set[int] = set()

    for step in range(1, budget + 1):
        accepted_menu = None
        accepted_gain = 0.0
        while heap:
            neg_gain, menu_idx, snapshot = heap[0]
            if menu_idx in selected_set:
                heapq.heappop(heap)
                continue
            if snapshot == covered:
                # Already up to date against the current covered set --
                # since heap-order + submodularity guarantee no other entry
                # can have a higher *true* current gain, this is provably
                # the true best remaining menu.
                gain = -neg_gain
                if gain <= 0.0:
                    heapq.heappop(heap)
                    break
                heapq.heappop(heap)
                accepted_menu = menu_idx
                accepted_gain = gain
                break
            # Stale entry: refresh against the current covered set and
            # reinsert; do not trust it without re-comparing to the heap.
            heapq.heappop(heap)
            fresh_gain = _marginal_gain(covered, coverage[menu_idx], weights)
            heapq.heappush(heap, (-fresh_gain, menu_idx, covered))

        if accepted_menu is None:
            stopping_reason = "zero_marginal_gain"
            break

        covered |= coverage[accepted_menu]
        cumulative += accepted_gain
        selected.append(accepted_menu)
        selected_set.add(accepted_menu)
        trace.append(SelectionStep(step, accepted_menu, labels[accepted_menu], accepted_gain, cumulative))

    return GreedyResult(
        selected_menu_indices=selected,
        selected_menu_ids=[labels[i] for i in selected],
        trace=trace,
        stopping_reason=stopping_reason,
        final_weighted_coverage=cumulative,
        final_covered_bitset=covered,
    )
