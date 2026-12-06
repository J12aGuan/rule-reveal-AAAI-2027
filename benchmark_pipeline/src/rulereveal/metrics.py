"""Shared budget-curve metrics: consumed by J3 (rulereveal.j3) and every J5
baseline (rulereveal.j5) so coverage/redundancy/diagnostic math is computed
in exactly one place, never duplicated per method.

A "budget curve" is one row per integer budget 0..budget_max (default 50),
built from a selection *order* (a list of candidate menu indices, however
that order was produced -- greedy, random, or any other baseline) plus that
candidate bank's coverage bitsets and pair-weight vector. If the order is
shorter than budget_max (an early-stopping method), the curve plateaus:
later rows repeat the final covered state rather than inventing a new
selection (see docs -- "do not append useless selected menus").

For the default 500-menu candidate banks, budget_max defaults to 50 and the
menu-facing display samples DEFAULT_DISPLAY_POINTS from the full 0..50
curve -- but every integer prefix is always computed and saved, so moving
the displayed budget within the cached range never re-runs Python.

Column-by-column meaning of a BudgetCurveRow (the dashboard's primary
metric is normalized_weighted_coverage; the rest are technical detail):

- weighted_pair_coverage: raw covered positive-pair weight (a mass, not a
  fraction -- its ceiling is total_positive_weight(weights), which need not
  be 1.0). Kept unchanged/unrenamed for backward compatibility.
- normalized_weighted_coverage: weighted_pair_coverage / total_positive_
  weight(weights), always in [0, 1] (0.0 if the denominator is ~0). This is
  the primary, unit-independent scientific quantity -- "what fraction of
  the achievable positive-pair weight has been covered so far."
- unweighted_positive_pair_coverage: a COUNT (not a fraction) of
  positively-weighted pairs covered -- named "coverage" but literally an
  integer tally, included as an unweighted cross-check against the
  weighted quantity above.
- residual_weighted_ambiguity: total_positive_weight(weights) -
  weighted_pair_coverage -- the raw covered-weight mass's complement (not
  itself normalized; divide by the same total_positive_weight to get a
  residual fraction).
- provisional_weighted_redundancy: 1 - unique_covered_weight / sum(each
  selected menu's own individually-covered weight) -- how much of the
  selected menus' individual coverage overlaps with menus already
  selected (0 if nothing selected yet, or if the covered set is
  degenerate). Name intentionally left "provisional_" (an existing,
  unrelated naming convention -- never confused with a threshold's
  freeze/provisional status elsewhere in this codebase).
"""

from __future__ import annotations

from dataclasses import dataclass

DEFAULT_BUDGET_MAX = 50
DEFAULT_DISPLAY_POINTS = (0, 1, 2, 3, 4, 5, 10, 15, 20, 30, 40, 50)

REDUNDANCY_ZERO_DENOMINATOR_TOLERANCE = 1e-12


@dataclass(frozen=True)
class BudgetCurveRow:
    """One row of a budget curve, at a specific integer budget."""

    budget: int
    menu_index: int | None  # the menu newly added at this budget, or None (budget 0, or plateaued past the order)
    menu_id: str | None
    weighted_pair_coverage: float
    normalized_weighted_coverage: float
    unweighted_positive_pair_coverage: int
    residual_weighted_ambiguity: float
    provisional_weighted_redundancy: float
    average_pairwise_jaccard: float


def total_positive_weight(weights: list[float]) -> float:
    """Sum of every strictly positive pair weight -- F(S)'s asymptotic ceiling."""
    return sum(w for w in weights if w > 0)


def weighted_coverage_of_bitset(bitset: int, weights: list[float]) -> float:
    """sum of weights[k] for every bit k set in bitset (positive, zero, or
    negative weights all contribute their literal value -- callers wanting
    only the "positive ceiling" should use total_positive_weight).
    """
    total = 0.0
    k = 0
    b = bitset
    while b:
        if b & 1:
            total += weights[k]
        b >>= 1
        k += 1
    return total


def popcount(bitset: int) -> int:
    return bin(bitset).count("1")


def unweighted_positive_pair_coverage(bitset: int, weights: list[float]) -> int:
    """Count of pairs (bits) both set in bitset and assigned a strictly
    positive weight -- an unweighted count, never a weight sum.
    """
    count = 0
    k = 0
    b = bitset
    while b:
        if (b & 1) and weights[k] > 0:
            count += 1
        b >>= 1
        k += 1
    return count


def jaccard(bitset_a: int, bitset_b: int) -> float:
    """|a & b| / |a | b|, in bit-popcount terms. 0 if both bitsets are empty."""
    union = bitset_a | bitset_b
    if union == 0:
        return 0.0
    return popcount(bitset_a & bitset_b) / popcount(union)


def average_pairwise_jaccard(bitsets: list[int]) -> float:
    """Mean Jaccard overlap over every unordered pair of selected menus'
    coverage bitsets. 0.0 if fewer than two menus are selected.
    """
    n = len(bitsets)
    if n < 2:
        return 0.0
    total = 0.0
    count = 0
    for i in range(n):
        for j in range(i + 1, n):
            total += jaccard(bitsets[i], bitsets[j])
            count += 1
    return total / count


def normalize_weighted_coverage(weighted_pair_coverage: float, total_positive_weight_value: float) -> float:
    """weighted_pair_coverage / total_positive_weight_value, in [0, 1].

    0.0 when the denominator is ~0 (no positively-weighted pairs exist at
    all, e.g. a degenerate all-zero-weight configuration) -- never a
    division error or NaN, so this is always safe to display directly as a
    percentage. This is the primary, unit-independent coverage quantity;
    weighted_pair_coverage itself remains the raw covered-weight mass
    (unbounded by any fixed ceiling other than total_positive_weight_value),
    kept unchanged and unrenamed for backward compatibility.
    """
    if abs(total_positive_weight_value) < REDUNDANCY_ZERO_DENOMINATOR_TOLERANCE:
        return 0.0
    return weighted_pair_coverage / total_positive_weight_value


def provisional_weighted_redundancy(weighted_union_coverage: float, individual_covered_weight_sum: float) -> float:
    """1 - unique_covered_weight / sum(individual_selected_menu_covered_weight).

    0 when the denominator is ~0 (no menus selected, or every selected
    menu covers zero positively-weighted pairs) -- never a division error.
    """
    if abs(individual_covered_weight_sum) < REDUNDANCY_ZERO_DENOMINATOR_TOLERANCE:
        return 0.0
    return 1.0 - (weighted_union_coverage / individual_covered_weight_sum)


def build_budget_curve(
    order: list[int], coverage: list[int], weights: list[float], budget_max: int = DEFAULT_BUDGET_MAX,
    menu_ids: list[str] | None = None,
) -> list[BudgetCurveRow]:
    """Build the full 0..budget_max budget curve for one selection order.

    order: candidate menu indices in the order they were selected (may be
    shorter than budget_max -- e.g. a method that stops early, or a
    baseline never asked to fill the full budget). Rows beyond len(order)
    plateau: they repeat the final covered state with menu_index=None,
    never inventing a new selection.
    """
    covered = 0
    selected_bitsets: list[int] = []
    individual_sum = 0.0
    rows: list[BudgetCurveRow] = []

    for budget in range(0, budget_max + 1):
        menu_index: int | None = None
        if 1 <= budget <= len(order):
            menu_index = order[budget - 1]
            bitset = coverage[menu_index]
            covered |= bitset
            selected_bitsets.append(bitset)
            individual_sum += weighted_coverage_of_bitset(bitset, weights)

        wpc = weighted_coverage_of_bitset(covered, weights)
        total_positive = total_positive_weight(weights)
        normalized_wpc = normalize_weighted_coverage(wpc, total_positive)
        upc = unweighted_positive_pair_coverage(covered, weights)
        residual = total_positive - wpc
        redundancy = provisional_weighted_redundancy(wpc, individual_sum)
        jac = average_pairwise_jaccard(selected_bitsets)
        menu_id = None
        if menu_index is not None:
            menu_id = menu_ids[menu_index] if menu_ids is not None else str(menu_index)

        rows.append(
            BudgetCurveRow(
                budget=budget, menu_index=menu_index, menu_id=menu_id,
                weighted_pair_coverage=wpc, normalized_weighted_coverage=normalized_wpc,
                unweighted_positive_pair_coverage=upc,
                residual_weighted_ambiguity=residual, provisional_weighted_redundancy=redundancy,
                average_pairwise_jaccard=jac,
            )
        )

    return rows


def display_rows(rows: list[BudgetCurveRow], display_points: tuple[int, ...] = DEFAULT_DISPLAY_POINTS) -> list[BudgetCurveRow]:
    """Select the subset of a full budget curve meant for chart display.

    The full curve (every integer prefix) is always computed/saved by
    build_budget_curve; this only filters which rows a chart renders --
    never re-runs any computation, and moving within the cached
    budget_max range is always instant.
    """
    by_budget = {row.budget: row for row in rows}
    return [by_budget[b] for b in display_points if b in by_budget]


def bootstrap_confidence_interval(
    values: list[float], num_resamples: int = 1000, confidence: float = 0.95, seed: int = 0,
) -> tuple[float, float, float]:
    """Nonparametric bootstrap (mean, lower, upper) over `values`.

    Deterministic given `seed`: draws num_resamples resamples (with
    replacement, same size as values) using numpy's default_rng(seed), and
    returns the empirical mean plus the [(1-confidence)/2, 1-(1-confidence)/2]
    percentiles of the resampled means. Returns (value, value, value) if
    values has fewer than 2 elements (nothing to resample).
    """
    import numpy as np

    arr = np.asarray(values, dtype=float)
    if arr.size == 0:
        return (0.0, 0.0, 0.0)
    mean = float(arr.mean())
    if arr.size < 2:
        return (mean, mean, mean)

    rng = np.random.default_rng(seed)
    resample_means = np.empty(num_resamples, dtype=float)
    n = arr.size
    for i in range(num_resamples):
        idx = rng.integers(0, n, size=n)
        resample_means[i] = arr[idx].mean()

    alpha = 1.0 - confidence
    lo = float(np.percentile(resample_means, 100 * (alpha / 2)))
    hi = float(np.percentile(resample_means, 100 * (1 - alpha / 2)))
    return (mean, lo, hi)
