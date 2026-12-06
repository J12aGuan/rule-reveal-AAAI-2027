"""Exact selection for eq. (15): exhaustive search and a pure-Python
branch-and-bound, compared against greedy, on tiny instances only.

No ILP library (pulp/mip/ortools/scipy) is installed or declared anywhere
in this repository, and the paper's own exact-selection instances are
tiny (largest reported: 10 agents x 12 menus, budget 4 -- Table 2).
Exhaustive search and a hand-rolled branch-and-bound are therefore
sufficient and introduce zero new dependencies or license exposure,
matching the paper's own description ("computed both by exhaustive search
and by branch-and-bound solution of (15)").

These are COMPUTATIONAL TEST FIXTURES/CHECKS ONLY. This module never
claims the full 500-menu/179-agent selection problem was solved exactly
-- see run_paper_table2_sweep's docstring for the explicit, recorded
tiny-instance configuration this reproduces.
"""

from __future__ import annotations

import itertools
import time
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Any


def _objective(menu_covers_pairs: list[frozenset[tuple[int, int]]], pair_weights: dict[tuple[int, int], float], chosen_menus: tuple[int, ...]) -> float:
    covered: set[tuple[int, int]] = set()
    for m in chosen_menus:
        covered |= menu_covers_pairs[m]
    return sum(pair_weights.get(p, 0.0) for p in covered)


@dataclass(frozen=True)
class ExhaustiveResult:
    optimal_value: float
    optimal_menu_sets: list[tuple[int, ...]]  # every menu-index combination achieving optimal_value
    combinations_checked: int
    runtime_seconds: float


def exhaustive_search(
    num_menus: int, budget: int, menu_covers_pairs: list[frozenset[tuple[int, int]]], pair_weights: dict[tuple[int, int], float],
) -> ExhaustiveResult:
    """Brute-force optimum over every size-budget menu subset. Records
    EVERY optimal set (not just one), so tied optima are never silently
    collapsed to a single "the" answer.
    """
    started = time.monotonic()
    best_value = -1.0
    best_sets: list[tuple[int, ...]] = []
    checked = 0
    for combo in itertools.combinations(range(num_menus), budget):
        checked += 1
        value = _objective(menu_covers_pairs, pair_weights, combo)
        if value > best_value:
            best_value, best_sets = value, [combo]
        elif value == best_value:
            best_sets.append(combo)
    return ExhaustiveResult(optimal_value=best_value, optimal_menu_sets=best_sets, combinations_checked=checked, runtime_seconds=time.monotonic() - started)


@dataclass(frozen=True)
class BranchAndBoundResult:
    optimal_value: float
    optimal_menu_set: tuple[int, ...]
    nodes_explored: int
    runtime_seconds: float
    solver_status: str  # "optimal" (always, for this bounded search space)


def _upper_bound(remaining_pair_weight_sum: float, covered_weight: float) -> float:
    """Loose but valid upper bound: current covered weight plus every
    remaining positively-weighted pair not yet covered (as if one menu
    could cover everything still uncovered) -- sufficient for effective
    pruning on tiny instances without any per-menu bookkeeping.
    """
    return covered_weight + remaining_pair_weight_sum


def branch_and_bound(
    num_menus: int, budget: int, menu_covers_pairs: list[frozenset[tuple[int, int]]], pair_weights: dict[tuple[int, int], float],
) -> BranchAndBoundResult:
    """Depth-first branch-and-bound for max sum_i<j w_ij y_ij s.t. y_ij <=
    sum_m c_ijm x_m, sum x_m <= B (eq. 15), pruning a partial selection
    once its upper bound cannot beat the best complete solution found so
    far. Deterministic (menu indices considered in increasing order at
    each branch point) -- returns exactly ONE optimal set (unlike
    exhaustive_search, which records every tie); use exhaustive_search
    directly when every tied optimum is needed.
    """
    started = time.monotonic()
    total_positive_weight = sum(w for w in pair_weights.values() if w > 0)
    best_value = -1.0
    best_set: tuple[int, ...] = ()
    nodes = 0

    def recurse(start_menu: int, chosen: list[int], covered: set[tuple[int, int]]) -> None:
        nonlocal best_value, best_set, nodes
        nodes += 1
        covered_weight = sum(pair_weights.get(p, 0.0) for p in covered)
        if covered_weight > best_value:
            best_value, best_set = covered_weight, tuple(chosen)

        if len(chosen) == budget or start_menu >= num_menus:
            return
        # Upper bound: current + every remaining positive pair weight not yet covered.
        uncovered_positive = total_positive_weight - covered_weight
        if _upper_bound(uncovered_positive, covered_weight) <= best_value:
            return  # cannot possibly beat the best found so far -- prune

        for m in range(start_menu, num_menus):
            new_covered = covered | menu_covers_pairs[m]
            chosen.append(m)
            recurse(m + 1, chosen, new_covered)
            chosen.pop()

    recurse(0, [], set())
    return BranchAndBoundResult(optimal_value=best_value, optimal_menu_set=best_set, nodes_explored=nodes, runtime_seconds=time.monotonic() - started, solver_status="optimal")


@dataclass(frozen=True)
class GreedyVsExactComparison:
    instance_description: str
    num_agents: int
    num_menus: int
    budget: int
    seed: int
    exhaustive_optimal_value: float
    branch_and_bound_optimal_value: float
    greedy_value: float
    greedy_to_exact_ratio: float
    tied: bool  # exhaustive search found more than one optimal menu set
    exhaustive_vs_bnb_mismatch: bool  # True only if the two exact methods disagree (should never happen)
    exhaustive_runtime_seconds: float
    branch_and_bound_runtime_seconds: float
    greedy_runtime_seconds: float
    exhaustive_optimal_menu_sets: tuple[tuple[int, ...], ...] = ()  # EVERY tied optimum, never just one
    branch_and_bound_optimal_menu_set: tuple[int, ...] = ()
    branch_and_bound_solver_status: str = ""  # "optimal" for this bounded search space, always
    greedy_selected_menu_set: tuple[int, ...] = ()
    tied_sets_share_the_optimal_objective: bool | None = None  # None when not tied (nothing to compare)

    @property
    def exhaustive_runtime_ms(self) -> float:
        return self.exhaustive_runtime_seconds * 1000.0

    @property
    def branch_and_bound_runtime_ms(self) -> float:
        return self.branch_and_bound_runtime_seconds * 1000.0

    @property
    def greedy_runtime_ms(self) -> float:
        return self.greedy_runtime_seconds * 1000.0


def compare_greedy_exact_exhaustive(
    *, description: str, num_agents: int, num_menus: int, budget: int, seed: int,
    menu_covers_pairs: list[frozenset[tuple[int, int]]], pair_weights: dict[tuple[int, int], float],
    greedy_fn,
) -> GreedyVsExactComparison:
    """One instance's full comparison: exhaustive optimum (every tied
    optimal set, never just one), branch-and-bound optimum + solver status
    (must agree with exhaustive, reported as a mismatch flag if they ever
    do not), and greedy's objective/selected set/ratio -- greedy_fn(menu_
    covers_pairs, pair_weights, budget) -> (float, tuple[int, ...]) is
    supplied by the caller so this module never depends on rulereveal.j3's
    exact call signature (tests can pass a trivial greedy implementation
    for the tiny abstract instances used here).
    """
    exhaustive = exhaustive_search(num_menus, budget, menu_covers_pairs, pair_weights)
    bnb = branch_and_bound(num_menus, budget, menu_covers_pairs, pair_weights)
    greedy_started = time.monotonic()
    greedy_value, greedy_selected_set = greedy_fn(menu_covers_pairs, pair_weights, budget)
    greedy_runtime_seconds = time.monotonic() - greedy_started
    ratio = (greedy_value / exhaustive.optimal_value) if exhaustive.optimal_value > 1e-12 else 1.0
    tied = len(exhaustive.optimal_menu_sets) > 1
    tied_sets_share_objective = None
    if tied:
        # By construction every set in optimal_menu_sets achieves EXACTLY
        # exhaustive.optimal_value (that is what "optimal" means) -- this
        # is an explicit, checked confirmation of that invariant, never
        # assumed silently.
        tied_sets_share_objective = all(
            abs(_objective(menu_covers_pairs, pair_weights, s) - exhaustive.optimal_value) < 1e-9
            for s in exhaustive.optimal_menu_sets
        )
    return GreedyVsExactComparison(
        instance_description=description, num_agents=num_agents, num_menus=num_menus, budget=budget, seed=seed,
        exhaustive_optimal_value=exhaustive.optimal_value, branch_and_bound_optimal_value=bnb.optimal_value,
        greedy_value=greedy_value, greedy_to_exact_ratio=ratio,
        tied=tied,
        exhaustive_vs_bnb_mismatch=abs(exhaustive.optimal_value - bnb.optimal_value) > 1e-9,
        exhaustive_runtime_seconds=exhaustive.runtime_seconds, branch_and_bound_runtime_seconds=bnb.runtime_seconds,
        greedy_runtime_seconds=greedy_runtime_seconds,
        exhaustive_optimal_menu_sets=tuple(exhaustive.optimal_menu_sets),
        branch_and_bound_optimal_menu_set=bnb.optimal_menu_set,
        branch_and_bound_solver_status=bnb.solver_status,
        greedy_selected_menu_set=greedy_selected_set,
        tied_sets_share_the_optimal_objective=tied_sets_share_objective,
    )


def default_reference_greedy(
    menu_covers_pairs: list[frozenset[tuple[int, int]]], pair_weights: dict[tuple[int, int], float], budget: int,
) -> tuple[float, tuple[int, ...]]:
    """A minimal, deterministic (smallest-index tie-break) greedy over the
    abstract (menu_covers_pairs, pair_weights) representation -- used as
    the default greedy_fn for tiny synthetic instances that are not
    expressed as real menu-bank action matrices. For real seed-2099 data,
    callers should pass rulereveal.j3.rulereveal_greedy's own objective
    instead, never a second greedy implementation.

    Returns (objective_value, selected_menu_indices) -- the actual chosen
    set is returned alongside the value so a tied-optimum case can be
    audited against exhaustive/branch-and-bound's own selected sets,
    never just the scalar objective.
    """
    num_menus = len(menu_covers_pairs)
    covered: set[tuple[int, int]] = set()
    chosen: list[int] = []
    for _ in range(budget):
        best_m, best_gain = None, 0.0
        for m in range(num_menus):
            if m in chosen:
                continue
            gain = sum(pair_weights.get(p, 0.0) for p in menu_covers_pairs[m] - covered)
            if gain > best_gain:
                best_gain, best_m = gain, m
        if best_m is None:
            break
        chosen.append(best_m)
        covered |= menu_covers_pairs[best_m]
    return sum(pair_weights.get(p, 0.0) for p in covered), tuple(chosen)


@dataclass(frozen=True)
class Table2SweepConfig:
    """An explicit, recorded tiny-instance sweep configuration -- never a
    silently assumed trial count. Defaults to the paper's own Table 2
    design (4 shapes x 50 trials each = 200 instances), but every field is
    overridable and always recorded verbatim alongside the results.
    """

    shapes: tuple[tuple[int, int, int], ...] = ((4, 6, 2), (6, 8, 3), (8, 10, 3), (10, 12, 4))
    trials_per_shape: int = 50
    base_seed: int = 0


# The ONE canonical paper-scale sweep config (4 shapes x 50 trials = 200
# instances) every consumer that needs "the real Table 1 evidence" must
# share -- rulereveal.main_results_bundle's Table 1 and rulereveal.
# demo_bundle_export's robustness exact-solver evidence/claim-audit both
# default to this exact same object, so a robustness bundle's exact-
# solver sweep is never a second, disconnected, smaller sweep than the
# 200-instance one Table 1 actually reports.
PAPER_TABLE2_SWEEP_CONFIG = Table2SweepConfig()


def run_table2_sweep(config: Table2SweepConfig = Table2SweepConfig()) -> list[GreedyVsExactComparison]:
    """Reproduce the paper's own tiny-instance design (Table 2): for each
    (num_agents, num_menus, budget) shape, run `trials_per_shape`
    independent random instances (the same binary-action-menu, weight-1-
    pair construction used in the Theorem 2 hardness reduction -- see
    tests/toy_exact_solver_fixtures.random_tiny_instance for the identical
    construction used in tests), and compare exhaustive/branch-and-bound/
    greedy on each.

    NEVER claims the full 500-menu/179-agent problem was solved exactly --
    every instance here is bounded by `config.shapes`, explicitly recorded
    on the returned Table2SweepConfig-shaped provenance the caller attaches
    alongside these results.
    """
    import numpy as np

    results: list[GreedyVsExactComparison] = []
    for num_agents, num_menus, budget in config.shapes:
        for trial in range(config.trials_per_shape):
            seed = config.base_seed * 1_000_003 + hash((num_agents, num_menus, budget, trial)) % 1_000_000
            rng = np.random.default_rng(seed)
            actions = rng.integers(0, 2, size=(num_agents, num_menus))
            pairs = [(i, j) for i in range(num_agents) for j in range(i + 1, num_agents)]
            weights = {pair: 1.0 for pair in pairs}
            covers = [
                frozenset(pair for pair in pairs if actions[pair[0], m] != actions[pair[1], m])
                for m in range(num_menus)
            ]
            results.append(compare_greedy_exact_exhaustive(
                description=f"table1_{num_agents}x{num_menus}_B{budget}_trial{trial}",
                num_agents=num_agents, num_menus=num_menus, budget=budget, seed=seed,
                menu_covers_pairs=covers, pair_weights=weights, greedy_fn=default_reference_greedy,
            ))
    return results


def table2_sweep_record_hash(sweep_results: list[GreedyVsExactComparison]) -> str:
    """A canonical identity for a run_table2_sweep result set, over its
    SCIENTIFIC content only (instance identity, exhaustive/branch-and-
    bound/greedy objective values and selected sets) -- deliberately
    EXCLUDES the runtime_seconds fields, which are real wall-clock
    measurements that legitimately differ between two independent calls
    to run_table2_sweep even when given the identical config (same seeds,
    so the same instances/objectives/selected sets are reproduced
    byte-for-byte, but actual measured runtime is never reproducible
    across separate process invocations).

    Table 1 (rulereveal.server's Table 1 build) and Bundle 03's
    exact-solver evidence (rulereveal.demo_bundle_export) each call
    run_table2_sweep independently with the SAME PAPER_TABLE2_SWEEP_CONFIG
    -- this hash lets a test (or a reader) confirm both actually reproduce
    the identical 200-instance scientific result, even though each has
    its own independently-measured, genuinely-differing timing figures
    (see runtime_memory_demo.json's component_runtime_seconds and
    exact_solver_demo_sweep.json for the timing side, never conflated with
    this identity).
    """
    import hashlib
    import json

    payload = [
        {
            "instance_description": r.instance_description,
            "num_agents": r.num_agents, "num_menus": r.num_menus, "budget": r.budget, "seed": r.seed,
            "exhaustive_optimal_value": r.exhaustive_optimal_value,
            "exhaustive_optimal_menu_sets": sorted(sorted(s) for s in r.exhaustive_optimal_menu_sets),
            "branch_and_bound_optimal_value": r.branch_and_bound_optimal_value,
            "branch_and_bound_optimal_menu_set": sorted(r.branch_and_bound_optimal_menu_set),
            "greedy_value": r.greedy_value,
            "greedy_selected_menu_set": sorted(r.greedy_selected_menu_set),
        }
        for r in sweep_results
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode("utf-8")).hexdigest()


# =============================================================================
# Table 1 per-instance/aggregated row shaping -- lives here (not in
# rulereveal.main_results_bundle) so rulereveal.study's canonical
# compute_or_get_exact_solver_sweep can call these directly without a
# circular import (main_results_bundle already imports FROM study).
# =============================================================================


def _sweep_field(item: Any, key: str) -> Any:
    """Read one field from a sweep-result item that may be either a live
    GreedyVsExactComparison instance (right after run_table2_sweep) or a
    plain dict (round-tripped through JSON -- e.g. rulereveal.study.
    compute_or_get_exact_solver_sweep's persisted per_instance_records) --
    so build_table1_aggregated_rows works identically on either
    representation. This is what lets Table 1's runtime summaries be
    recomputed directly from the SAME persisted canonical rows Bundle 03
    reads, rather than requiring a fresh dataclass-producing sweep.
    """
    return item[key] if isinstance(item, dict) else getattr(item, key)


def build_table1_per_instance_records(sweep_results: list) -> list[dict[str, Any]]:
    """One record per actual instance run (200 for the paper's own 4-shape
    x 50-trial design) -- named fields, never a positional array, so tied-
    optimum cases can be audited: exhaustive/branch-and-bound/greedy
    selected sets, objective values, branch-and-bound's own solver status
    (this codebase's hand-rolled branch-and-bound, never an ILP library --
    see this module's own docstring; labeled accurately as "branch_and_
    bound", never "integer program"), runtimes in BOTH seconds and
    milliseconds, tie status, and whether every tied optimal set actually
    shares the identical objective value (checked, not assumed).
    """
    return [
        {
            "instance_description": r.instance_description, "num_agents": r.num_agents, "num_menus": r.num_menus,
            "budget": r.budget, "seed": r.seed,
            "exhaustive_optimal_value": r.exhaustive_optimal_value, "exhaustive_solver_status": "optimal",
            "exhaustive_optimal_menu_sets": [list(s) for s in r.exhaustive_optimal_menu_sets],
            "branch_and_bound_optimal_value": r.branch_and_bound_optimal_value,
            "branch_and_bound_solver_status": r.branch_and_bound_solver_status,
            "branch_and_bound_optimal_menu_set": list(r.branch_and_bound_optimal_menu_set),
            "greedy_value": r.greedy_value, "greedy_selected_menu_set": list(r.greedy_selected_menu_set),
            "greedy_to_exact_ratio": r.greedy_to_exact_ratio,
            "tied": r.tied, "tied_sets_share_the_optimal_objective": r.tied_sets_share_the_optimal_objective,
            "exhaustive_vs_bnb_mismatch": r.exhaustive_vs_bnb_mismatch,
            "exhaustive_runtime_seconds": r.exhaustive_runtime_seconds, "exhaustive_runtime_ms": r.exhaustive_runtime_ms,
            "branch_and_bound_runtime_seconds": r.branch_and_bound_runtime_seconds, "branch_and_bound_runtime_ms": r.branch_and_bound_runtime_ms,
            "greedy_runtime_seconds": r.greedy_runtime_seconds, "greedy_runtime_ms": r.greedy_runtime_ms,
        }
        for r in sweep_results
    ]


TABLE1_AGGREGATED_COLUMNS: tuple[str, ...] = (
    "instance_shape", "budget", "num_instances", "tied_instances", "exact_solver_mismatches",
    "mean_exhaustive_runtime_ms", "mean_branch_and_bound_runtime_ms", "mean_greedy_runtime_ms",
    "mean_greedy_to_exact_ratio",
)


def build_table1_aggregated_rows(sweep_results: list) -> list[dict[str, Any]]:
    """One AGGREGATED row per (num_agents, num_menus, budget) instance
    shape, grouped from either live run_table2_sweep GreedyVsExactComparison
    results OR their persisted per_instance_records dict form (see
    _sweep_field) -- exhaustive search (brute-force) and branch-and-bound
    (this codebase's hand-rolled exact solver, never an ILP library)
    compared against greedy, on tiny instances only. Runtimes are reported
    in MILLISECONDS (the paper's own specified unit for this table) --
    never seconds. Never hardcodes any paper-claimed number -- every value
    here is a fresh aggregate over sweep_results.

    Rows are named objects (TABLE1_AGGREGATED_COLUMNS keys), never a bare
    positional array -- a packaged data file's aggregate rows must be
    self-describing without cross-referencing a separate header list.
    """
    groups: dict[tuple[int, int, int], list] = defaultdict(list)
    for r in sweep_results:
        groups[(_sweep_field(r, "num_agents"), _sweep_field(r, "num_menus"), _sweep_field(r, "budget"))].append(r)

    rows = []
    for (num_agents, num_menus, budget), trials in sorted(groups.items()):
        n = len(trials)
        rows.append({
            "instance_shape": f"{num_agents}x{num_menus}", "budget": budget, "num_instances": n,
            "tied_instances": sum(1 for t in trials if _sweep_field(t, "tied")),
            "exact_solver_mismatches": sum(1 for t in trials if _sweep_field(t, "exhaustive_vs_bnb_mismatch")),
            "mean_exhaustive_runtime_ms": sum(_sweep_field(t, "exhaustive_runtime_ms") for t in trials) / n,
            "mean_branch_and_bound_runtime_ms": sum(_sweep_field(t, "branch_and_bound_runtime_ms") for t in trials) / n,
            "mean_greedy_runtime_ms": sum(_sweep_field(t, "greedy_runtime_ms") for t in trials) / n,
            "mean_greedy_to_exact_ratio": sum(_sweep_field(t, "greedy_to_exact_ratio") for t in trials) / n,
        })
    return rows
