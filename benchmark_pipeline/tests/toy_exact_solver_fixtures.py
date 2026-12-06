"""Tiny, deterministic weighted-pair-coverage instances for testing the
exact selection solver (rulereveal.exact_selection, Phase 3): exhaustive
search vs. branch-and-bound vs. greedy, on instances small enough that
exhaustive search is trivially feasible.

These are COMPUTATIONAL TEST FIXTURES ONLY -- never seed-2099 paper
evidence. They operate at the same abstract level as the paper's integer
program (eq. 15): a set of weighted agent PAIRS, and a set of candidate
menus each covering (separating) some subset of those pairs. This is
deliberately decoupled from any real menu bank or J2/J3 internal
representation, so these fixtures do not need to track Phase 3's
eventual solver interface -- any solver taking (pair_weights,
menu_covers_pairs, budget) can consume them directly.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class TinyCoverageInstance:
    """description: what this instance is for. num_agents/num_menus: L, M
    in the paper's own Table 2 notation. pair_weights: {(i, j): weight}
    for i < j (agent indices). menu_covers_pairs: menu_covers_pairs[m] is
    the set of (i, j) pairs that menu m separates. budget: B. seed: the
    RNG seed used to build this instance (0 for hand-constructed ones).
    """

    description: str
    num_agents: int
    num_menus: int
    budget: int
    pair_weights: dict[tuple[int, int], float]
    menu_covers_pairs: list[frozenset[tuple[int, int]]]
    seed: int


def greedy_matches_optimum_instance() -> TinyCoverageInstance:
    """A simple instance where the greedy 1-1/e-approximation actually
    attains the exact optimum -- the paper's own Table 2 finding that
    greedy matched the exact optimum in all 200 tested tiny instances.
    Three pairs, three menus, budget 2: menu A covers {p1}, menu B covers
    {p2}, menu C covers {p1, p2, p3}. Greedy picks C first (largest
    marginal, weight 3), then either A or B (marginal 0, already
    covered) -- optimal total weight is exactly what C alone achieves
    plus nothing more is achievable within budget 2, so the exact
    optimum equals greedy's result.
    """
    weights = {(0, 1): 1.0, (0, 2): 1.0, (1, 2): 1.0}
    covers = [
        frozenset({(0, 1)}),           # menu A: separates pair (0,1) only
        frozenset({(0, 2)}),           # menu B: separates pair (0,2) only
        frozenset({(0, 1), (0, 2), (1, 2)}),  # menu C: separates every pair
    ]
    return TinyCoverageInstance("greedy_matches_optimum", num_agents=3, num_menus=3, budget=2, pair_weights=weights, menu_covers_pairs=covers, seed=0)


def suboptimal_greedy_instance() -> TinyCoverageInstance:
    """A deliberately constructed instance (the classic greedy-vs-optimal
    counterexample for weighted coverage) where a greedy tie-break that
    favors the "middle" overlapping menu is strictly suboptimal.

    4 independent agent pairs, weight 1 each (total weight 4): e1=(0,1),
    e2=(1,2), e3=(2,3), e4=(3,4) -- 5 agents in a path so each pair is a
    distinct element. Menu "Y" (index 0) separates {e2, e3}; menu "X"
    (index 1) separates {e1, e2}; menu "Z" (index 2) separates {e3, e4}.
    Budget 2.

    Greedy (ties broken toward the SMALLEST menu index, the same
    deterministic rule rulereveal.j3.rulereveal_greedy uses): step 1 is a
    3-way tie (Y, X, Z all have marginal weight 2), so index-order picks
    Y first, covering {e2, e3}. Step 2: X's new marginal is only {e1}
    (e2 already covered, weight 1), Z's new marginal is only {e4} (e3
    already covered, weight 1) -- tied again, index-order picks X,
    yielding Y+X = {e1, e2, e3} = weight 3.

    The EXACT optimum for budget 2 is X+Z = {e1, e2, e3, e4} = weight 4
    (verified by exhaustive search over all 3-choose-2 = 3 menu pairs --
    Y+X=3, Y+Z=3, X+Z=4). Greedy therefore attains 3/4 = 0.75 of the
    exact optimum on this instance -- strictly suboptimal, though still
    above the worst-case 1-1/e ~ 0.632 guarantee.
    """
    weights = {(0, 1): 1.0, (1, 2): 1.0, (2, 3): 1.0, (3, 4): 1.0}
    covers = [
        frozenset({(1, 2), (2, 3)}),  # menu index 0 = "Y": separates e2=(1,2) and e3=(2,3)
        frozenset({(0, 1), (1, 2)}),  # menu index 1 = "X": separates e1=(0,1) and e2=(1,2)
        frozenset({(2, 3), (3, 4)}),  # menu index 2 = "Z": separates e3=(2,3) and e4=(3,4)
    ]
    return TinyCoverageInstance("suboptimal_greedy", num_agents=5, num_menus=3, budget=2, pair_weights=weights, menu_covers_pairs=covers, seed=0)


def tied_optimum_instance() -> TinyCoverageInstance:
    """An instance with two distinct optimal menu sets achieving the same
    objective value -- exercises "allow different selected sets when
    tied" (the paper's own stated allowance). Two pairs, weight 1 each.
    Menu A separates only pair (0,1); menu B separates only pair (0,1)
    too (a structurally different menu, same coverage); menu C separates
    only pair (2,3). Budget 2: {A, C} and {B, C} both achieve the same
    total weight (2), and are both optimal.
    """
    weights = {(0, 1): 1.0, (2, 3): 1.0}
    covers = [
        frozenset({(0, 1)}),  # menu A
        frozenset({(0, 1)}),  # menu B (duplicate coverage, distinct menu)
        frozenset({(2, 3)}),  # menu C
    ]
    return TinyCoverageInstance("tied_optimum", num_agents=4, num_menus=3, budget=2, pair_weights=weights, menu_covers_pairs=covers, seed=0)


def random_tiny_instance(num_agents: int, num_menus: int, budget: int, seed: int) -> TinyCoverageInstance:
    """A random instance matching the paper's own Table 2 shape
    (L agents x M menus, budget B, drawn from a seed) -- binary-action
    menus, deterministic agent action assignment, weight-1 pairs (the
    same construction used in the Theorem 2 hardness reduction: each
    menu separates exactly the pairs whose two agents disagree on that
    menu's binary action).
    """
    rng = np.random.default_rng(seed)
    actions = rng.integers(0, 2, size=(num_agents, num_menus))
    pairs = [(i, j) for i in range(num_agents) for j in range(i + 1, num_agents)]
    weights = {pair: 1.0 for pair in pairs}
    covers = []
    for m in range(num_menus):
        covered = frozenset(pair for pair in pairs if actions[pair[0], m] != actions[pair[1], m])
        covers.append(covered)
    return TinyCoverageInstance(
        f"random_{num_agents}x{num_menus}_B{budget}_seed{seed}", num_agents=num_agents, num_menus=num_menus,
        budget=budget, pair_weights=weights, menu_covers_pairs=covers, seed=seed,
    )


# The paper's own Table 2 instance shapes (L x M, B), reused verbatim as
# the default configuration for exact_selection.py's tiny-instance sweep
# -- see rulereveal.exact_selection for where this is actually run with
# an explicit, recorded trial count (never silently assumed).
PAPER_TABLE_2_SHAPES: tuple[tuple[int, int, int], ...] = (
    (4, 6, 2),
    (6, 8, 3),
    (8, 10, 3),
    (10, 12, 4),
)
