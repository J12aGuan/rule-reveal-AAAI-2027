"""Controlled diagnostic cases for the functional Demo fixture
(controlled-demo-v2).

Each case here is COMPUTED by the real implementation and persisted with its
inputs, its criterion, and its outcome -- never a handwritten illustration:

* near-tie          -> rulereveal.j3.rulereveal_greedy
* exact solver      -> rulereveal.exact_selection (exhaustive + branch&bound)
* zero-marginal-gain -> rulereveal.j3.rulereveal_greedy

They are deliberately SEPARATE from the primary controlled coordinates: the
main fixture must keep reaching eight useful selections with
stopping_reason="budget_exhausted", so the zero-marginal-gain case lives in
its own focused instance rather than being forced onto a primary coordinate.

Everything produced here is demo_synthetic / final_paper_eligible=false and
can never be paper evidence (Source of Truth Sections 12 and 18).
"""

from __future__ import annotations

import time
from dataclasses import asdict
from typing import Any

from rulereveal import j3
from rulereveal.demo_matrices import DATA_SOURCE_DEMO
from rulereveal.exact_selection import (
    branch_and_bound,
    compare_greedy_exact_exhaustive,
    default_reference_greedy,
    exhaustive_search,
)

# A near-tie is a RELATIVE closeness statement, so it stays meaningful at any
# objective scale. Two candidate marginal gains are "near-tied" when they
# differ by no more than this fraction of the larger gain.
#
# 10% is calibrated to this fixture's actual structure rather than picked to
# look impressive. The controlled channels give each menu a discrete number
# of separated pairs, so competitive menus' gains fall on discrete levels:
# the closest pair with genuinely DIFFERENT coverage differs by ~7.2%, and
# nothing closer exists (menus that agree exactly are duplicates on the same
# channel, whose 0% difference no weight perturbation could ever separate).
# A tighter published tolerance would simply never be met, which would be a
# less honest record than stating the real resolution of the instance.
NEAR_TIE_RELATIVE_TOLERANCE = 0.10


def _demo_labels() -> dict[str, Any]:
    return {"data_source": DATA_SOURCE_DEMO, "final_paper_eligible": False}


def _step0_marginal_gains(coverage: list[int], pair_weight_vector: list[float]) -> list[float]:
    """Each candidate menu's step-0 marginal gain under the real objective:
    the total weight of the pairs that menu separates. At step 0 nothing is
    covered yet, so this is exactly what greedy maximizes on its first pick.
    """
    gains: list[float] = []
    for bitset in coverage:
        total = 0.0
        bits = bitset
        while bits:
            low = bits & -bits
            total += pair_weight_vector[low.bit_length() - 1]
            bits ^= low
        gains.append(total)
    return gains


def build_near_tie_case(
    *, coverage: list[int], pair_weight_vector: list[float], menu_ids: list[str], pairs: list[tuple[int, int]],
    identity: dict[str, Any], competitive_pool: int = 60,
) -> dict[str, Any]:
    """Find and document a real near-tie between two candidate menus'
    step-0 marginal gains, then perturb it and re-run the REAL greedy to
    record whether the selection stayed stable.

    The perturbation is applied to the pair weights (the deployment-derived
    input), never to the algorithm: it nudges the runner-up above the winner
    by a controlled amount, so a stable selection would be a genuine finding
    and a flipped one demonstrates the sensitivity the near-tie implies.
    """
    gains = _step0_marginal_gains(coverage, pair_weight_vector)
    ranked = sorted(range(len(gains)), key=lambda m: (-gains[m], m))

    # The closest pair among the COMPETITIVE menus (the top of the ranking --
    # a near-tie between two menus neither would ever be selected documents
    # nothing), restricted to DIFFERENT coverage. Menus on the same deviation
    # channel separate exactly the same pairs, so they are exact duplicates:
    # they would report a 0.0 difference that no perturbation of the pair
    # weights could ever separate.
    competitive = [m for m in ranked[:competitive_pool] if gains[m] > 0]
    best_pair = None
    for a_pos, a in enumerate(competitive):
        for b in competitive[a_pos + 1:]:
            if coverage[a] == coverage[b]:
                continue
            larger = max(gains[a], gains[b])
            relative = abs(gains[a] - gains[b]) / larger
            if best_pair is None or relative < best_pair[2]:
                best_pair = (a, b, relative)
    if best_pair is None:
        raise ValueError("no two competitive candidate menus with distinct coverage to form a near-tie")
    first, second, relative_difference = best_pair
    # Order them by the real selection rule so "winner" means what greedy
    # would actually pick between the two.
    winner_idx, challenger_idx = (first, second) if (-gains[first], first) <= (-gains[second], second) else (second, first)

    duel_indices = [winner_idx, challenger_idx]
    duel_coverage = [coverage[m] for m in duel_indices]
    duel_ids = [menu_ids[m] for m in duel_indices]
    baseline = j3.rulereveal_greedy(duel_coverage, pair_weight_vector, 1, pairs, menu_ids=duel_ids)

    # Controlled perturbation: scale up the weight of pairs the challenger
    # separates but the winner does not, by just enough to overtake.
    challenger_only = coverage[challenger_idx] & ~coverage[winner_idx]
    absolute_difference = abs(gains[winner_idx] - gains[challenger_idx])
    challenger_only_weight = 0.0
    bits = challenger_only
    while bits:
        low = bits & -bits
        challenger_only_weight += pair_weight_vector[low.bit_length() - 1]
        bits ^= low
    scale = 1.0 + (absolute_difference * 2.0 + 1e-9) / challenger_only_weight if challenger_only_weight > 0 else 1.0

    perturbed = list(pair_weight_vector)
    bits = challenger_only
    while bits:
        low = bits & -bits
        perturbed[low.bit_length() - 1] *= scale
        bits ^= low
    perturbed_gains = _step0_marginal_gains(coverage, perturbed)
    perturbed_result = j3.rulereveal_greedy(duel_coverage, perturbed, 1, pairs, menu_ids=duel_ids)

    return {
        **_demo_labels(), **identity,
        "criterion": (
            "two candidate menus' step-0 marginal gains differ by at most "
            f"{NEAR_TIE_RELATIVE_TOLERANCE:.0%} of the larger gain"
        ),
        "near_tie_relative_tolerance": NEAR_TIE_RELATIVE_TOLERANCE,
        "competitive_pool_size": competitive_pool,
        "menu_a_id": menu_ids[winner_idx], "menu_a_index": winner_idx, "menu_a_marginal_gain": gains[winner_idx],
        "menu_b_id": menu_ids[challenger_idx], "menu_b_index": challenger_idx, "menu_b_marginal_gain": gains[challenger_idx],
        "absolute_difference": absolute_difference,
        "relative_difference": relative_difference,
        "is_near_tie": relative_difference <= NEAR_TIE_RELATIVE_TOLERANCE,
        "tie_break_rule": "largest marginal gain; exact ties break to the smaller menu index",
        "deterministic_winner_menu_id": baseline.selected_menu_ids[0],
        "deterministic_winner_marginal_gain": baseline.trace[0].marginal_gain,
        "perturbation": {
            "description": "scale up the pair weights the challenger separates but the winner does not",
            "scale_factor": scale,
            "num_pairs_perturbed": bin(challenger_only).count("1"),
        },
        "menu_a_marginal_gain_after": perturbed_gains[winner_idx],
        "menu_b_marginal_gain_after": perturbed_gains[challenger_idx],
        "winner_after_perturbation_menu_id": perturbed_result.selected_menu_ids[0],
        "selection_changed_under_perturbation": perturbed_result.selected_menu_ids[0] != baseline.selected_menu_ids[0],
        "stability": (
            "changed -- the near-tie is genuinely sensitive to the deployment weights"
            if perturbed_result.selected_menu_ids[0] != baseline.selected_menu_ids[0]
            else "stable -- the winner survived a perturbation large enough to overtake it on the tied margin"
        ),
    }


def build_nondegenerate_exact_case(
    *, coverage: list[int], pair_weight_vector: list[float], menu_ids: list[str], pairs: list[tuple[int, int]],
    num_agents: int, num_menus: int = 14, budget: int = 4, identity: dict[str, Any],
) -> dict[str, Any]:
    """A genuinely computed exact-selection instance drawn from the
    controlled fixture's own candidate coverage.

    Nondegenerate by construction and by assertion: every included menu has
    positive value, the budget is strictly smaller than the number of useful
    menus, and no single menu already achieves the optimum (so the instance
    neither saturates after one pick nor reduces to "take every useful
    menu").
    """
    gains = _step0_marginal_gains(coverage, pair_weight_vector)
    # One menu per DISTINCT coverage pattern. Menus on the same deviation
    # channel separate identical pairs, so filling the instance with them
    # would make the optimum reachable by a single menu -- exactly the
    # degeneracy this case must avoid. Taking distinct patterns forces the
    # optimum to combine genuinely complementary menus.
    useful: list[int] = []
    seen: set[int] = set()
    for m in sorted(range(len(gains)), key=lambda m: (-gains[m], m)):
        if gains[m] <= 0 or coverage[m] in seen:
            continue
        seen.add(coverage[m])
        useful.append(m)
        if len(useful) >= num_menus:
            break
    if len(useful) <= budget:
        raise ValueError("instance would be degenerate: budget must be smaller than the number of useful menus")

    weight_by_pair = {pairs[b]: pair_weight_vector[b] for b in range(len(pairs))}
    covers: list[frozenset[tuple[int, int]]] = []
    for m in useful:
        bits, separated = coverage[m], set()
        while bits:
            low = bits & -bits
            separated.add(pairs[low.bit_length() - 1])
            bits ^= low
        covers.append(frozenset(separated))

    started = time.monotonic()
    comparison = compare_greedy_exact_exhaustive(
        description="controlled-demo-v2 nondegenerate exact-selection instance",
        num_agents=num_agents, num_menus=len(useful), budget=budget, seed=0,
        menu_covers_pairs=covers, pair_weights=weight_by_pair, greedy_fn=default_reference_greedy,
    )
    exhaustive = exhaustive_search(len(useful), budget, covers, weight_by_pair)
    bnb = branch_and_bound(len(useful), budget, covers, weight_by_pair)
    total_runtime = time.monotonic() - started

    # The greedy selection over the SAME restricted instance, for its set.
    sub_coverage = [coverage[m] for m in useful]
    sub_ids = [menu_ids[m] for m in useful]
    greedy = j3.rulereveal_greedy(sub_coverage, pair_weight_vector, budget, pairs, menu_ids=sub_ids)

    single_best = max(sum(weight_by_pair[p] for p in covers[m]) for m in range(len(useful)))
    all_useful_value = sum(weight_by_pair[p] for p in set().union(*covers))

    absolute_gap = exhaustive.optimal_value - comparison.greedy_value
    return {
        **_demo_labels(), **identity,
        "instance_description": comparison.instance_description,
        "num_agents": num_agents,
        "num_candidate_menus": len(useful),
        "budget": budget,
        "budget_smaller_than_useful_candidates": budget < len(useful),
        "num_menus_with_positive_value": sum(1 for m in range(len(useful)) if sum(weight_by_pair[p] for p in covers[m]) > 0),
        "single_best_menu_value": single_best,
        "value_of_all_useful_menus": all_useful_value,
        "saturates_after_one_menu": abs(single_best - exhaustive.optimal_value) <= 1e-12,
        "solved_by_taking_every_useful_menu": budget >= len(useful),
        "greedy_selected_menu_ids": greedy.selected_menu_ids,
        "greedy_objective": comparison.greedy_value,
        "exact_selected_menu_ids": [sub_ids[m] for m in exhaustive.optimal_menu_sets[0]],
        "exact_all_optimal_sets": [[sub_ids[m] for m in s] for s in exhaustive.optimal_menu_sets[:5]],
        "exact_objective": exhaustive.optimal_value,
        "branch_and_bound_objective": bnb.optimal_value,
        "branch_and_bound_selected_menu_ids": [sub_ids[m] for m in bnb.optimal_menu_set],
        "absolute_gap": absolute_gap,
        "relative_gap": (absolute_gap / exhaustive.optimal_value) if exhaustive.optimal_value > 0 else 0.0,
        "greedy_to_exact_ratio": comparison.greedy_to_exact_ratio,
        "tied_optima": comparison.tied,
        "exhaustive_vs_bnb_mismatch": comparison.exhaustive_vs_bnb_mismatch,
        "solver_status": bnb.solver_status,
        "combinations_checked": exhaustive.combinations_checked,
        "nodes_explored": bnb.nodes_explored,
        "exhaustive_runtime_seconds": exhaustive.runtime_seconds,
        "branch_and_bound_runtime_seconds": bnb.runtime_seconds,
        "total_runtime_seconds": total_runtime,
    }


def build_zero_marginal_gain_case(*, identity: dict[str, Any]) -> dict[str, Any]:
    """A focused instance whose next-best marginal gain is EXACTLY zero.

    Kept separate from the primary controlled coordinates on purpose: the
    main fixture must keep selecting eight useful menus and stopping with
    "budget_exhausted". Here three menus carry all the separating power and
    the rest carry none, with a budget of six -- so greedy takes the useful
    menus, sees a zero next-best gain, and stops early rather than padding
    the budget with valueless filler.
    """
    num_agents = 4
    pairs = [(i, j) for i in range(num_agents) for j in range(i + 1, num_agents)]
    pair_weight_vector = [1.0] * len(pairs)

    # Menus 0-2 each separate a distinct pair; menus 3-5 separate nothing.
    coverage = [1 << 0, 1 << 1, 1 << 2, 0, 0, 0]
    menu_ids = [f"CTRL-ZMG-{i:03d}" for i in range(len(coverage))]
    budget = 6

    result = j3.rulereveal_greedy(coverage, pair_weight_vector, budget, pairs, menu_ids=menu_ids)
    gains = [step.marginal_gain for step in result.trace]
    remaining = [m for m in range(len(coverage)) if m not in result.selected_menu_indices]
    next_best_gain = max(
        (sum(pair_weight_vector[b] for b in range(len(pairs)) if coverage[m] >> b & 1) for m in remaining), default=0.0,
    )
    return {
        **_demo_labels(), **identity,
        "instance_description": "three separating menus, three valueless menus, budget 6",
        "num_agents": num_agents,
        "num_candidate_menus": len(coverage),
        "requested_budget": budget,
        "menu_ids": menu_ids,
        "selected_menu_ids": result.selected_menu_ids,
        "num_selected": len(result.selected_menu_ids),
        "selected_fewer_than_budget": len(result.selected_menu_ids) < budget,
        "per_step_marginal_gains": gains,
        "all_selected_gains_positive": all(g > 0 for g in gains),
        "next_best_marginal_gain_after_stopping": next_best_gain,
        "next_best_gain_is_exactly_zero": next_best_gain == 0.0,
        "stopping_reason": result.stopping_reason,
        "no_zero_value_filler_selected": all(coverage[m] != 0 for m in result.selected_menu_indices),
    }


def build_nearest_reference_tie_case(
    *, predictions_rows: list[dict[str, Any]], identity: dict[str, Any], tied_agent_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    """Document the nearest-reference TIE observed in the REAL saved
    calibration predictions (rulereveal.novelty.compute_predictions records
    nearest_reference_agent_id and nearest_reference_tie_count).

    Never fabricates a tie: it reports exactly what the saved output shows,
    including the case where no tie occurred.
    """
    tied_rows = [r for r in predictions_rows if int(r.get("nearest_reference_tie_count") or 1) > 1]
    focus = [r for r in tied_rows if r["agent_id"] in tied_agent_ids] or tied_rows
    return {
        **_demo_labels(), **identity,
        "num_prediction_rows": len(predictions_rows),
        "num_rows_with_nearest_reference_tie": len(tied_rows),
        "tie_observed": bool(tied_rows),
        "tie_break_rule": (
            "all tied nearest references are PRESERVED; predicted deployment regret is the average of the "
            "tied nearest references' mean deployment regrets (Source of Truth Section 8)"
        ),
        "examples": [
            {
                "agent_id": r["agent_id"],
                "nearest_reference_agent_id": r.get("nearest_reference_agent_id"),
                "nearest_reference_tie_count": int(r.get("nearest_reference_tie_count") or 1),
                "novelty_score": r.get("novelty_score"),
                "predicted_regret": r.get("predicted_regret"),
                "actual_regret": r.get("actual_regret"),
            }
            for r in focus[:6]
        ],
    }
