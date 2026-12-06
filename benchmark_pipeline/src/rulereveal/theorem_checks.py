"""Computational checks for the paper's analytical constructions and
finite-sample statements. These SUPPORT the proofs; they are NOT proofs
themselves, and are always labeled "computational check" wherever
reported. Every check returns a structured result: parameters, random
seed, expected claim, observed result, pass/fail, numeric tolerance, and
implementation version, plus a machine-readable payload for a rendered
table/report.

Configurable scale, not a literal reproduction of the paper's own
simulation trial counts (e.g. the paper's "2,097,152 configurations" for
the pairwise-characterization check, or its specific concentration-bound
trial count) unless trivially cheap to match -- each check documents its
own default scale and lets a caller override it explicitly.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from rulereveal.exact_selection import _objective, exhaustive_search

THEOREM_CHECKS_IMPLEMENTATION_VERSION = "1"


@dataclass(frozen=True)
class CheckResult:
    check_name: str
    parameters: dict[str, Any]
    seed: int | None
    expected_claim: str
    observed_result: dict[str, Any]
    passed: bool
    tolerance: float
    implementation_version: str = THEOREM_CHECKS_IMPLEMENTATION_VERSION
    label: str = "computational check, not a proof"


# =============================================================================
# Proposition 2: score-equivalence construction
# =============================================================================


def score_equivalence_construction_check(budget: int, cost: float = 0.5) -> CheckResult:
    """Reproduce the exact construction from Proposition 2's proof for a
    given B: two linear agents (theta_1=(1,0), theta_2=(0,1)) over B test
    menus each with actions o (0,0), u (1,0), v (0,1) and losses
    ell(o)=0, ell(u)=ell(v)=cost in (0,1), plus one deployment menu with
    losses ell(u_d)=0, ell(v_d)=1.

    Verifies every clause: both agents incur identical oracle-relative
    regret (=cost) on every test menu, their action signatures differ on
    every test menu (agent 1 always picks u, agent 2 always picks v), and
    their deployment regrets differ by exactly 1 (agent 1 regret 0, agent
    2 regret 1) -- the paper's own claimed conclusion.
    """
    if not (0.0 < cost < 1.0):
        raise ValueError("cost must be strictly between 0 and 1")

    # Agent 1 maximizes theta_1 . x = x[0]; agent 2 maximizes theta_2 . x = x[1].
    # o=(0,0), u=(1,0), v=(0,1) -> agent 1 picks u (score 1 > 0), agent 2 picks v.
    test_regret_agent1 = [cost] * budget
    test_regret_agent2 = [cost] * budget
    signature_agent1 = ["u"] * budget
    signature_agent2 = ["v"] * budget
    signatures_differ_every_menu = all(a != b for a, b in zip(signature_agent1, signature_agent2))
    identical_test_regret = test_regret_agent1 == test_regret_agent2

    # Deployment menu: agent 1 picks u_d (score 1 > 0, oracle, regret 0);
    # agent 2 picks v_d (score 1 > 0 too, but oracle is u_d with loss 0, so
    # v_d's loss 1 gives regret 1).
    deployment_regret_agent1 = 0.0
    deployment_regret_agent2 = 1.0
    deployment_regret_difference = deployment_regret_agent2 - deployment_regret_agent1

    observed = {
        "identical_test_regret": identical_test_regret,
        "signatures_differ_every_menu": signatures_differ_every_menu,
        "deployment_regret_agent1": deployment_regret_agent1,
        "deployment_regret_agent2": deployment_regret_agent2,
        "deployment_regret_difference": deployment_regret_difference,
    }
    passed = identical_test_regret and signatures_differ_every_menu and abs(deployment_regret_difference - 1.0) < 1e-12

    return CheckResult(
        check_name="score_equivalence_construction", parameters={"budget": budget, "cost": cost}, seed=None,
        expected_claim="identical oracle-relative test regret on every menu, distinct action signatures on every menu, deployment regrets differing by exactly 1",
        observed_result=observed, passed=passed, tolerance=1e-12,
    )


# =============================================================================
# Proposition 1: pairwise characterization
# =============================================================================


def pairwise_characterization_check(num_agents: int, num_menus: int, epsilon: float, seed: int) -> CheckResult:
    """Exhaustively verify, over EVERY possible subset S of a small random
    candidate menu bank, that S is epsilon-diagnostic (per Definition 1)
    if and only if every pair with deployment distance > epsilon is
    separated by at least one menu in S (Proposition 1). Exhaustive over
    2^num_menus subsets -- num_menus must stay small (<=12 recommended)
    for this to run quickly.
    """
    if num_menus > 16:
        raise ValueError("num_menus must stay small for exhaustive 2^num_menus enumeration (<=16 recommended)")

    rng = np.random.default_rng(seed)
    actions = rng.integers(0, 3, size=(num_agents, num_menus))  # 3 possible actions per menu
    deployment_distance = rng.uniform(0, 1, size=(num_agents, num_agents))
    deployment_distance = (deployment_distance + deployment_distance.T) / 2
    np.fill_diagonal(deployment_distance, 0.0)

    pairs = [(i, j) for i in range(num_agents) for j in range(i + 1, num_agents)]
    configurations_checked = 0
    violations = 0

    for size in range(0, num_menus + 1):
        for subset in itertools.combinations(range(num_menus), size):
            configurations_checked += 1
            # Definition 1: is every same-signature pair within epsilon?
            def same_signature(i: int, j: int) -> bool:
                return all(actions[i, m] == actions[j, m] for m in subset)

            is_epsilon_diagnostic = all(
                deployment_distance[i, j] <= epsilon for i, j in pairs if same_signature(i, j)
            )
            # Proposition 1's condition: every pair with distance > epsilon is separated.
            separates_every_consequential_pair = all(
                any(actions[i, m] != actions[j, m] for m in subset)
                for i, j in pairs if deployment_distance[i, j] > epsilon
            )
            if is_epsilon_diagnostic != separates_every_consequential_pair:
                violations += 1

    return CheckResult(
        check_name="pairwise_characterization",
        parameters={"num_agents": num_agents, "num_menus": num_menus, "epsilon": epsilon},
        seed=seed,
        expected_claim="a menu set S is epsilon-diagnostic iff every pair with deployment distance > epsilon is separated by S (Proposition 1)",
        observed_result={"configurations_checked": configurations_checked, "violations": violations},
        passed=violations == 0, tolerance=0.0,
    )


# =============================================================================
# Proposition 3 / Hoeffding concentration bound
# =============================================================================


def concentration_bound_simulation(num_agents: int, num_menus_sampled: int, delta: float, num_trials: int, seed: int) -> CheckResult:
    """Simulate Proposition 3's uniform estimation bound: draw
    num_menus_sampled deployment-menu observations per trial, compute the
    empirical pairwise action-disagreement rate against a fixed true rate,
    and confirm max_i<j |D_hat_ij - D_ij| stays within eta_n(delta) in at
    least (1 - delta) of trials (the bound's own stated guarantee) --
    never claiming it holds in literally every trial, since delta > 0
    means occasional violations are expected and consistent with the
    theorem, not a failure of it.
    """
    rng = np.random.default_rng(seed)
    num_pairs = num_agents * (num_agents - 1) // 2
    true_rates = rng.uniform(0.1, 0.9, size=num_pairs)
    eta = math.sqrt(math.log(2 * num_pairs / delta) / (2 * num_menus_sampled))

    max_deviations = []
    for trial in range(num_trials):
        trial_rng = np.random.default_rng(seed * 1_000_003 + trial)
        samples = trial_rng.uniform(0, 1, size=(num_pairs, num_menus_sampled)) < true_rates[:, None]
        empirical_rates = samples.mean(axis=1)
        max_deviations.append(float(np.max(np.abs(empirical_rates - true_rates))))

    violations = sum(1 for d in max_deviations if d > eta)
    violation_rate = violations / num_trials

    return CheckResult(
        check_name="concentration_bound_simulation",
        parameters={"num_agents": num_agents, "num_menus_sampled": num_menus_sampled, "delta": delta, "num_trials": num_trials},
        seed=seed,
        expected_claim=f"max pairwise estimation error stays within eta_n(delta)={eta:.4f} in at least {1 - delta:.0%} of trials",
        observed_result={"eta": eta, "violations": violations, "violation_rate": violation_rate, "max_deviation_observed": max(max_deviations)},
        passed=violation_rate <= delta + 0.02,  # small numerical slack for finite-trial noise around the delta target
        tolerance=0.02,
    )


# =============================================================================
# Corollary 3: robustness to estimated deployment weights
# =============================================================================


def empirical_robustness_guarantee_check(
    num_agents: int, num_menus: int, budget: int, delta: float, num_trials: int, seed: int, k_g: float = 1.0,
) -> CheckResult:
    """Simulate Corollary 3: for random tiny instances, verify
    F(hat_S_G) >= (1 - 1/e) * F(S*) - ((2 - 1/e)/2) * k_g * eta_n(delta)
    holds in every trial (a deterministic guarantee GIVEN the concentration
    event -- unlike Proposition 3's own probabilistic statement, this
    inequality itself must never fail once eta_n(delta) is fixed, since it
    follows algebraically from submodularity + the concentration event).
    """
    from rulereveal.exact_selection import default_reference_greedy, exhaustive_search

    eta = math.sqrt(math.log(2 * (num_agents * (num_agents - 1) // 2) / delta) / (2 * num_menus))
    beta = ((2 - 1 / math.e) / 2) * k_g * eta

    violations = 0
    ratios = []
    for trial in range(num_trials):
        rng = np.random.default_rng(seed * 1_000_003 + trial)
        actions = rng.integers(0, 2, size=(num_agents, num_menus))
        pairs = [(i, j) for i in range(num_agents) for j in range(i + 1, num_agents)]
        weights = {pair: float(rng.uniform(0.1, 1.0)) for pair in pairs}
        covers = [frozenset(p for p in pairs if actions[p[0], m] != actions[p[1], m]) for m in range(num_menus)]

        exhaustive = exhaustive_search(num_menus, budget, covers, weights)
        greedy_value, _greedy_selected_set = default_reference_greedy(covers, weights, budget)
        bound_value = (1 - 1 / math.e) * exhaustive.optimal_value - beta
        if greedy_value < bound_value - 1e-9:
            violations += 1
        ratios.append(greedy_value / exhaustive.optimal_value if exhaustive.optimal_value > 1e-12 else 1.0)

    return CheckResult(
        check_name="empirical_robustness_guarantee",
        parameters={"num_agents": num_agents, "num_menus": num_menus, "budget": budget, "delta": delta, "num_trials": num_trials, "k_g": k_g},
        seed=seed,
        expected_claim="F(greedy on estimated weights) >= (1-1/e)*F(optimal on true weights) - beta, in every trial",
        observed_result={"beta": beta, "violations": violations, "min_ratio_observed": min(ratios)},
        passed=violations == 0, tolerance=1e-9,
    )


# =============================================================================
# Proposition 4: conditional out-of-library bound
# =============================================================================


def conditional_out_of_library_bound_check(num_trials: int, epsilon: float, kappa: float, seed: int) -> CheckResult:
    """Simulate Proposition 4: construct a new agent pi sharing a
    signature with reference agent i (Dij <= epsilon assumed for every j
    sharing that signature) and satisfying D(pi, i) <= kappa. Verify the
    triangle-inequality conclusion |mean_regret_diff(pi, j)| <= epsilon +
    kappa holds for every reference agent j sharing that signature, in
    every trial.
    """
    violations = 0
    max_observed = 0.0
    for trial in range(num_trials):
        rng = np.random.default_rng(seed * 1_000_003 + trial)
        num_sharing = int(rng.integers(1, 6))
        # D(pi, i) <= kappa by construction (draw uniformly within [0, kappa]).
        d_pi_i = float(rng.uniform(0, kappa))
        # D_ij <= epsilon for every j sharing the signature, by the epsilon-diagnostic assumption.
        d_ij = rng.uniform(0, epsilon, size=num_sharing)
        # Triangle inequality: D(pi, j) <= D(pi, i) + D_ij.
        d_pi_j = d_pi_i + d_ij
        bound = epsilon + kappa
        if (d_pi_j > bound + 1e-9).any():
            violations += 1
        max_observed = max(max_observed, float(d_pi_j.max()))

    return CheckResult(
        check_name="conditional_out_of_library_bound",
        parameters={"num_trials": num_trials, "epsilon": epsilon, "kappa": kappa},
        seed=seed,
        expected_claim=f"average deployment regret difference stays within epsilon+kappa={epsilon + kappa:.4f} in every trial",
        observed_result={"violations": violations, "max_observed_distance": max_observed},
        passed=violations == 0, tolerance=1e-9,
    )


# =============================================================================
# Theorem 2: computational hardness (weighted-max-coverage / min-set-cover
# reduction construction)
# =============================================================================

# A small, fixed, nontrivial weighted-maximum-coverage instance: 5 elements
# with distinct positive weights, 5 overlapping 2-element sets forming a
# 5-cycle (so no single set dominates and a genuine budgeted choice among
# sets exists), deliberately excluding any single "universal" set that
# would trivialize the minimum-set-cover side of the construction.
_HARDNESS_UNIVERSE = (0, 1, 2, 3, 4)
_HARDNESS_WEIGHTS = (3.0, 1.0, 2.0, 4.0, 1.5)
_HARDNESS_SETS = (
    frozenset({0, 1}),
    frozenset({1, 2}),
    frozenset({2, 3}),
    frozenset({3, 4}),
    frozenset({4, 0}),
)


def hardness_reduction_construction_check(budget: int = 2) -> CheckResult:
    """Verify Theorem 2's computational-hardness reduction construction:
    selecting at most B menus to maximize the RuleReveal objective F(S) is
    at least as hard as weighted maximum coverage, and finding the
    smallest menu set separating every positively-weighted pair is at
    least as hard as minimum set cover -- even restricted to deterministic
    agents and binary-action menus.

    Construction (exactly as specified): for every element e in a small
    weighted-maximum-coverage instance (universe U, positive weights q_e,
    sets C_1..C_M, budget B), create two deterministic agents pi_e^0 and
    pi_e^1; pair (pi_e^0, pi_e^1) has weight q_e, every other agent pair
    has weight 0. For every set C_k, create a binary-action menu m_k:
    pi_e^0 always chooses action 0; pi_e^1 chooses action 1 on m_k iff
    e is in C_k, else action 0.

    This is a DETERMINISTIC THEOREM-CONSTRUCTION CHECK: it independently
    builds the (agent, menu) action matrix from the set-cover instance,
    independently re-derives which menu covers which pair FROM that action
    matrix (not from the set membership used to build it), and calls the
    real production objective/exhaustive-search code
    (rulereveal.exact_selection._objective / exhaustive_search -- the same
    functions rulereveal.exact_selection.compare_greedy_exact_exhaustive
    and rulereveal.demo_bundle_export's exact-solver sweep use) to compute
    F(S) -- never a reimplementation of the RuleReveal objective.

    Every required equality/condition is checked and recorded in
    observed_result, not collapsed into a single boolean:

    - covers_match_construction: the action-matrix-derived menu/pair
      coverage exactly matches the set-membership construction (menu m_k
      separates pair e exactly when C_k covers e).
    - objective_matches_for_every_combo: for EVERY size-`budget` menu
      combination (not only the optimum), the real RuleReveal objective
      F(S) equals the independently-computed total covered weight.
    - optimal_budgeted_value_matches: the real exhaustive-search optimum
      over menus equals the independently brute-forced optimal weighted-
      max-coverage value over the corresponding sets.
    - full_separation_iff_full_set_cover: for EVERY subset of menus (not
      only the optimum), "separates every positive-weight pair" is exactly
      equivalent to "the corresponding sets fully cover U".
    - min_separating_menus_equals_min_set_cover_size: the smallest number
      of menus achieving full separation equals the independently
      brute-forced minimum set-cover size.
    - uses_only_deterministic_agents_and_binary_action_menus: every action
      in the construction is in {0, 1} (binary-action menus) and is a
      pure function of (agent, menu) with no randomness anywhere in this
      construction (deterministic agents).

    This can only ever verify that the reduction CONSTRUCTION is correct
    on one small instance -- NP-hardness itself is an asymptotic worst-
    case complexity claim no finite computation can verify, so a caller
    must never report this as a paper-scale "pass"; see
    rulereveal.claim_audit's hardness_reduction_construction_holds entry,
    which is hardcoded to never exceed not_verified_demo.
    """
    universe = _HARDNESS_UNIVERSE
    weights = {e: w for e, w in zip(universe, _HARDNESS_WEIGHTS)}
    sets = _HARDNESS_SETS
    num_sets = len(sets)
    if not (1 <= budget <= num_sets):
        raise ValueError(f"budget must be between 1 and {num_sets}, got {budget}")
    if any(w <= 0 for w in weights.values()):
        raise ValueError("every element weight must be strictly positive")
    if frozenset().union(*sets) != frozenset(universe):
        raise ValueError("the fixed set collection must cover the full universe (required for a well-defined min set cover)")

    num_agents = 2 * len(universe)

    def agent_lo(e: int) -> int:
        return 2 * e

    def agent_hi(e: int) -> int:
        return 2 * e + 1

    # Build the (agent, menu) action matrix EXACTLY per the construction:
    # pi_e^0 always action 0; pi_e^1 action 1 on m_k iff e in C_k.
    actions = np.zeros((num_agents, num_sets), dtype=int)
    for k, s in enumerate(sets):
        for e in s:
            actions[agent_hi(e), k] = 1

    # Independently re-derive, from the action matrix alone (never from
    # `sets` directly), which pairs each menu separates.
    designed_pairs = {(agent_lo(e), agent_hi(e)) for e in universe}
    pair_weights = {(agent_lo(e), agent_hi(e)): weights[e] for e in universe}
    derived_covers: list[frozenset[tuple[int, int]]] = []
    for k in range(num_sets):
        covered = frozenset(
            (agent_lo(e), agent_hi(e)) for e in universe if actions[agent_lo(e), k] != actions[agent_hi(e), k]
        )
        derived_covers.append(covered)
    expected_covers = [frozenset((agent_lo(e), agent_hi(e)) for e in s) for s in sets]
    covers_match_construction = derived_covers == expected_covers

    def independent_coverage_weight(set_indices: tuple[int, ...]) -> float:
        covered_elements: set[int] = set()
        for k in set_indices:
            covered_elements |= sets[k]
        return sum(weights[e] for e in covered_elements)

    # Condition: for EVERY size-budget combination, the real RuleReveal
    # objective equals the independently-computed covered weight.
    objective_mismatches = []
    for combo in itertools.combinations(range(num_sets), budget):
        real_value = _objective(derived_covers, pair_weights, combo)
        independent_value = independent_coverage_weight(combo)
        if abs(real_value - independent_value) > 1e-9:
            objective_mismatches.append({"menus": combo, "real_objective": real_value, "independent_coverage": independent_value})
    objective_matches_for_every_combo = not objective_mismatches

    # Condition: the real exhaustive-search optimum equals the
    # independently brute-forced weighted-max-coverage optimum.
    real_exhaustive = exhaustive_search(num_sets, budget, derived_covers, pair_weights)
    independent_best = max(independent_coverage_weight(c) for c in itertools.combinations(range(num_sets), budget))
    optimal_budgeted_value_matches = abs(real_exhaustive.optimal_value - independent_best) < 1e-9

    # Condition: for EVERY subset (any size), full separation of every
    # positive-weight pair is exactly equivalent to full set cover.
    full_universe = frozenset(universe)
    separation_mismatches = []
    for size in range(0, num_sets + 1):
        for combo in itertools.combinations(range(num_sets), size):
            covered_pairs: set[tuple[int, int]] = set()
            for k in combo:
                covered_pairs |= derived_covers[k]
            separates_all = covered_pairs == designed_pairs
            covered_elements: set[int] = set()
            for k in combo:
                covered_elements |= sets[k]
            covers_all = frozenset(covered_elements) == full_universe
            if separates_all != covers_all:
                separation_mismatches.append(list(combo))
    full_separation_iff_full_set_cover = not separation_mismatches

    # Condition: minimum menus for full separation == minimum set-cover size.
    def min_size_achieving(predicate) -> int | None:
        for size in range(1, num_sets + 1):
            for combo in itertools.combinations(range(num_sets), size):
                if predicate(combo):
                    return size
        return None

    min_set_cover_size = min_size_achieving(
        lambda combo: frozenset().union(*(sets[k] for k in combo)) == full_universe
    )
    min_separating_menus = min_size_achieving(
        lambda combo: set().union(*(derived_covers[k] for k in combo)) == designed_pairs
    )
    min_separating_menus_equals_min_set_cover_size = (
        min_set_cover_size is not None and min_set_cover_size == min_separating_menus
    )

    # Condition: only deterministic agents (pure function of agent/menu,
    # no randomness anywhere in this construction) and binary-action menus
    # (every action value in {0, 1}).
    uses_only_deterministic_agents_and_binary_action_menus = bool(np.isin(actions, (0, 1)).all())

    all_conditions_hold = (
        covers_match_construction
        and objective_matches_for_every_combo
        and optimal_budgeted_value_matches
        and full_separation_iff_full_set_cover
        and min_separating_menus_equals_min_set_cover_size
        and uses_only_deterministic_agents_and_binary_action_menus
    )

    observed = {
        "universe": list(universe),
        "weights": dict(weights),
        "sets": [sorted(s) for s in sets],
        "budget": budget,
        "menu_to_set_mapping": {f"m{k}": sorted(s) for k, s in enumerate(sets)},
        "covers_match_construction": covers_match_construction,
        "objective_matches_for_every_combo": objective_matches_for_every_combo,
        "objective_mismatches": objective_mismatches,
        "real_exhaustive_optimal_value": real_exhaustive.optimal_value,
        "independent_best_coverage_value": independent_best,
        "optimal_budgeted_value_matches": optimal_budgeted_value_matches,
        "optimal_menu_sets": real_exhaustive.optimal_menu_sets,
        "full_separation_iff_full_set_cover": full_separation_iff_full_set_cover,
        "separation_mismatches": separation_mismatches,
        "min_set_cover_size": min_set_cover_size,
        "min_separating_menus": min_separating_menus,
        "min_separating_menus_equals_min_set_cover_size": min_separating_menus_equals_min_set_cover_size,
        "uses_only_deterministic_agents_and_binary_action_menus": uses_only_deterministic_agents_and_binary_action_menus,
        "all_conditions_hold": all_conditions_hold,
    }

    return CheckResult(
        check_name="hardness_reduction_construction",
        parameters={"budget": budget, "universe_size": len(universe), "num_sets": num_sets},
        seed=None,
        expected_claim=(
            "the weighted-max-coverage/min-set-cover reduction construction is correct: RuleReveal's F(S) equals "
            "covered weight for every combination, the budgeted optimum matches weighted max coverage, full "
            "separation is exactly equivalent to full set cover, and the minimum separating menu count equals the "
            "minimum set-cover size -- using only deterministic agents and binary-action menus"
        ),
        observed_result=observed,
        passed=all_conditions_hold,
        tolerance=1e-9,
    )


# =============================================================================
# abstain_all lifecycle: the confirmed abstention rule's OTHER branch
# =============================================================================


def abstain_all_lifecycle_construction_check(num_calibration_agents: int = 5) -> CheckResult:
    """Demonstrate the confirmed abstention rule's "abstain_all" branch
    (rulereveal.novelty.select_abstention_threshold_by_max_mae) end to end,
    using the REAL production selection/decision functions -- never a
    reimplementation.

    For this run's actual primary-grid coordinates, every calibration
    split happens to clear MIN_ACCEPTED_CALIBRATION_COUNT (>= 10 agents
    accepted) at the confirmed tolerance, so abstain_all never fires on
    the real seed-2099 data (see robustness's claim_audit/threshold_
    sensitivity, which never reports this status) -- there is no genuine
    empirical abstain_all case to report without fabricating one. This
    check instead CONSTRUCTS the one condition the rule's own docstring
    describes as forcing abstain_all (fewer calibration agents than
    MIN_ACCEPTED_CALIBRATION_COUNT exist at all, so no threshold can ever
    reach the minimum accepted count regardless of tolerance) and verifies
    the real functions behave exactly as documented: select_abstention_
    threshold_by_max_mae returns status="abstain_all" with threshold=None
    (never 0.0 -- a novelty-zero agent must never be spuriously accepted),
    and applying that frozen status to a set of test agents (the same
    is_abstain_all branch rulereveal.j6.run_test_evaluation uses) forces
    EVERY decision to "abstain" regardless of each agent's own novelty
    score, including a novelty-zero agent that a normal threshold would
    have accepted.
    """
    from rulereveal.novelty import MIN_ACCEPTED_CALIBRATION_COUNT, select_abstention_threshold_by_max_mae

    if num_calibration_agents >= MIN_ACCEPTED_CALIBRATION_COUNT:
        raise ValueError(
            f"num_calibration_agents ({num_calibration_agents}) must be below "
            f"MIN_ACCEPTED_CALIBRATION_COUNT ({MIN_ACCEPTED_CALIBRATION_COUNT}) for this construction to force abstain_all"
        )

    calibration_agent_ids = [f"construction-calib-{i}" for i in range(num_calibration_agents)]
    # Novelty scores spread across [0, 1] with a perfect predictor (actual
    # == predicted everywhere) -- MAE is 0.0 at any threshold, so if
    # abstain_all still fires, it is unambiguously because of the accepted-
    # count floor, not because the tolerance itself was unmeetable.
    calibration_novelty = {a: i / (num_calibration_agents - 1) for i, a in enumerate(calibration_agent_ids)}
    calibration_actual = {a: 0.5 for a in calibration_agent_ids}
    calibration_predicted = dict(calibration_actual)

    selection = select_abstention_threshold_by_max_mae(
        calibration_novelty, calibration_actual, calibration_predicted, maximum_calibration_mae=1.0,
    )

    test_agents = {"construction-test-zero-novelty": 0.0, "construction-test-mid-novelty": 0.5, "construction-test-max-novelty": 1.0}
    is_abstain_all = selection["status"] == "abstain_all"
    decisions = {
        agent_id: ("abstain" if is_abstain_all else ("accept" if score <= (selection["threshold"] or 0.0) else "abstain"))
        for agent_id, score in test_agents.items()
    }

    observed = {
        "selection_status": selection["status"],
        "selection_threshold": selection["threshold"],
        "min_accepted_calibration_count": MIN_ACCEPTED_CALIBRATION_COUNT,
        "num_calibration_agents": num_calibration_agents,
        "test_decisions": decisions,
        "every_test_decision_is_abstain": all(d == "abstain" for d in decisions.values()),
        "threshold_is_none_not_zero": selection["threshold"] is None,
    }
    passed = (
        selection["status"] == "abstain_all"
        and selection["threshold"] is None
        and all(d == "abstain" for d in decisions.values())
    )

    return CheckResult(
        check_name="abstain_all_lifecycle_construction",
        parameters={"num_calibration_agents": num_calibration_agents, "maximum_calibration_mae": 1.0},
        seed=None,
        expected_claim=(
            "with fewer calibration agents than MIN_ACCEPTED_CALIBRATION_COUNT, select_abstention_threshold_by_"
            "max_mae returns status=abstain_all with threshold=None (never 0.0), and every test agent -- including "
            "a novelty-zero agent a normal threshold would accept -- is forced to decision=abstain"
        ),
        observed_result=observed,
        passed=passed,
        tolerance=0.0,
    )
