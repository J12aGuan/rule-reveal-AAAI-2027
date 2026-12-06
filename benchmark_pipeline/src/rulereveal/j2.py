"""J2 core mathematics: deployment-weighted distances, pair weights, and
candidate-menu coverage bitsets.

Matrix orientation throughout is fixed: rows = agents, columns = menus.
the matrix producer supplies labeled `actions.csv` / `regret.csv` (see
docs/J2_DATA_CONTRACT.md); `src/rulereveal/j2_data.py` loads those into
plain NumPy arrays before anything here ever sees them, so this module
only ever consumes already-loaded, already-validated arrays -- it never
enumerates actions, recalculates regret from utilities, or interprets what
an action-ID string means (only whether two cells are equal). Canonical
action-ID formatting (order-invariant for subset selection, order-sensitive
for scheduling) lives in src/rulereveal/action_canonicalization.py.

Action-based and regret-based pair weights are always produced separately
(never combined into one matrix), and matched-deployment vs.
shifted-deployment distances are always computed from exactly one
deployment bank at a time -- callers must never concatenate the two banks
before calling into this module.
"""

from __future__ import annotations

import numpy as np

PRIOR_SUM_TOLERANCE = 1e-6

PAIR_WEIGHT_MODES = ("graded", "threshold")


def compute_action_distance(deploy_actions: np.ndarray, deploy_weights: np.ndarray) -> np.ndarray:
    """Deployment-weighted disagreement rate between every pair of agents.

        action_distance[i, j] = sum_m deploy_weights[m] * 1[actions[i, m] != actions[j, m]]

    deploy_actions: [num_agents, num_menus] canonical action IDs (integer or
    fixed-width string dtype) from exactly one deployment bank (matched OR
    shifted, never both). deploy_weights: [num_menus] weights for that same
    bank, expected to already be validated and sum to 1.

    Returns a symmetric [num_agents, num_agents] array with a zero diagonal
    and entries in [0, 1] for validated weights.
    """
    disagree = deploy_actions[:, None, :] != deploy_actions[None, :, :]  # [A, A, M]
    distance = (disagree * deploy_weights[None, None, :]).sum(axis=2)
    np.fill_diagonal(distance, 0.0)
    return distance


def compute_regret_distance(deploy_regret: np.ndarray, deploy_weights: np.ndarray) -> np.ndarray:
    """Deployment-weighted mean absolute regret difference between every pair of agents.

        regret_distance[i, j] = sum_m deploy_weights[m] * abs(regret[i, m] - regret[j, m])

    deploy_regret: [num_agents, num_menus] regret values in [0, 1] from
    exactly one deployment bank. deploy_weights: that bank's weights.

    Returns a symmetric [num_agents, num_agents] array with a zero diagonal
    and entries in [0, 1] for validated weights and regret.
    """
    diff = np.abs(deploy_regret[:, None, :] - deploy_regret[None, :, :])  # [A, A, M]
    distance = (diff * deploy_weights[None, None, :]).sum(axis=2)
    np.fill_diagonal(distance, 0.0)
    return distance


def build_pair_weights(
    distance: np.ndarray, agent_prior: np.ndarray, mode: str, epsilon: float | None = None
) -> np.ndarray:
    """Combine a distance matrix and agent priors into a pair-weight matrix.

    graded mode:    pair_weight[i, j] = prior[i] * prior[j] * distance[i, j]
    threshold mode: pair_weight[i, j] = prior[i] * prior[j] if distance[i, j] > epsilon else 0
                     (strict '>', matching the paper -- not '>=')

    epsilon is *required* in threshold mode (ValueError if missing or
    outside [0, 1]). Policy for graded mode: epsilon must be left as None --
    passing a value is rejected with ValueError rather than silently
    ignored, so a caller can never believe epsilon took effect in graded
    mode when it did not.

    Distance and prior come from exactly one (distance_type, mode)
    combination for one deployment bank -- action-based and regret-based
    pair weights are always separate calls, never blended.

    Returns a symmetric, nonnegative [num_agents, num_agents] array with a
    zero diagonal.
    """
    if mode not in PAIR_WEIGHT_MODES:
        raise ValueError(f"mode must be one of {PAIR_WEIGHT_MODES}, got {mode!r}")

    if mode == "threshold":
        if epsilon is None:
            raise ValueError("epsilon is required in threshold mode")
        if not (0.0 <= epsilon <= 1.0):
            raise ValueError(f"epsilon must be between 0 and 1, got {epsilon}")
    elif epsilon is not None:
        raise ValueError("epsilon must not be provided in graded mode (graded mode never uses epsilon)")

    prior = np.asarray(agent_prior, dtype=float)
    if (prior < 0).any():
        raise ValueError("agent priors must be nonnegative")
    prior_sum = float(prior.sum())
    if abs(prior_sum - 1.0) > PRIOR_SUM_TOLERANCE:
        raise ValueError(f"agent priors must sum to 1 within tolerance {PRIOR_SUM_TOLERANCE}, got {prior_sum}")

    outer_prior = prior[:, None] * prior[None, :]
    if mode == "graded":
        pair_weight = outer_prior * distance
    else:
        pair_weight = np.where(distance > epsilon, outer_prior, 0.0)

    np.fill_diagonal(pair_weight, 0.0)
    return pair_weight


def build_pair_index(num_agents: int) -> list[tuple[int, int]]:
    """Deterministic unordered-agent-pair ordering used everywhere in J2/J3.

    pair_bit_index k corresponds to build_pair_index(L)[k] == (i, j), built
    by iterating i from 0 to L-1 and, for each i, j from i+1 to L-1. This
    exact ordering is what build_menu_coverage's bitsets are indexed by, and
    what pair_index.csv records -- so J3 (or any other consumer) can always
    reconstruct pair k for a given num_agents without re-deriving the order
    from scratch.
    """
    return [(i, j) for i in range(num_agents) for j in range(i + 1, num_agents)]


def build_menu_coverage(test_actions: np.ndarray) -> list[int]:
    """One Python integer bitset per candidate menu.

    test_actions: [num_agents, num_menus] candidate-bank action IDs (never
    a deployment bank -- coverage is always computed from candidate
    actions only). Bit k of a menu's bitset is 1 iff that menu separates
    the agent pair build_pair_index(num_agents)[k] (i.e. the two agents
    chose different actions on that menu).

    Returns a plain list[int] (arbitrary-precision Python ints, not a
    NumPy array), so bitsets always survive num_agents large enough to
    exceed 64 bits without truncation, and serialize losslessly to CSV as
    plain decimal text (see menu_coverage.csv's coverage_bitset_decimal
    column) with no pickling required to reconstruct them: see
    docs/J2_DATA_CONTRACT.md, "Coverage bitset reconstruction".
    """
    num_agents, num_menus = test_actions.shape
    pairs = build_pair_index(num_agents)
    coverage: list[int] = []
    for menu_idx in range(num_menus):
        col = test_actions[:, menu_idx]
        diffs = col[:, None] != col[None, :]
        bitset = 0
        for bit_idx, (i, j) in enumerate(pairs):
            if diffs[i, j]:
                bitset |= 1 << bit_idx
        coverage.append(bitset)
    return coverage
