"""Tiny deterministic fixtures for testing the deployed-algorithm
ingestion/analysis workflow (rulereveal.deployed_algorithm_ingestion /
deployed_algorithm_analysis, Phase 2) -- an out-of-library evaluation
population (Table 1 / Figure 2a's "Deployed algorithms" row), never used
to influence reference-library selection, pair weights, calibration, or
threshold freezing.

Never a substitute for seed-2099 evidence: these fixtures build a small
toy candidate+deployment bank of their own (abstract 0/1/2 action
tokens, not real canonical action IDs), matching the same "menu-columns,
agent-rows" shape the real deployed-algorithm ingestion module expects,
but at a scale fast enough for unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ToyAlgorithmAgent:
    """One toy deployed-algorithm agent's full record: its registry
    metadata plus its actions/regret on a small toy candidate bank (the
    frozen "selected menus" stand-in) and both toy deployment banks.
    """

    algorithm_agent_id: str
    domain: str
    algorithm_family: str
    algorithm_name: str
    deterministic: bool
    seed: int | None
    candidate_actions: dict[str, int]
    matched_actions: dict[str, int]
    shifted_actions: dict[str, int]
    matched_regret: dict[str, float]
    shifted_regret: dict[str, float]


def _toy_menu_ids(prefix: str, n: int) -> list[str]:
    return [f"{prefix}-{i:03d}" for i in range(n)]


TOY_CANDIDATE_MENU_IDS = _toy_menu_ids("TOY-ALG-CAND", 6)
TOY_MATCHED_MENU_IDS = _toy_menu_ids("TOY-ALG-MATCHED", 8)
TOY_SHIFTED_MENU_IDS = _toy_menu_ids("TOY-ALG-SHIFTED", 8)


def _deterministic_policy_actions(menu_ids: list[str], bias: float, offset: int) -> dict[str, int]:
    return {menu_id: (offset + i + (1 if bias > 0 else 0)) % 3 for i, menu_id in enumerate(menu_ids)}


def _regret_for_actions(actions: dict[str, int], seed: int) -> dict[str, float]:
    # Deterministic pseudo-regret derived from (seed, menu_id, action) --
    # never a real oracle computation, purely for fixture variety.
    out = {}
    for menu_id, action in actions.items():
        rng = np.random.default_rng(abs(hash((seed, menu_id, action))) % (2**32))
        out[menu_id] = round(float(rng.uniform(0.0, 0.3)), 6)
    return out


def build_toy_deployed_algorithm_fixtures(domain: str = "subset") -> list[ToyAlgorithmAgent]:
    """Four deterministic toy algorithms (two genuinely distinct families,
    plus one exact repeat of another to test "deterministic algorithms
    reproduce identical actions on repeat") and one randomized toy
    algorithm (different actions across repeated calls unless the same
    seed is supplied) -- enough variety to exercise the ingestion
    validators' determinism/seed-recording checks.
    """
    agents = []
    specs = [
        ("TOY-ALG-GREEDY-REWARD", "greedy_reward", "greedy_reward_v1", 0),
        ("TOY-ALG-KNAPSACK-DP", "knapsack_dp", "knapsack_dp_v1", 1),
        ("TOY-ALG-GREEDY-REWARD-REPEAT", "greedy_reward", "greedy_reward_v1", 0),  # identical policy, distinct agent id
        ("TOY-ALG-BRANCH-AND-BOUND", "branch_and_bound", "bnb_depth3", 2),
    ]
    for agent_id, family, name, offset in specs:
        candidate = _deterministic_policy_actions(TOY_CANDIDATE_MENU_IDS, bias=1.0, offset=offset)
        matched = _deterministic_policy_actions(TOY_MATCHED_MENU_IDS, bias=1.0, offset=offset)
        shifted = _deterministic_policy_actions(TOY_SHIFTED_MENU_IDS, bias=1.0, offset=offset)
        agents.append(ToyAlgorithmAgent(
            algorithm_agent_id=agent_id, domain=domain, algorithm_family=family, algorithm_name=name,
            deterministic=True, seed=None,
            candidate_actions=candidate, matched_actions=matched, shifted_actions=shifted,
            matched_regret=_regret_for_actions(matched, seed=offset), shifted_regret=_regret_for_actions(shifted, seed=offset),
        ))

    # One randomized algorithm: actions depend on an explicit seed, and
    # MUST differ across different seeds (recorded, never silently
    # treated as deterministic) while reproducing identically given the
    # same seed.
    def randomized_actions(menu_ids: list[str], seed: int) -> dict[str, int]:
        rng = np.random.default_rng(seed)
        return {menu_id: int(rng.integers(0, 3)) for menu_id in menu_ids}

    rand_seed = 99
    rand_candidate = randomized_actions(TOY_CANDIDATE_MENU_IDS, rand_seed)
    rand_matched = randomized_actions(TOY_MATCHED_MENU_IDS, rand_seed)
    rand_shifted = randomized_actions(TOY_SHIFTED_MENU_IDS, rand_seed)
    agents.append(ToyAlgorithmAgent(
        algorithm_agent_id="TOY-ALG-RANDOMIZED-SATISFICER", domain=domain, algorithm_family="threshold_satisficer",
        algorithm_name="randomized_satisficer_v1", deterministic=False, seed=rand_seed,
        candidate_actions=rand_candidate, matched_actions=rand_matched, shifted_actions=rand_shifted,
        matched_regret=_regret_for_actions(rand_matched, seed=rand_seed), shifted_regret=_regret_for_actions(rand_shifted, seed=rand_seed),
    ))
    return agents
