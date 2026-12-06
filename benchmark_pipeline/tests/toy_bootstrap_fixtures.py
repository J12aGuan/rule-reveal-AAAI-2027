"""Small, deterministic deployment-menu-bank fixtures for fast tests of
the deployment-bank bootstrap (rulereveal.bootstrap_deployment, Phase 3).

NOT shipped in src/ and never used by any production bundle -- matches
the tests/toy_matrices.py convention of test-only synthetic fixtures.
Deliberately small (12-20 menus) so bootstrap tests run in milliseconds;
production-scale (1,000-menu) deployment banks are exercised separately
against the real generated menu banks, never duplicated here.

The deployment-menu bootstrap resamples MENUS (columns), never agents
(rows) -- these fixtures reflect that directly: one fixed roster of
reference agents, and a menu bank large/varied enough that repeated
resamples with different seeds visibly change which menus are drawn,
the estimated pairwise distances, and (for near-tied menus) which suite
RuleReveal selects.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ToyDeploymentBank:
    """A tiny deployment bank: fixed reference-agent actions over a small,
    fixed set of deployment menus, plus per-agent regret on those same
    menus. Actions are abstract 0/1/2 tokens (never real canonical action
    IDs) -- sufficient for exercising J2 action/regret distance and J3
    greedy selection logic without depending on any real generated menu
    bank.
    """

    agent_ids: list[str]
    menu_ids: list[str]
    actions: dict[str, list[int]]  # agent_id -> [action per menu, same order as menu_ids]
    regret: dict[str, list[float]]  # agent_id -> [regret per menu, same order as menu_ids]
    priors: dict[str, float]
    seed: int


def build_toy_deployment_bank(num_agents: int = 5, num_menus: int = 16, seed: int = 0) -> ToyDeploymentBank:
    """Deterministic toy deployment bank with enough menus (default 16) and
    enough behavioral variety that repeated bootstrap resamples visibly
    change estimated distances and, for near-tied candidate menus,
    occasionally change which menu the greedy selection prefers.

    Agents are given DISTINCT deterministic biases (not identical RNG
    draws) so pairwise distances are nonzero and vary across menus --
    otherwise every bootstrap resample would trivially agree.
    """
    rng = np.random.default_rng(seed)
    agent_ids = [f"TOY-AGENT-{i:02d}" for i in range(num_agents)]
    menu_ids = [f"TOY-DEPLOY-{i:03d}" for i in range(num_menus)]

    # Each agent gets a fixed bias vector (one weight per action token 0/1/2)
    # so its choices are a deterministic, agent-specific function of a
    # per-menu random utility draw -- reproducible given the same seed,
    # but genuinely different agent-to-agent.
    biases = {a: rng.normal(size=3) for a in agent_ids}

    actions: dict[str, list[int]] = {a: [] for a in agent_ids}
    regret: dict[str, list[float]] = {a: [] for a in agent_ids}
    for menu_id in menu_ids:
        menu_rng = np.random.default_rng(abs(hash((seed, menu_id))) % (2**32))
        utility_noise = menu_rng.normal(size=3)
        for agent_id in agent_ids:
            scores = biases[agent_id] + utility_noise
            chosen = int(np.argmax(scores))
            actions[agent_id].append(chosen)
            best_score = float(scores.max())
            regret[agent_id].append(round(float(best_score - scores[chosen]) + float(menu_rng.uniform(0, 0.1)), 6))

    priors = {a: 1.0 / num_agents for a in agent_ids}
    return ToyDeploymentBank(agent_ids=agent_ids, menu_ids=menu_ids, actions=actions, regret=regret, priors=priors, seed=seed)


def resample_menu_indices(num_menus: int, seed: int) -> list[int]:
    """The bootstrap's sampling step in isolation: draw num_menus indices
    with replacement from range(num_menus), deterministic given seed.
    Exposed separately so tests can assert on the exact resample (e.g.
    "same seed always reproduces the same sampled indices") without
    needing the full bootstrap pipeline.
    """
    rng = np.random.default_rng(seed)
    return [int(i) for i in rng.integers(0, num_menus, size=num_menus)]
