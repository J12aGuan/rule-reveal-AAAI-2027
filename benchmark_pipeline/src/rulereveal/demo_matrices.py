"""Deterministic synthetic/demo agent-matrix generator, for pipeline
testing only -- NEVER a substitute for the matrix producer's real evaluations.

the matrix producer cannot yet provide the real matrices for a run. This module lets
the rest of the pipeline (J2 distances/pair-weights, RuleReveal direct and
lazy, every J5 baseline, matched vs. shifted experiments, selected-menu
preview, budget curves, caching, reference-agent priors) be exercised end
to end against a small, clearly-labeled, deterministic roster of synthetic
agents instead.

Every agent's action, for every menu in every one of the six banks, is
chosen only from that menu's actual feasible-action set -- enumerated by
rulereveal.oracle (never reimplemented here) -- using a simple, named,
deterministic scoring heuristic. Regret is derived from the same
oracle.summarize_oracle best/worst-utility bounds used to enforce the
generator's own oracle-tie filter, so it is internally consistent by
construction, never a separate approximation of what the generator or a
real evaluator would compute.

Output matches the exact contract the matrix producer's real matrices must satisfy
(matrices/<run_id>/reference_agents.csv, manifest.json,
{subset,scheduling}/{candidate,matched_deployment,shifted_deployment}/
{actions.csv,regret.csv,raw_regret.csv}) and is validated by the same
loader (rulereveal.j2_data.load_rule_reveal_data /
validate_rule_reveal_data) and the same standalone script
(portable_validator/validate_handoff.py) -- so a demo bundle exercising the
pipeline today is a faithful stand-in for the shape the matrix producer's real
delivery will eventually take.

The manifest always records "data_source": "demo_synthetic" so it can
never be silently mistaken for real external agent data -- see
rulereveal.server / the dashboard's Agent Data tab for how this flows into
a mandatory "DEMO / SYNTHETIC -- NOT FOR PAPER RESULTS" label.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from rulereveal.generators.common import derive_seed
from rulereveal.matrix_upload import derive_bundle_id
from rulereveal.oracle import (
    EMPTY_SCHEDULE_ACTION_ID,
    EMPTY_SUBSET_ACTION_ID,
    FeasibleAction,
    enumerate_feasible_schedules,
    enumerate_feasible_subset_actions,
    normalized_and_raw_regret,
    summarize_oracle,
)
from rulereveal.schemas import BANKS, DOMAINS

DEMO_MATRIX_SCHEMA_VERSION = 1
DATA_SOURCE_DEMO = "demo_synthetic"

_SUBSET_PREFIX = "subset:"
_SCHEDULE_PREFIX = "schedule:"


@dataclass(frozen=True)
class DemoAgentSpec:
    """One synthetic demo agent: a deterministic scoring policy in each domain.

    subset_policy / scheduling_policy name a scoring heuristic (see
    _SUBSET_POLICIES / _SCHEDULING_POLICIES below) applied over that
    menu's already-enumerated feasible actions -- never a reimplementation
    of feasibility or utility, only a secondary ranking of the oracle's own
    candidate list.
    """

    agent_id: str
    agent_family: str
    subset_policy: str
    scheduling_policy: str


# Nine deterministic demo REFERENCE agents: the eight named, behaviorally
# distinct roles requested (four subset-native, four scheduling-native,
# each also given a reasonable behavior in its non-native domain so every
# agent has a well-defined choice against all six banks), plus one seeded-
# stochastic baseline for additional variation.
#
# Five more "near-duplicate" reference agents (reusing the exact _noisy/
# _blend policies already built for calibration/test agents): against a
# REAL, full-scale candidate bank (500 menus), a reference library made
# entirely of maximally-distinct linear scorers turns out to be near-
# instantly separable -- empirically, one candidate menu already
# separates every one of the 36 reference pairs, so RuleReveal's greedy
# selection stops at a single menu (correct algorithm behavior: F(S)
# rewards a pair only once) long before reaching a B=8 budget. Adding
# agents that are CLOSE to an existing reference agent (agree on most
# menus, occasionally disagree depending on specific menu content) means
# separating those pairs requires several different, non-redundant
# menus -- which is what actually exercises a genuine B=8 selection.
DEMO_REFERENCE_AGENTS: tuple[DemoAgentSpec, ...] = (
    DemoAgentSpec("DEMO-REF-REWARD-FOCUSED", "reward_focused", "reward_focused", "reward_first"),
    DemoAgentSpec("DEMO-REF-RISK-AVERSE", "risk_averse", "risk_averse", "lateness_averse"),
    DemoAgentSpec("DEMO-REF-COST-SENSITIVE", "cost_sensitive", "cost_sensitive", "least_processing_time"),
    DemoAgentSpec("DEMO-REF-COMPLEMENTARITY-AWARE", "complementarity_aware", "complementarity_aware", "setup_family_aware"),
    DemoAgentSpec("DEMO-REF-EARLIEST-DEADLINE", "earliest_deadline", "reward_focused", "earliest_deadline"),
    DemoAgentSpec("DEMO-REF-REWARD-FIRST-SCHEDULING", "reward_first_scheduling", "reward_focused", "reward_first"),
    DemoAgentSpec("DEMO-REF-LATENESS-AVERSE", "lateness_averse", "risk_averse", "lateness_averse"),
    DemoAgentSpec("DEMO-REF-SETUP-FAMILY-AWARE", "setup_family_aware", "complementarity_aware", "setup_family_aware"),
    DemoAgentSpec("DEMO-REF-STOCHASTIC-BASELINE", "stochastic_baseline", "stochastic", "stochastic"),
    DemoAgentSpec("DEMO-REF-REWARD-NEAR-DUP", "reward_focused_reflib_noisy", "reward_focused_noisy", "reward_first_noisy"),
    DemoAgentSpec("DEMO-REF-RISK-AVERSE-NEAR-DUP", "risk_averse_reflib_noisy", "risk_averse_noisy", "lateness_averse_noisy"),
    DemoAgentSpec("DEMO-REF-COST-SENSITIVE-NEAR-DUP", "cost_sensitive_reflib_noisy", "cost_sensitive_noisy", "least_processing_time_noisy"),
    DemoAgentSpec("DEMO-REF-COMPLEMENTARITY-NEAR-DUP", "complementarity_reflib_noisy", "complementarity_aware_noisy", "setup_family_aware_noisy"),
    DemoAgentSpec("DEMO-REF-REWARD-COST-BLEND", "reward_cost_blend_reflib", "reward_cost_blend", "reward_processing_blend"),
    # Additional independently-seeded stochastic agents: each chooses
    # uniformly at random among nonempty feasible actions per menu (see
    # _choose_action's "stochastic" branch), so any two stochastic
    # agents' agreement/disagreement genuinely varies menu-by-menu rather
    # than being resolved by one or two "generic" menus -- the property
    # actually needed for a B=8 primary selection to keep finding new
    # marginal gain instead of stopping early (near-duplicate linear/
    # noisy-linear agents above still resolve almost entirely via a
    # single menu, since their relative preference ordering is largely
    # menu-content-independent).
    DemoAgentSpec("DEMO-REF-STOCHASTIC-2", "stochastic_baseline_2", "stochastic", "stochastic"),
    DemoAgentSpec("DEMO-REF-STOCHASTIC-3", "stochastic_baseline_3", "stochastic", "stochastic"),
    DemoAgentSpec("DEMO-REF-STOCHASTIC-4", "stochastic_baseline_4", "stochastic", "stochastic"),
    DemoAgentSpec("DEMO-REF-STOCHASTIC-5", "stochastic_baseline_5", "stochastic", "stochastic"),
)
# Deprecated alias -- kept only so any external reference to the old name
# (pre-calibration/test workflow) keeps working.
DEMO_AGENTS = DEMO_REFERENCE_AGENTS

_REFERENCE_FAMILIES = frozenset(a.agent_family for a in DEMO_REFERENCE_AGENTS)

# Calibration/test demo agents: deliberately varied novelty behavior,
# through POLICY DESIGN alone (never post-hoc score manipulation) --
# * a "twin" reusing an existing reference family's exact policy (near-zero
#   novelty against that reference agent);
# * a same-family agent with a small seeded score perturbation ("_noisy",
#   moderate, controlled disagreement);
# * a genuinely new blended heuristic ("reward_cost_blend"/
#   "reward_processing_blend") -- a near-out-of-family agent whose behavior
#   is not trivially different from every reference policy;
# * an adversarial (negated-score) policy in a family absent from the
#   reference roster -- high novelty by actual disagreement.
#
# Calibration population expansion (12 total): the original 4 above remain
# byte-identical and first in order, so DEMO_CALIBRATION_AGENTS[:4] alone
# reproduces today's existing small-population behavior verbatim (used
# deliberately as the "abstain_all" fixture -- 4 agents can never reach
# MIN_ACCEPTED_CALIBRATION_COUNT=10 regardless of error, a structural
# guarantee that needs no numeric tuning). The 8 new agents below add
# real behavioral variety -- four more exact "twins" of reference families
# not yet covered by a twin (near-zero novelty/error by construction, the
# same mechanism as DEMO-CAL-REWARD-TWIN), two small-perturbation "_noisy"
# variants of NEW base policies (moderate, controlled novelty/error, never
# duplicating the existing risk_averse_noisy variant), and two genuinely
# new composite behaviors (a partial blend, a partial adversarial) that do
# not reuse any existing agent's exact policy pair -- so the population
# has real error variety, not merely padding, while still making the
# ">=10 accepted at MAE<=0.05" success path achievable (verified in
# tests/test_demo_matrices.py) once the full 12 are requested.
DEMO_CALIBRATION_AGENTS: tuple[DemoAgentSpec, ...] = (
    DemoAgentSpec("DEMO-CAL-REWARD-TWIN", "reward_focused", "reward_focused", "reward_first"),
    DemoAgentSpec("DEMO-CAL-RISK-AVERSE-NOISY", "risk_averse_noisy_family", "risk_averse_noisy", "lateness_averse_noisy"),
    DemoAgentSpec("DEMO-CAL-BLENDED-NOVEL", "blended_novel_family", "reward_cost_blend", "reward_processing_blend"),
    DemoAgentSpec("DEMO-CAL-ADVERSARIAL", "adversarial_family", "adversarial", "adversarial"),
    DemoAgentSpec("DEMO-CAL-RISK-AVERSE-TWIN", "risk_averse", "risk_averse", "lateness_averse"),
    DemoAgentSpec("DEMO-CAL-COST-SENSITIVE-TWIN", "cost_sensitive", "cost_sensitive", "least_processing_time"),
    DemoAgentSpec("DEMO-CAL-COMPLEMENTARITY-TWIN", "complementarity_aware", "complementarity_aware", "setup_family_aware"),
    DemoAgentSpec("DEMO-CAL-EARLIEST-DEADLINE-TWIN", "earliest_deadline", "reward_focused", "earliest_deadline"),
    DemoAgentSpec("DEMO-CAL-COST-SENSITIVE-NOISY", "cost_sensitive_perturbed_family", "cost_sensitive_noisy", "least_processing_time_noisy"),
    DemoAgentSpec("DEMO-CAL-COMPLEMENTARITY-NOISY", "complementarity_perturbed_family", "complementarity_aware_noisy", "setup_family_aware_noisy"),
    DemoAgentSpec("DEMO-CAL-REWARD-BLEND-DEADLINE", "reward_blend_deadline_family", "reward_cost_blend", "earliest_deadline"),
    DemoAgentSpec("DEMO-CAL-PARTIAL-ADVERSARIAL", "partial_adversarial_family", "adversarial", "reward_first"),
    DemoAgentSpec("DEMO-CAL-REWARD-NOISY", "reward_noisy_family", "reward_focused_noisy", "reward_first_noisy"),
)
# Test population expansion (8 total): the original 4 remain first/
# unchanged. Four new agents mirror the same twin/noisy-variety
# construction, keeping a balanced represented-family (4) vs. outside-
# family (4) split and a mix of expected-low-error and expected-higher-
# error agents (see test_calibration_and_test_agents_have_varied_novelty
# and the new test_test_population_has_represented_and_outside_family_
# variety for the exact composition asserted).
DEMO_TEST_AGENTS: tuple[DemoAgentSpec, ...] = (
    DemoAgentSpec("DEMO-TEST-REWARD-TWIN", "reward_focused", "reward_focused", "reward_first"),
    DemoAgentSpec("DEMO-TEST-COST-SENSITIVE-NOISY", "cost_sensitive_noisy_family", "risk_averse_noisy", "lateness_averse_noisy"),
    DemoAgentSpec("DEMO-TEST-BLENDED-NOVEL", "blended_novel_family", "reward_cost_blend", "reward_processing_blend"),
    DemoAgentSpec("DEMO-TEST-ADVERSARIAL", "adversarial_family", "adversarial", "adversarial"),
    DemoAgentSpec("DEMO-TEST-RISK-AVERSE-TWIN", "risk_averse", "risk_averse", "lateness_averse"),
    DemoAgentSpec("DEMO-TEST-COMPLEMENTARITY-TWIN", "complementarity_aware", "complementarity_aware", "setup_family_aware"),
    DemoAgentSpec("DEMO-TEST-EARLIEST-DEADLINE-TWIN", "earliest_deadline", "reward_focused", "earliest_deadline"),
    DemoAgentSpec("DEMO-TEST-COMPLEMENTARITY-NOISY", "complementarity_perturbed_family", "complementarity_aware_noisy", "setup_family_aware_noisy"),
)

MIN_DEMO_REFERENCE_AGENTS = 2
MAX_DEMO_REFERENCE_AGENTS = len(DEMO_REFERENCE_AGENTS)
# Deprecated aliases (pre-calibration/test workflow naming).
MIN_DEMO_AGENTS = MIN_DEMO_REFERENCE_AGENTS
MAX_DEMO_AGENTS = MAX_DEMO_REFERENCE_AGENTS


def _subset_components(action: FeasibleAction) -> list[str]:
    if action.action_id == EMPTY_SUBSET_ACTION_ID:
        return []
    return action.action_id[len(_SUBSET_PREFIX):].split("|")


def _scheduling_components(action: FeasibleAction) -> list[str]:
    if action.action_id == EMPTY_SCHEDULE_ACTION_ID:
        return []
    return action.action_id[len(_SCHEDULE_PREFIX):].split("|")


# Small, deterministic seeded score perturbation for "_noisy" policy
# variants -- moderate, controlled disagreement with a reference twin,
# never full randomness. Keyed by (agent, menu, action) so it actually
# changes which action wins the ranking (a perturbation that only depended
# on (agent, menu) would be a constant offset added to every candidate
# action and could never change the argmax).
_NOISY_PERTURBATION_SCALE = 0.5


def _noisy_perturbation(stochastic_seed: int, agent_id: str, menu_id: str, action: FeasibleAction) -> float:
    rng = np.random.default_rng(derive_seed(stochastic_seed, agent_id, menu_id, action.action_id))
    return float(rng.normal(0.0, _NOISY_PERTURBATION_SCALE))


# =============================================================================
# Controlled "rank-deviation" policies (functional Demo fixture)
# =============================================================================
# The maximally-distinct and stochastic policies above have a structural
# problem for a functional fixture: agents that disagree almost everywhere
# are separated by one or two menus, so RuleReveal's greedy saturates at
# step 2 with zero marginal gain and matched/shifted select the same set.
#
# The controlled policies invert that. Every controlled agent follows ONE
# shared base ranking, so by default they all choose the same action and no
# menu separates anything. Each agent additionally owns one "deviation
# channel"; on the menus assigned to its channel (and only there) it takes
# the runner-up action instead of the best one.
#
# With one channel per agent, a menu on channel k separates agent k from
# every other agent -- and separates no pair that excludes k. So a pair
# (i, j) is separated ONLY by channel-i or channel-j menus. Covering all
# C(n,2) pairs therefore needs almost every channel, which is exactly what
# keeps marginal gain positive step after step at B=8 instead of saturating,
# and what makes WHICH menus greedy picks depend on the deployment pair
# weights -- so matched and shifted genuinely select different suites.
CONTROLLED_POLICY_PREFIX = "controlled_channel_"
CONTROLLED_BASE_POLICY_SUBSET = "reward_focused"
CONTROLLED_BASE_POLICY_SCHEDULING = "reward_first"


# An outside-library agent must deviate on menus the reference library
# actually SELECTS, or it is indistinguishable from the base policy there and
# scores novelty 0 -- which would make every "outside" agent trivially
# accepted. "all" deviates on every menu, so it differs from each reference
# agent on all but that agent's own channel: genuinely maximal novelty.
CONTROLLED_ALL_CHANNELS = "all"


def controlled_channel_of(policy: str) -> int | str | None:
    """The deviation channel a controlled policy owns, or None if the policy
    is not a controlled one. Returns CONTROLLED_ALL_CHANNELS for the
    deviate-everywhere outside-library policy."""
    if not policy.startswith(CONTROLLED_POLICY_PREFIX):
        return None
    suffix = policy[len(CONTROLLED_POLICY_PREFIX):]
    if suffix == CONTROLLED_ALL_CHANNELS:
        return CONTROLLED_ALL_CHANNELS
    return int(suffix)


def menu_channel(menu_id: str, num_channels: int) -> int:
    """Deterministic channel a menu belongs to. Derived from the menu id
    alone (never from an agent), so every agent agrees about which channel a
    menu is on and the separation structure is exactly the designed one."""
    digest = hashlib.sha256(menu_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % num_channels


def _controlled_choice(
    policy: str, nonempty_actions: list[FeasibleAction], base_score_fn: Callable[[FeasibleAction], Any],
    menu_id: str, num_channels: int,
) -> str:
    """Best action under the shared base ranking, except on this agent's own
    channel where it takes the deterministic runner-up.

    Falls back to the best action when a menu offers only one feasible
    action -- a menu that cannot express disagreement simply separates
    nothing, which is honest rather than forced.
    """
    ordered = sorted(nonempty_actions, key=lambda a: (base_score_fn(a), a.action_id), reverse=True)
    channel = controlled_channel_of(policy)
    if channel is None or len(ordered) <= 1:
        return ordered[0].action_id
    deviates = channel == CONTROLLED_ALL_CHANNELS or menu_channel(menu_id, num_channels) == channel
    return ordered[1].action_id if deviates else ordered[0].action_id


def _subset_score_fn(
    policy: str, item_lookup: dict[str, dict[str, Any]], bonus_lookup: dict[tuple[str, str], float],
    agent_id: str = "", menu_id: str = "", stochastic_seed: int = 0,
) -> Callable[[FeasibleAction], Any]:
    if policy == "reward_focused":
        return lambda a: sum(item_lookup[i]["reward"] for i in _subset_components(a))
    if policy == "risk_averse":
        return lambda a: -sum(item_lookup[i]["risk"] for i in _subset_components(a))
    if policy == "cost_sensitive":
        return lambda a: -sum(item_lookup[i]["cost"] for i in _subset_components(a))
    if policy == "complementarity_aware":
        def score(a: FeasibleAction) -> float:
            comps = _subset_components(a)
            total = 0.0
            for i in range(len(comps)):
                for j in range(i + 1, len(comps)):
                    pair = tuple(sorted((comps[i], comps[j])))
                    total += bonus_lookup.get(pair, 0.0)
            return total
        return score
    if policy == "risk_averse_noisy":
        return lambda a: -sum(item_lookup[i]["risk"] for i in _subset_components(a)) + _noisy_perturbation(
            stochastic_seed, agent_id, menu_id, a
        )
    if policy == "reward_focused_noisy":
        return lambda a: sum(item_lookup[i]["reward"] for i in _subset_components(a)) + _noisy_perturbation(
            stochastic_seed, agent_id, menu_id, a
        )
    if policy == "cost_sensitive_noisy":
        return lambda a: -sum(item_lookup[i]["cost"] for i in _subset_components(a)) + _noisy_perturbation(
            stochastic_seed, agent_id, menu_id, a
        )
    if policy == "complementarity_aware_noisy":
        def score(a: FeasibleAction) -> float:
            comps = _subset_components(a)
            total = 0.0
            for i in range(len(comps)):
                for j in range(i + 1, len(comps)):
                    pair = tuple(sorted((comps[i], comps[j])))
                    total += bonus_lookup.get(pair, 0.0)
            return total + _noisy_perturbation(stochastic_seed, agent_id, menu_id, a)
        return score
    if policy == "reward_cost_blend":
        # A genuinely new heuristic (not a mirror of any single reference
        # policy) -- "near-out-of-family, not trivially different".
        return lambda a: sum(item_lookup[i]["reward"] for i in _subset_components(a)) - 0.5 * sum(
            item_lookup[i]["cost"] for i in _subset_components(a)
        )
    if policy == "adversarial":
        return lambda a: -sum(item_lookup[i]["reward"] for i in _subset_components(a))
    if controlled_channel_of(policy) is not None:
        # Every controlled agent shares this ONE base ranking; the channel
        # only decides where it takes the runner-up (see _controlled_choice).
        return _subset_score_fn(CONTROLLED_BASE_POLICY_SUBSET, item_lookup, bonus_lookup, agent_id, menu_id, stochastic_seed)
    raise ValueError(f"unknown subset demo policy {policy!r}")


def _scheduling_score_fn(
    policy: str, job_lookup: dict[str, dict[str, Any]], agent_id: str = "", menu_id: str = "", stochastic_seed: int = 0,
) -> Callable[[FeasibleAction], Any]:
    if policy == "reward_first":
        return lambda a: sum(job_lookup[j]["reward"] for j in _scheduling_components(a))
    if policy == "lateness_averse":
        return lambda a: -sum(job_lookup[j]["lateness_penalty"] for j in _scheduling_components(a))
    if policy == "least_processing_time":
        return lambda a: -sum(job_lookup[j]["processing_time"] for j in _scheduling_components(a))
    if policy == "earliest_deadline":
        def score(a: FeasibleAction) -> tuple[int, float]:
            comps = _scheduling_components(a)
            sorted_by_deadline = sorted(comps, key=lambda j: job_lookup[j]["deadline"])
            matches_sorted = 1 if comps == sorted_by_deadline else 0
            return (matches_sorted, -sum(job_lookup[j]["deadline"] for j in comps))
        return score
    if policy == "setup_family_aware":
        def score(a: FeasibleAction) -> int:
            comps = _scheduling_components(a)
            return sum(1 for k in range(len(comps) - 1) if job_lookup[comps[k]]["setup_family"] == job_lookup[comps[k + 1]]["setup_family"])
        return score
    if policy == "lateness_averse_noisy":
        return lambda a: -sum(job_lookup[j]["lateness_penalty"] for j in _scheduling_components(a)) + _noisy_perturbation(
            stochastic_seed, agent_id, menu_id, a
        )
    if policy == "reward_first_noisy":
        return lambda a: sum(job_lookup[j]["reward"] for j in _scheduling_components(a)) + _noisy_perturbation(
            stochastic_seed, agent_id, menu_id, a
        )
    if policy == "least_processing_time_noisy":
        return lambda a: -sum(job_lookup[j]["processing_time"] for j in _scheduling_components(a)) + _noisy_perturbation(
            stochastic_seed, agent_id, menu_id, a
        )
    if policy == "setup_family_aware_noisy":
        def score(a: FeasibleAction) -> float:
            comps = _scheduling_components(a)
            base = sum(1 for k in range(len(comps) - 1) if job_lookup[comps[k]]["setup_family"] == job_lookup[comps[k + 1]]["setup_family"])
            return base + _noisy_perturbation(stochastic_seed, agent_id, menu_id, a)
        return score
    if policy == "reward_processing_blend":
        return lambda a: sum(job_lookup[j]["reward"] for j in _scheduling_components(a)) - 0.5 * sum(
            job_lookup[j]["processing_time"] for j in _scheduling_components(a)
        )
    if policy == "adversarial":
        return lambda a: -sum(job_lookup[j]["reward"] for j in _scheduling_components(a))
    if controlled_channel_of(policy) is not None:
        return _scheduling_score_fn(CONTROLLED_BASE_POLICY_SCHEDULING, job_lookup, agent_id, menu_id, stochastic_seed)
    raise ValueError(f"unknown scheduling demo policy {policy!r}")


def _choose_action(
    agent: DemoAgentSpec, policy: str, nonempty_actions: list[FeasibleAction], score_fn: Callable[[FeasibleAction], Any] | None,
    menu_id: str, stochastic_seed: int, num_channels: int = 0,
) -> str:
    if policy == "stochastic":
        rng = np.random.default_rng(derive_seed(stochastic_seed, agent.agent_id, menu_id))
        return nonempty_actions[int(rng.integers(0, len(nonempty_actions)))].action_id
    if controlled_channel_of(policy) is not None:
        return _controlled_choice(policy, nonempty_actions, score_fn, menu_id, num_channels)
    return max(nonempty_actions, key=score_fn).action_id


def _generate_subset_bank_matrices(
    menus_df: pd.DataFrame, items_df: pd.DataFrame, comps_df: pd.DataFrame,
    agents: tuple[DemoAgentSpec, ...], stochastic_seed: int, num_channels: int = 0,
) -> tuple[list[list[Any]], list[list[Any]], list[list[Any]]]:
    menu_ids = menus_df["menu_id"].tolist()
    actions_by_agent: dict[str, list[str]] = {a.agent_id: [] for a in agents}
    regret_by_agent: dict[str, list[float]] = {a.agent_id: [] for a in agents}
    raw_regret_by_agent: dict[str, list[float]] = {a.agent_id: [] for a in agents}

    items_by_menu = dict(tuple(items_df.groupby("menu_id")))
    comps_by_menu = dict(tuple(comps_df.groupby("menu_id"))) if not comps_df.empty else {}
    menu_row_by_id = menus_df.set_index("menu_id")

    for menu_id in menu_ids:
        item_rows = items_by_menu[menu_id].sort_values("item_index", kind="mergesort")
        item_ids = item_rows["item_id"].tolist()
        rewards = item_rows["reward"].tolist()
        costs = item_rows["cost"].tolist()
        risks = item_rows["risk"].tolist()
        categories = item_rows["category"].tolist()
        menu_row = menu_row_by_id.loc[menu_id]

        bonus_lookup: dict[tuple[str, str], float] = {}
        comp_rows = comps_by_menu.get(menu_id)
        if comp_rows is not None:
            for _, r in comp_rows.iterrows():
                bonus_lookup[(r["item_id_1"], r["item_id_2"])] = float(r["bonus"])

        feasible = enumerate_feasible_subset_actions(
            item_ids, rewards, costs, risks, categories,
            float(menu_row["capacity"]), int(menu_row["max_selected"]),
            float(menu_row["risk_coefficient"]), float(menu_row["category_overlap_penalty"]), bonus_lookup,
        )
        oracle_summary = summarize_oracle(feasible)
        nonempty = [f for f in feasible if f.action_id != EMPTY_SUBSET_ACTION_ID]
        if not nonempty:
            raise ValueError(f"subset menu {menu_id} has no nonempty feasible action -- cannot export a demo action for it")
        utility_by_action = {f.action_id: f.utility for f in feasible}

        item_lookup = {
            iid: {"reward": r, "cost": c, "risk": rk, "category": cat}
            for iid, r, c, rk, cat in zip(item_ids, rewards, costs, risks, categories)
        }

        for agent in agents:
            policy = agent.subset_policy
            score_fn = (
                None if policy == "stochastic"
                else _subset_score_fn(policy, item_lookup, bonus_lookup, agent.agent_id, menu_id, stochastic_seed)
            )
            chosen = _choose_action(agent, policy, nonempty, score_fn, menu_id, stochastic_seed, num_channels)
            normalized, raw = normalized_and_raw_regret(utility_by_action[chosen], oracle_summary.best_feasible_utility, oracle_summary.worst_feasible_utility)
            actions_by_agent[agent.agent_id].append(chosen)
            regret_by_agent[agent.agent_id].append(normalized)
            raw_regret_by_agent[agent.agent_id].append(raw)

    actions_rows = [[a.agent_id] + actions_by_agent[a.agent_id] for a in agents]
    regret_rows = [[a.agent_id] + regret_by_agent[a.agent_id] for a in agents]
    raw_regret_rows = [[a.agent_id] + raw_regret_by_agent[a.agent_id] for a in agents]
    return actions_rows, regret_rows, raw_regret_rows


def _generate_scheduling_bank_matrices(
    menus_df: pd.DataFrame, jobs_df: pd.DataFrame, agents: tuple[DemoAgentSpec, ...], stochastic_seed: int,
    num_channels: int = 0,
) -> tuple[list[list[Any]], list[list[Any]], list[list[Any]]]:
    menu_ids = menus_df["menu_id"].tolist()
    actions_by_agent: dict[str, list[str]] = {a.agent_id: [] for a in agents}
    regret_by_agent: dict[str, list[float]] = {a.agent_id: [] for a in agents}
    raw_regret_by_agent: dict[str, list[float]] = {a.agent_id: [] for a in agents}

    jobs_by_menu = dict(tuple(jobs_df.groupby("menu_id")))
    menu_row_by_id = menus_df.set_index("menu_id")

    for menu_id in menu_ids:
        job_rows = jobs_by_menu[menu_id].sort_values("job_index", kind="mergesort")
        job_ids = job_rows["job_id"].tolist()
        rewards = job_rows["reward"].tolist()
        processing_times = job_rows["processing_time"].tolist()
        setup_families = job_rows["setup_family"].tolist()
        deadlines = job_rows["deadline"].tolist()
        lateness_penalties = job_rows["lateness_penalty"].tolist()
        menu_row = menu_row_by_id.loc[menu_id]

        feasible = enumerate_feasible_schedules(
            job_ids, rewards, processing_times, setup_families, deadlines, lateness_penalties,
            float(menu_row["time_capacity"]), int(menu_row["max_selected_jobs"]),
            float(menu_row["setup_switch_time"]), float(menu_row["setup_switch_penalty"]), float(menu_row["completion_time_coefficient"]),
        )
        oracle_summary = summarize_oracle(feasible)
        nonempty = [f for f in feasible if f.action_id != EMPTY_SCHEDULE_ACTION_ID]
        if not nonempty:
            raise ValueError(f"scheduling menu {menu_id} has no nonempty feasible action -- cannot export a demo action for it")
        utility_by_action = {f.action_id: f.utility for f in feasible}

        job_lookup = {
            jid: {"reward": r, "processing_time": p, "setup_family": sf, "deadline": d, "lateness_penalty": lp}
            for jid, r, p, sf, d, lp in zip(job_ids, rewards, processing_times, setup_families, deadlines, lateness_penalties)
        }

        for agent in agents:
            policy = agent.scheduling_policy
            score_fn = (
                None if policy == "stochastic"
                else _scheduling_score_fn(policy, job_lookup, agent.agent_id, menu_id, stochastic_seed)
            )
            chosen = _choose_action(agent, policy, nonempty, score_fn, menu_id, stochastic_seed, num_channels)
            normalized, raw = normalized_and_raw_regret(utility_by_action[chosen], oracle_summary.best_feasible_utility, oracle_summary.worst_feasible_utility)
            actions_by_agent[agent.agent_id].append(chosen)
            regret_by_agent[agent.agent_id].append(normalized)
            raw_regret_by_agent[agent.agent_id].append(raw)

    actions_rows = [[a.agent_id] + actions_by_agent[a.agent_id] for a in agents]
    regret_rows = [[a.agent_id] + regret_by_agent[a.agent_id] for a in agents]
    raw_regret_rows = [[a.agent_id] + raw_regret_by_agent[a.agent_id] for a in agents]
    return actions_rows, regret_rows, raw_regret_rows


def generate_demo_matrices(
    menu_run_dir: str | Path,
    matrix_run_dir: str | Path,
    num_reference_agents: int = MAX_DEMO_REFERENCE_AGENTS,
    num_calibration_agents: int = len(DEMO_CALIBRATION_AGENTS),
    num_test_agents: int = len(DEMO_TEST_AGENTS),
    stochastic_seed: int = 0,
    splits: tuple[str, ...] = ("reference", "calibration", "test"),
    run_id: str | None = None,
    reference_roster: tuple[DemoAgentSpec, ...] | None = None,
    calibration_roster: tuple[DemoAgentSpec, ...] | None = None,
    test_roster: tuple[DemoAgentSpec, ...] | None = None,
    num_channels: int = 0,
) -> dict[str, Any]:
    """Generate a complete demo/synthetic matrices/<run_id>/ bundle covering
    reference, calibration, and test agents.

    menu_run_dir must be an already-published, valid menu-bank run
    (data/generated/runs/<run_id>/). matrix_run_dir is where the bundle is
    written on disk -- this may be a temporary staging location, so the
    recorded run_id is NEVER derived from matrix_run_dir's basename by
    default; it is taken from the explicit `run_id` argument when given,
    falling back to matrix_run_dir.name only when `run_id` is omitted (the
    common case: writing directly to matrices_root/<run_id>). Regardless of
    which is used, the caller is responsible for ensuring the directory
    actually validated/published under that name matches -- see
    rulereveal.j2_data.validate_rule_reveal_data, which independently
    checks the validated directory's own basename against this same
    run_id, so a temporary staging directory must still be named (or
    renamed to) the target run_id before validation, not after.

    splits restricts which agent splits this call actually writes -- e.g.
    splits=("calibration", "test") writes only evaluation_actions.csv/
    evaluation_deployment_regret.csv/agent_registry.csv rows for
    calibration+test agents, and no reference_agents.csv/actions.csv/
    regret.csv at all. This is what lets a hybrid bundle fill only a
    genuinely missing split (see rulereveal.matrix_upload.
    compose_hybrid_bundle) without ever regenerating a split that already
    has valid external data.

    Reference agents' actions.csv/regret.csv/raw_regret.csv are written
    reference-agents-only (never a calibration/test row), preserving the
    leakage guarantee that calibration/test data can never reach J2 pair-
    distance/menu-selection code. Calibration/test agents' behavior lives
    only in evaluation_actions.csv (candidate bank) and
    evaluation_deployment_regret.csv (both deployment banks).

    Returns a summary dict. Raises ValueError if any menu has no nonempty
    feasible action, or if a requested agent count is out of range for its
    split.
    """
    menu_run_dir = Path(menu_run_dir)
    matrix_run_dir = Path(matrix_run_dir)
    effective_run_id = run_id if run_id is not None else matrix_run_dir.name

    write_reference = "reference" in splits
    write_calibration = "calibration" in splits
    write_test = "test" in splits

    # Explicit rosters (the controlled functional fixture) bypass the
    # built-in roster's count bounds: those bounds describe the built-in
    # roster's own length, not a caller-supplied design.
    if reference_roster is not None:
        num_reference_agents = len(reference_roster)
    if calibration_roster is not None:
        num_calibration_agents = len(calibration_roster)
    if test_roster is not None:
        num_test_agents = len(test_roster)

    if reference_roster is None and write_reference and not (MIN_DEMO_REFERENCE_AGENTS <= num_reference_agents <= MAX_DEMO_REFERENCE_AGENTS):
        raise ValueError(
            f"num_reference_agents must be between {MIN_DEMO_REFERENCE_AGENTS} and {MAX_DEMO_REFERENCE_AGENTS}, "
            f"got {num_reference_agents}"
        )
    if calibration_roster is None and write_calibration and not (0 <= num_calibration_agents <= len(DEMO_CALIBRATION_AGENTS)):
        raise ValueError(f"num_calibration_agents must be between 0 and {len(DEMO_CALIBRATION_AGENTS)}, got {num_calibration_agents}")
    if test_roster is None and write_test and not (0 <= num_test_agents <= len(DEMO_TEST_AGENTS)):
        raise ValueError(f"num_test_agents must be between 0 and {len(DEMO_TEST_AGENTS)}, got {num_test_agents}")

    base_reference = reference_roster if reference_roster is not None else DEMO_REFERENCE_AGENTS
    base_calibration = calibration_roster if calibration_roster is not None else DEMO_CALIBRATION_AGENTS
    base_test = test_roster if test_roster is not None else DEMO_TEST_AGENTS
    reference_agents = base_reference[:num_reference_agents] if write_reference else ()
    calibration_agents = base_calibration[:num_calibration_agents] if write_calibration else ()
    test_agents = base_test[:num_test_agents] if write_test else ()
    evaluation_agents = calibration_agents + test_agents

    # represented_family must be checked against the families actually
    # present in THIS call's reference roster -- never the module-level
    # default DEMO_REFERENCE_AGENTS roster (_REFERENCE_FAMILIES), which is
    # wrong whenever a caller supplies its own reference_roster (e.g. the
    # controlled fixture's CONTROLLED_REFERENCE_AGENTS, whose
    # "controlled_channel_NN" families never appear in _REFERENCE_
    # FAMILIES). Using the wrong roster silently forced represented_family
    # to "false" for every controlled calibration/test agent, even exact
    # twins of a controlled reference channel.
    reference_families = frozenset(a.agent_family for a in reference_agents) if write_reference else _REFERENCE_FAMILIES

    menu_manifest = json.loads((menu_run_dir / "manifest.json").read_text(encoding="utf-8"))
    matrix_run_dir.mkdir(parents=True, exist_ok=True)

    n = len(reference_agents)
    if write_reference:
        reference_agents_df = pd.DataFrame({
            "agent_index": list(range(n)),
            "agent_id": [a.agent_id for a in reference_agents],
            "agent_family": [a.agent_family for a in reference_agents],
            "current_prior": [1.0 / n] * n,
        })
        reference_agents_df.to_csv(matrix_run_dir / "reference_agents.csv", index=False)

    agent_registry_rows = []
    for domain in DOMAINS:
        for a in reference_agents:
            agent_registry_rows.append({
                "agent_id": a.agent_id, "domain": domain, "split": "reference", "family": a.agent_family,
                "architecture": "deterministic_heuristic", "objective_or_training_regime": "rule_based_demo",
                "seed": stochastic_seed, "represented_family": "true", "artifact_version": "demo-v1",
            })
        for a in calibration_agents:
            agent_registry_rows.append({
                "agent_id": a.agent_id, "domain": domain, "split": "calibration", "family": a.agent_family,
                "architecture": "deterministic_heuristic", "objective_or_training_regime": "rule_based_demo",
                "seed": stochastic_seed, "represented_family": str(a.agent_family in reference_families).lower(),
                "artifact_version": "demo-v1",
            })
        for a in test_agents:
            agent_registry_rows.append({
                "agent_id": a.agent_id, "domain": domain, "split": "test", "family": a.agent_family,
                "architecture": "deterministic_heuristic", "objective_or_training_regime": "rule_based_demo",
                "seed": stochastic_seed, "represented_family": str(a.agent_family in reference_families).lower(),
                "artifact_version": "demo-v1",
            })
    if agent_registry_rows:
        pd.DataFrame(agent_registry_rows).to_csv(matrix_run_dir / "agent_registry.csv", index=False)

    bank_summaries: dict[str, Any] = {}
    for domain in DOMAINS:
        for bank in BANKS:
            bank_dir = menu_run_dir / bank / domain
            menus_df = pd.read_csv(bank_dir / "menus.csv", keep_default_na=False).sort_values("bank_menu_index", kind="mergesort")
            menu_ids = menus_df["menu_id"].tolist()
            columns = ["agent_id"] + menu_ids
            out_dir = matrix_run_dir / domain / bank
            out_dir.mkdir(parents=True, exist_ok=True)

            if domain == "subset":
                items_df = pd.read_csv(bank_dir / "items.csv")
                comps_df = pd.read_csv(bank_dir / "complementarities.csv")
                gen_fn = lambda roster: _generate_subset_bank_matrices(menus_df, items_df, comps_df, roster, stochastic_seed, num_channels)  # noqa: E731
            else:
                jobs_df = pd.read_csv(bank_dir / "jobs.csv")
                gen_fn = lambda roster: _generate_scheduling_bank_matrices(menus_df, jobs_df, roster, stochastic_seed, num_channels)  # noqa: E731

            if write_reference:
                actions_rows, regret_rows, raw_regret_rows = gen_fn(reference_agents)
                pd.DataFrame(actions_rows, columns=columns).to_csv(out_dir / "actions.csv", index=False)
                pd.DataFrame(regret_rows, columns=columns).to_csv(out_dir / "regret.csv", index=False)
                pd.DataFrame(raw_regret_rows, columns=columns).to_csv(out_dir / "raw_regret.csv", index=False)
            bank_summaries[f"{domain}/{bank}"] = {"num_menus": len(menu_ids)}

            if evaluation_agents:
                eval_actions_rows, eval_regret_rows, _ = gen_fn(evaluation_agents)
                if bank == "candidate":
                    pd.DataFrame(eval_actions_rows, columns=columns).to_csv(out_dir / "evaluation_actions.csv", index=False)
                elif bank in ("matched_deployment", "shifted_deployment"):
                    pd.DataFrame(eval_regret_rows, columns=columns).to_csv(out_dir / "evaluation_deployment_regret.csv", index=False)

    data_source_by_split = {}
    if write_reference:
        data_source_by_split["reference"] = DATA_SOURCE_DEMO
    if write_calibration:
        data_source_by_split["calibration"] = DATA_SOURCE_DEMO
    if write_test:
        data_source_by_split["test"] = DATA_SOURCE_DEMO

    # bundle_id: same content-based identity convention as an external
    # upload's derived bundle_id (rulereveal.matrix_upload.derive_bundle_id)
    # -- a checksum over every real content file already written under
    # matrix_run_dir plus run_id/full_config_hash, computed here before
    # manifest.json itself exists so it is never self-referential.
    bundle_id = derive_bundle_id(matrix_run_dir, effective_run_id, menu_manifest["full_config_hash"])

    manifest = {
        "run_id": effective_run_id,
        "full_config_hash": menu_manifest["full_config_hash"],
        "matrix_schema_version": DEMO_MATRIX_SCHEMA_VERSION,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "data_source": DATA_SOURCE_DEMO,
        "data_source_by_split": data_source_by_split,
        "bundle_id": bundle_id,
        "menu_generator_version": menu_manifest.get("generator_version"),
        "demo_agent_count": n,
        "demo_agent_ids": [a.agent_id for a in reference_agents],
        "demo_stochastic_seed": stochastic_seed,
        "calibration_agent_ids": [a.agent_id for a in calibration_agents],
        "test_agent_ids": [a.agent_id for a in test_agents],
        "num_calibration_agents": len(calibration_agents),
        "num_test_agents": len(test_agents),
    }
    (matrix_run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    return {
        "run_id": effective_run_id, "num_agents": n, "agent_ids": [a.agent_id for a in reference_agents],
        "banks": bank_summaries, "matrix_run_dir": str(matrix_run_dir), "data_source": DATA_SOURCE_DEMO,
        "calibration_agent_ids": [a.agent_id for a in calibration_agents],
        "test_agent_ids": [a.agent_id for a in test_agents],
        "num_calibration_agents": len(calibration_agents), "num_test_agents": len(test_agents),
        "splits_written": list(splits),
    }
