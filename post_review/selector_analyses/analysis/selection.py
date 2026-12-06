"""Frozen J1-J3 selectors using the submitted production implementations.

The primary selector is action distance with graded pair weights. Exact-budget
padding is explicit new-protocol behavior; the submitted selector's natural
zero-gain stopping point remains recoverable as len(selected)-padding_count.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from collections import OrderedDict

import numpy as np
import pandas as pd

from rulereveal.j2 import compute_action_distance, build_pair_weights, build_pair_index, build_menu_coverage
from rulereveal.j3 import rulereveal_greedy
from rulereveal.j4 import score_profile_coreset
from rulereveal.j5 import (unweighted_disagreement, max_average_regret,
                           kcenter_menu_diversity, facility_location_coreset)


@dataclass(frozen=True)
class Suite:
    method: str
    draw: int
    selected_menu_ids: list[str]
    padding_count: int = 0
    seed: int | None = None


def stable_seed(task, domain, bank, replicate=0):
    payload = f"20261027|{task}|{domain}|{bank}|{replicate}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


_DISTANCE_CACHE = OrderedDict()
_COVERAGE_CACHE = OrderedDict()
_FULL_EQUAL_CACHE = OrderedDict()


def _fingerprint(frame):
    digest = hashlib.sha256()
    digest.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    digest.update("|".join(map(str, frame.columns)).encode())
    return digest.hexdigest()


def _cache(cache, key, build):
    if key not in cache:
        cache[key] = build()
        while len(cache) > 16:
            cache.popitem(last=False)
    cache.move_to_end(key)
    return cache[key]


def _distance(deployment_actions):
    key = _fingerprint(deployment_actions)
    return _cache(_DISTANCE_CACHE, key, lambda: compute_action_distance(
        deployment_actions.to_numpy(), np.full(deployment_actions.shape[1], 1. / deployment_actions.shape[1])))


def _coverage(candidate_actions):
    key = _fingerprint(candidate_actions)
    return _cache(_COVERAGE_CACHE, key, lambda: build_menu_coverage(candidate_actions.to_numpy()))


def _priors(priors, agent_ids):
    if isinstance(priors, (dict, pd.Series)):
        values = np.asarray([priors[a] for a in agent_ids], dtype=float)
    else:
        values = np.asarray(priors, dtype=float)
    if values.shape != (len(agent_ids),) or not np.isfinite(values).all():
        raise ValueError("Priors must be finite and aligned with reference rows")
    if (values < 0).any() or not np.isclose(values.sum(), 1., atol=1e-6, rtol=0):
        raise ValueError("Priors must be nonnegative and sum to 1")
    return values


def _validate_actions(frame, label):
    if not isinstance(frame, pd.DataFrame) or not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f"{label} must have unique labeled agent/menu axes")
    if frame.empty or frame.isna().any().any() or (frame.astype(str) == "").any().any():
        raise ValueError(f"{label} contains missing actions")


def _embedding_array(embeddings, menu_ids):
    frame = embeddings.copy()
    if "menu_id" in frame.columns:
        frame = frame.set_index("menu_id")
    frame = frame.loc[menu_ids].drop(columns=["menu_index"], errors="ignore")
    array = frame.to_numpy(dtype=float)
    if not np.isfinite(array).all():
        raise ValueError("Nonfinite candidate embeddings")
    return array


def _explicit_distance(distance_matrix, agents):
    """Validate a predeclared reference distance, preserving labeled alignment."""
    if isinstance(distance_matrix, pd.DataFrame):
        if not distance_matrix.index.is_unique or not distance_matrix.columns.is_unique:
            raise ValueError("Distance matrix labels must be unique")
        distance = distance_matrix.loc[agents, agents].to_numpy(dtype=float)
    else:
        distance = np.asarray(distance_matrix, dtype=float)
    if distance.shape != (len(agents), len(agents)) or not np.isfinite(distance).all():
        raise ValueError("Distance matrix must be finite and reference-agent aligned")
    if ((distance < -1e-12) | (distance > 1 + 1e-12)).any():
        raise ValueError("Distance matrix must be in [0,1]")
    if not np.allclose(distance, distance.T, atol=1e-12, rtol=0) or not np.allclose(np.diag(distance), 0, atol=1e-12, rtol=0):
        raise ValueError("Distance matrix must be symmetric with zero diagonal")
    return distance


def select_suites(*, candidate_actions, candidate_regrets, deployment_actions,
                  deployment_regrets, priors, embeddings, budget, task, domain,
                  bank="candidate", exact_budget=True, allowed_menu_ids=None,
                  methods=None, distance_matrix=None):
    """Return six deterministic suites and 100 PCG64 random suites.

    Inputs contain reference agents only. Random seeds omit deployment regime
    intentionally, pairing draws across target banks. The source's candidate-only
    geometry normalization and score-profile selector are called unchanged.
    """
    _validate_actions(candidate_actions, "candidate_actions")
    _validate_actions(deployment_actions, "deployment_actions")
    agents = list(candidate_actions.index)
    deployment_actions = deployment_actions.loc[agents]
    prior = _priors(priors, agents)
    menu_ids = list(candidate_actions.columns)
    if allowed_menu_ids is not None:
        allowed = set(allowed_menu_ids)
        if allowed - set(menu_ids):
            raise ValueError("Allowed menu IDs absent from candidate bank")
        menu_ids = [menu for menu in menu_ids if menu in allowed]
        candidate_actions = candidate_actions.loc[:, menu_ids]
    if not isinstance(budget, int) or not 1 <= budget <= len(menu_ids):
        raise ValueError("Budget must be a positive integer no larger than candidate bank")
    regrets = candidate_regrets.loc[agents, menu_ids].to_numpy(dtype=float)
    if not np.isfinite(regrets).all() or ((regrets < 0) | (regrets > 1)).any():
        raise ValueError("Candidate regrets must be complete in [0,1]")
    distance = _distance(deployment_actions) if distance_matrix is None else _explicit_distance(distance_matrix, agents)
    weights_matrix = build_pair_weights(distance, prior, mode="graded")
    pairs = build_pair_index(len(agents))
    weights = [weights_matrix[i, j] for i, j in pairs]
    coverage = _coverage(candidate_actions)
    all_methods = ("rulereveal", "unweighted_disagreement", "max_average_regret", "kcenter", "facility_location", "score_profile_coreset", "random")
    requested = set(all_methods if methods is None else methods)
    if requested - set(all_methods):
        raise ValueError(f"Unknown selectors: {requested - set(all_methods)}")
    geometry = _embedding_array(embeddings, menu_ids) if requested & {"kcenter", "facility_location"} else None
    builders = {
        "rulereveal": lambda: rulereveal_greedy(coverage, weights, budget, pairs, menu_ids),
        "unweighted_disagreement": lambda: unweighted_disagreement(candidate_actions.to_numpy(), menu_ids, budget),
        "max_average_regret": lambda: max_average_regret(regrets, prior, menu_ids, budget),
        "kcenter": lambda: kcenter_menu_diversity(geometry, menu_ids, budget),
        "facility_location": lambda: facility_location_coreset(geometry, menu_ids, budget),
        "score_profile_coreset": lambda: score_profile_coreset(regrets, menu_ids, budget),
    }
    result = [(method, build()) for method, build in builders.items() if method in requested]
    suites = []
    for method, selected in result:
        ids = list(selected.selected_menu_ids)
        padding = 0
        if exact_budget and len(ids) < budget:
            additional = [menu for menu in menu_ids if menu not in ids][:budget - len(ids)]
            padding = len(additional)
            ids.extend(additional)
        suites.append(Suite(method, 0, ids, padding))
    for draw in range(100 if "random" in requested else 0):
        seed = stable_seed(task, domain, bank, draw)
        rng = np.random.Generator(np.random.PCG64(seed))
        indices = rng.choice(len(menu_ids), size=budget, replace=False).tolist()
        suites.append(Suite("random", draw, [menu_ids[i] for i in indices], 0, seed))
    return suites


def suite_diagnostics(candidate_actions, deployment_actions, priors, selected_menu_ids,
                      *, distance_matrix=None):
    """Reference-library ambiguity and within-signature deployment radius.

    A is the sum over unordered unresolved pairs of p_i*p_j*D_ij.
    Coverable residual is (A(S)-A(full))/(A(empty)-A(full)); a zero
    denominator is unavailable, rather than an invented perfect score.
    """
    agents = list(candidate_actions.index)
    deployment_actions = deployment_actions.loc[agents]
    prior = _priors(priors, agents)
    distance = _distance(deployment_actions) if distance_matrix is None else _explicit_distance(distance_matrix, agents)
    weights = build_pair_weights(distance, prior, mode="graded")
    upper = np.triu(np.ones_like(distance, dtype=bool), 1)
    actions = candidate_actions.to_numpy()
    selected = candidate_actions.loc[:, list(selected_menu_ids)].to_numpy()
    same_selected = (selected[:, None, :] == selected[None, :, :]).all(axis=2)
    same_full = _cache(_FULL_EQUAL_CACHE, _fingerprint(candidate_actions),
                       lambda: (actions[:, None, :] == actions[None, :, :]).all(axis=2))
    a_empty = float(weights[upper].sum())
    a_full = float(weights[upper & same_full].sum())
    ambiguity = float(weights[upper & same_selected].sum())
    coverable = a_empty - a_full
    radius = float(distance[upper & same_selected].max()) if (upper & same_selected).any() else 0.
    return {"A": ambiguity, "A_empty": a_empty, "A_full": a_full,
            "normalized_coverable_residual": (ambiguity - a_full) / coverable if coverable > 0 else None,
            "coverable_residual_zero_denominator": coverable <= 0,
            "diagnostic_radius": radius, "reference_count": len(agents),
            "candidate_count": len(candidate_actions.columns),
            "selected_menu_count": len(selected_menu_ids)}
