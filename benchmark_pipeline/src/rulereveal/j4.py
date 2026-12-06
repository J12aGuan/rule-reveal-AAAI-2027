"""J4: score-based comparisons (Work Packet J4).

Two independent methods, both operating on already-computed reference-
agent regret matrices -- neither ever reads deployment-bank data to build
its OWN structure (mirroring rulereveal.j5's baselines, which likewise
never touch deployment data to build their selections):

- J4A `score_profile_coreset`: represents each CANDIDATE menu by its
  reference-agent regret vector ("score profile") and selects a coreset
  via a greedy facility-location objective in that space. This is a
  clustering/coreset construction, never an Item Response Theory (IRT)
  model -- no item-response curve, difficulty parameter, or ability
  parameter is ever fit here, so this module (and everything downstream
  of it) must never describe the method as "IRT".

- J4B `same_evidence_ridge_predictor`: using CALIBRATION agents only,
  predicts each agent's mean deployment regret from its regret vector on
  the SAME eight RuleReveal-selected menus, via ridge regression with a
  frozen protocol (standardization, intercept, regularization grid,
  cross-validation unit, tie handling, missing-value rule) decided BEFORE
  any test-set evaluation -- no test or external outcome may influence
  which alpha is chosen.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


# --- J4A: score-profile coreset ---------------------------------------------


@dataclass(frozen=True)
class ScoreProfileCoresetResult:
    method: str
    selected_menu_indices: list[int]
    selected_menu_ids: list[str]
    # Per CANDIDATE menu (by index, same order as the input matrix's
    # columns): index into selected_menu_indices of its nearest exemplar.
    cluster_assignment: list[int]
    # {exemplar menu_id: number of candidate menus -- including the
    # exemplar itself -- assigned to it}. Sums to num_candidate_menus.
    # This is the "cluster-size reconstruction weight" Work Packet J4A
    # requires: it is exactly the weight a reader would use to reconstruct
    # an aggregate full-bank statistic from the coreset alone (weight each
    # exemplar's own regret vector by its cluster size).
    cluster_size_weights: dict[str, int]
    # Mean, over every candidate menu, of its distance (in score-profile
    # space) to its nearest exemplar -- "full-bank score reconstruction
    # error".
    full_bank_reconstruction_error: float
    # Max, over every candidate menu, of that same nearest-exemplar
    # distance -- the coreset's worst-case ("diagnostic radius").
    diagnostic_radius: float
    config: dict = field(default_factory=dict)


def _pairwise_euclidean(profiles: np.ndarray) -> np.ndarray:
    """[n, n] Euclidean distance matrix over profiles' rows ([n, d])."""
    diffs = profiles[:, None, :] - profiles[None, :, :]
    return np.sqrt(np.sum(diffs**2, axis=-1))


def score_profile_coreset(candidate_regret: np.ndarray, menu_ids: list[str], budget: int) -> ScoreProfileCoresetResult:
    """Greedy facility-location coreset over candidate menus' reference-
    agent regret vectors.

    candidate_regret: [num_agents, num_candidate_menus] (the SAME shape
    and agent ordering as rulereveal.j5's candidate-regret baselines
    read). Each candidate menu's "score profile" is its OWN column
    (regret across every reference agent).

    Stated objective: greedily add, one at a time, whichever remaining
    candidate menu most reduces the SUM over every candidate menu of its
    distance to the nearest already-selected menu -- the standard greedy
    k-medoid / facility-location construction, explicitly NOT an IRT fit.
    Runs until `budget` menus are selected (or every candidate menu is
    selected, if budget exceeds the bank size).
    """
    num_agents, num_menus = candidate_regret.shape
    profiles = candidate_regret.T  # [num_menus, num_agents]
    dist = _pairwise_euclidean(profiles)

    selected: list[int] = []
    remaining = set(range(num_menus))
    nearest_dist = np.full(num_menus, np.inf)

    for _ in range(min(budget, num_menus)):
        best_idx, best_cost = None, None
        for candidate in remaining:
            proposed_cost = np.minimum(nearest_dist, dist[candidate]).sum()
            if best_cost is None or proposed_cost < best_cost:
                best_cost, best_idx = proposed_cost, candidate
        selected.append(best_idx)
        remaining.discard(best_idx)
        nearest_dist = np.minimum(nearest_dist, dist[best_idx])

    selected_arr = np.array(selected)
    assignment = [int(selected_arr[np.argmin(dist[i, selected_arr])]) for i in range(num_menus)]

    cluster_size_weights: dict[str, int] = {menu_ids[m]: 0 for m in selected}
    for exemplar in assignment:
        cluster_size_weights[menu_ids[exemplar]] += 1

    nearest_exemplar_distance = np.array([dist[i, assignment[i]] for i in range(num_menus)])

    return ScoreProfileCoresetResult(
        method="score_profile_coreset",
        selected_menu_indices=selected,
        selected_menu_ids=[menu_ids[i] for i in selected],
        cluster_assignment=assignment,
        cluster_size_weights=cluster_size_weights,
        full_bank_reconstruction_error=float(nearest_exemplar_distance.mean()),
        diagnostic_radius=float(nearest_exemplar_distance.max()),
        config={"budget": budget, "num_candidate_menus": num_menus, "num_agents": num_agents},
    )


def held_out_deployment_regret_mae(
    coreset: ScoreProfileCoresetResult, candidate_regret: np.ndarray, deployment_regret: np.ndarray,
) -> float:
    """held-out deployment-regret prediction (Work Packet J4A): for every
    HELD-OUT deployment menu (deployment_regret's columns -- never a
    candidate menu, and never touched when building the coreset above),
    predict its per-agent regret vector as its nearest coreset exemplar's
    OWN candidate-bank regret vector, then report mean absolute error
    against the deployment menu's true regret vector, averaged over every
    held-out deployment menu.

    candidate_regret/deployment_regret must share the SAME agent ordering
    (both indexed [num_agents, num_menus]) -- this is a prediction task
    over menus, never over agents, so no agent-level held-out split is
    involved here (contrast rulereveal.j4.same_evidence_ridge_predictor,
    which holds out AGENTS).
    """
    medoid_indices = np.array(coreset.selected_menu_indices)
    medoid_profiles = candidate_regret[:, medoid_indices].T  # [k, num_agents]
    deployment_profiles = deployment_regret.T  # [num_deployment_menus, num_agents]

    dist = _pairwise_euclidean_cross(deployment_profiles, medoid_profiles)
    nearest = np.argmin(dist, axis=1)

    predicted = medoid_profiles[nearest]  # [num_deployment_menus, num_agents]
    errors = np.mean(np.abs(predicted - deployment_profiles), axis=1)
    return float(errors.mean())


def _pairwise_euclidean_cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """[len(a), len(b)] Euclidean distance between two (possibly
    different-length) sets of row-vectors."""
    diffs = a[:, None, :] - b[None, :, :]
    return np.sqrt(np.sum(diffs**2, axis=-1))


# --- J4B: same-evidence ridge predictor -------------------------------------

# Frozen BEFORE any test-set evaluation (Work Packet J4B). Changing any of
# these after seeing test/external outcomes would be exactly the
# calibration/test leakage the work packet forbids.
RIDGE_ALPHA_GRID: tuple[float, ...] = (0.01, 0.1, 1.0, 10.0, 100.0)
RIDGE_STANDARDIZE = True  # z-score each of the 8 menu-regret features, fit on the training fold only
RIDGE_FIT_INTERCEPT = True
RIDGE_CV_UNIT = "agent"  # leave-one-CALIBRATION-AGENT-out CV, never a menu-level or repetition-level split
RIDGE_TIE_BREAK = "smallest_alpha"  # among alphas tied at the best CV MAE (within RIDGE_TIE_TOLERANCE), keep the least-regularized
RIDGE_TIE_TOLERANCE = 1e-9
RIDGE_MISSING_VALUE_RULE = "drop_agent"  # an agent with any missing/NaN feature or target is dropped entirely (complete-case), never imputed


@dataclass(frozen=True)
class RidgePredictorResult:
    method: str
    alpha: float
    alpha_grid: tuple[float, ...]
    standardize: bool
    fit_intercept: bool
    cv_unit: str
    tie_break: str
    missing_value_rule: str
    coefficients: list[float]
    intercept: float
    feature_menu_ids: list[str]
    calibration_agent_ids: list[str]
    dropped_agent_ids: list[str]
    cv_mae_by_alpha: dict[float, float]
    overall_mae: float
    represented_family_mae: float | None
    non_represented_family_mae: float | None
    predictions_by_agent: dict[str, float]


def _fit_ridge(X: np.ndarray, y: np.ndarray, alpha: float, *, standardize: bool, fit_intercept: bool):
    """Closed-form ridge regression: beta = (X^T X + alpha*I)^-1 X^T y,
    fit on already (optionally) standardized/centered X/y. Returns
    (coefficients, intercept, feature_mean, feature_std, target_mean).
    No external ML library dependency, matching this codebase's existing
    convention (see rulereveal.rendering's numpy-only quantile/mean/SE).
    """
    feature_mean = X.mean(axis=0) if standardize else np.zeros(X.shape[1])
    feature_std = X.std(axis=0, ddof=0) if standardize else np.ones(X.shape[1])
    feature_std = np.where(feature_std == 0, 1.0, feature_std)
    Xs = (X - feature_mean) / feature_std

    target_mean = y.mean() if fit_intercept else 0.0
    ys = y - target_mean

    n_features = Xs.shape[1]
    A = Xs.T @ Xs + alpha * np.eye(n_features)
    b = Xs.T @ ys
    coefficients = np.linalg.solve(A, b)
    intercept = target_mean
    return coefficients, intercept, feature_mean, feature_std


def _predict_ridge(X: np.ndarray, coefficients: np.ndarray, intercept: float, feature_mean: np.ndarray, feature_std: np.ndarray) -> np.ndarray:
    Xs = (X - feature_mean) / feature_std
    return Xs @ coefficients + intercept


def same_evidence_ridge_predictor(
    calibration_regret_on_selected_menus: dict[str, list[float]],
    calibration_mean_deployment_regret: dict[str, float],
    selected_menu_ids: list[str],
    represented_family_by_agent: dict[str, bool] | None = None,
    *, alpha_grid: tuple[float, ...] = RIDGE_ALPHA_GRID,
) -> RidgePredictorResult:
    """Using CALIBRATION agents only, predict mean deployment regret from
    each agent's regret vector on the SAME eight (or however many)
    RuleReveal-selected menus, via ridge regression.

    calibration_regret_on_selected_menus: {agent_id: [regret on each of
    selected_menu_ids, same order]}. calibration_mean_deployment_regret:
    {agent_id: target scalar}. Both must be CALIBRATION-only -- no test or
    external-population agent may appear in either, since this function
    performs its own leave-one-agent-out cross-validation over exactly
    the agents given here to pick alpha, and any test/external agent
    present would leak into that selection.

    The protocol (standardization, intercept, alpha grid, CV unit, tie
    handling, missing-value rule) is fixed at the module-level constants
    above, decided before this function ever sees a specific run's data.
    """
    all_agent_ids = sorted(set(calibration_regret_on_selected_menus) & set(calibration_mean_deployment_regret))
    kept_agent_ids: list[str] = []
    dropped_agent_ids: list[str] = []
    for agent_id in all_agent_ids:
        features = calibration_regret_on_selected_menus[agent_id]
        target = calibration_mean_deployment_regret[agent_id]
        if any(v is None or (isinstance(v, float) and np.isnan(v)) for v in features) or target is None or (
            isinstance(target, float) and np.isnan(target)
        ):
            dropped_agent_ids.append(agent_id)  # RIDGE_MISSING_VALUE_RULE: drop_agent
        else:
            kept_agent_ids.append(agent_id)

    if len(kept_agent_ids) < 3:
        raise ValueError(
            f"same_evidence_ridge_predictor requires at least 3 complete-case calibration agents, got {len(kept_agent_ids)}"
        )

    X = np.array([calibration_regret_on_selected_menus[a] for a in kept_agent_ids], dtype=float)
    y = np.array([calibration_mean_deployment_regret[a] for a in kept_agent_ids], dtype=float)
    n = len(kept_agent_ids)

    # Leave-one-CALIBRATION-agent-out CV over the frozen alpha grid --
    # calibration data only, never touches a test/external outcome.
    cv_mae_by_alpha: dict[float, float] = {}
    for alpha in alpha_grid:
        fold_errors = []
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            coefficients, intercept, feature_mean, feature_std = _fit_ridge(
                X[mask], y[mask], alpha, standardize=RIDGE_STANDARDIZE, fit_intercept=RIDGE_FIT_INTERCEPT,
            )
            pred = _predict_ridge(X[i : i + 1], coefficients, intercept, feature_mean, feature_std)[0]
            fold_errors.append(abs(pred - y[i]))
        cv_mae_by_alpha[alpha] = float(np.mean(fold_errors))

    best_mae = min(cv_mae_by_alpha.values())
    tied = [a for a, mae in cv_mae_by_alpha.items() if mae <= best_mae + RIDGE_TIE_TOLERANCE]
    chosen_alpha = min(tied)  # RIDGE_TIE_BREAK: smallest_alpha

    coefficients, intercept, feature_mean, feature_std = _fit_ridge(
        X, y, chosen_alpha, standardize=RIDGE_STANDARDIZE, fit_intercept=RIDGE_FIT_INTERCEPT,
    )
    predictions = _predict_ridge(X, coefficients, intercept, feature_mean, feature_std)
    predictions_by_agent = {a: float(p) for a, p in zip(kept_agent_ids, predictions)}

    overall_mae = float(np.mean(np.abs(predictions - y)))

    represented_family_mae = None
    non_represented_family_mae = None
    if represented_family_by_agent is not None:
        represented_errors = [
            abs(predictions_by_agent[a] - calibration_mean_deployment_regret[a])
            for a in kept_agent_ids if represented_family_by_agent.get(a) is True
        ]
        non_represented_errors = [
            abs(predictions_by_agent[a] - calibration_mean_deployment_regret[a])
            for a in kept_agent_ids if represented_family_by_agent.get(a) is False
        ]
        represented_family_mae = float(np.mean(represented_errors)) if represented_errors else None
        non_represented_family_mae = float(np.mean(non_represented_errors)) if non_represented_errors else None

    return RidgePredictorResult(
        method="same_evidence_ridge_predictor",
        alpha=chosen_alpha,
        alpha_grid=tuple(alpha_grid),
        standardize=RIDGE_STANDARDIZE,
        fit_intercept=RIDGE_FIT_INTERCEPT,
        cv_unit=RIDGE_CV_UNIT,
        tie_break=RIDGE_TIE_BREAK,
        missing_value_rule=RIDGE_MISSING_VALUE_RULE,
        coefficients=[float(c) for c in coefficients],
        intercept=float(intercept),
        feature_menu_ids=list(selected_menu_ids),
        calibration_agent_ids=kept_agent_ids,
        dropped_agent_ids=dropped_agent_ids,
        cv_mae_by_alpha=cv_mae_by_alpha,
        overall_mae=overall_mae,
        represented_family_mae=represented_family_mae,
        non_represented_family_mae=non_represented_family_mae,
        predictions_by_agent=predictions_by_agent,
    )
