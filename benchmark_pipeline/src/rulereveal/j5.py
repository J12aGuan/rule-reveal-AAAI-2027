"""J5: selection baselines, under one shared result contract.

Every baseline returns a BaselineSelection (an ordered list of selected
candidate menu indices, up to `budget`) built by one of these reproducible
conventions:

- random_selection: uniform-random, without replacement, 100 deterministic
  repetitions by default.
- max_average_regret: independent ranking by prior-weighted mean candidate
  regret (never deployment regret).
- unweighted_disagreement: greedy weighted-coverage over candidate action
  disagreements with every pair weight fixed at 1 (a thin, uniform-weight
  call into rulereveal.j3.rulereveal_greedy -- never a second greedy
  implementation).
- kcenter_menu_diversity / facility_location_coreset: greedy diversity
  maximization over standardized, domain-specific candidate embeddings.

None of these baselines ever use deployment-bank data (matched or shifted)
-- only candidate-bank actions/regret/embeddings, exactly like RuleReveal's
own coverage step. Any of their selections can be fed into
rulereveal.metrics.build_budget_curve for the same weighted-coverage/
redundancy/Jaccard diagnostics J3 reports, for direct comparison.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from rulereveal.j2 import build_menu_coverage
from rulereveal.j3 import rulereveal_greedy
from rulereveal.metrics import bootstrap_confidence_interval, build_budget_curve


@dataclass(frozen=True)
class BaselineSelection:
    """Shared result contract for every J5 baseline."""

    method: str
    selected_menu_indices: list[int]
    selected_menu_ids: list[str]
    scores: list[float] = field(default_factory=list)  # method-specific, one per selected step
    config: dict = field(default_factory=dict)  # provenance: exact settings used


@dataclass(frozen=True)
class RandomSelectionResult:
    """random_selection's full result: every repetition's raw curve, the
    aggregated mean/CI curve (the scientifically primary output), and the
    bootstrap configuration used.

    representative_repetition_index identifies the ONE repetition (always 0,
    deterministic) whose own concrete selected-menu order is exposed for
    "what would a single random draw actually look like" inspection (e.g.
    selected_menus.csv/selection_trace.csv rows) -- it must never be
    presented as, or compared against, budget_curve_mean_ci: that repetition
    is one sample from the same distribution the mean/CI summarize, not an
    estimate of the mean itself, and a single draw is expected to often
    fall outside the mean's confidence interval.
    """

    method: str
    repetitions: list[BaselineSelection]
    repetition_seeds: list[int]
    budget_curve_mean_ci: list[dict] | None  # one dict per budget: {"budget", "mean", "ci_lower", "ci_upper", "se", plus mean-derived diagnostic fields -- see random_selection}
    representative_repetition_index: int
    bootstrap_seed: int
    bootstrap_resamples: int
    confidence: float
    config: dict
    # One BudgetCurveRow list per repetition (index-aligned with
    # `repetitions`/`repetition_seeds`), i.e. the exact repetition-level
    # weighted_pair_coverage/normalized_weighted_coverage/residual_
    # weighted_ambiguity observations budget_curve_mean_ci's mean/SE/CI are
    # themselves computed from -- exported so a reader can recompute (and
    # verify) those aggregates rather than trust them alone (Work Packet
    # J7: "export repetition-level outcomes"). Empty when coverage/weights
    # were not supplied to random_selection (no curve to report).
    per_repetition_curves: list[list] = field(default_factory=list)


# --- Random -----------------------------------------------------------------


def _derive_repetition_seed(root_seed: int, repetition_index: int) -> int:
    """Deterministic per-repetition seed: SHA-256 of (root_seed, repetition_index).

    Mirrors rulereveal.generators.common.derive_seed's approach (never
    Python's salted hash()), kept local here to avoid a generators/
    dependency from core J5 math.
    """
    import hashlib

    payload = f"{root_seed}|random_selection|{repetition_index}".encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    return int(digest[:16], 16) % (2**32)


def random_selection(
    num_menus: int, menu_ids: list[str], budget: int, root_seed: int,
    coverage: list[int] | None = None, weights: list[float] | None = None,
    num_repetitions: int = 100, bootstrap_seed: int = 0, bootstrap_resamples: int = 1000,
    confidence: float = 0.95, budget_max: int | None = None,
) -> RandomSelectionResult:
    """Uniform-random selection without replacement, num_repetitions times.

    Each repetition's seed is deterministically derived from (root_seed,
    repetition_index) -- never reused, never resampled by wall-clock time.
    If coverage and weights are given, every repetition's full budget curve
    (rulereveal.metrics.build_budget_curve) is computed and saved, and the
    per-budget mean plus a bootstrap_confidence_interval-based 95% (default)
    CI across repetitions is reported as budget_curve_mean_ci. If either is
    omitted, only the raw repetition selections are returned (no curve).
    """
    budget = min(budget, num_menus)
    curve_budget_max = budget_max if budget_max is not None else budget

    repetitions: list[BaselineSelection] = []
    repetition_seeds: list[int] = []
    per_repetition_curves = []

    for rep in range(num_repetitions):
        seed = _derive_repetition_seed(root_seed, rep)
        repetition_seeds.append(seed)
        rng = np.random.default_rng(seed)
        order = rng.choice(num_menus, size=budget, replace=False).tolist()
        repetitions.append(
            BaselineSelection(
                method="random_selection",
                selected_menu_indices=order,
                selected_menu_ids=[menu_ids[i] for i in order],
                config={"repetition": rep, "seed": seed},
            )
        )
        if coverage is not None and weights is not None:
            per_repetition_curves.append(build_budget_curve(order, coverage, weights, budget_max=curve_budget_max, menu_ids=menu_ids))

    budget_curve_mean_ci = None
    if per_repetition_curves:
        budget_curve_mean_ci = []
        for b in range(curve_budget_max + 1):
            # weighted_pair_coverage's mean and its bootstrap CI are computed
            # TOGETHER, from the exact same across-repetition sample, by the
            # same call -- so the CI's own "mean" field and the row's
            # reported point value can never disagree (this is what fixes
            # the historical bug where the displayed point value was
            # repetition 0's single draw while the CI described the mean of
            # all repetitions: two different statistics of the same
            # process, stitched into one row as if they matched).
            values = [curve[b].weighted_pair_coverage for curve in per_repetition_curves]
            mean, lo, hi = bootstrap_confidence_interval(values, num_resamples=bootstrap_resamples, confidence=confidence, seed=bootstrap_seed)
            # Standard error of the mean, computed DIRECTLY from these same
            # across-repetition values (never inferred by dividing the
            # bootstrap CI's half-width by 1.96, which would silently
            # assume the CI is itself a 1.96*SE normal interval -- it is a
            # percentile bootstrap interval, a different construction).
            n = len(values)
            se = 0.0
            if n >= 2:
                variance = sum((v - mean) ** 2 for v in values) / (n - 1)
                se = (variance ** 0.5) / (n ** 0.5)
            # The remaining diagnostic fields have no natural CI requirement
            # (only weighted_pair_coverage's uncertainty band is displayed),
            # but are still reported as plain across-repetition means -- so
            # the primary random curve is a full, self-consistent
            # BudgetCurveRow-shaped aggregate, never a single field of mean
            # bolted onto an otherwise single-repetition row.
            normalized_values = [curve[b].normalized_weighted_coverage for curve in per_repetition_curves]
            unweighted_values = [curve[b].unweighted_positive_pair_coverage for curve in per_repetition_curves]
            residual_values = [curve[b].residual_weighted_ambiguity for curve in per_repetition_curves]
            redundancy_values = [curve[b].provisional_weighted_redundancy for curve in per_repetition_curves]
            jaccard_values = [curve[b].average_pairwise_jaccard for curve in per_repetition_curves]
            budget_curve_mean_ci.append({
                "budget": b, "mean": mean, "ci_lower": lo, "ci_upper": hi, "se": se,
                "mean_minus_1se": mean - se, "mean_plus_1se": mean + se,
                "mean_normalized_weighted_coverage": sum(normalized_values) / len(normalized_values),
                "mean_unweighted_positive_pair_coverage": sum(unweighted_values) / len(unweighted_values),
                "mean_residual_weighted_ambiguity": sum(residual_values) / len(residual_values),
                "mean_provisional_weighted_redundancy": sum(redundancy_values) / len(redundancy_values),
                "mean_average_pairwise_jaccard": sum(jaccard_values) / len(jaccard_values),
            })

    return RandomSelectionResult(
        method="random_selection",
        repetitions=repetitions,
        repetition_seeds=repetition_seeds,
        budget_curve_mean_ci=budget_curve_mean_ci,
        representative_repetition_index=0,
        bootstrap_seed=bootstrap_seed,
        bootstrap_resamples=bootstrap_resamples,
        confidence=confidence,
        config={"num_repetitions": num_repetitions, "root_seed": root_seed, "budget": budget},
        per_repetition_curves=per_repetition_curves,
    )


# --- Maximum average regret --------------------------------------------------


def max_average_regret(
    candidate_regret: np.ndarray, agent_priors: np.ndarray, menu_ids: list[str], budget: int, weighted: bool = True,
) -> BaselineSelection:
    """Rank candidate menus by (prior-)weighted mean regret, descending.

    candidate_regret: [num_agents, num_menus] candidate-bank normalized
    regret -- never deployment regret. agent_priors: [num_agents] weights
    (typically reference-agent current_prior); ignored (uniform 1/num_agents
    implied) when weighted=False, an explicit sensitivity-analysis
    configuration.

    Ranking is independent (every menu's score computed once, not
    adaptively re-scored after each pick) -- ties broken by smaller
    menu_index, largest score first.
    """
    num_agents, num_menus = candidate_regret.shape
    if weighted:
        weights_vec = np.asarray(agent_priors, dtype=float)
    else:
        weights_vec = np.full(num_agents, 1.0 / num_agents)

    scores = (weights_vec[:, None] * candidate_regret).sum(axis=0)  # [num_menus]
    order = sorted(range(num_menus), key=lambda m: (-scores[m], m))[:budget]

    return BaselineSelection(
        method="max_average_regret",
        selected_menu_indices=order,
        selected_menu_ids=[menu_ids[i] for i in order],
        scores=[float(scores[i]) for i in order],
        config={"weighted": weighted},
    )


# --- Unweighted disagreement --------------------------------------------------


def unweighted_disagreement(candidate_actions: np.ndarray, menu_ids: list[str], budget: int) -> BaselineSelection:
    """Greedy weighted-coverage over candidate action disagreements, with
    every unordered reference-agent pair fixed at weight 1 (no priors, no
    deployment-distance weighting at all).

    A thin call into rulereveal.j3.rulereveal_greedy with a uniform weight
    vector -- reuses J3's exact greedy/tie-break/stopping logic rather than
    a second implementation that could drift from it.
    """
    coverage = build_menu_coverage(candidate_actions)
    num_agents = candidate_actions.shape[0]
    num_pairs = num_agents * (num_agents - 1) // 2
    weights = [1.0] * num_pairs

    result = rulereveal_greedy(coverage, weights, budget=budget, pairs=[], menu_ids=menu_ids)
    return BaselineSelection(
        method="unweighted_disagreement",
        selected_menu_indices=result.selected_menu_indices,
        selected_menu_ids=result.selected_menu_ids,
        scores=[step.marginal_gain for step in result.trace],
        config={"stopping_reason": result.stopping_reason},
    )


# --- Shared embedding standardization -----------------------------------------


def standardize_embeddings(embeddings: np.ndarray) -> np.ndarray:
    """Candidate-only z-score standardization, column by column.

    A zero-variance column (every candidate menu has an identical value)
    becomes exactly 0 for every row, rather than dividing by zero.
    """
    mean = embeddings.mean(axis=0)
    std = embeddings.std(axis=0, ddof=0)
    standardized = np.zeros_like(embeddings, dtype=float)
    nonzero = std > 0
    standardized[:, nonzero] = (embeddings[:, nonzero] - mean[nonzero]) / std[nonzero]
    return standardized


def _euclidean_distance_matrix(standardized: np.ndarray) -> np.ndarray:
    diff = standardized[:, None, :] - standardized[None, :, :]
    return np.sqrt((diff ** 2).sum(axis=2))


# --- K-center menu diversity ---------------------------------------------------


def kcenter_menu_diversity(embeddings: np.ndarray, menu_ids: list[str], budget: int) -> BaselineSelection:
    """Farthest-first k-center over standardized candidate embeddings.

    embeddings: [num_menus, num_features] domain-specific candidate
    embeddings (IDs already excluded by the caller -- see
    rulereveal.schemas.SUBSET_EMBEDDING_COLUMNS/SCHEDULING_EMBEDDING_COLUMNS,
    which include menu_index/menu_id columns the caller must drop first).

    First center: the candidate menu nearest the standardized centroid
    (Euclidean). Then greedily add, at each step, the menu maximizing its
    minimum distance to every already-selected center (farthest-first);
    ties broken by smaller menu_index.
    """
    standardized = standardize_embeddings(np.asarray(embeddings, dtype=float))
    num_menus = standardized.shape[0]
    budget = min(budget, num_menus)
    if budget <= 0:
        return BaselineSelection(method="kcenter_menu_diversity", selected_menu_indices=[], selected_menu_ids=[])

    centroid = standardized.mean(axis=0)
    dist_to_centroid = np.sqrt(((standardized - centroid[None, :]) ** 2).sum(axis=1))
    first = int(np.argmin(dist_to_centroid))  # nearest to centroid; ties: argmin already returns smallest index

    selected = [first]
    scores = [float(dist_to_centroid[first])]
    # min_dist_to_selected[m] = distance from m to the nearest selected center so far.
    min_dist_to_selected = np.sqrt(((standardized - standardized[first][None, :]) ** 2).sum(axis=1))
    min_dist_to_selected[first] = -1.0  # never reselect

    while len(selected) < budget:
        best_menu = None
        best_dist = -1.0
        for m in range(num_menus):
            if min_dist_to_selected[m] < 0:
                continue
            if min_dist_to_selected[m] > best_dist:
                best_dist = min_dist_to_selected[m]
                best_menu = m
        if best_menu is None:
            break
        selected.append(best_menu)
        scores.append(float(best_dist))
        new_dist = np.sqrt(((standardized - standardized[best_menu][None, :]) ** 2).sum(axis=1))
        min_dist_to_selected = np.minimum(min_dist_to_selected, new_dist)
        min_dist_to_selected[best_menu] = -1.0

    return BaselineSelection(
        method="kcenter_menu_diversity",
        selected_menu_indices=selected,
        selected_menu_ids=[menu_ids[i] for i in selected],
        scores=scores,
    )


# --- Facility location coreset --------------------------------------------------


def _default_sigma(distance_matrix: np.ndarray) -> float:
    """Median of every strictly positive pairwise distance. Returns 1.0
    (an arbitrary but deterministic fallback) if every distance is 0 (all
    candidate feature vectors identical) -- never divides by zero.
    """
    n = distance_matrix.shape[0]
    positive = [distance_matrix[i, j] for i in range(n) for j in range(i + 1, n) if distance_matrix[i, j] > 0]
    if not positive:
        return 1.0
    return float(np.median(positive))


def facility_location_coreset(
    embeddings: np.ndarray, menu_ids: list[str], budget: int, sigma: float | None = None,
) -> BaselineSelection:
    """Greedy facility-location maximization over standardized candidate embeddings.

    similarity(i, j) = exp(-distance(i, j)^2 / (2 * sigma^2)) (Gaussian
    kernel over Euclidean distance). sigma defaults to the median strictly
    positive pairwise candidate distance (1.0 if every distance is 0, i.e.
    every feature vector is identical -- a deterministic fallback, not an
    error). Objective: sum_i max_{j in S} similarity(i, j); greedy adds the
    menu with the largest marginal increase at each step, ties broken by
    smaller menu_index, stopping only at budget (facility location has no
    natural "zero gain" stop the way coverage does, since every menu has
    positive self-similarity).
    """
    standardized = standardize_embeddings(np.asarray(embeddings, dtype=float))
    num_menus = standardized.shape[0]
    budget = min(budget, num_menus)
    if budget <= 0:
        return BaselineSelection(method="facility_location_coreset", selected_menu_indices=[], selected_menu_ids=[])

    distance_matrix = _euclidean_distance_matrix(standardized)
    used_sigma = sigma if sigma is not None else _default_sigma(distance_matrix)
    similarity = np.exp(-(distance_matrix ** 2) / (2.0 * used_sigma ** 2))

    best_similarity_to_selected = np.zeros(num_menus)  # max similarity to any selected facility so far
    selected: list[int] = []
    scores: list[float] = []

    for _ in range(budget):
        best_menu = None
        best_gain = -math.inf
        for m in range(num_menus):
            if m in selected:
                continue
            candidate_best = np.maximum(best_similarity_to_selected, similarity[:, m])
            gain = float((candidate_best - best_similarity_to_selected).sum())
            if gain > best_gain:
                best_gain = gain
                best_menu = m
        selected.append(best_menu)
        scores.append(best_gain)
        best_similarity_to_selected = np.maximum(best_similarity_to_selected, similarity[:, best_menu])

    return BaselineSelection(
        method="facility_location_coreset",
        selected_menu_indices=selected,
        selected_menu_ids=[menu_ids[i] for i in selected],
        scores=scores,
        config={"sigma": used_sigma},
    )
