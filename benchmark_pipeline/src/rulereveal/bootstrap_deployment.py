"""Deployment-bank bootstrap: resample deployment-bank MENUS (never
agents) with replacement, keep the reference library fixed, recompute
pairwise deployment distances and RuleReveal selection at the confirmed
operating settings, and evaluate the resampled suite against the full-
sample (population) target.

Reuses every underlying computation unchanged: rulereveal.j2.
compute_action_distance/compute_regret_distance/build_pair_weights/
build_pair_index for the resampled distances/weights,
rulereveal.j3.rulereveal_greedy for the resampled selection (the SAME
canonical direct-greedy method Table 1/Figure 1 use -- never rulereveal_
lazy here, to avoid a paper-facing consistency question about which
selection engine actually produced a reported number; the direct-vs-lazy
comparison itself belongs to J6/rulereveal.scaling_study only), and
rulereveal.cross_regime_analysis.evaluate_suite_under_weights/
selected_menu_overlap_jaccard for evaluating the resampled suite against
the full-sample population target -- no new low-level math is
introduced, only the resample-recompute-evaluate orchestration.

The reference library is a fixed finite population, never resampled --
only deployment menu COLUMNS are drawn with replacement, matching the
paper's own bootstrap design ("the deployment menu is the sampling unit
for this analysis").

Repetition count is always explicit and recorded -- never a silently
chosen "paper-level" default (see run_bootstrap_repetitions' `paper_run`
flag).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from rulereveal.cross_regime_analysis import evaluate_suite_under_weights, selected_menu_overlap_jaccard
from rulereveal.j2 import build_pair_index, build_pair_weights, compute_action_distance, compute_regret_distance
from rulereveal.j3 import rulereveal_greedy


def resample_deployment_menu_indices(num_menus: int, resample_seed: int) -> list[int]:
    """Draw num_menus deployment-menu indices with replacement,
    deterministic given resample_seed -- the bootstrap's sampling step in
    isolation."""
    rng = np.random.default_rng(resample_seed)
    return [int(i) for i in rng.integers(0, num_menus, size=num_menus)]


def _pair_index_arrays(pairs: list[tuple[int, int]]) -> tuple[np.ndarray, np.ndarray]:
    """(pairs_i, pairs_j) numpy index arrays for pairs -- computed ONCE per
    bootstrap run (see run_bootstrap_repetitions) and reused across every
    repetition's _flatten_pair_weights call, rather than rebuilt from
    scratch each time: pairs depends only on num_agents, which never
    changes across repetitions of the same run."""
    pairs_i = np.fromiter((p[0] for p in pairs), dtype=np.intp, count=len(pairs))
    pairs_j = np.fromiter((p[1] for p in pairs), dtype=np.intp, count=len(pairs))
    return pairs_i, pairs_j


def _flatten_pair_weights(
    pair_weight_matrix: np.ndarray, pairs: list[tuple[int, int]],
    pairs_i: np.ndarray | None = None, pairs_j: np.ndarray | None = None,
) -> list[float]:
    """Flatten pair_weight_matrix into pairs order. Vectorized (single
    numpy fancy-index) whenever the caller supplies precomputed pairs_i/
    pairs_j (the hot bootstrap-repetition path always does); falls back to
    a plain Python loop over `pairs` when they are omitted, for callers
    that only need this once (e.g. direct single-repetition calls/tests)
    where precomputing index arrays would not pay for itself. Both paths
    return bit-for-bit identical values -- this is a performance-only
    change, never a numeric one."""
    if pairs_i is not None and pairs_j is not None:
        return pair_weight_matrix[pairs_i, pairs_j].tolist()
    return [float(pair_weight_matrix[i, j]) for i, j in pairs]


def recompute_distance_and_pair_weights(
    *,
    deploy_actions: np.ndarray | None,
    deploy_regret: np.ndarray | None,
    sampled_indices: list[int],
    agent_prior: np.ndarray,
    distance_type: str,
    mode: str,
    epsilon: float | None,
) -> np.ndarray:
    """Recompute the [num_agents, num_agents] distance matrix from a
    resampled set of deployment-menu column indices (uniform weight over
    the resampled index list, same size as the original bank -- the
    standard nonparametric bootstrap). Exactly one of deploy_actions/
    deploy_regret must be supplied, matching distance_type.
    """
    n = len(sampled_indices)
    uniform_weights = np.full(n, 1.0 / n)
    if distance_type == "action":
        if deploy_actions is None:
            raise ValueError("deploy_actions is required for distance_type='action'")
        resampled = deploy_actions[:, sampled_indices]
        distance = compute_action_distance(resampled, uniform_weights)
    elif distance_type == "regret":
        if deploy_regret is None:
            raise ValueError("deploy_regret is required for distance_type='regret'")
        resampled = deploy_regret[:, sampled_indices]
        distance = compute_regret_distance(resampled, uniform_weights)
    else:
        raise ValueError(f"distance_type must be 'action' or 'regret', got {distance_type!r}")
    return distance, build_pair_weights(distance, agent_prior, mode, epsilon)


@dataclass(frozen=True)
class BootstrapRepetitionResult:
    resample_seed: int
    sampled_menu_indices: list[int]
    sampled_menu_counts: dict[int, int]
    # Flattened (agent_i, agent_j) pairwise distance, recomputed from this
    # repetition's resampled deployment menus -- the actual "pair-distance
    # estimates" the work packet requires per repetition (max_pairwise_
    # distance_error below is a derived scalar summary of these, not a
    # substitute for the estimates themselves).
    pair_distance_estimates: list[float]
    max_pairwise_distance_error: float
    # The reselected suite's OWN objective, judged under the SAME resampled
    # weights it was selected for -- "RuleReveal objective under resampled
    # weights".
    rulereveal_objective_under_resampled_weights: float
    # The ORIGINAL full-sample suite (never reselected), re-scored under
    # this repetition's resampled weights -- "full-sample suite value under
    # resampled weights", i.e. how much the frozen paper-reported suite's
    # value moves under resampling uncertainty.
    full_sample_suite_value_under_resampled_weights: float
    # Kept for backward compatibility: the RESELECTED suite scored under
    # the FULL-SAMPLE (population) weights -- a third, distinct quantity
    # (reselection accuracy relative to the population target), not one of
    # the two the work packet names above.
    achieved_population_objective: float
    population_objective_deviation: float
    residual_weighted_ambiguity: float
    selected_menu_indices: list[int]
    selected_menu_ids: list[str]
    jaccard_overlap_with_full_sample: float
    # 1 for every menu_id in (this repetition's reselected suite UNION the
    # full-sample suite) that was actually reselected here, 0 otherwise --
    # the per-repetition "indicator per selected menu" the work packet
    # requires, from which menu_selection_frequency is the across-
    # repetition mean.
    per_menu_selection_indicator: dict[str, int]
    runtime_seconds: float


def run_one_bootstrap_repetition(
    *,
    candidate_coverage: list[int],
    candidate_menu_ids: list[str],
    deploy_actions: np.ndarray | None,
    deploy_regret: np.ndarray | None,
    agent_prior: np.ndarray,
    distance_type: str,
    mode: str,
    epsilon: float | None,
    budget: int,
    resample_seed: int,
    full_sample_distance: np.ndarray,
    full_sample_pair_weights: np.ndarray,
    full_sample_selected_menu_ids: list[str],
    full_sample_objective_normalized_coverage: float,
    full_sample_selected_menu_indices: list[int],
    pairs: list[tuple[int, int]] | None = None,
    pairs_i: np.ndarray | None = None,
    pairs_j: np.ndarray | None = None,
) -> BootstrapRepetitionResult:
    """One full bootstrap repetition: resample deployment menus, recompute
    distances/pair-weights/RuleReveal selection at the confirmed settings,
    then evaluate the resampled suite against the FULL-SAMPLE (population)
    pair weights -- reusing rulereveal.cross_regime_analysis's evaluation
    primitive, since "evaluate an already-selected suite under a different
    weight vector" is exactly the same operation cross-regime analysis
    performs (there, "different" means a different deployment regime;
    here, it means the full-sample population target instead of a
    resampled estimate).

    pairs/pairs_i/pairs_j are optional performance hooks: run_bootstrap_
    repetitions precomputes them ONCE (they depend only on num_agents, not
    on any per-repetition state) and passes them into every repetition, so
    this function never rebuilds build_pair_index or re-derives the numpy
    index arrays 500+ times over. Omitted (e.g. a direct single-call test),
    they are computed locally exactly as before -- identical result either
    way.
    """
    started = time.monotonic()
    num_menus = deploy_actions.shape[1] if deploy_actions is not None else deploy_regret.shape[1]
    sampled_indices = resample_deployment_menu_indices(num_menus, resample_seed)
    num_agents = full_sample_distance.shape[0]
    if pairs is None:
        pairs = build_pair_index(num_agents)

    resampled_distance, resampled_pair_weight = recompute_distance_and_pair_weights(
        deploy_actions=deploy_actions, deploy_regret=deploy_regret, sampled_indices=sampled_indices,
        agent_prior=agent_prior, distance_type=distance_type, mode=mode, epsilon=epsilon,
    )
    max_dist_error = float(np.max(np.abs(resampled_distance - full_sample_distance)))
    pair_distance_estimates = _flatten_pair_weights(resampled_distance, pairs, pairs_i, pairs_j)

    resampled_weights_vector = _flatten_pair_weights(resampled_pair_weight, pairs, pairs_i, pairs_j)
    # Direct greedy, deliberately not lazy: J3's bootstrap must use the SAME
    # canonical selection method as Table 1/Figure 1 (rulereveal_direct),
    # never a silently-substituted engine -- even though rulereveal_lazy is
    # designed to select the identical suite, mixing engines across
    # deliverables would raise an avoidable paper-facing consistency
    # question. The direct-vs-lazy comparison itself belongs to J6 only
    # (see rulereveal.scaling_study), which runs and reports both
    # explicitly -- it is never approximated by using one everywhere else.
    greedy_result = rulereveal_greedy(candidate_coverage, resampled_weights_vector, budget, pairs, menu_ids=candidate_menu_ids)

    full_sample_weights_vector = _flatten_pair_weights(full_sample_pair_weights, pairs, pairs_i, pairs_j)
    evaluation = evaluate_suite_under_weights(candidate_coverage, full_sample_weights_vector, greedy_result.selected_menu_indices)

    # The two quantities the work packet names explicitly: the RESELECTED
    # suite's own objective under the resampled weights it was chosen for,
    # and the ORIGINAL full-sample suite re-scored under those same
    # resampled weights (never recomputed under the population weights --
    # that is `evaluation` above).
    reselected_under_resampled = evaluate_suite_under_weights(
        candidate_coverage, resampled_weights_vector, greedy_result.selected_menu_indices,
    )
    full_sample_under_resampled = evaluate_suite_under_weights(
        candidate_coverage, resampled_weights_vector, full_sample_selected_menu_indices,
    )

    counts: dict[int, int] = {}
    for idx in sampled_indices:
        counts[idx] = counts.get(idx, 0) + 1

    reselected_ids = set(greedy_result.selected_menu_ids)
    per_menu_selection_indicator = {
        menu_id: int(menu_id in reselected_ids)
        for menu_id in sorted(reselected_ids | set(full_sample_selected_menu_ids))
    }

    return BootstrapRepetitionResult(
        resample_seed=resample_seed,
        sampled_menu_indices=sampled_indices,
        sampled_menu_counts=counts,
        pair_distance_estimates=pair_distance_estimates,
        max_pairwise_distance_error=max_dist_error,
        rulereveal_objective_under_resampled_weights=reselected_under_resampled.normalized_weighted_coverage,
        full_sample_suite_value_under_resampled_weights=full_sample_under_resampled.normalized_weighted_coverage,
        achieved_population_objective=evaluation.normalized_weighted_coverage,
        population_objective_deviation=evaluation.normalized_weighted_coverage - full_sample_objective_normalized_coverage,
        residual_weighted_ambiguity=evaluation.residual_weighted_ambiguity,
        selected_menu_indices=greedy_result.selected_menu_indices,
        selected_menu_ids=greedy_result.selected_menu_ids,
        jaccard_overlap_with_full_sample=selected_menu_overlap_jaccard(greedy_result.selected_menu_ids, full_sample_selected_menu_ids),
        per_menu_selection_indicator=per_menu_selection_indicator,
        runtime_seconds=time.monotonic() - started,
    )


@dataclass(frozen=True)
class BootstrapRunSummary:
    """Aggregate across every repetition of one bootstrap run."""

    num_repetitions: int
    paper_run: bool
    base_seed: int
    repetitions: list[BootstrapRepetitionResult] = field(default_factory=list)

    @property
    def max_pairwise_distance_error(self) -> float:
        return max((r.max_pairwise_distance_error for r in self.repetitions), default=0.0)

    @property
    def mean_achieved_population_objective(self) -> float:
        if not self.repetitions:
            return 0.0
        return sum(r.achieved_population_objective for r in self.repetitions) / len(self.repetitions)

    @property
    def objective_stability(self) -> float:
        """Standard deviation of the achieved population objective across
        repetitions -- 0.0 if fewer than 2 repetitions (nothing to vary)."""
        if len(self.repetitions) < 2:
            return 0.0
        values = np.array([r.achieved_population_objective for r in self.repetitions])
        return float(values.std(ddof=1))

    @property
    def standard_error_achieved_population_objective(self) -> float:
        """Standard error of the mean (objective_stability / sqrt(n)) --
        0.0 if fewer than 2 repetitions."""
        if len(self.repetitions) < 2:
            return 0.0
        return self.objective_stability / (len(self.repetitions) ** 0.5)

    @property
    def percentile_interval_95_achieved_population_objective(self) -> tuple[float, float] | None:
        """Empirical 2.5th/97.5th percentile interval of the achieved
        population objective across repetitions -- distinct from (and
        required in addition to) a normal-approximation mean +/- 1.96*SE
        interval, since the work packet requires a genuine percentile
        interval, not one inferred from an undocumented confidence
        interval. None if fewer than 2 repetitions (nothing to form a
        distribution from)."""
        if len(self.repetitions) < 2:
            return None
        values = np.array([r.achieved_population_objective for r in self.repetitions])
        lo, hi = np.percentile(values, [2.5, 97.5])
        return float(lo), float(hi)

    @property
    def mean_jaccard_overlap_with_full_sample(self) -> float:
        if not self.repetitions:
            return 0.0
        return sum(r.jaccard_overlap_with_full_sample for r in self.repetitions) / len(self.repetitions)

    @property
    def menu_selection_frequency(self) -> dict[str, int]:
        """How many repetitions selected each menu_id at least once."""
        freq: dict[str, int] = {}
        for rep in self.repetitions:
            for menu_id in set(rep.selected_menu_ids):
                freq[menu_id] = freq.get(menu_id, 0) + 1
        return freq

    @property
    def total_runtime_seconds(self) -> float:
        return sum(r.runtime_seconds for r in self.repetitions)


# Smoke-test default -- explicitly NON-paper.
SMOKE_TEST_DEFAULT_REPETITIONS = 20

# Work Packet J3: "at least 500 repetitions" for any run marked paper_run=True.
# Enforced below so a paper-eligible run can never silently under-count.
PAPER_SCALE_MIN_REPETITIONS = 500


def run_bootstrap_repetitions(
    *,
    candidate_coverage: list[int],
    candidate_menu_ids: list[str],
    deploy_actions: np.ndarray | None,
    deploy_regret: np.ndarray | None,
    agent_prior: np.ndarray,
    distance_type: str,
    mode: str,
    epsilon: float | None,
    budget: int,
    base_seed: int,
    full_sample_distance: np.ndarray,
    full_sample_pair_weights: np.ndarray,
    full_sample_selected_menu_ids: list[str],
    full_sample_objective_normalized_coverage: float,
    full_sample_selected_menu_indices: list[int],
    num_repetitions: int = SMOKE_TEST_DEFAULT_REPETITIONS,
    paper_run: bool = False,
) -> BootstrapRunSummary:
    """Run num_repetitions independent bootstrap repetitions (resample
    seeds derived deterministically from base_seed + repetition index, so
    the whole run is reproducible from (base_seed, num_repetitions)).

    paper_run must be explicitly set True by the caller to mark this
    summary as paper-eligible -- never inferred from num_repetitions alone
    (a caller could request many repetitions for a smoke test, or few for
    a quick paper-adjacent sanity check; the flag is the only source of
    truth for "is this the confirmed paper configuration"). paper_run=True
    with num_repetitions < PAPER_SCALE_MIN_REPETITIONS (500, per Work
    Packet J3) raises rather than silently mislabeling a too-small run as
    paper-eligible.
    """
    if paper_run and num_repetitions < PAPER_SCALE_MIN_REPETITIONS:
        raise ValueError(
            f"paper_run=True requires num_repetitions >= {PAPER_SCALE_MIN_REPETITIONS} "
            f"(Work Packet J3: 'at least 500 repetitions'), got {num_repetitions}"
        )
    # Computed ONCE for the whole run (depends only on num_agents) and
    # handed to every repetition below -- see run_one_bootstrap_
    # repetition's own docstring for why this is safe (pure performance
    # hoisting, identical pairs/values either way).
    num_agents = full_sample_distance.shape[0]
    pairs = build_pair_index(num_agents)
    pairs_i, pairs_j = _pair_index_arrays(pairs)
    repetitions = [
        run_one_bootstrap_repetition(
            candidate_coverage=candidate_coverage, candidate_menu_ids=candidate_menu_ids,
            deploy_actions=deploy_actions, deploy_regret=deploy_regret, agent_prior=agent_prior,
            distance_type=distance_type, mode=mode, epsilon=epsilon, budget=budget,
            resample_seed=base_seed * 1_000_003 + i,
            full_sample_distance=full_sample_distance, full_sample_pair_weights=full_sample_pair_weights,
            full_sample_selected_menu_ids=full_sample_selected_menu_ids,
            full_sample_objective_normalized_coverage=full_sample_objective_normalized_coverage,
            full_sample_selected_menu_indices=full_sample_selected_menu_indices,
            pairs=pairs, pairs_i=pairs_i, pairs_j=pairs_j,
        )
        for i in range(num_repetitions)
    ]
    return BootstrapRunSummary(num_repetitions=num_repetitions, paper_run=paper_run, base_seed=base_seed, repetitions=repetitions)
