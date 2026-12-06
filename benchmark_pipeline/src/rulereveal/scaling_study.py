"""J6: direct-vs-lazy RuleReveal runtime/scaling comparison (Work Packet
J6).

Named `scaling_study`, deliberately NOT `j6`, to avoid colliding with the
pre-existing `rulereveal.j6` module (the per-(domain, deployment_condition,
distance_type, budget) experiment runner) -- a name collision the prior
audit flagged as a real risk of the two being confused. That module has no
overlap with this one: it runs ONE fixed-size configuration end to end;
this one sweeps reference-agent count x candidate-menu count x budget,
comparing direct vs. lazy RuleReveal's own runtime/evaluation-count
behavior at each grid cell.

Every grid cell operates on a deterministic SUBSAMPLE of an existing
candidate-actions matrix (never new menu generation, never touching
deployment-bank data) -- reference agents and candidate menus are both
drawn without replacement via a seeded rng, so the exact same cell always
reproduces the identical subsample (subsample_id is a hash of the chosen
indices, i.e. Work Packet J6's "deterministic subsample IDs").
"""

from __future__ import annotations

import hashlib
import platform
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

from rulereveal import j2, j3

REFERENCE_AGENT_COUNTS: tuple[int, ...] = (32, 64, 122)
CANDIDATE_MENU_COUNTS: tuple[int, ...] = (100, 250, 500)
BUDGETS: tuple[int, ...] = (4, 8, 16)


@contextmanager
def _count_marginal_gain_calls():
    """Monkey-patch j3._marginal_gain to count calls without changing its
    behavior. Restores the original function on exit even if the wrapped
    call raises -- this is instrumentation only, never a second
    implementation of the marginal-gain math (both rulereveal_greedy and
    rulereveal_lazy resolve `_marginal_gain` as a bare module-global name
    at call time, so patching the module attribute here correctly routes
    every call made during the `with` block through the counter, for
    either function, without editing rulereveal.j3 itself)."""
    counter = {"n": 0}
    original = j3._marginal_gain

    def wrapped(*args, **kwargs):
        counter["n"] += 1
        return original(*args, **kwargs)

    j3._marginal_gain = wrapped
    try:
        yield counter
    finally:
        j3._marginal_gain = original


def _deterministic_subsample_indices(pool_size: int, sample_size: int, seed: int) -> list[int]:
    """Deterministic, seed-derived subsample of `sample_size` indices out
    of range(pool_size), without replacement, sorted so the same
    (pool_size, sample_size, seed) always returns the identical subset."""
    sample_size = min(sample_size, pool_size)
    rng = np.random.default_rng(seed)
    return sorted(int(i) for i in rng.choice(pool_size, size=sample_size, replace=False))


def _subsample_id(agent_indices: list[int], menu_indices: list[int]) -> str:
    payload = f"agents:{agent_indices}|menus:{menu_indices}".encode()
    return hashlib.sha256(payload).hexdigest()[:16]


def _source_snapshot() -> str | None:
    """Anonymous checksum of the producing source tree. Deliberately not a
    git commit id (publicly resolvable); see rulereveal.source_snapshot."""
    from .source_snapshot import source_snapshot

    return source_snapshot()


def _peak_memory_bytes() -> int | None:
    try:
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # ru_maxrss's unit is platform-defined: Darwin reports bytes,
        # every other POSIX platform reports KiB (matches
        # rulereveal.j6._peak_memory_bytes's own convention).
        return peak if platform.system() == "Darwin" else peak * 1024
    except Exception:
        return None


@dataclass(frozen=True)
class ScalingGridPoint:
    num_reference_agents: int
    num_candidate_menus: int
    budget: int
    subsample_id: str
    agent_indices: list[int]
    menu_indices: list[int]
    direct_wall_clock_seconds: float
    lazy_wall_clock_seconds: float
    direct_marginal_evaluations: int
    lazy_marginal_evaluations: int
    direct_selected_menu_indices: list[int]
    lazy_selected_menu_indices: list[int]
    # Direct and lazy greedy are mathematically guaranteed to select the
    # identical suite (lazy is an acceleration, never an approximation) --
    # this is a real, checked equality, not an assumed invariant.
    objective_agreement: bool
    direct_peak_memory_bytes: int | None
    lazy_peak_memory_bytes: int | None


def run_one_scaling_point(
    candidate_actions: np.ndarray, num_reference_agents: int, num_candidate_menus: int, budget: int, *, seed: int = 0,
) -> ScalingGridPoint:
    """One (reference_agents, candidate_menus, budget) grid cell: direct
    vs. lazy RuleReveal over a deterministic subsample of
    candidate_actions ([num_agents, num_menus])."""
    total_agents, total_menus = candidate_actions.shape
    agent_indices = _deterministic_subsample_indices(total_agents, num_reference_agents, seed)
    menu_indices = _deterministic_subsample_indices(total_menus, num_candidate_menus, seed + 1)
    subsample_id = _subsample_id(agent_indices, menu_indices)

    sub_actions = candidate_actions[np.ix_(agent_indices, menu_indices)]
    coverage = j2.build_menu_coverage(sub_actions)
    pairs = j2.build_pair_index(len(agent_indices))
    prior = np.array([1.0 / len(agent_indices)] * len(agent_indices))
    # Uniform weight PER MENU (compute_action_distance's deploy_weights is
    # over menus, not agents) -- this scaling study only needs a real,
    # well-formed distance matrix to drive greedy selection, never a
    # deployment-weighted one (no deployment-bank data is read here at all).
    uniform_menu_weights = np.full(len(menu_indices), 1.0 / len(menu_indices))
    distance = j2.compute_action_distance(sub_actions, uniform_menu_weights)
    pair_weight = j2.build_pair_weights(distance, prior, mode="graded")
    weights_vector = [float(pair_weight[i, j]) for i, j in pairs]
    menu_ids = [f"menu_{i}" for i in menu_indices]

    with _count_marginal_gain_calls() as counter:
        started = time.perf_counter()
        direct_result = j3.rulereveal_greedy(coverage, weights_vector, budget, pairs, menu_ids=menu_ids)
        direct_elapsed = time.perf_counter() - started
        direct_calls = counter["n"]
    direct_peak = _peak_memory_bytes()

    with _count_marginal_gain_calls() as counter:
        started = time.perf_counter()
        lazy_result = j3.rulereveal_lazy(coverage, weights_vector, budget, pairs, menu_ids=menu_ids)
        lazy_elapsed = time.perf_counter() - started
        lazy_calls = counter["n"]
    lazy_peak = _peak_memory_bytes()

    return ScalingGridPoint(
        num_reference_agents=num_reference_agents, num_candidate_menus=num_candidate_menus, budget=budget,
        subsample_id=subsample_id, agent_indices=agent_indices, menu_indices=menu_indices,
        direct_wall_clock_seconds=direct_elapsed, lazy_wall_clock_seconds=lazy_elapsed,
        direct_marginal_evaluations=direct_calls, lazy_marginal_evaluations=lazy_calls,
        direct_selected_menu_indices=direct_result.selected_menu_indices,
        lazy_selected_menu_indices=lazy_result.selected_menu_indices,
        objective_agreement=(direct_result.selected_menu_indices == lazy_result.selected_menu_indices),
        direct_peak_memory_bytes=direct_peak, lazy_peak_memory_bytes=lazy_peak,
    )


@dataclass(frozen=True)
class ScalingStudyResult:
    grid: list[ScalingGridPoint]
    source_snapshot: str | None
    hardware: dict
    software_environment: dict


def run_scaling_study(
    candidate_actions: np.ndarray, *,
    reference_agent_counts: tuple[int, ...] = REFERENCE_AGENT_COUNTS,
    candidate_menu_counts: tuple[int, ...] = CANDIDATE_MENU_COUNTS,
    budgets: tuple[int, ...] = BUDGETS,
    seed: int = 0,
) -> ScalingStudyResult:
    """The full direct-vs-lazy scaling grid: reference_agent_counts x
    candidate_menu_counts x budgets (27 cells by default, per Work Packet
    J6). Each cell uses its own deterministic seed offset, so the whole
    grid is reproducible from one base seed."""
    grid = []
    for i, num_agents in enumerate(reference_agent_counts):
        for j, num_menus in enumerate(candidate_menu_counts):
            for k, budget in enumerate(budgets):
                cell_seed = seed + 1_000 * i + 100 * j + 10 * k
                grid.append(run_one_scaling_point(candidate_actions, num_agents, num_menus, budget, seed=cell_seed))
    return ScalingStudyResult(
        grid=grid,
        source_snapshot=_source_snapshot(),
        hardware={"platform": platform.platform(), "processor": platform.processor(), "machine": platform.machine()},
        software_environment={"python_version": platform.python_version(), "numpy_version": np.__version__},
    )


def compact_main_paper_table(result: ScalingStudyResult) -> list[dict]:
    """One compact row per (candidate_menu_count, budget), at the LARGEST
    reference-agent count only (the paper's actual operating point) --
    Work Packet J6's "one compact table" for the main paper. The complete
    grid (every reference-agent count too) stays available via
    result.grid for the supplement; nothing here discards it."""
    if not result.grid:
        return []
    max_agents = max(p.num_reference_agents for p in result.grid)
    rows = [
        {
            "num_candidate_menus": point.num_candidate_menus, "budget": point.budget,
            "direct_wall_clock_seconds": point.direct_wall_clock_seconds,
            "lazy_wall_clock_seconds": point.lazy_wall_clock_seconds,
            "direct_marginal_evaluations": point.direct_marginal_evaluations,
            "lazy_marginal_evaluations": point.lazy_marginal_evaluations,
            "objective_agreement": point.objective_agreement,
            "subsample_id": point.subsample_id,
        }
        for point in result.grid
        if point.num_reference_agents == max_agents
    ]
    return sorted(rows, key=lambda r: (r["num_candidate_menus"], r["budget"]))
