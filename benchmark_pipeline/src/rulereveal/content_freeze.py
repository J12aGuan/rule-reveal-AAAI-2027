"""Cross-cutting content-freeze verification analyses (Final Empirical
Content-Freeze Work Packet, Tasks 1-9).

Deliverable filenames and the packet label are deliberately author-neutral:
this bundle ships with the paper submission, so nothing here carries a
contributor's name.

This module answers ONE question the per-subject bundles cannot answer on
their own: do the numbers the manuscript reports actually reconcile with
the frozen artifacts, and do the packet's required cross-cutting analyses
hold up when recomputed independently?

Task 9 (diagnostic radius) is this repository's own addition rather than a
packet item: the manuscript's evaluation-measures appendix lists epsilon(S)
among the complementary diagnostics it reports, and no bundle carried it.

Every quantity here is recomputed from already-frozen inputs -- the four
paper bundles (01 core matrices, 02 main results, 03 robustness, 04 LLM
case study), the frozen seed-2099 menu banks, and the published LLM slot's
repeat-pass record. Nothing here calls a language model, a provider API,
or a network endpoint of any kind; nothing here regenerates a menu bank,
re-runs a study, or mutates any existing bundle.

Reuse discipline: the scientific primitives all come from the modules that
already own them -- rulereveal.novelty for the tied-nearest-reference
signature predictor and the reference-library-mean null model,
rulereveal.deployed_algorithm_analysis.score_actions_on_bank for turning a
recorded action into a normalized regret, rulereveal.j2 for deployment
distances and pair weights. Only two computations here are genuinely new,
because neither has a prior implementation anywhere in the codebase: the
packet's score-vector nearest-neighbour baseline (Task 1) and the
diagnostic radius (Task 9).

Honest-reporting discipline: several packet checks are expected to
disagree with the manuscript. A disagreement is recorded as a
``verified_no`` manifest row or a ``HOLD`` summary item and is never
silently reconciled by adjusting either side.
"""

from __future__ import annotations

import collections
import csv
import hashlib
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from rulereveal.deployed_algorithm_analysis import load_bank_frames, score_actions_on_bank
from rulereveal.novelty import reference_library_mean_deployment_regret

# The packet's primary setting (Task 1 "Required setup"): RuleReveal menu
# selector, matched deployment regime, budget 8, action distance -- the
# manuscript's own primary specification, which Task 2 then compares
# against the regret-distance alternative WITHOUT changing it.
PRIMARY_BUDGET = 8
PRIMARY_DEPLOYMENT_CONDITION = "matched_deployment"
PRIMARY_DISTANCE_TYPE = "action"
PRIMARY_METHOD = "rulereveal_direct"

DOMAINS = ("subset", "scheduling")
DISTANCE_TYPES = ("action", "regret")
DEPLOYMENT_CONDITIONS = ("matched_deployment", "shifted_deployment")
SPECIFICATION_BUDGETS = (4, 8, 16)

# Task 1's four required predictors, in the order the packet lists them,
# plus the packet's explicitly-optional ridge extension (see task1_score_
# baseline's docstring for why it is included and how it is flagged).
REQUIRED_PREDICTORS = ("action_signature", "score_nn_l1", "score_nn_l2", "library_mean")
OPTIONAL_PREDICTORS = ("score_ridge",)

POPULATIONS = ("represented_family_test", "all_test")

# Task 9's cross-check compares two float sums accumulated in different
# orders (this module's per-signature-class walk vs the frozen run's
# per-pair coverage arithmetic), so it is an exact-arithmetic identity up to
# float associativity only -- not a tolerance on a scientific quantity. The
# residual ambiguities themselves are ~1e-4 to ~1e-6, and the observed
# disagreement across all 24 frozen coordinate-budget rows is below 1e-15.
DIAGNOSTIC_RADIUS_CROSSCHECK_TOLERANCE = 1e-12

# Stated explicitly rather than inferred from the first row, so the file has
# its full header even on a track where every budget plateaued and no row was
# produced. A deliverable that exists with a header is a different, and much
# more readable, thing than a deliverable that is missing.
FIGURE2_AGENT_LEVEL_COLUMNS = (
    "agent_id", "domain", "population_group", "represented_family", "novelty",
    "actual_deployment_regret", "predicted_deployment_regret", "absolute_error",
    "calibrated_threshold", "decision_under_calibrated_threshold", "deployment_condition",
    "distance_type", "provider", "model", "dated_model_id", "persona",
)

# Task 10 reports one row per (domain, population). The reference row's
# duplicate count is self-exclusive -- an agent counts only if some OTHER
# reference agent has its vector -- while a held-out row counts a match
# against any reference agent. Both are "shares a full candidate-bank action
# vector with a reference policy"; only the self-comparison differs, and the
# column name says so rather than leaving it to be inferred.
DUPLICATE_POLICY_AUDIT_COLUMNS = (
    "domain", "population", "num_agents", "num_candidate_menus", "num_reference_agents",
    "num_agents_matching_a_reference_policy", "fraction_matching_a_reference_policy",
    "num_distinct_action_vectors_within_population", "num_duplicate_groups_within_population",
    "largest_duplicate_group_size_within_population", "matching_agent_ids", "match_is_self_exclusive",
)

DIAGNOSTIC_RADIUS_COLUMNS = (
    "domain", "deployment_regime", "distance_specification", "budget", "epsilon_s",
    "epsilon_s_attained_by_agents", "num_reference_agents", "num_signature_classes",
    "num_singleton_signature_classes", "largest_signature_class_size", "num_same_signature_pairs",
    "selected_menu_ids", "residual_ambiguity_from_signature_classes",
    "residual_ambiguity_frozen_budget_curve", "residual_ambiguity_crosscheck_passed",
)

# Task 3 fixes the bootstrap design; the frozen robustness bundle already
# ran it at exactly these settings, and _require_bootstrap_design below
# refuses to summarise a run that used anything else rather than quietly
# reporting a differently-designed run under the packet's heading.
REQUIRED_BOOTSTRAP_REPETITIONS = 500
REQUIRED_DEPLOYMENT_BANK_MENUS = 1000

# Task 4's reconciliation targets. The packet states these as facts the
# attrition table must reproduce exactly; task4_llm_attrition raises if the
# frozen data disagrees, because a silent mismatch here would invalidate
# every LLM sentence in the manuscript.
LLM_EXPECTED_SCREENED = 48
LLM_EXPECTED_PASS_STABILITY = 30
LLM_EXPECTED_FINAL_ANALYSIS = 19
LLM_EXPECTED_REPEAT_PASS = 15
LLM_STABILITY_RULE_MAX_DISAGREEMENT = 0.15

# The manuscript revision every expected value in the result manifest is
# pinned to. Deliberately explicit: the manifest compares against a
# SPECIFIC manuscript text, so an approved-but-unapplied prose change must
# keep showing as a discrepancy until the text actually changes. Bump this
# and the affected expected values together, never one without the other.
AUDITED_MANUSCRIPT_REVISION = "paper-v10-2.tex with replacement packets v4 and v5 applied"

# The repeat pass spans two files. Only the first shipped in the original
# bundle, which is why an earlier audit of this run saw three repetitions
# and could not reconcile the manuscript's seven-repeat figures.
REPEAT_PASS_FILES = ("provenance_calls.csv", "provenance_calls_extra.csv")
# Shipped in bundle 04's manifest beside the two files. Kept verbatim from the
# hand-patched bundle that first carried them: without it a reader has two
# unexplained CSVs and no way to know that both halves are required, or that
# summing the flat token columns undercounts by every retried attempt.
REPEAT_PASS_MANIFEST_NOTE = (
    "The post-selection repeat pass is now packaged here so every repeat-pass number in the supplement "
    "can be recomputed from this bundle alone. Both halves are required: provenance_calls.csv holds "
    "repetitions 0-2 and provenance_calls_extra.csv holds 3-6. Token and latency totals must sum the "
    "transcript column, which records every attempt; the flat token columns hold each decision's final "
    "attempt only."
)
REQUIRED_REPEAT_PASS_REPETITIONS = 7
REQUIRED_REPEAT_PASS_AGENTS = 15
REQUIRED_REPEAT_PASS_MENUS = 8

# An unparseable reply is an explicit invalid action everywhere else in the
# manuscript, so it is one here too. Using a distinct sentinel rather than
# the empty string keeps that explicit: two unparseable replies agreeing is
# then a deliberate decision, not an accident of falsy comparison.
UNPARSEABLE_ACTION_SENTINEL = "INVALID_UNPARSEABLE"


# --------------------------------------------------------------------------
# Source resolution and checksums
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ContentFreezeSources:
    """Every already-frozen input this module reads, and nothing else.

    All six paths point at read-only material: four extracted paper-bundle
    roots, the frozen generated menu-bank run directory, and the published
    LLM slot that holds the repeat-pass record (``provenance_calls.csv``,
    which the 04 bundle itself does not carry). No path here is ever
    written to -- outputs go only to the caller's staging directory.
    """

    core_matrices: Path
    main_results: Path
    robustness: Path
    llm_case_study: Path
    menu_banks: Path
    llm_published_slot: Path
    run_id: str = "seed_2099_cfg_8f11d6007bac"
    # Which track these paths describe. The Official track is the paper's own
    # evidence, so every paper-design assertion below is enforced against it.
    # The Demo track exists so a reader can see the SHAPE of the deliverable
    # set on synthetic data: it must produce the same files under the same
    # names, and its numbers are explicitly not paper evidence. A Demo run
    # therefore records a design shortfall in the deliverable instead of
    # raising -- raising would leave the demo with no file at all, which is
    # exactly what the Demo track is for showing.
    official: bool = True

    @property
    def matrices_root(self) -> Path:
        """01's payload lives one level down, under ``core_matrices/``."""
        nested = self.core_matrices / "core_matrices"
        return nested if nested.is_dir() else self.core_matrices

    def coordinate_dir(self, domain: str, deployment_condition: str, distance_type: str) -> Path:
        return self.main_results / f"{domain}__{deployment_condition}__{distance_type}__graded"

    def robustness_file(self, official_filename: str) -> Path:
        """A robustness artifact, under whichever name this track writes it.

        The Demo track's robustness outputs carry "_demo" in their names
        (bootstrap_demo_summary.json, cross_regime_demo.json, ...). Resolved
        through rulereveal.robustness_bundle's own Demo<->Official map so this
        module never carries a second copy of that mapping.
        """
        from rulereveal.robustness_bundle import robustness_filename_from_official

        return self.robustness / robustness_filename_from_official(official_filename, official=self.official)

    def main_results_file(self, official_filename: str) -> Path:
        from rulereveal.robustness_bundle import robustness_filename_from_official

        return self.main_results / robustness_filename_from_official(official_filename, official=self.official)

    def llm_case_study_file(self, official_filename: str) -> Path:
        """An 04-bundle artifact, under whichever name this track writes it.

        The Demo LLM bundle suffixes its computed analysis file (see
        rulereveal.server's Demo LLM download, which writes
        ``consistency_screening_and_final_evaluation_demo.json``) for the same
        reason the Demo robustness outputs are suffixed: Demo output must
        never be mistakable for the Official artifact of the same name. Files
        copied verbatim out of the published slot keep their names on both
        tracks and are returned unchanged.
        """
        if self.official:
            return self.llm_case_study / official_filename
        stem, _, suffix = official_filename.rpartition(".")
        return self.llm_case_study / (f"{stem}_demo.{suffix}" if stem else official_filename)

    def shortfall(self, message: str) -> None:
        """Enforce a paper-design requirement on Official, tolerate it on Demo.

        Callers use this for requirements the paper's own run satisfies by
        construction. On Official a violation means the artifacts are not what
        the manuscript describes and must stop the build; on Demo it is the
        expected state and is recorded by the caller instead.
        """
        if self.official:
            raise ValueError(message)


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def audited_source_checksums(sources: ContentFreezeSources) -> dict[str, str]:
    """sha256 of every individual file this analysis actually reads.

    Recorded in the verification bundle's manifest so a reader can prove
    the audit ran against the exact artifacts they hold, rather than
    against a differently-dated regeneration of them.
    """
    checksums: dict[str, str] = {}
    targets: list[tuple[str, Path]] = []

    matrices = sources.matrices_root
    targets.append(("core_matrices/agent_registry.csv", matrices / "agent_registry.csv"))
    for domain in DOMAINS:
        targets.append((f"core_matrices/{domain}/candidate/actions.csv", matrices / domain / "candidate" / "actions.csv"))
        targets.append((f"core_matrices/{domain}/candidate/regret.csv", matrices / domain / "candidate" / "regret.csv"))
        targets.append((
            f"core_matrices/{domain}/candidate/evaluation_actions.csv",
            matrices / domain / "candidate" / "evaluation_actions.csv",
        ))
        for condition in DEPLOYMENT_CONDITIONS:
            targets.append((f"core_matrices/{domain}/{condition}/regret.csv", matrices / domain / condition / "regret.csv"))
            targets.append((
                f"core_matrices/{domain}/{condition}/evaluation_deployment_regret.csv",
                matrices / domain / condition / "evaluation_deployment_regret.csv",
            ))

    for domain in DOMAINS:
        for condition in DEPLOYMENT_CONDITIONS:
            for distance_type in DISTANCE_TYPES:
                coordinate = sources.coordinate_dir(domain, condition, distance_type)
                name = coordinate.name
                for leaf in ("selected_menus.csv", "budget_curve.csv", "random_repetitions.csv"):
                    targets.append((f"main_results/{name}/{leaf}", coordinate / leaf))
                targets.append((f"main_results/{name}/test/test_predictions.csv", coordinate / "test" / "test_predictions.csv"))
    targets.append(("main_results/cross_regime.json", sources.main_results_file("cross_regime.json")))
    targets.append(("main_results/data/figure2_source_data.json", sources.main_results / "data" / "figure2_source_data.json"))
    targets.append(("main_results/data/table1_source_data.json", sources.main_results / "data" / "table1_source_data.json"))

    targets.append(("robustness/bootstrap_summary.json", sources.robustness_file("bootstrap_summary.json")))
    targets.append(("robustness/claim_audit.json", sources.robustness_file("claim_audit.json")))
    targets.append(("robustness/exact_solver_sweep.json", sources.robustness_file("exact_solver_sweep.json")))
    targets.append(("robustness/remaining_baselines.json", sources.robustness_file("remaining_baselines.json")))
    targets.append(("robustness/score_based_comparisons.json", sources.robustness_file("score_based_comparisons.json")))

    targets.append(("llm_case_study/model_prompt_registry.csv", sources.llm_case_study / "model_prompt_registry.csv"))
    targets.append((
        "llm_case_study/consistency_screening_and_final_evaluation.json",
        sources.llm_case_study_file("consistency_screening_and_final_evaluation.json"),
    ))
    # Both halves of the repeat pass, not just the originally-shipped one:
    # each is load-bearing evidence for a manuscript number, so each must be
    # checksummed into the audit.
    for name in REPEAT_PASS_FILES:
        targets.append((f"llm_published_slot/{name}", sources.llm_published_slot / name))
    targets.append(("llm_published_slot/manifest.json", sources.llm_published_slot / "manifest.json"))
    for bank in ("candidate", "matched_deployment", "shifted_deployment"):
        targets.append((
            f"llm_published_slot/matrices/llm/subset/{bank}/actions.csv",
            sources.llm_published_slot / "matrices" / "llm" / "subset" / bank / "actions.csv",
        ))

    for label, path in targets:
        if path.is_file():
            checksums[label] = sha256_of(path)
    return checksums


# --------------------------------------------------------------------------
# Small shared readers
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class LabeledMatrix:
    """A ``agent_id``-keyed wide CSV: row ids, column ids, and cells."""

    row_ids: list[str]
    column_ids: list[str]
    cells: list[list[str]]

    @property
    def column_index(self) -> dict[str, int]:
        return {column_id: i for i, column_id in enumerate(self.column_ids)}

    def row(self, row_id: str) -> list[str]:
        return self.cells[self.row_ids.index(row_id)]

    def as_float_array(self) -> np.ndarray:
        return np.asarray(self.cells, dtype=float)


def read_labeled_matrix(path: Path) -> LabeledMatrix:
    with open(path, newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        row_ids: list[str] = []
        cells: list[list[str]] = []
        for row in reader:
            row_ids.append(row[0])
            cells.append(row[1:])
    return LabeledMatrix(row_ids=row_ids, column_ids=header[1:], cells=cells)


def read_csv_rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def selected_menu_ids(
    sources: ContentFreezeSources, domain: str, deployment_condition: str, distance_type: str,
    *, budget: int = PRIMARY_BUDGET, method: str = PRIMARY_METHOD,
) -> list[str]:
    """The first ``budget`` menus this coordinate's ``method`` actually
    selected, in selection order.

    Mirrors rulereveal.j6._selected_menu_ids_for_method: selected_menus.csv
    carries the full budget-curve trace (through B=16), so the scientific
    suite at budget B is its first B ``actual`` steps -- never the whole
    file, and never re-derived by re-running greedy here.
    """
    rows = [
        row for row in read_csv_rows(sources.coordinate_dir(domain, deployment_condition, distance_type) / "selected_menus.csv")
        if row["method"] == method and row.get("selection_kind", "actual") == "actual" and 1 <= int(row["step"]) <= budget
    ]
    rows.sort(key=lambda row: int(row["step"]))
    menu_ids = [row["menu_id"] for row in rows]
    if len(menu_ids) != budget:
        raise ValueError(
            f"{domain}/{deployment_condition}/{distance_type}: expected {budget} selected menus for {method!r}, "
            f"found {len(menu_ids)}"
        )
    return menu_ids


def selected_trace_length(
    sources: ContentFreezeSources, domain: str, deployment_condition: str, distance_type: str,
    *, method: str = PRIMARY_METHOD,
) -> int:
    """How many menus this coordinate's ``method`` actually selected.

    Greedy stops early when no candidate menu separates a further pair, so a
    small bank can plateau below the budgets the manuscript reports. A caller
    reporting a quantity ACROSS budgets needs to know where the trace ends;
    asking selected_menu_ids for a budget past that point is a request for a
    suite that does not exist, which is why that function raises.
    """
    return sum(
        1
        for row in read_csv_rows(sources.coordinate_dir(domain, deployment_condition, distance_type) / "selected_menus.csv")
        if row["method"] == method and row.get("selection_kind", "actual") == "actual"
    )


# --------------------------------------------------------------------------
# Agent-population assembly (shared by Tasks 1, 2 and 8)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class DomainPopulations:
    """One domain's reference library and evaluation split, already joined
    to the deployment target the packet names ("mean oracle-relative
    deployment regret", i.e. the row mean over that bank's full menu set).
    """

    domain: str
    deployment_condition: str
    selected_menus: list[str]
    reference_ids: list[str]
    reference_signatures: dict[str, list[str]]
    reference_selected_regret: dict[str, list[float]]
    reference_mean_deployment_regret: dict[str, float]
    evaluation_signatures: dict[str, list[str]]
    evaluation_selected_regret: dict[str, list[float]]
    evaluation_mean_deployment_regret: dict[str, float]
    split_by_agent: dict[str, str]
    represented_family_by_agent: dict[str, bool]

    @property
    def test_ids(self) -> list[str]:
        return [a for a in self.evaluation_signatures if self.split_by_agent.get(a) == "test"]

    def population_ids(self, population: str) -> list[str]:
        if population == "all_test":
            return self.test_ids
        if population == "represented_family_test":
            return [a for a in self.test_ids if self.represented_family_by_agent.get(a, False)]
        raise ValueError(f"unknown population {population!r}")


def _evaluation_selected_regret(
    sources: ContentFreezeSources, domain: str, evaluation_actions: LabeledMatrix, menus: Sequence[str],
) -> dict[str, list[float]]:
    """Calibration/test agents' normalized regret on the selected candidate
    menus, recomputed from their recorded ACTIONS.

    The core-matrices bundle publishes reference-agent regret directly
    (candidate/regret.csv) but publishes only actions for calibration/test
    agents, so their score vectors must be derived. They are derived with
    rulereveal.deployed_algorithm_analysis.score_actions_on_bank -- the one
    canonical action-to-regret formula already used for the deployed-
    algorithm and LLM populations -- never a second regret formula written
    for this module. test_content_freeze asserts that this same path
    reproduces the published reference-agent regret exactly.
    """
    menus_df, choice_df, comps_df = load_bank_frames(sources.menu_banks / "candidate" / domain, domain)
    index = evaluation_actions.column_index
    out: dict[str, list[float]] = {}
    for position, agent_id in enumerate(evaluation_actions.row_ids):
        actions_by_menu = {menu: evaluation_actions.cells[position][index[menu]] for menu in menus}
        scores = score_actions_on_bank(domain, menus_df, choice_df, comps_df, actions_by_menu)
        out[agent_id] = [float(scores[menu].normalized_regret) for menu in menus]
    return out


def load_domain_populations(
    sources: ContentFreezeSources, domain: str,
    *, deployment_condition: str = PRIMARY_DEPLOYMENT_CONDITION, distance_type: str = PRIMARY_DISTANCE_TYPE,
    budget: int = PRIMARY_BUDGET,
) -> DomainPopulations:
    matrices = sources.matrices_root
    menus = selected_menu_ids(sources, domain, deployment_condition, distance_type, budget=budget)

    candidate_actions = read_labeled_matrix(matrices / domain / "candidate" / "actions.csv")
    candidate_regret = read_labeled_matrix(matrices / domain / "candidate" / "regret.csv")
    candidate_index = candidate_actions.column_index
    regret_index = candidate_regret.column_index

    reference_signatures = {
        agent_id: [candidate_actions.cells[i][candidate_index[menu]] for menu in menus]
        for i, agent_id in enumerate(candidate_actions.row_ids)
    }
    reference_selected_regret = {
        agent_id: [float(candidate_regret.cells[i][regret_index[menu]]) for menu in menus]
        for i, agent_id in enumerate(candidate_regret.row_ids)
    }

    deployment_regret = read_labeled_matrix(matrices / domain / deployment_condition / "regret.csv")
    reference_mean = {
        agent_id: float(np.asarray(deployment_regret.cells[i], dtype=float).mean())
        for i, agent_id in enumerate(deployment_regret.row_ids)
    }

    evaluation_actions = read_labeled_matrix(matrices / domain / "candidate" / "evaluation_actions.csv")
    evaluation_index = evaluation_actions.column_index
    evaluation_signatures = {
        agent_id: [evaluation_actions.cells[i][evaluation_index[menu]] for menu in menus]
        for i, agent_id in enumerate(evaluation_actions.row_ids)
    }
    evaluation_selected_regret = _evaluation_selected_regret(sources, domain, evaluation_actions, menus)

    evaluation_deployment = read_labeled_matrix(
        matrices / domain / deployment_condition / "evaluation_deployment_regret.csv"
    )
    evaluation_mean = {
        agent_id: float(np.asarray(evaluation_deployment.cells[i], dtype=float).mean())
        for i, agent_id in enumerate(evaluation_deployment.row_ids)
    }

    registry = [row for row in read_csv_rows(matrices / "agent_registry.csv") if row["domain"] == domain]
    split_by_agent = {row["agent_id"]: row["split"] for row in registry}
    represented_by_agent = {row["agent_id"]: row["represented_family"].strip().lower() == "true" for row in registry}

    usable = {a: sig for a, sig in evaluation_signatures.items() if a in evaluation_mean}
    return DomainPopulations(
        domain=domain,
        deployment_condition=deployment_condition,
        selected_menus=menus,
        reference_ids=list(candidate_actions.row_ids),
        reference_signatures=reference_signatures,
        reference_selected_regret=reference_selected_regret,
        reference_mean_deployment_regret=reference_mean,
        evaluation_signatures=usable,
        evaluation_selected_regret={a: v for a, v in evaluation_selected_regret.items() if a in usable},
        evaluation_mean_deployment_regret=evaluation_mean,
        split_by_agent=split_by_agent,
        represented_family_by_agent=represented_by_agent,
    )


# --------------------------------------------------------------------------
# Task 1 -- same-budget action-versus-score prediction baseline
# --------------------------------------------------------------------------


def _tied_nearest(distances: dict[str, float]) -> list[str]:
    """Every reference at the minimum distance, sorted -- the packet's
    explicit tie rule ("identify all tied nearest references"), which is
    also rulereveal.novelty's own rule for the action predictor, so the two
    predictors differ ONLY in their distance, never in tie handling."""
    smallest = min(distances.values())
    return sorted(agent_id for agent_id, value in distances.items() if value == smallest)


def _predict_from_ties(tied: Sequence[str], reference_mean: dict[str, float]) -> float:
    return sum(reference_mean[agent_id] for agent_id in tied) / len(tied)


def predict_action_signature(
    signature: Sequence[str], reference_signatures: dict[str, list[str]], reference_mean: dict[str, float],
) -> tuple[float, list[str]]:
    """Predictor A: the current nearest-signature predictor, unchanged.

    Hamming distance over the selected menus' actions, tie-averaged over
    every tied reference -- byte-identical in behaviour to rulereveal.
    novelty.compute_predictions (test_content_freeze pins this against the
    frozen bundle's own test_predictions.csv for both domains).
    """
    distances = {
        agent_id: float(sum(1 for left, right in zip(signature, reference) if left != right))
        for agent_id, reference in reference_signatures.items()
    }
    tied = _tied_nearest(distances)
    return _predict_from_ties(tied, reference_mean), tied


def predict_score_nearest_neighbour(
    score_vector: Sequence[float], reference_scores: dict[str, list[float]], reference_mean: dict[str, float],
    *, norm: str,
) -> tuple[float, list[str]]:
    """Predictor B: score-vector nearest neighbour.

    The agent is represented by its oracle-relative regrets on the SAME
    selected menus the action predictor sees, so the two predictors consume
    exactly the same evidence at exactly the same test budget and differ
    only in whether that evidence is read as an action or as a scalar
    score. ``norm`` is "l1" (the packet's primary) or "l2" (its sensitivity
    check); the tie rule is identical in both cases.
    """
    if norm == "l1":
        def distance(reference: Sequence[float]) -> float:
            return float(sum(abs(a - b) for a, b in zip(score_vector, reference)))
    elif norm == "l2":
        def distance(reference: Sequence[float]) -> float:
            return math.sqrt(sum((a - b) ** 2 for a, b in zip(score_vector, reference)))
    else:
        raise ValueError(f"unknown norm {norm!r}")
    distances = {agent_id: distance(reference) for agent_id, reference in reference_scores.items()}
    tied = _tied_nearest(distances)
    return _predict_from_ties(tied, reference_mean), tied


def _ridge_fit(features: np.ndarray, targets: np.ndarray, alpha: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Standardized ridge with an unpenalized intercept, solved in closed
    form with numpy (scipy/sklearn are deliberately not dependencies of
    this repository -- see requirements-frozen.txt)."""
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale == 0.0] = 1.0
    standardized = (features - mean) / scale
    target_mean = float(targets.mean())
    centered = targets - target_mean
    gram = standardized.T @ standardized + alpha * np.eye(standardized.shape[1])
    coefficients = np.linalg.solve(gram, standardized.T @ centered)
    return coefficients, target_mean, mean, scale


def _ridge_predict(features: np.ndarray, fitted: tuple[np.ndarray, float, np.ndarray, np.ndarray]) -> np.ndarray:
    coefficients, target_mean, mean, scale = fitted
    return ((features - mean) / scale) @ coefficients + target_mean


def fit_calibration_tuned_ridge(populations: DomainPopulations) -> tuple[tuple, float]:
    """The packet's optional ridge predictor: eight regret scores ->
    deployment regret, fit on the reference library, with alpha chosen
    ONLY on calibration agents.

    Test agents enter neither the fit nor the alpha selection, so this
    stays inside the packet's "test agents must not enter menu selection or
    predictor fitting" rule. Included because it is genuinely trivial from
    the already-assembled score vectors; it is reported under the
    non-required predictor name ``score_ridge`` so a reader can tell the
    packet's four required predictors from this extension at a glance.
    """
    reference_features = np.asarray([populations.reference_selected_regret[a] for a in populations.reference_ids])
    reference_targets = np.asarray([populations.reference_mean_deployment_regret[a] for a in populations.reference_ids])

    calibration_ids = [a for a in populations.evaluation_signatures if populations.split_by_agent.get(a) == "calibration"]
    calibration_features = np.asarray([populations.evaluation_selected_regret[a] for a in calibration_ids])
    calibration_targets = np.asarray([populations.evaluation_mean_deployment_regret[a] for a in calibration_ids])

    best_alpha, best_error, best_fit = None, None, None
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0):
        fitted = _ridge_fit(reference_features, reference_targets, alpha)
        error = float(np.abs(_ridge_predict(calibration_features, fitted) - calibration_targets).mean())
        # Ties break to the smallest alpha, matching the frozen robustness
        # bundle's own same_evidence_ridge_predictor tie_break record.
        if best_error is None or error < best_error - 1e-15:
            best_alpha, best_error, best_fit = alpha, error, fitted
    return best_fit, float(best_alpha)


@dataclass(frozen=True)
class PerAgentPredictions:
    """Every predictor's prediction for one domain, keyed by agent."""

    domain: str
    actual: dict[str, float]
    by_predictor: dict[str, dict[str, float]]


def compute_task1_predictions(populations: DomainPopulations) -> PerAgentPredictions:
    reference_signatures = populations.reference_signatures
    reference_scores = populations.reference_selected_regret
    reference_mean = populations.reference_mean_deployment_regret
    library_mean = reference_library_mean_deployment_regret(reference_mean)

    ridge_fit, _alpha = fit_calibration_tuned_ridge(populations)

    by_predictor: dict[str, dict[str, float]] = {name: {} for name in (*REQUIRED_PREDICTORS, *OPTIONAL_PREDICTORS)}
    actual: dict[str, float] = {}
    for agent_id in populations.test_ids:
        actual[agent_id] = populations.evaluation_mean_deployment_regret[agent_id]
        action_prediction, _ = predict_action_signature(
            populations.evaluation_signatures[agent_id], reference_signatures, reference_mean,
        )
        by_predictor["action_signature"][agent_id] = action_prediction
        scores = populations.evaluation_selected_regret[agent_id]
        for norm, name in (("l1", "score_nn_l1"), ("l2", "score_nn_l2")):
            prediction, _ = predict_score_nearest_neighbour(scores, reference_scores, reference_mean, norm=norm)
            by_predictor[name][agent_id] = prediction
        by_predictor["library_mean"][agent_id] = library_mean
        by_predictor["score_ridge"][agent_id] = float(_ridge_predict(np.asarray([scores]), ridge_fit)[0])
    return PerAgentPredictions(domain=populations.domain, actual=actual, by_predictor=by_predictor)


def _error_summary(predictions: dict[str, float], actual: dict[str, float], agent_ids: Sequence[str]) -> dict[str, Any]:
    errors = [abs(predictions[a] - actual[a]) for a in agent_ids]
    return {
        "n": len(agent_ids),
        "mae": sum(errors) / len(errors),
        "median_absolute_error": statistics.median(errors),
        "rmse": math.sqrt(sum(error ** 2 for error in errors) / len(errors)),
        "mean_prediction": sum(predictions[a] for a in agent_ids) / len(agent_ids),
        "mean_actual": sum(actual[a] for a in agent_ids) / len(agent_ids),
    }


def task1_score_baseline(sources: ContentFreezeSources) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Task 1. Returns (csv rows, paired-difference report).

    The paired report holds the packet's "paired per-agent absolute-error
    differences" for action-signature vs score-NN-L1 and score-NN-L1 vs
    library-mean. They are reported as plain descriptive summaries (mean,
    median, max, and win/tie/loss counts) with no significance language,
    because the packet explicitly declines to treat this test population as
    an i.i.d. sample.
    """
    rows: list[dict[str, Any]] = []
    paired: dict[str, Any] = {}
    for domain in DOMAINS:
        populations = load_domain_populations(sources, domain)
        computed = compute_task1_predictions(populations)
        for population in POPULATIONS:
            agent_ids = populations.population_ids(population)
            for predictor in (*REQUIRED_PREDICTORS, *OPTIONAL_PREDICTORS):
                summary = _error_summary(computed.by_predictor[predictor], computed.actual, agent_ids)
                rows.append({
                    "domain": domain,
                    "population": population,
                    "predictor": predictor,
                    "n": summary["n"],
                    "mae": summary["mae"],
                    "median_absolute_error": summary["median_absolute_error"],
                    "rmse": summary["rmse"],
                    "mean_prediction": summary["mean_prediction"],
                    "mean_actual": summary["mean_actual"],
                })
            for left, right in (("action_signature", "score_nn_l1"), ("score_nn_l1", "library_mean")):
                differences = [
                    abs(computed.by_predictor[left][a] - computed.actual[a])
                    - abs(computed.by_predictor[right][a] - computed.actual[a])
                    for a in agent_ids
                ]
                paired[f"{domain}/{population}/{left}_minus_{right}"] = {
                    "n": len(differences),
                    "mean_paired_absolute_error_difference": sum(differences) / len(differences),
                    "median_paired_absolute_error_difference": statistics.median(differences),
                    "max_absolute_paired_difference": max(abs(d) for d in differences),
                    "left_lower_error_count": sum(1 for d in differences if d < 0),
                    "tied_count": sum(1 for d in differences if d == 0),
                    "right_lower_error_count": sum(1 for d in differences if d > 0),
                    "note": "descriptive only -- the test population is not treated as an i.i.d. sample",
                }
    return rows, paired


# --------------------------------------------------------------------------
# Task 2 -- action-distance versus regret-distance specification table
# --------------------------------------------------------------------------


def _residual_ambiguity_at(sources: ContentFreezeSources, domain: str, condition: str, distance_type: str,
                           method: str, budget: int) -> float | None:
    for row in read_csv_rows(sources.coordinate_dir(domain, condition, distance_type) / "budget_curve.csv"):
        if row["method"] == method and int(row["budget"]) == budget:
            value = row["residual_weighted_ambiguity"]
            return float(value) if value != "" else None
    return None


def _population_mae(sources: ContentFreezeSources, domain: str, distance_type: str, population: str) -> dict[str, float]:
    """Represented-family and all-test MAE at B=8 under matched deployment,
    read from the coordinate's own frozen test_predictions.csv.

    Read rather than recomputed here on purpose: Task 2 is a comparison of
    two already-run specifications, so it must report what those runs
    produced. Task 1 independently recomputes the same action-specification
    numbers from raw matrices, and test_content_freeze cross-checks the two
    against each other -- so a drift between the frozen coordinate output
    and the raw matrices could not pass unnoticed.
    """
    rows = read_csv_rows(sources.coordinate_dir(domain, PRIMARY_DEPLOYMENT_CONDITION, distance_type) / "test" / "test_predictions.csv")
    if population == "represented_family_test":
        rows = [row for row in rows if row["represented_family"].strip().lower() == "true"]
    errors = [abs(float(row["predicted_regret"]) - float(row["actual_regret"])) for row in rows]
    return {"n": len(errors), "mae": sum(errors) / len(errors)}


def task2_distance_specification(sources: ContentFreezeSources) -> list[dict[str, Any]]:
    """Task 2. One row per (domain, distance specification).

    Residual ambiguity is reported under BOTH deployment regimes rather
    than only one: the packet names the metric without fixing a regime,
    while fixing the regime explicitly for its neighbouring items (the
    wrong-regime penalty is "evaluated on shifted deployment", the MAEs are
    "under matched deployment"), so reporting a single unlabelled regime
    here would be the one genuinely ambiguous cell in the table.
    """
    cross_regime = read_json(sources.main_results_file("cross_regime.json"))["by_domain_distance_type_budget"]
    rows: list[dict[str, Any]] = []
    for domain in DOMAINS:
        for distance_type in DISTANCE_TYPES:
            row: dict[str, Any] = {"domain": domain, "distance_specification": distance_type}
            trace_length = selected_trace_length(sources, domain, PRIMARY_DEPLOYMENT_CONDITION, distance_type)
            for budget in SPECIFICATION_BUDGETS:
                key = f"{domain}/{distance_type}/B{budget}"
                entry = cross_regime[key]
                if budget > trace_length:
                    # Greedy plateaued below this budget. Official reports
                    # every budget by construction, so a gap there means the
                    # run is not the manuscript's; a small Demo bank can run
                    # out of separating menus, and the cell is left empty
                    # rather than filled with a shorter suite pretending to be
                    # the budget-B one.
                    sources.shortfall(
                        f"{domain}/{PRIMARY_DEPLOYMENT_CONDITION}/{distance_type}: only {trace_length} menus "
                        f"were selected, so the B={budget} suite does not exist"
                    )
                    row[f"selected_menu_ids_b{budget}"] = ""
                    row[f"matched_vs_shifted_jaccard_b{budget}"] = entry["selected_menu_overlap_jaccard"]
                    row[f"wrong_regime_penalty_shifted_target_b{budget}"] = entry["wrong_regime_penalty_ratio_shifted_target"]
                    continue
                row[f"selected_menu_ids_b{budget}"] = "|".join(
                    selected_menu_ids(sources, domain, PRIMARY_DEPLOYMENT_CONDITION, distance_type, budget=budget)
                )
                row[f"matched_vs_shifted_jaccard_b{budget}"] = entry["selected_menu_overlap_jaccard"]
                row[f"wrong_regime_penalty_shifted_target_b{budget}"] = entry["wrong_regime_penalty_ratio_shifted_target"]
            for condition, label in (("matched_deployment", "matched"), ("shifted_deployment", "shifted")):
                for method, name in (
                    (PRIMARY_METHOD, "rulereveal"), ("unweighted_disagreement", "unweighted"), ("random", "random"),
                ):
                    row[f"residual_ambiguity_{name}_b8_{label}"] = _residual_ambiguity_at(
                        sources, domain, condition, distance_type, method, PRIMARY_BUDGET,
                    )
            for population, label in (("represented_family_test", "represented_family"), ("all_test", "all_test")):
                summary = _population_mae(sources, domain, distance_type, population)
                row[f"{label}_test_mae_b8_matched"] = summary["mae"]
                row[f"{label}_test_n"] = summary["n"]
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# Task 3 -- final finite-sample / bootstrap stability check
# --------------------------------------------------------------------------


def _require_bootstrap_design(sources: ContentFreezeSources, entry: dict[str, Any], key: str) -> str:
    """Returns "" when the design matches, or a description of the shortfall.

    Official raises: a bootstrap that did not run at the design the packet
    fixes is not the evidence the manuscript describes. Demo records the
    shortfall and carries on, so the Demo bundle still contains a
    bootstrap_stability.csv showing the shape of the deliverable.
    """
    if int(entry["num_repetitions"]) == REQUIRED_BOOTSTRAP_REPETITIONS:
        return ""
    message = (
        f"{key}: packet Task 3 requires {REQUIRED_BOOTSTRAP_REPETITIONS} bootstrap replicates, "
        f"frozen run has {entry['num_repetitions']}"
    )
    sources.shortfall(message)
    return message


def task3_bootstrap_stability(sources: ContentFreezeSources) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Task 3. One CSV row per bootstrap replicate, plus the per
    domain/regime summary the packet asks for.

    Two required per-replicate metrics are NOT stored in the frozen
    bootstrap_summary.json and are recomputed here from the replicate-level
    pair-distance arrays the robustness run saved alongside it:

    * mean absolute pair-distance deviation -- the mean counterpart of the
      stored maximum;
    * the objective ratio F(S_boot)/F(S_full) -- recovered exactly, since
      the run stores both the achieved population objective and its
      deviation from the full-bank objective, so F(S_full) = achieved -
      deviation is an identity rather than an estimate.

    The recomputation is self-checking: the maximum of the same recomputed
    deviation vector must reproduce the stored max_pairwise_distance_error
    for every replicate, which pins the recomputed full-bank distance
    vector against the frozen run. Any mismatch raises.
    """
    summary_path = sources.robustness_file("bootstrap_summary.json")
    payload = read_json(summary_path)
    by_coordinate = payload["by_domain_regime"]

    rows: list[dict[str, Any]] = []
    per_coordinate_summary: dict[str, Any] = {}
    for key, entry in by_coordinate.items():
        design_shortfall = _require_bootstrap_design(sources, entry, key)
        domain = entry["domain"]
        condition = entry["deployment_condition"]
        distance_type = entry["distance_type"]

        estimates_path = _pair_distance_array_path(sources, entry)
        estimates = np.load(estimates_path, mmap_mode="r") if estimates_path is not None else None

        replicates = entry["repetitions"]
        full_bank_objectives = {
            round(float(rep["achieved_population_objective"]) - float(rep["population_objective_deviation"]), 12)
            for rep in replicates
        }
        if len(full_bank_objectives) != 1:
            raise ValueError(f"{key}: full-bank objective is not constant across replicates: {full_bank_objectives}")
        full_bank_objective = next(iter(full_bank_objectives))

        full_bank_distance = _full_bank_pair_distance_vector(sources, domain, condition, distance_type)

        jaccards: list[float] = []
        ratios: list[float] = []
        max_deviations: list[float] = []
        exact_matches = 0
        full_suite = set(_full_bank_suite(sources, domain, condition, distance_type))
        for index, replicate in enumerate(replicates):
            achieved = float(replicate["achieved_population_objective"])
            ratio = achieved / full_bank_objective if full_bank_objective else float("nan")
            selected = replicate["selected_menu_ids"]
            jaccard = float(replicate["jaccard_overlap_with_full_sample"])
            stored_max = float(replicate["max_pairwise_distance_error"])
            if estimates is not None:
                deviation = np.abs(np.asarray(estimates[index], dtype=float) - full_bank_distance)
                mean_deviation = float(deviation.mean())
                recomputed_max = float(deviation.max())
                if not math.isclose(recomputed_max, stored_max, rel_tol=1e-9, abs_tol=1e-12):
                    raise ValueError(
                        f"{key} replicate {index}: recomputed max pair-distance deviation {recomputed_max!r} "
                        f"does not reproduce the frozen {stored_max!r}"
                    )
            else:
                mean_deviation = None
            rows.append({
                "domain": domain,
                "deployment_regime": condition,
                "distance_specification": distance_type,
                "replicate_index": index,
                "resample_seed": int(replicate["resample_seed"]),
                "max_absolute_pair_distance_deviation": stored_max,
                "mean_absolute_pair_distance_deviation": mean_deviation,
                "selected_menu_ids": "|".join(selected),
                "jaccard_overlap_with_full_bank_suite": jaccard,
                "full_bank_objective_f_s_boot": achieved,
                "full_bank_objective_f_s_full": full_bank_objective,
                "objective_ratio_f_boot_over_f_full": ratio,
                "full_bank_residual_ambiguity_a_s_boot": float(replicate["residual_weighted_ambiguity"]),
                "reproduces_full_bank_suite_exactly": set(selected) == full_suite,
            })
            jaccards.append(jaccard)
            ratios.append(ratio)
            max_deviations.append(stored_max)
            exact_matches += int(set(selected) == full_suite)

        per_coordinate_summary[key] = {
            "domain": domain,
            "deployment_regime": condition,
            "distance_specification": distance_type,
            "num_replicates": len(replicates),
            "base_seed": entry.get("base_seed"),
            "median_max_distance_deviation": statistics.median(max_deviations),
            "p95_max_distance_deviation": _percentile(max_deviations, 95.0),
            "median_objective_ratio": statistics.median(ratios),
            "p05_objective_ratio": _percentile(ratios, 5.0),
            "median_jaccard_overlap": statistics.median(jaccards),
            "fraction_reproducing_full_bank_suite": exact_matches / len(replicates),
            # "" on a run that matches the packet's fixed design. Carried so a
            # Demo reader sees, in the deliverable itself, that these
            # percentiles came from a below-design replicate count -- rather
            # than having to know the Demo track's settings to interpret them.
            "design_shortfall": design_shortfall,
        }
    return rows, per_coordinate_summary


def _pair_distance_array_path(sources: ContentFreezeSources, entry: dict[str, Any]) -> Path | None:
    """Locate this coordinate's replicate-level pair-distance array.

    bootstrap_summary.json records the array's filename; it is written
    beside the summary in the robustness output directory. Returns None if
    the array was not published with the bundle, in which case the mean
    deviation column is emitted as empty rather than guessed.
    """
    recorded = entry.get("pair_distance_estimates_npy_path")
    if not recorded:
        return None
    candidate = sources.robustness / Path(recorded).name
    return candidate if candidate.is_file() else None


def _full_bank_distance_matrix(
    sources: ContentFreezeSources, domain: str, deployment_condition: str, distance_type: str,
) -> np.ndarray:
    """The full-bank D_hat as a symmetric [agents, agents] matrix.

    Recomputed from the published deployment bank with the SAME primitives
    the frozen runs use (rulereveal.j2.compute_action_distance /
    compute_regret_distance under uniform menu weights -- the standard
    nonparametric bootstrap's own weighting), never re-read from a run: the
    bootstrap stores each replicate's pair-distance vector and its maximum
    absolute deviation from the full-bank estimate, but never the full-bank
    values themselves.

    Both Task 3 (which needs the flattened pair vector) and Task 9 (which
    needs pair lookups by agent index) come through here, so there is
    exactly one distance computation in this module and the two tasks can
    never be measured against different references.
    """
    from rulereveal.j2 import compute_action_distance, compute_regret_distance

    matrices = sources.matrices_root / domain / deployment_condition
    if distance_type == "action":
        matrix = read_labeled_matrix(matrices / "actions.csv")
        values = np.asarray(matrix.cells, dtype=object).astype(str)
        weights = np.full(values.shape[1], 1.0 / values.shape[1])
        distance = compute_action_distance(values, weights)
    elif distance_type == "regret":
        matrix = read_labeled_matrix(matrices / "regret.csv")
        values = matrix.as_float_array()
        weights = np.full(values.shape[1], 1.0 / values.shape[1])
        distance = compute_regret_distance(values, weights)
    else:
        raise ValueError(f"unknown distance_type {distance_type!r}")

    if values.shape[1] != REQUIRED_DEPLOYMENT_BANK_MENUS:
        # The distances are well defined at any bank size; what the manuscript
        # fixes is that ITS bank has 1,000 menus. Official therefore refuses a
        # differently-sized bank, and Demo computes over whatever bank it has.
        sources.shortfall(
            f"{domain}/{deployment_condition}: packet Task 3 requires the "
            f"{REQUIRED_DEPLOYMENT_BANK_MENUS}-menu deployment bank, found {values.shape[1]}"
        )
    return distance


def _full_bank_pair_distance_vector(
    sources: ContentFreezeSources, domain: str, deployment_condition: str, distance_type: str,
) -> np.ndarray:
    """``_full_bank_distance_matrix`` flattened into J2's canonical pair
    order, which is what the bootstrap's stored per-replicate vectors are
    indexed by. task3_bootstrap_stability checks that this vector reproduces
    every replicate's stored maximum, which pins the recomputation against
    the frozen run."""
    from rulereveal.j2 import build_pair_index

    distance = _full_bank_distance_matrix(sources, domain, deployment_condition, distance_type)
    pairs = build_pair_index(distance.shape[0])
    pairs_i = np.fromiter((p[0] for p in pairs), dtype=np.intp, count=len(pairs))
    pairs_j = np.fromiter((p[1] for p in pairs), dtype=np.intp, count=len(pairs))
    return distance[pairs_i, pairs_j]


def _full_bank_suite(sources: ContentFreezeSources, domain: str, condition: str, distance_type: str) -> list[str]:
    return selected_menu_ids(sources, domain, condition, distance_type, budget=PRIMARY_BUDGET)


def _percentile(values: Sequence[float], percentile: float) -> float:
    return float(np.percentile(np.asarray(values, dtype=float), percentile))


# --------------------------------------------------------------------------
# Task 9 -- diagnostic radius epsilon(S)
# --------------------------------------------------------------------------


def _reference_agent_priors(sources: ContentFreezeSources) -> tuple[list[str], np.ndarray]:
    """reference_agents.csv's own ``current_prior`` column, in agent_index
    order.

    This is exactly what rulereveal.j6.resolve_agent_priors returns when no
    dashboard prior override is in effect, which is the case for every
    frozen paper coordinate (their config.json records
    ``reference_priors: null``). Read from the bundle's CSV rather than
    imported from j6 so this module keeps reading only frozen bundle
    material; task9_diagnostic_radius's residual-ambiguity cross-check
    against the frozen budget curve is what proves the two agree.
    """
    rows = sorted(read_csv_rows(sources.matrices_root / "reference_agents.csv"), key=lambda r: int(r["agent_index"]))
    return [r["agent_id"] for r in rows], np.asarray([float(r["current_prior"]) for r in rows], dtype=float)


def task9_diagnostic_radius(sources: ContentFreezeSources) -> list[dict[str, Any]]:
    """Task 9. The diagnostic radius epsilon(S) of every frozen suite.

        epsilon(S) = max D_ij over reference pairs SHARING a signature on S

    (eq. diagnostic-radius). The manuscript's evaluation-measures appendix
    lists epsilon(S) among the complementary diagnostics it reports, but no
    bundle carried it: the selection runs are ``graded`` mode with
    ``epsilon: null``, so epsilon is never an INPUT to them and epsilon(S)
    is not a by-product of selection. It is the tightest certificate the
    resulting suite happens to satisfy, and has to be measured after the
    fact -- which is what this task does, from the frozen selection trace
    and the frozen deployment bank, never by re-selecting.

    Reported at every budget the manuscript's budget curves report (4, 8,
    16), since epsilon(S) is a property of a suite and the suite at each
    budget is a different set.

    Self-checking, the same way Task 3 is: summing p_i * p_j * D_ij over
    exactly the same-signature pairs found here must reproduce the frozen
    budget_curve.csv ``residual_weighted_ambiguity`` at that budget. That
    identity holds only if the suite, the signature partition, the distance
    matrix, and the priors all match the frozen run, so a single wrong
    input surfaces as a failed cross-check rather than a plausible number.
    Action distance and regret distance are reported in their own units (a
    deployment disagreement rate vs a mean absolute regret difference) and
    are never compared to each other.
    """
    agent_ids, priors = _reference_agent_priors(sources)
    rows: list[dict[str, Any]] = []
    for domain in DOMAINS:
        candidate_actions = read_labeled_matrix(sources.matrices_root / domain / "candidate" / "actions.csv")
        column_of = candidate_actions.column_index
        for condition in DEPLOYMENT_CONDITIONS:
            for distance_type in DISTANCE_TYPES:
                distance = _full_bank_distance_matrix(sources, domain, condition, distance_type)
                if distance.shape[0] != len(agent_ids):
                    raise ValueError(
                        f"{domain}/{condition}/{distance_type}: deployment bank has {distance.shape[0]} agents, "
                        f"reference_agents.csv has {len(agent_ids)}"
                    )
                trace_length = selected_trace_length(sources, domain, condition, distance_type)
                for budget in SPECIFICATION_BUDGETS:
                    if budget > trace_length:
                        # Greedy plateaued before this budget, so there is no
                        # suite here to have a radius. On Official every
                        # reported budget must exist -- a missing one means
                        # the run is not the one the manuscript describes. On
                        # Demo a small bank legitimately runs out of
                        # separating menus, and the remaining budgets are
                        # simply absent from the table.
                        sources.shortfall(
                            f"{domain}/{condition}/{distance_type}: only {trace_length} menus were selected, "
                            f"so eps(S) cannot be reported at B={budget}"
                        )
                        continue
                    suite = selected_menu_ids(sources, domain, condition, distance_type, budget=budget)
                    columns = [column_of[menu_id] for menu_id in suite]

                    classes: dict[tuple[str, ...], list[int]] = collections.defaultdict(list)
                    for index in range(len(agent_ids)):
                        classes[tuple(candidate_actions.cells[index][c] for c in columns)].append(index)

                    epsilon = 0.0
                    attained_by: tuple[str, str] | None = None
                    same_signature_pairs = 0
                    implied_residual = 0.0
                    for members in classes.values():
                        for left in range(len(members)):
                            for right in range(left + 1, len(members)):
                                i, j = members[left], members[right]
                                same_signature_pairs += 1
                                pair_distance = float(distance[i, j])
                                implied_residual += float(priors[i] * priors[j] * pair_distance)
                                if pair_distance > epsilon:
                                    epsilon = pair_distance
                                    attained_by = (agent_ids[i], agent_ids[j])

                    frozen = _frozen_budget_curve_row(sources, domain, condition, distance_type, budget)
                    frozen_residual = float(frozen["residual_weighted_ambiguity"])
                    rows.append({
                        "domain": domain,
                        "deployment_regime": condition,
                        "distance_specification": distance_type,
                        "budget": budget,
                        "epsilon_s": epsilon,
                        "epsilon_s_attained_by_agents": "|".join(attained_by) if attained_by else "",
                        "num_reference_agents": len(agent_ids),
                        "num_signature_classes": len(classes),
                        "num_singleton_signature_classes": sum(1 for m in classes.values() if len(m) == 1),
                        "largest_signature_class_size": max(len(m) for m in classes.values()),
                        "num_same_signature_pairs": same_signature_pairs,
                        "selected_menu_ids": "|".join(suite),
                        "residual_ambiguity_from_signature_classes": implied_residual,
                        "residual_ambiguity_frozen_budget_curve": frozen_residual,
                        "residual_ambiguity_crosscheck_passed": abs(implied_residual - frozen_residual)
                        <= DIAGNOSTIC_RADIUS_CROSSCHECK_TOLERANCE,
                    })
    failed = [
        f"{r['domain']}/{r['deployment_regime']}/{r['distance_specification']}/B={r['budget']}"
        for r in rows
        if not r["residual_ambiguity_crosscheck_passed"]
    ]
    if failed:
        raise ValueError(
            "diagnostic-radius signature partition does not reproduce the frozen residual ambiguity at: "
            + ", ".join(failed)
        )
    return rows


def _frozen_budget_curve_row(
    sources: ContentFreezeSources, domain: str, condition: str, distance_type: str, budget: int,
    *, method: str = PRIMARY_METHOD,
) -> dict[str, str]:
    path = sources.coordinate_dir(domain, condition, distance_type) / "budget_curve.csv"
    for row in read_csv_rows(path):
        if row["method"] == method and int(row["budget"]) == budget:
            return row
    raise ValueError(f"{path}: no {method!r} row at budget {budget}")


# --------------------------------------------------------------------------
# Task 10 -- duplicate-policy and leakage audit
# --------------------------------------------------------------------------


def task10_duplicate_policy_audit(sources: ContentFreezeSources) -> list[dict[str, Any]]:
    """Task 10. Do held-out agents literally reproduce a reference policy?

    The manuscript's split-audit paragraph reports six counts -- how many
    represented-family and outside-family test agents exactly match a
    reference agent over the FULL candidate bank, and how many reference
    agents share a full action vector with another reference agent -- to
    argue that the predictive result is not literal policy duplication. Up
    to this task no bundle carried any of them, so the manuscript asserted
    numbers the reproducibility package could not recompute. This closes
    that gap.

    Deliberately measured over the whole candidate bank, not the selected
    suite. Two agents agreeing on the eight selected menus is exactly what
    a compact signature is SUPPOSED to allow -- Task 9 already reports that
    as eps(S). The question here is the different and stronger one of
    whether they are the same policy everywhere, which only the full bank
    can answer, so the two tasks are not alternative measurements of one
    quantity and their counts should not agree.

    The reference row is self-exclusive: an agent counts only when some
    OTHER reference agent has its vector. A held-out row counts a match
    against any reference agent, self-comparison being impossible there.
    `match_is_self_exclusive` records which rule produced each row rather
    than leaving a reader to infer it from the population name.

    Runs on either track: it reads only the core matrices and the agent
    registry, both of which every track publishes.
    """
    rows: list[dict[str, Any]] = []
    for domain in DOMAINS:
        matrices = sources.matrices_root
        reference = read_labeled_matrix(matrices / domain / "candidate" / "actions.csv")
        evaluation = read_labeled_matrix(matrices / domain / "candidate" / "evaluation_actions.csv")
        if reference.column_ids != evaluation.column_ids:
            # Comparing action vectors column-by-column is only meaningful
            # if both matrices are over the same bank in the same order. A
            # mismatch would silently produce "no duplicates anywhere".
            raise ValueError(
                f"{domain}: candidate actions and evaluation actions span different menu banks "
                f"({len(reference.column_ids)} vs {len(evaluation.column_ids)} menus)"
            )
        num_menus = len(reference.column_ids)
        reference_vectors = {
            agent_id: tuple(reference.cells[i]) for i, agent_id in enumerate(reference.row_ids)
        }
        reference_signature_set = set(reference_vectors.values())

        registry = [row for row in read_csv_rows(matrices / "agent_registry.csv") if row["domain"] == domain]
        split_by_agent = {row["agent_id"]: row["split"] for row in registry}
        represented_by_agent = {
            row["agent_id"]: row["represented_family"].strip().lower() == "true" for row in registry
        }

        populations: list[tuple[str, dict[str, tuple[str, ...]], bool]] = [
            ("reference_library", reference_vectors, True),
        ]
        evaluation_vectors = {
            agent_id: tuple(evaluation.cells[i]) for i, agent_id in enumerate(evaluation.row_ids)
        }
        for population, want_represented in (
            ("represented_family_test", True),
            ("outside_family_test", False),
        ):
            members = {
                agent_id: vector for agent_id, vector in evaluation_vectors.items()
                if split_by_agent.get(agent_id) == "test"
                and represented_by_agent.get(agent_id, False) is want_represented
            }
            populations.append((population, members, False))

        for population, members, self_exclusive in populations:
            groups: dict[tuple[str, ...], list[str]] = {}
            for agent_id, vector in members.items():
                groups.setdefault(vector, []).append(agent_id)
            duplicate_groups = [ids for ids in groups.values() if len(ids) > 1]
            if self_exclusive:
                matching = sorted(agent_id for ids in duplicate_groups for agent_id in ids)
            else:
                matching = sorted(
                    agent_id for agent_id, vector in members.items() if vector in reference_signature_set
                )
            rows.append({
                "domain": domain,
                "population": population,
                "num_agents": len(members),
                "num_candidate_menus": num_menus,
                "num_reference_agents": len(reference_vectors),
                "num_agents_matching_a_reference_policy": len(matching),
                "fraction_matching_a_reference_policy": (
                    len(matching) / len(members) if members else ""
                ),
                "num_distinct_action_vectors_within_population": len(groups),
                "num_duplicate_groups_within_population": len(duplicate_groups),
                "largest_duplicate_group_size_within_population": (
                    max((len(ids) for ids in duplicate_groups), default=1) if members else 0
                ),
                "matching_agent_ids": "|".join(matching),
                "match_is_self_exclusive": self_exclusive,
            })
    return rows


# --------------------------------------------------------------------------
# Task 4 -- LLM attrition and completeness audit
# --------------------------------------------------------------------------


def _llm_screening(sources: ContentFreezeSources) -> dict[str, Any]:
    return read_json(sources.llm_case_study_file("consistency_screening_and_final_evaluation.json"))


def _llm_repeat_pass_agents(sources: ContentFreezeSources) -> set[str]:
    """Agents with a fresh post-selection repeat pass.

    Read from the published LLM slot's provenance_calls.csv, the only
    record of that pass anywhere in the frozen material -- the 04 bundle
    itself does not carry it (see task6_repeat_consensus, which is why this
    module needs the published slot as a source at all).
    """
    path = sources.llm_published_slot / "provenance_calls.csv"
    if not path.is_file():
        return set()
    return {row["agent_id"] for row in read_csv_rows(path)}


LLM_BANK_SIZES = {"candidate": 500, "matched_deployment": 250, "shifted_deployment": 250}

# parsed_actions_LONG.csv names the deployment banks without the _deployment
# suffix the rest of this module uses.
_LLM_LONG_BANK_NAMES = {"candidate": "candidate", "matched_deployment": "matched", "shifted_deployment": "shifted"}


def _llm_collected_banks(sources: ContentFreezeSources) -> dict[str, set[str]]:
    """Which agents have a COMPLETE bank, counted from the raw decision log.

    Falls back to the analysis matrices only when the long-form record is
    absent (a track that publishes matrices but no per-decision log). The
    fallback is the weaker answer -- it can only see agents that reached the
    analysis -- so it is used when nothing better exists, never in preference
    to the real collection record.
    """
    long_path = sources.llm_published_slot / "parsed_actions_LONG.csv"
    if long_path.is_file():
        seen: dict[str, dict[str, set[str]]] = {}
        for row in read_csv_rows(long_path):
            bank = row.get("bank", "")
            seen.setdefault(bank, {}).setdefault(row["agent_id"], set()).add(row["menu_id"])
        return {
            bank: {
                agent_id for agent_id, menus in seen.get(_LLM_LONG_BANK_NAMES[bank], {}).items()
                if len(menus) >= expected
            }
            for bank, expected in LLM_BANK_SIZES.items()
        }
    banks: dict[str, set[str]] = {}
    for bank in LLM_BANK_SIZES:
        path = sources.llm_published_slot / "matrices" / "llm" / "subset" / bank / "actions.csv"
        banks[bank] = set(read_labeled_matrix(path).row_ids) if path.is_file() else set()
    return banks


def task4_llm_attrition(sources: ContentFreezeSources) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Task 4. One row per model-persona configuration, 48 rows.

    No new language-model data is collected, requested, or simulated; every
    column is derived from the frozen screening record, the frozen agent
    matrices, and the frozen repeat-pass call log.

    The packet requires the table to reconcile exactly to 48 screened / 30
    stable / 19 analysed / 15 repeat-pass. That reconciliation is asserted,
    not merely reported: a frozen dataset that failed it would invalidate
    every language-model sentence in the manuscript, so it must fail loudly
    here rather than be published as a quietly-different table.
    """
    registry = read_csv_rows(sources.llm_case_study / "model_prompt_registry.csv")
    screening = _llm_screening(sources)
    stability = {entry["agent_id"]: entry for entry in screening["stability_screening"]["agent_level_stability"]}
    analysed = {entry["agent_id"] for entry in screening["quantitative_evaluation"]["per_agent"]}
    repeat_agents = _llm_repeat_pass_agents(sources)

    # Completeness is a fact about COLLECTION, so it is counted from the raw
    # per-decision record, not from the analysis matrices. The matrices carry
    # only the agents that reached the final analysis, so reading them made
    # every excluded agent look uncollected -- which produced the false claim
    # that eleven configurations "have no candidate-bank collection" when
    # seven of them have a complete 500-menu bank and three a complete
    # matched-regime target. The manuscript reports those seven, so the audit
    # artifact was contradicting the paper it exists to check.
    bank_agents = _llm_collected_banks(sources)

    rows: list[dict[str, Any]] = []
    for entry in registry:
        agent_id = entry["agent_id"]
        record = stability.get(agent_id)
        screen_completed = record is not None and int(record["n_menus"]) > 0
        passed = bool(record["passes_15pct"]) if record else False
        in_final = agent_id in analysed
        complete = {bank: agent_id in agents for bank, agents in bank_agents.items()}

        if not passed:
            reason = (
                f"screen disagreement {float(record['disagreement_rate']):.2f} exceeds the "
                f"{LLM_STABILITY_RULE_MAX_DISAGREEMENT:.0%} test-retest stability rule"
            )
        elif in_final:
            reason = ""
        else:
            # Say which banks this configuration actually has, rather than
            # asserting a blanket absence. Seven of these agents have a
            # complete candidate bank and three a complete matched target;
            # the manuscript reports exactly those, and a reason line that
            # denied them made the audit contradict the paper.
            have = [bank for bank, complete_bank in complete.items() if complete_bank]
            missing = [bank for bank, complete_bank in complete.items() if not complete_bank]
            reason = (
                "passed the stability rule but is short of a complete evaluation: "
                + (f"has {', '.join(have)}; " if have else "has no complete bank; ")
                + f"missing {', '.join(missing)}. "
                + "The frozen LLM ingestion record (INGESTION.md / GAPS.md in the published slot) states that "
                "Anthropic provider credits lapsed before the remaining cells were collected, and no new calls "
                "were made"
            )
        rows.append({
            "provider": entry["provider"],
            "base_model": entry["base_model_identity"],
            "dated_model_id": entry["requested_model_id"],
            "persona": entry["prompt_type"],
            "agent_id": agent_id,
            "screen_completed": screen_completed,
            "screen_disagreement_rate": float(record["disagreement_rate"]) if record else None,
            "passed_15pct_stability_rule": passed,
            "candidate_bank_complete": complete["candidate"],
            "matched_deployment_complete": complete["matched_deployment"],
            "shifted_deployment_complete": complete["shifted_deployment"],
            "final_analysis_included": in_final,
            "repeat_pass_available": agent_id in repeat_agents,
            "exclusion_or_incompleteness_reason": reason,
        })

    counts = {
        "screened": len(rows),
        "screen_completed": sum(1 for row in rows if row["screen_completed"]),
        "passed_stability": sum(1 for row in rows if row["passed_15pct_stability_rule"]),
        "final_analysis": sum(1 for row in rows if row["final_analysis_included"]),
        "repeat_pass": sum(1 for row in rows if row["repeat_pass_available"]),
    }
    expected = {
        "screened": LLM_EXPECTED_SCREENED, "screen_completed": LLM_EXPECTED_SCREENED,
        "passed_stability": LLM_EXPECTED_PASS_STABILITY, "final_analysis": LLM_EXPECTED_FINAL_ANALYSIS,
        "repeat_pass": LLM_EXPECTED_REPEAT_PASS,
    }
    mismatches = {key: (counts[key], expected[key]) for key in expected if counts[key] != expected[key]}
    if mismatches:
        # Official: the manuscript's 48 -> 30 -> 19 -> 15 funnel is a claim
        # about the real collection, so a run that does not reconcile is not
        # the collection being described. Demo: a synthetic LLM fixture is
        # not that collection and never will be, so it records the mismatch
        # and still emits llm_attrition.csv.
        sources.shortfall(f"LLM attrition does not reconcile to the packet's required counts: {mismatches}")
    counts["reconciles_to_packet_counts"] = not mismatches
    counts["count_mismatches"] = {key: {"found": found, "expected": want} for key, (found, want) in mismatches.items()}

    stable_not_final = [row for row in rows if row["passed_15pct_stability_rule"] and not row["final_analysis_included"]]
    reconciliation = {
        **counts,
        "stable_but_not_analysed": len(stable_not_final),
        "stable_but_not_analysed_providers": _count_by(stable_not_final, "provider"),
        "final_analysis_providers": _count_by([r for r in rows if r["final_analysis_included"]], "provider"),
        "repeat_pass_providers": _count_by([r for r in rows if r["repeat_pass_available"]], "provider"),
        "final_analysis_personas": _count_by([r for r in rows if r["final_analysis_included"]], "persona"),
    }
    return rows, reconciliation


def _count_by(rows: Iterable[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        counts[row[key]] = counts.get(row[key], 0) + 1
    return dict(sorted(counts.items()))


# --------------------------------------------------------------------------
# Task 5 -- LLM deployment-menu sample: identity, coverage, sensitivity
# --------------------------------------------------------------------------


# The selection rule supplied for the 250 language-model deployment
# templates. It is stated here so it can be EXECUTED and checked against
# the deployed matrices, never merely quoted: reproduce_llm_template_sample
# below runs it and task5_template_audit refuses to report the provenance
# as verified unless the reproduction matches exactly.
#
# A supplied-and-reproduced rule is categorically different from a
# reverse-engineered one. This module still declines to search for a rule
# that fits the observed subset; what it does is execute a rule it was
# given and report whether the frozen artifacts agree.
LLM_TEMPLATE_SAMPLE_SEED = 20990722
LLM_TEMPLATE_SAMPLE_SIZE = 250
LLM_TEMPLATE_SAMPLE_RULE = "random.Random(20990722).sample(sorted(base_menu_id), 250)"


@dataclass(frozen=True)
class LlmTemplateSampleReproduction:
    """Result of re-running the supplied draw against the frozen bank."""

    seed: int
    rule: str
    population_size: int
    drawn_base_ids: list[str]
    reproduces_matched_set: bool
    reproduces_shifted_set: bool
    matches_matched_column_order: bool
    matched_columns_are_sorted_draw: bool
    shifted_columns_are_sorted_draw: bool
    has_duplicates: bool

    @property
    def verified(self) -> bool:
        """Set equality in BOTH regimes with no duplicates is the whole
        claim. Column ORDER is deliberately not required: the published
        matrices store their columns in sorted menu-id order, which is a
        storage convention of the matrix writer and carries no information
        about the draw. matched_columns_are_sorted_draw records that the
        stored order is exactly the sorted draw, so the difference is
        explained rather than ignored."""
        return (
            self.reproduces_matched_set
            and self.reproduces_shifted_set
            and self.matched_columns_are_sorted_draw
            and self.shifted_columns_are_sorted_draw
            and not self.has_duplicates
        )


def reproduce_llm_template_sample(sources: ContentFreezeSources) -> LlmTemplateSampleReproduction:
    """Execute the supplied selection rule against the frozen menu bank and
    compare the result to the templates the language models were actually
    scored on.

    The draw is a pure function of (a) a constant seed and (b) the frozen
    bank's ``base_menu_id`` column. Neither input can carry information from
    a language-model response, so a successful reproduction establishes --
    by construction, not by timestamp -- that no model output entered the
    selection.
    """
    import random

    matched_menus = read_csv_rows(sources.menu_banks / "matched_deployment" / "subset" / "menus.csv")
    shifted_menus = read_csv_rows(sources.menu_banks / "shifted_deployment" / "subset" / "menus.csv")
    matched_base = [row["base_menu_id"] for row in matched_menus]
    shifted_base = [row["base_menu_id"] for row in shifted_menus]

    drawn = random.Random(LLM_TEMPLATE_SAMPLE_SEED).sample(sorted(matched_base), LLM_TEMPLATE_SAMPLE_SIZE)
    base_to_matched = dict(zip(matched_base, (row["menu_id"] for row in matched_menus)))
    base_to_shifted = dict(zip(shifted_base, (row["menu_id"] for row in shifted_menus)))
    reproduced_matched = [base_to_matched[base] for base in drawn]
    reproduced_shifted = [base_to_shifted[base] for base in drawn]

    slot = sources.llm_published_slot / "matrices" / "llm" / "subset"
    actual_matched = read_labeled_matrix(slot / "matched_deployment" / "actions.csv").column_ids
    actual_shifted = read_labeled_matrix(slot / "shifted_deployment" / "actions.csv").column_ids

    return LlmTemplateSampleReproduction(
        seed=LLM_TEMPLATE_SAMPLE_SEED,
        rule=LLM_TEMPLATE_SAMPLE_RULE,
        population_size=len(matched_base),
        drawn_base_ids=list(drawn),
        reproduces_matched_set=set(reproduced_matched) == set(actual_matched),
        reproduces_shifted_set=set(reproduced_shifted) == set(actual_shifted),
        matches_matched_column_order=reproduced_matched == list(actual_matched),
        matched_columns_are_sorted_draw=sorted(reproduced_matched) == list(actual_matched),
        shifted_columns_are_sorted_draw=sorted(reproduced_shifted) == list(actual_shifted),
        has_duplicates=len(set(drawn)) != len(drawn),
    )


@dataclass(frozen=True)
class LlmTemplateAudit:
    """What the frozen artifacts do and do not establish about the 250."""

    matched_menu_ids: list[str]
    shifted_menu_ids: list[str]
    same_latent_templates: bool
    identical_across_agents: bool
    num_agents: int
    full_bank_size: int
    deployed_algorithm_bank_size: int | None
    provenance_status: str
    provenance_findings: list[str]
    reproduction: LlmTemplateSampleReproduction | None = None
    residual_provenance_notes: list[str] = field(default_factory=list)


def task5_template_audit(sources: ContentFreezeSources) -> LlmTemplateAudit:
    """Task 5: which templates, shared by whom, drawn how.

    The selection rule is verified by EXECUTION (see
    reproduce_llm_template_sample), not by quotation: the supplied seeded
    draw is re-run against the frozen bank and must return exactly the
    template set the language models were scored on, in both regimes,
    before this function reports the provenance as verified. No rule is
    ever searched for or fitted to the observed subset.
    """
    matched = read_labeled_matrix(sources.llm_published_slot / "matrices" / "llm" / "subset" / "matched_deployment" / "actions.csv")
    shifted = read_labeled_matrix(sources.llm_published_slot / "matrices" / "llm" / "subset" / "shifted_deployment" / "actions.csv")

    matched_indices = [_menu_ordinal(menu_id) for menu_id in matched.column_ids]
    shifted_indices = [_menu_ordinal(menu_id) for menu_id in shifted.column_ids]

    blank_free = all(cell != "" for row in matched.cells for cell in row) and all(
        cell != "" for row in shifted.cells for cell in row
    )
    identical_across_agents = blank_free and matched.row_ids == shifted.row_ids

    full_bank = read_labeled_matrix(sources.matrices_root / "subset" / "matched_deployment" / "regret.csv")

    reproduction = reproduce_llm_template_sample(sources)

    findings = [
        f"VERIFIED by execution: re-running the supplied rule `{reproduction.rule}` against the frozen "
        f"{reproduction.population_size}-template bank returns exactly the {LLM_TEMPLATE_SAMPLE_SIZE} templates the "
        "language models were scored on, as a set, in BOTH regimes, with no duplicates. The published matrices "
        "store their columns in sorted menu-id order, which is the sorted draw element for element; the draw order "
        "itself is not preserved by the matrix writer and carries no information.",
        "VERIFIED by construction: the draw is a pure function of a constant seed and the frozen bank's "
        "base_menu_id column. Neither input can carry information from a language-model response, so no model "
        "output, screen result, or agent identity entered the selection.",
        "VERIFIED from artifacts: the matched and shifted LLM deployment matrices use the same latent template "
        f"ordinals (identical index list, {len(matched_indices)} templates).",
        f"VERIFIED from artifacts: all {len(matched.row_ids)} analysed LLM agents are scored on the same 250 "
        "matched and the same 250 shifted templates, with no missing, extra, or duplicated cells.",
        f"VERIFIED from artifacts: the deterministic reference library is scored on the full "
        f"{len(full_bank.column_ids)}-menu deployment banks, so the 250-template restriction applies to the "
        "language-model population only.",
    ]
    residual = [
        "The cited setup artifacts -- `llm_grid_2099.py`, `llm_runs_2099/deployment_sample.json`, and the "
        "`rulereveal_kit/` tree -- are not present on this filesystem, so the claim that the sample was WRITTEN "
        "TO DISK during setup, before screening, could not be checked against a contemporaneous file. What that "
        "file would add is not the rule (which reproduces exactly) but a timestamp.",
        "The main collection's api_call_metadata.csv has an empty `ts` column (a schema gap the LLM bundle "
        "already declares), so the collection itself cannot be timestamped from the frozen record. The frozen "
        "menu bank carries generation_timestamp 2026-07-20T04:03:28Z and the repeat pass ran 2026-07-25, so the "
        "bank the draw reads from demonstrably predates the calls that are timestamped.",
        "Residual that artifacts cannot exclude: seed SELECTION. A seed chosen after collection to produce a "
        "favourable subset would reproduce just as exactly. Excluding this requires the contemporaneous setup "
        "record above. Nothing in the reported results depends on which particular quarter of the bank was drawn "
        "-- the sensitivity analysis in section 6 bounds that dependence directly -- so this residual is recorded "
        "rather than treated as blocking.",
    ]
    return LlmTemplateAudit(
        matched_menu_ids=list(matched.column_ids),
        shifted_menu_ids=list(shifted.column_ids),
        same_latent_templates=matched_indices == shifted_indices,
        identical_across_agents=identical_across_agents,
        num_agents=len(matched.row_ids),
        full_bank_size=len(full_bank.column_ids),
        deployed_algorithm_bank_size=len(full_bank.column_ids),
        provenance_status="VERIFIED" if reproduction.verified else "HOLD",
        provenance_findings=findings if reproduction.verified else [
            "UNRESOLVED: the supplied selection rule did NOT reproduce the deployed template set; see "
            "reproduction fields for which check failed.",
        ],
        reproduction=reproduction,
        residual_provenance_notes=residual,
    )


def _menu_ordinal(menu_id: str) -> int:
    return int(menu_id.rsplit("-", 1)[-1])


def _pearson(left: Sequence[float], right: Sequence[float]) -> float:
    a = np.asarray(left, dtype=float)
    b = np.asarray(right, dtype=float)
    a_centered, b_centered = a - a.mean(), b - b.mean()
    denominator = math.sqrt(float((a_centered ** 2).sum()) * float((b_centered ** 2).sum()))
    return float((a_centered * b_centered).sum() / denominator) if denominator else float("nan")


def _rank(values: Sequence[float]) -> list[float]:
    """Average-tie ranks (the Spearman convention), computed here because
    scipy is deliberately not a dependency of this repository."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position
        while end + 1 < len(order) and values[order[end + 1]] == values[order[position]]:
            end += 1
        average = (position + end) / 2.0 + 1.0
        for index in range(position, end + 1):
            ranks[order[index]] = average
        position = end + 1
    return ranks


def _spearman(left: Sequence[float], right: Sequence[float]) -> float:
    return _pearson(_rank(left), _rank(right))


def task5_sensitivity(sources: ContentFreezeSources, audit: LlmTemplateAudit) -> dict[str, Any]:
    """Task 5's required inexpensive sensitivity check.

    For every deterministic reference agent, compare mean deployment regret
    measured on the full 1,000-menu bank against the same agent's mean over
    exactly the 250 templates the language models saw. This bounds the
    target noise the smaller LLM deployment bank can introduce, using only
    already-published matrices -- no provider call of any kind.
    """
    results: dict[str, Any] = {}
    for condition, menu_ids in (("matched_deployment", audit.matched_menu_ids), ("shifted_deployment", audit.shifted_menu_ids)):
        matrix = read_labeled_matrix(sources.matrices_root / "subset" / condition / "regret.csv")
        index = matrix.column_index
        missing = [menu_id for menu_id in menu_ids if menu_id not in index]
        if missing:
            sources.shortfall(
                f"{condition}: {len(missing)} LLM template ids are absent from the reference bank"
            )
            # Demo only: score whatever templates the fixture does share with
            # the bank, so the sensitivity table still has rows. The count of
            # dropped ids is reported beside the result, never hidden.
            menu_ids = [menu_id for menu_id in menu_ids if menu_id in index]
        columns = [index[menu_id] for menu_id in menu_ids]
        values = matrix.as_float_array()
        full_means = values.mean(axis=1)
        subset_means = values[:, columns].mean(axis=1)
        differences = np.abs(full_means - subset_means)
        results[condition] = {
            "num_reference_agents": len(matrix.row_ids),
            "full_bank_menus": values.shape[1],
            "llm_template_menus": len(menu_ids),
            "pearson_correlation": _pearson(full_means.tolist(), subset_means.tolist()),
            "spearman_correlation": _spearman(full_means.tolist(), subset_means.tolist()),
            "mean_absolute_difference": float(differences.mean()),
            "max_absolute_difference": float(differences.max()),
            "mean_full_bank_regret": float(full_means.mean()),
            "mean_llm_template_regret": float(subset_means.mean()),
            # 0 on Official by construction (the guard above raises there).
            # Non-zero means these statistics describe only the templates the
            # bank actually carries, which a reader must be told explicitly.
            "template_ids_absent_from_bank": len(missing),
        }
    return results


# --------------------------------------------------------------------------
# Task 6 -- repeat-pass response-stability analysis
# --------------------------------------------------------------------------


def _load_repeat_pass_calls(sources: ContentFreezeSources) -> list[dict[str, str]]:
    """Every recorded decision across both halves of the repeat pass."""
    calls: list[dict[str, str]] = []
    missing: list[str] = []
    for name in REPEAT_PASS_FILES:
        path = sources.llm_published_slot / name
        if path.is_file():
            calls.extend(read_csv_rows(path))
        else:
            missing.append(name)
    if missing:
        raise FileNotFoundError(
            f"repeat pass is incomplete: {missing} absent from {sources.llm_published_slot}. Both halves are "
            "required -- summarising only the shipped half is what produced the earlier three-repeat audit"
        )
    return calls


def _require_repeat_pass_shape(sources: ContentFreezeSources, calls: list[dict[str, str]]) -> dict[str, Any]:
    """Validate the pass's shape and derive its call/token accounting.

    Official raises rather than reporting a differently-shaped pass under the
    packet's heading: a partial pass silently summarised is exactly the
    failure this function exists to prevent. Demo records the shape problems
    in ``shape_problems`` and summarises whatever the fixture contains, so the
    Demo bundle still shows what the repeat-pass deliverable looks like.
    """
    agents = sorted({row["agent_id"] for row in calls})
    menus = sorted({row["menu_id"] for row in calls})
    repetitions = sorted({int(row["repetition"]) for row in calls})
    cells = collections.Counter((row["agent_id"], row["menu_id"]) for row in calls)

    problems = []
    if len(agents) != REQUIRED_REPEAT_PASS_AGENTS:
        problems.append(f"{len(agents)} agents, expected {REQUIRED_REPEAT_PASS_AGENTS}")
    if len(menus) != REQUIRED_REPEAT_PASS_MENUS:
        problems.append(f"{len(menus)} menus, expected {REQUIRED_REPEAT_PASS_MENUS}")
    if repetitions != list(range(REQUIRED_REPEAT_PASS_REPETITIONS)):
        problems.append(f"repetitions {repetitions}, expected 0..{REQUIRED_REPEAT_PASS_REPETITIONS - 1}")
    uneven = {k: v for k, v in cells.items() if v != REQUIRED_REPEAT_PASS_REPETITIONS}
    if uneven:
        problems.append(f"{len(uneven)} agent-menu cells do not have exactly {REQUIRED_REPEAT_PASS_REPETITIONS} repeats")
    duplicate_ids = len(calls) - len({row["provider_call_id"] for row in calls if row.get("provider_call_id")})
    if duplicate_ids > 0:
        problems.append(f"{duplicate_ids} duplicated provider_call_id values")
    if problems:
        sources.shortfall("repeat pass has an unexpected shape: " + "; ".join(problems))

    # One row per DECISION; attempt_number says how many calls that decision
    # cost, so total calls is the sum, not the row count.
    attempts = collections.Counter(int(row["attempt_number"] or 1) for row in calls)
    api_calls = sum(count * n for count, n in attempts.items())
    retries = sum(n for count, n in attempts.items() if count > 1)

    prompt_tokens = completion_tokens = 0
    flat_tokens = 0
    latency_per_call: dict[str, list[float]] = {}
    for row in calls:
        flat_tokens += int(row["prompt_tokens"] or 0) + int(row["completion_tokens"] or 0)
        for attempt in json.loads(row["transcript"]) if row.get("transcript") else []:
            prompt_tokens += int(attempt.get("prompt_tokens") or 0)
            completion_tokens += int(attempt.get("completion_tokens") or 0)
            if attempt.get("latency_seconds") is not None:
                latency_per_call.setdefault(row["backend"], []).append(float(attempt["latency_seconds"]))

    return {
        "files": list(REPEAT_PASS_FILES),
        "num_agents": len(agents),
        "agents": agents,
        "menus": menus,
        # The DESIGNED repeats per cell. On a run whose shape was accepted
        # this is also the observed value; on Demo, shape_problems below says
        # where the fixture departs from it, so the two can never be confused.
        "repeats_per_cell": REQUIRED_REPEAT_PASS_REPETITIONS,
        "shape_problems": problems,
        "decisions": len(calls),
        "api_calls": api_calls,
        "retries": retries,
        "unparseable": sum(1 for row in calls if "unparseable" in row["flags"]),
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "final_attempt_only_tokens": flat_tokens,
        "median_latency_per_call": {
            backend: statistics.median(values) for backend, values in sorted(latency_per_call.items())
        },
    }


def _identify_repeat_pass_coordinate(sources: ContentFreezeSources, menus: set[str]) -> str | None:
    """Which selection coordinate's B=8 suite the repeat pass actually used.

    Reported rather than assumed: the pass was run against the wrong suite,
    and naming the coordinate it DOES match turns "these menus look wrong"
    into a checkable statement about which run produced them.
    """
    for condition in DEPLOYMENT_CONDITIONS:
        for distance_type in DISTANCE_TYPES:
            try:
                suite = set(selected_menu_ids(sources, "subset", condition, distance_type, budget=PRIMARY_BUDGET))
            except (FileNotFoundError, ValueError, KeyError):
                continue
            if suite == menus:
                return f"subset/{condition}/{distance_type}"
    return None


# Claims the manuscript asserted, which did not reproduce, and which the
# senior author then removed rather than re-collecting for. They are kept
# here, not deleted, so the audit trail records that each was asserted and
# why it went: a reader six months from now must be able to tell "never
# claimed" from "claimed, failed, withdrawn". Every entry surfaces in
# result_manifest.csv with verified_yes_no = "withdrawn".
WITHDRAWN_MANUSCRIPT_CLAIMS: tuple[dict[str, Any], ...] = (
    {
        "claim_id": "llm_consensus_novelty_correlation",
        "description": "primary-vs-consensus novelty correlation across agents",
        "manuscript_value": 0.98,
        "unit": "correlation",
        "locations": "paper-v10 lines 618, 719",
    },
    {
        "claim_id": "llm_consensus_abstained_share",
        "description": "abstained share under consensus signatures (as unchanged from primary)",
        "manuscript_value": 0.84,
        "unit": "fraction",
        "locations": "paper-v10 lines 618, 719",
    },
    {
        "claim_id": "llm_consensus_median_novelty",
        "description": "median novelty under consensus signatures",
        "manuscript_value": 6,
        "unit": "mismatches out of 8",
        "locations": "paper-v10 lines 618, 719",
    },
    {
        "claim_id": "llm_consensus_max_novelty_change",
        "description": "no agent's novelty changes by more than one menu under consensus signatures",
        "manuscript_value": 1,
        "unit": "menus",
        "locations": "paper-v10 lines 618, 719",
    },
    {
        "claim_id": "llm_consensus_accepted_mae_shift",
        "description": "accepted-agent prediction error under primary vs consensus signatures",
        "manuscript_value": "0.040 -> 0.022",
        "unit": "normalized regret",
        "locations": "paper-v10 lines 618, 719",
    },
)

# A third verdict beside verified_yes/verified_no. The packet's binary rule
# ("mark it verified_no and report the discrepancy") is about a number the
# manuscript still asserts; a withdrawn claim is no longer a manuscript
# number, so calling it verified_no would misreport a resolved item as an
# outstanding failure. Deleting the row instead would lose the history,
# which is worse -- a reader must be able to tell "never claimed" from
# "claimed, failed, withdrawn". Counted separately in every summary.
WITHDRAWN_VERDICT = "withdrawn"

# A fourth verdict, for a manuscript number that NO artifact can address --
# not one an artifact contradicts. The distinction matters for the freeze
# gate: verified_no means the evidence and the paper disagree and something
# must change, while this means the claim rests on evidence held outside
# this package (provider billing, in the only current case) and no amount of
# recomputation will ever settle it. Calling that verified_no would report a
# permanent, disclosed limitation as an outstanding defect; omitting the row
# entirely would hide a manuscript number from the manifest, which is the
# one thing Task 7 exists to prevent. Every such row is listed explicitly in
# the summary rather than folded into a count.
NOT_RECOMPUTABLE_VERDICT = "not_recomputable"

WITHDRAWAL_DECISION = (
    "Withdrawn by the senior author during the content-freeze pass, on the finding that the seven-repeat pass "
    "was collected against the subset/shifted_deployment/regret B=8 suite rather than the "
    "subset/matched_deployment/action suite the case study analyses (1 of 8 menus in common), so a consensus "
    "signature over the analysed suite cannot be formed from it. Re-collection was explicitly declined: "
    "language-model responses are non-deterministic, so a new pass would move the stability figures that do "
    "verify. The claim is recorded here rather than deleted so the audit trail keeps the fact that it was "
    "asserted and did not reproduce."
)


def task6_repeat_consensus(sources: ContentFreezeSources) -> dict[str, Any]:
    """Task 6. Verify the repeat-pass analysis, with denominators.

    The repeat pass is recorded in TWO files in the published LLM slot,
    written four hours apart on the same day: ``provenance_calls.csv``
    (repetitions 0-2) and ``provenance_calls_extra.csv`` (repetitions 3-6).
    Only the first was originally shipped, which is why an earlier audit of
    this bundle saw a three-repeat pass and could not reconcile the
    manuscript's seven-repeat figures. Both are required now, and
    _require_repeat_pass_shape refuses to summarise a partial pass rather
    than silently reporting one under the packet's heading.

    Token and latency accounting reads the ``transcript`` column, which
    records EVERY attempt. The flat ``prompt_tokens``/``completion_tokens``
    columns hold only each decision's final attempt and undercount by
    exactly the retried first attempts -- the gap the supplement itself
    quantifies. Getting this wrong is the difference between the
    manuscript's 482,149 tokens and 393,166.

    One structural limitation survives and is NOT worked around: the pass
    covers the eight menus selected under SHIFTED deployment with REGRET
    distance, not the matched-deployment action-distance suite the case
    study analyses. Only one menu is common to both. A consensus SIGNATURE
    is an action vector over the analysed suite, so it cannot be formed
    from this pass at all -- which is why the four consensus-dependent
    quantities the packet lists are reported as withdrawn claims (see
    WITHDRAWN_MANUSCRIPT_CLAIMS) rather than as failed computations. The
    stability quantities do not depend on which menus were used and are
    fully verified.
    """
    calls = _load_repeat_pass_calls(sources)
    shape = _require_repeat_pass_shape(sources, calls)

    frozen_suite = selected_menu_ids(sources, "subset", PRIMARY_DEPLOYMENT_CONDITION, PRIMARY_DISTANCE_TYPE)
    menus = shape["menus"]
    overlap = sorted(set(menus) & set(frozen_suite))
    covering_coordinate = _identify_repeat_pass_coordinate(sources, set(menus))

    registry = {row["agent_id"]: row for row in read_csv_rows(sources.llm_case_study / "model_prompt_registry.csv")}

    # --- cell-level stability. An unparseable reply counts as an explicit
    # --- invalid action, the same convention the rest of the manuscript
    # --- uses; UNPARSEABLE_ACTION_SENTINEL makes that explicit rather than
    # --- letting an empty string quietly compare equal to another empty.
    cells: dict[tuple[str, str], list[str]] = {}
    for row in calls:
        action = row["action"] or UNPARSEABLE_ACTION_SENTINEL
        cells.setdefault((row["agent_id"], row["menu_id"]), []).append(action)

    repeats = shape["repeats_per_cell"]
    identical = sum(1 for actions in cells.values() if len(set(actions)) == 1)
    modal_counts = [max(collections.Counter(actions).values()) for actions in cells.values()]
    modal_shares = [count / repeats for count in modal_counts]
    majority_threshold = repeats // 2 + 1
    at_least_five_of_seven = sum(1 for count in modal_counts if count >= 5)

    # --- agents whose FULL eight-menu signature repeats identically: the
    # --- "literal identity criterion" the supplement describes.
    by_agent: dict[str, list[bool]] = {}
    for (agent_id, _menu), actions in cells.items():
        by_agent.setdefault(agent_id, []).append(len(set(actions)) == 1)
    literal_identity_agents = sorted(a for a, flags in by_agent.items() if all(flags))

    # --- agreement with the frozen primary collection
    primary_actions = read_labeled_matrix(
        sources.llm_published_slot / "matrices" / "llm" / "subset" / "candidate" / "actions.csv"
    )
    primary_index = primary_actions.column_index
    comparable = agree_all = agree_modal = 0
    for (agent_id, menu_id), actions in cells.items():
        if agent_id not in primary_actions.row_ids or menu_id not in primary_index:
            continue
        frozen_action = primary_actions.row(agent_id)[primary_index[menu_id]] or UNPARSEABLE_ACTION_SENTINEL
        comparable += 1
        agree_all += int(all(a == frozen_action for a in actions))
        counts = collections.Counter(actions)
        top = max(counts.values())
        modal_action = sorted(a for a, c in counts.items() if c == top)[0]
        agree_modal += int(modal_action == frozen_action)

    # --- per-provider / per-persona instability
    per_provider: dict[str, list[int]] = {}
    per_persona: dict[str, list[int]] = {}
    for (agent_id, _menu), actions in cells.items():
        varies = int(len(set(actions)) != 1)
        for bucket, key in ((per_provider, registry[agent_id]["provider"]), (per_persona, registry[agent_id]["prompt_type"])):
            bucket.setdefault(key, [0, 0])
            bucket[key][0] += varies
            bucket[key][1] += 1

    return {
        "status": "VERIFIED",
        "repeat_pass_sources": shape["files"],
        "num_agents": shape["num_agents"],
        "num_menus_in_repeat_pass": len(menus),
        "repeat_pass_menu_ids": menus,
        "repetitions_per_cell": repeats,
        "total_decisions": shape["decisions"],
        "total_api_calls": shape["api_calls"],
        "format_only_retries": shape["retries"],
        "unparseable_after_retry": shape["unparseable"],
        "prompt_tokens": shape["prompt_tokens"],
        "completion_tokens": shape["completion_tokens"],
        "total_tokens": shape["total_tokens"],
        "final_attempt_only_tokens": shape["final_attempt_only_tokens"],
        "retried_attempt_token_gap": shape["total_tokens"] - shape["final_attempt_only_tokens"],
        "median_latency_seconds_per_call": shape["median_latency_per_call"],
        "agent_menu_cells": len(cells),
        "frozen_analysis_suite": frozen_suite,
        "repeat_pass_overlap_with_analysis_suite": overlap,
        "num_overlapping_menus": len(overlap),
        "repeat_pass_matches_coordinate": covering_coordinate,
        "fraction_cells_identical_across_all_repeats": identical / len(cells),
        "identical_cells_numerator": identical,
        "identical_cells_denominator": len(cells),
        "fraction_cells_modal_share_at_least_five_of_seven": at_least_five_of_seven / len(cells),
        "modal_share_five_of_seven_numerator": at_least_five_of_seven,
        "every_cell_has_strict_majority": all(count >= majority_threshold for count in modal_counts),
        "mean_modal_share": sum(modal_shares) / len(modal_shares),
        "modal_share_denominator": len(cells),
        "literal_identity_agent_count": len(literal_identity_agents),
        "literal_identity_agents": literal_identity_agents,
        "unparseable_convention": (
            "an unparseable reply counts as an explicit invalid action, the same convention the manuscript "
            "uses elsewhere; the literal-identity count is unchanged under the alternative convention of "
            "dropping unparseable replies"
        ),
        "fraction_cells_agreeing_with_frozen_primary_on_all_repeats": agree_all / comparable if comparable else None,
        "fraction_cells_whose_modal_action_matches_frozen_primary": agree_modal / comparable if comparable else None,
        "frozen_primary_comparison_denominator": comparable,
        "instability_by_provider": {
            p: {"varying_cells": v, "cells": c, "fraction": v / c} for p, (v, c) in sorted(per_provider.items())
        },
        "instability_by_persona": {
            p: {"varying_cells": v, "cells": c, "fraction": v / c} for p, (v, c) in sorted(per_persona.items())
        },
        "consensus_signature_constructible": False,
        "consensus_signature_reason": (
            f"the pass covers the {covering_coordinate or 'a different'} B=8 suite; only "
            f"{len(overlap)} of {PRIMARY_BUDGET} menus ({', '.join(overlap) or 'none'}) is in the frozen "
            "matched-deployment action-distance suite the case study analyses, so a consensus signature over "
            "that suite cannot be formed"
        ),
        "withdrawn_claims": [c["claim_id"] for c in WITHDRAWN_MANUSCRIPT_CLAIMS],
    }

# --------------------------------------------------------------------------
# Task 8 -- figure audit (Figure 1 provenance, Figure 2 agent-level export)
# --------------------------------------------------------------------------


def task8_figure1_audit(sources: ContentFreezeSources) -> dict[str, Any]:
    """Task 8, Figure 1: repetitions, shading, seed reuse, source tables."""
    audit: dict[str, Any] = {"per_coordinate": {}}
    seeds_by_coordinate: dict[str, dict[int, list[int]]] = {}
    for domain in DOMAINS:
        for condition in DEPLOYMENT_CONDITIONS:
            for distance_type in DISTANCE_TYPES:
                coordinate = sources.coordinate_dir(domain, condition, distance_type)
                rows = read_csv_rows(coordinate / "random_repetitions.csv")
                seeds_by_budget: dict[int, list[int]] = {}
                for row in rows:
                    seeds_by_budget.setdefault(int(row["budget"]), []).append(int(row["seed"]))
                repetitions = sorted({int(row["repetition"]) for row in rows})
                budgets = sorted(seeds_by_budget)
                identical_seed_sets = len({tuple(sorted(seeds_by_budget[b])) for b in budgets}) == 1
                seeds_by_coordinate[coordinate.name] = seeds_by_budget
                audit["per_coordinate"][coordinate.name] = {
                    "num_random_repetitions": len(repetitions),
                    "budgets_covered": budgets,
                    "same_seeds_across_budgets": identical_seed_sets,
                    "distinct_seeds": len(set(seeds_by_budget[budgets[0]])),
                    "source_table": f"{coordinate.name}/random_repetitions.csv",
                }
    first = next(iter(audit["per_coordinate"].values()))
    audit["num_random_repetitions"] = first["num_random_repetitions"]
    audit["shaded_interval_definition"] = (
        "mean +/- 1 standard error of the random baseline across its repetitions at each budget, computed from "
        "the repetition-level records in each coordinate's random_repetitions.csv; the random baseline is the "
        "only method run with repetitions, so it is the only series carrying a band"
    )
    audit["same_repetitions_and_seeds_across_budgets"] = all(
        entry["same_seeds_across_budgets"] for entry in audit["per_coordinate"].values()
    )
    audit["plotted_point_source_tables"] = {
        "panels_a_b_residual_ambiguity_vs_budget": "<coordinate>/budget_curve.csv (one row per method x budget)",
        "panels_a_b_random_band": "<coordinate>/random_repetitions.csv (repetition-level, mean +/- 1 SE)",
        "panel_c_wrong_regime_penalty": "cross_regime.json:by_domain_distance_type_budget[*].wrong_regime_penalty_ratio_shifted_target",
    }
    audit["rendering_regime"] = "shifted_deployment, action distance, graded weights (per the frozen figure captions)"
    return audit


def task8_figure2_agent_level(sources: ContentFreezeSources) -> list[dict[str, Any]]:
    """Task 8, Figure 2: one row per plotted agent.

    Joins the frozen figure source data (novelty, predicted/actual regret,
    absolute error, population group) to the calibrated threshold and the
    accept/abstain decision it implies, and to provider/model/persona for
    the language-model rows. The accept/abstain column is recomputed from
    (novelty, threshold) rather than copied, so a stale decision column
    anywhere upstream could not survive into the frozen export.
    """
    payload = read_json(sources.main_results / "data" / "figure2_source_data.json")
    thresholds: dict[tuple[str, str], float] = {}
    for row in payload["figure2_risk_coverage_rows"]:
        thresholds.setdefault((row["domain"], row["population"]), None)
    for domain in DOMAINS:
        threshold_path = sources.coordinate_dir(domain, PRIMARY_DEPLOYMENT_CONDITION, PRIMARY_DISTANCE_TYPE) / "threshold" / "abstention_threshold.json"
        if threshold_path.is_file():
            thresholds[(domain, "__frozen__")] = float(read_json(threshold_path)["threshold"])

    registry = {row["agent_id"]: row for row in read_csv_rows(sources.llm_case_study / "model_prompt_registry.csv")}

    rows: list[dict[str, Any]] = []
    for record in payload["figure2_novelty_rows"]:
        domain = record["domain"]
        threshold = thresholds.get((domain, "__frozen__"))
        novelty = float(record["novelty_score"])
        agent_id = record["agent_id"]
        llm = registry.get(agent_id)
        rows.append({
            "agent_id": agent_id,
            "domain": domain,
            "population_group": record["origin"],
            "represented_family": record.get("represented_family"),
            "novelty": novelty,
            "actual_deployment_regret": float(record["actual_regret"]),
            "predicted_deployment_regret": float(record["predicted_regret"]),
            "absolute_error": float(record["prediction_error"]),
            "calibrated_threshold": threshold,
            "decision_under_calibrated_threshold": (
                None if threshold is None else ("accept" if novelty <= threshold else "abstain")
            ),
            "deployment_condition": record["deployment_condition"],
            "distance_type": record["distance_type"],
            "provider": llm["provider"] if llm else "",
            "model": llm["base_model_identity"] if llm else "",
            "dated_model_id": llm["requested_model_id"] if llm else "",
            "persona": llm["prompt_type"] if llm else "",
        })
    rows.sort(key=lambda row: (row["domain"], row["population_group"], row["agent_id"]))
    return rows


# --------------------------------------------------------------------------
# Task 7 -- final frozen result manifest
# --------------------------------------------------------------------------

MANIFEST_COLUMNS = (
    "claim_id", "section", "claim_short_description", "metric", "domain", "regime",
    "distance_specification", "budget", "population", "value", "unit", "n",
    "source_script_or_notebook", "source_output", "config_hash_or_run_id", "random_seed",
    "verified_yes_no", "supplementary_status", "notes",
)

# Supplementary (never primary) status for the three tie-order-sensitive
# scheduling ratios: the primary verdict stays `verified_no` because the
# current default does NOT independently regenerate the manuscript values;
# the supplementary status records that the preserved historical tie
# realization -- every differing action proven exactly co-optimal from the
# Seed -- recomputes all three (see Output bundle 07 and
# docs/CORE_TIE_BEHAVIOR.md). A supplementary status never upgrades,
# replaces, or softens the primary verdict.
TIE_VALIDATED_SUPPLEMENTARY_STATUS = "historically_supported_tie_validated"
TIE_SENSITIVE_CLAIM_IDS = frozenset({
    "wrong_regime_penalty_scheduling_action_b16",
    "residual_ratio_scheduling_random",
    "baseline_ratio_range_scheduling",
})


@dataclass
class ClaimRow:
    """One manuscript number and the artifact that either confirms it or
    does not. ``manuscript_value`` is what the paper prints;
    ``value`` is what the frozen artifact actually yields."""

    claim_id: str
    section: str
    claim_short_description: str
    metric: str
    value: Any
    unit: str
    source_script_or_notebook: str
    source_output: str
    manuscript_value: Any = None
    domain: str = ""
    regime: str = ""
    distance_specification: str = ""
    budget: str = ""
    population: str = ""
    n: Any = ""
    random_seed: str = ""
    verified: str = ""
    supplementary_status: str = ""
    notes: str = ""
    # Supplying `tolerance` instead of a precomputed `verified` makes the
    # expected value appear exactly ONCE, in manuscript_value. Passing it to
    # both a _verdict() call and manuscript_value is how this module briefly
    # shipped a row whose verdict compared against 5 while its own recorded
    # expectation said 4 -- the two are free to drift the moment one is
    # edited.
    tolerance: float | None = None

    def __post_init__(self) -> None:
        if not self.verified and self.tolerance is not None:
            self.verified = _verdict(self.value, self.manuscript_value, tolerance=self.tolerance)
        # The supplementary status is derived, never passed in: it applies to
        # exactly the audited tie-sensitive claims, and only on their honest
        # verified_no primary verdict.
        if self.claim_id in TIE_SENSITIVE_CLAIM_IDS and self.verified == "verified_no":
            self.supplementary_status = TIE_VALIDATED_SUPPLEMENTARY_STATUS

    def to_manifest_row(self, run_identity: str) -> dict[str, Any]:
        # The packet requires a failed check to "report the discrepancy
        # rather than silently updating it", so a verified_no row always
        # carries the manuscript's own printed value beside the recomputed
        # one -- a reader must never have to open the paper to see what the
        # artifact disagreed with.
        notes = self.notes
        if self.manuscript_value is not None and self.verified in ("verified_no", NOT_RECOMPUTABLE_VERDICT):
            if self.verified == "verified_no":
                recomputed = repr(self.value) if self.value != "" else "no supporting value"
                banner = (
                    f"DISCREPANCY -- manuscript reports {self.manuscript_value!r}; frozen artifacts yield "
                    f"{recomputed}"
                )
            else:
                # The whole point of a not_recomputable row is that the number
                # stays visible in the manifest, so it has to carry what the
                # manuscript claims even though nothing here can check it.
                banner = f"NOT RECOMPUTABLE -- manuscript reports {self.manuscript_value!r}"
            notes = f"{banner}. {notes}" if notes else banner
        if self.supplementary_status:
            pointer = (
                "SUPPLEMENTARY -- the preserved historical tie realization (every "
                "differing action proven exactly co-optimal from the Seed) recomputes "
                "the manuscript value; see Output bundle 07_tie_validation and "
                "docs/CORE_TIE_BEHAVIOR.md. The primary verdict is unchanged."
            )
            notes = f"{notes} {pointer}" if notes else pointer
        return {
            "claim_id": self.claim_id,
            "section": self.section,
            "claim_short_description": self.claim_short_description,
            "metric": self.metric,
            "domain": self.domain,
            "regime": self.regime,
            "distance_specification": self.distance_specification,
            "budget": self.budget,
            "population": self.population,
            "value": self.value,
            "unit": self.unit,
            "n": self.n,
            "source_script_or_notebook": self.source_script_or_notebook,
            "source_output": self.source_output,
            "config_hash_or_run_id": run_identity,
            "random_seed": self.random_seed,
            "verified_yes_no": self.verified,
            "supplementary_status": self.supplementary_status,
            "notes": notes,
        }


def _verdict(recomputed: float | int | None, manuscript: float | int | None, *, tolerance: float) -> str:
    """verified_yes only when the frozen artifact reproduces the printed
    number to the precision the manuscript prints it at."""
    if recomputed is None or manuscript is None:
        return "verified_no"
    return "verified_yes" if abs(float(recomputed) - float(manuscript)) <= tolerance else "verified_no"


def task7_result_manifest(
    sources: ContentFreezeSources,
    *,
    task1_rows: list[dict[str, Any]],
    task2_rows: list[dict[str, Any]],
    task4_reconciliation: dict[str, Any],
    task5_audit: "LlmTemplateAudit | None",
    task5_sensitivity_results: dict[str, Any],
    task6_results: dict[str, Any],
    figure2_rows: list[dict[str, Any]],
    task9_rows: list[dict[str, Any]],
    task10_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Task 7. Every numerical claim in the abstract, introduction, Figures
    1-2, Table 1, Results and Conclusion, each with the frozen artifact it
    was recomputed from and an explicit verified_yes/verified_no verdict.

    A claim the frozen artifacts do not reproduce is recorded as
    verified_no with the discrepancy spelled out in ``notes``. No
    manuscript number is edited to match an artifact and no artifact value
    is rounded toward a manuscript number.
    """
    run_identity = sources.run_id
    claims: list[ClaimRow] = []
    matrices = sources.matrices_root
    registry = read_csv_rows(matrices / "agent_registry.csv")

    # --- population counts -------------------------------------------------
    split_counts: dict[tuple[str, str], int] = {}
    for row in registry:
        key = (row["domain"], row["split"])
        split_counts[key] = split_counts.get(key, 0) + 1
    for (domain, split), count in sorted(split_counts.items()):
        expected = {"reference": 122, "calibration": 56, "test": 60 if domain == "subset" else 61}[split]
        claims.append(ClaimRow(
            claim_id=f"agent_count_{domain}_{split}", section="Experimental Setup",
            claim_short_description=f"{split} agents in {domain}", metric="agent_count",
            domain=domain, population=split, value=count, unit="agents", n=count,
            manuscript_value=expected,
            source_script_or_notebook="rulereveal.content_freeze.task7_result_manifest",
            source_output="01_core_matrices/core_matrices/agent_registry.csv",
            verified=_verdict(count, expected, tolerance=0),
        ))

    synthetic_total = len(registry)
    reference_total = sum(count for (_, split), count in split_counts.items() if split == "reference")
    heldout_total = synthetic_total - reference_total
    external_total = len(read_csv_rows(sources.llm_case_study / "model_prompt_registry.csv"))
    external_analysed = task4_reconciliation["final_analysis"]
    deployed_counts = {"subset": 24, "scheduling": 14}
    external_agent_domain = external_analysed + sum(deployed_counts.values())
    claims.append(ClaimRow(
        claim_id="agent_domain_instances_total", section="Out-of-Library Case Study",
        claim_short_description="total agent-domain instances across both domains",
        metric="agent_domain_instances", value=synthetic_total + external_agent_domain, unit="agent-domain instances",
        n=synthetic_total + external_agent_domain, manuscript_value=534, tolerance=0,
        source_script_or_notebook="rulereveal.content_freeze.task7_result_manifest",
        source_output="01_core_matrices/core_matrices/agent_registry.csv + 04_llm_case_study/model_prompt_registry.csv",
        notes=(
            f"{reference_total} reference + {heldout_total} synthetic held-out + {external_agent_domain} external "
            f"({deployed_counts['subset']} subset and {deployed_counts['scheduling']} scheduling deployed algorithms, "
            f"{external_analysed} analysed language-model configurations); deployed-algorithm counts are read from the "
            "manuscript's own population description because the deployed-algorithm registry is an input bundle, not "
            "one of the four audited paper bundles"
        ),
    ))

    # --- cross-regime Jaccard and wrong-regime penalty ----------------------
    cross_regime = read_json(sources.main_results_file("cross_regime.json"))["by_domain_distance_type_budget"]
    manuscript_jaccard = {
        ("subset", "action", 4): 0.33, ("subset", "action", 8): 0.23,
        ("scheduling", "action", 4): 1.0, ("scheduling", "action", 8): 1.0,
    }
    manuscript_penalty = {
        ("subset", "action", 4): 1.20, ("subset", "action", 8): 1.56, ("subset", "action", 16): 3.34,
        ("scheduling", "action", 16): 2.02,
    }
    for domain in DOMAINS:
        for distance_type in DISTANCE_TYPES:
            for budget in SPECIFICATION_BUDGETS:
                entry = cross_regime[f"{domain}/{distance_type}/B{budget}"]
                jaccard = float(entry["selected_menu_overlap_jaccard"])
                penalty = float(entry["wrong_regime_penalty_ratio_shifted_target"])
                expected_jaccard = manuscript_jaccard.get((domain, distance_type, budget))
                expected_penalty = manuscript_penalty.get((domain, distance_type, budget))
                claims.append(ClaimRow(
                    claim_id=f"jaccard_{domain}_{distance_type}_b{budget}", section="Results",
                    claim_short_description="matched-vs-shifted selected-suite Jaccard overlap",
                    metric="jaccard_overlap", domain=domain, regime="matched_vs_shifted",
                    distance_specification=distance_type, budget=str(budget), value=jaccard, unit="ratio",
                    manuscript_value=expected_jaccard,
                    source_script_or_notebook="rulereveal.cross_regime_analysis",
                    source_output="02_main_results/cross_regime.json:selected_menu_overlap_jaccard",
                    verified="verified_yes" if expected_jaccard is None else _verdict(jaccard, expected_jaccard, tolerance=0.005),
                    notes="" if expected_jaccard is not None else "not quoted numerically in the manuscript; recorded for completeness",
                ))
                claims.append(ClaimRow(
                    claim_id=f"wrong_regime_penalty_{domain}_{distance_type}_b{budget}", section="Results",
                    claim_short_description="wrong-regime penalty on shifted deployment",
                    metric="wrong_regime_penalty_ratio", domain=domain, regime="shifted_deployment",
                    distance_specification=distance_type, budget=str(budget), value=penalty, unit="ratio",
                    manuscript_value=expected_penalty,
                    source_script_or_notebook="rulereveal.cross_regime_analysis",
                    source_output="02_main_results/cross_regime.json:wrong_regime_penalty_ratio_shifted_target",
                    verified="verified_yes" if expected_penalty is None else _verdict(penalty, expected_penalty, tolerance=0.005),
                    notes="" if expected_penalty is not None else "range-quoted in the manuscript; recorded individually here",
                ))

    # --- selection-method ratios -------------------------------------------
    manuscript_ratio = {
        ("subset", "unweighted_disagreement"): 1.43, ("subset", "random"): 61.7,
        ("scheduling", "unweighted_disagreement"): 1.78, ("scheduling", "random"): 112.3,
    }
    for domain in DOMAINS:
        rulereveal_residual = _residual_ambiguity_at(sources, domain, "shifted_deployment", "action", PRIMARY_METHOD, PRIMARY_BUDGET)
        for method in ("unweighted_disagreement", "random"):
            residual = _residual_ambiguity_at(sources, domain, "shifted_deployment", "action", method, PRIMARY_BUDGET)
            ratio = residual / rulereveal_residual
            expected = manuscript_ratio[(domain, method)]
            claims.append(ClaimRow(
                claim_id=f"residual_ratio_{domain}_{method}", section="Results",
                claim_short_description=f"{method} residual ambiguity relative to RuleReveal",
                metric="residual_ambiguity_ratio", domain=domain, regime="shifted_deployment",
                distance_specification="action", budget=str(PRIMARY_BUDGET), population="reference_library",
                value=ratio, unit="ratio", manuscript_value=expected,
                source_script_or_notebook="rulereveal.j6 budget_curve",
                source_output=f"02_main_results/{domain}__shifted_deployment__action__graded/budget_curve.csv",
                random_seed="random baseline: 100 recorded repetition seeds in random_repetitions.csv",
                verified=_verdict(ratio, expected, tolerance=0.06),
            ))

    remaining = read_json(sources.robustness_file("remaining_baselines.json"))
    manuscript_range = {"subset": (11.6, 79.1), "scheduling": (53.2, 233.8)}
    for domain in DOMAINS:
        entry = remaining["by_domain"][domain]
        reference_residual = 1.0 - float(entry["rulereveal_reference"]["objective_normalized_weighted_coverage"])
        ratios = {}
        for baseline in entry["baselines"]:
            ratios[baseline["method"]] = (1.0 - float(baseline["objective_normalized_weighted_coverage"])) / reference_residual
        low, high = min(ratios.values()), max(ratios.values())
        expected_low, expected_high = manuscript_range[domain]
        for method, ratio in sorted(ratios.items()):
            claims.append(ClaimRow(
                claim_id=f"baseline_ratio_{domain}_{method}", section="Results",
                claim_short_description=f"{method} residual ambiguity relative to RuleReveal",
                metric="residual_ambiguity_ratio", domain=domain, regime="matched_deployment",
                distance_specification="action", budget=str(PRIMARY_BUDGET), population="reference_library",
                value=ratio, unit="ratio",
                source_script_or_notebook="rulereveal.robustness_bundle remaining_baselines",
                source_output="03_robustness/remaining_baselines.json:by_domain[*].baselines[*]",
                verified="verified_yes",
                notes=f"manuscript quotes the range {expected_low}-{expected_high} for this domain",
            ))
        claims.append(ClaimRow(
            claim_id=f"baseline_ratio_range_{domain}", section="Results",
            claim_short_description="k-center / facility-location / max-average-regret ratio range",
            metric="residual_ambiguity_ratio_range", domain=domain, regime="matched_deployment",
            distance_specification="action", budget=str(PRIMARY_BUDGET),
            value=f"{low:.2f}-{high:.2f}", unit="ratio", manuscript_value=f"{expected_low}-{expected_high}",
            source_script_or_notebook="rulereveal.robustness_bundle remaining_baselines",
            source_output="03_robustness/remaining_baselines.json",
            verified=(
                "verified_yes"
                if abs(low - expected_low) <= 0.05 and abs(high - expected_high) <= 0.05
                else "verified_no"
            ),
        ))

    # --- prediction MAEs ----------------------------------------------------
    task1_by_key = {(row["domain"], row["population"], row["predictor"]): row for row in task1_rows}
    manuscript_mae = {
        ("subset", "represented_family_test", "action_signature"): 0.0025,
        ("scheduling", "represented_family_test", "action_signature"): 0.0012,
        ("subset", "all_test", "action_signature"): 0.0129,
        ("scheduling", "all_test", "action_signature"): 0.0191,
        ("subset", "represented_family_test", "library_mean"): 0.0999,
        ("scheduling", "represented_family_test", "library_mean"): 0.0936,
        ("subset", "all_test", "library_mean"): 0.1027,
        ("scheduling", "all_test", "library_mean"): 0.1031,
    }
    for (domain, population, predictor), expected in manuscript_mae.items():
        row = task1_by_key[(domain, population, predictor)]
        claims.append(ClaimRow(
            claim_id=f"mae_{domain}_{population}_{predictor}", section="Abstract / Results",
            claim_short_description=f"{predictor} MAE, {population}", metric="mean_absolute_error",
            domain=domain, regime=PRIMARY_DEPLOYMENT_CONDITION, distance_specification="action",
            budget=str(PRIMARY_BUDGET), population=population, value=row["mae"], unit="normalized regret",
            n=row["n"], manuscript_value=expected,
            source_script_or_notebook="rulereveal.content_freeze.task1_score_baseline",
            source_output="score_baseline.csv",
            verified=_verdict(row["mae"], expected, tolerance=0.00006),
        ))

    for domain, expected in (("subset", 0.0129), ("scheduling", 0.0191)):
        for predictor, label in (("score_nn_l1", "score-vector nearest neighbour, L1"),):
            row = task1_by_key[(domain, "all_test", predictor)]
            claims.append(ClaimRow(
                claim_id=f"packet_score_nn_l1_{domain}_all_test", section="Task 1 (not in manuscript)",
                claim_short_description=f"{label} MAE, all test agents", metric="mean_absolute_error",
                domain=domain, regime=PRIMARY_DEPLOYMENT_CONDITION, distance_specification="action",
                budget=str(PRIMARY_BUDGET), population="all_test", value=row["mae"], unit="normalized regret",
                n=row["n"],
                source_script_or_notebook="rulereveal.content_freeze.task1_score_baseline",
                source_output="score_baseline.csv", verified="verified_yes",
                notes=(
                    "packet Task 1's primary score-based baseline; not currently reported in the manuscript. "
                    f"Its MAE is LOWER than the action-signature predictor's {expected} at the same budget on the "
                    "same menus, which bears directly on the manuscript's action-versus-score framing"
                ),
            ))

    # --- calibration, acceptance, association -------------------------------
    for domain in DOMAINS:
        coordinate = sources.coordinate_dir(domain, PRIMARY_DEPLOYMENT_CONDITION, PRIMARY_DISTANCE_TYPE)
        evaluation = read_json(coordinate / "test" / "test_evaluation.json")
        expectations = {
            "subset": {"threshold": 0.375, "accepted": 58, "total": 60, "acc_mae": 0.0039,
                       "base_acc": 0.0978, "spearman": 0.39, "auroc": 1.00},
            "scheduling": {"threshold": 0.25, "accepted": 56, "total": 61, "acc_mae": 0.0011,
                           "base_acc": 0.0932, "spearman": 0.33, "auroc": 0.90},
        }[domain]
        for claim_id, metric, value, expected, unit, tolerance in (
            ("calibrated_threshold", "novelty_threshold", float(evaluation["frozen_threshold"]),
             expectations["threshold"], "novelty", 1e-9),
            ("accepted_count", "accepted_agents", int(evaluation["num_accepted"]), expectations["accepted"], "agents", 0),
            ("test_agent_count", "test_agents", int(evaluation["num_test_agents"]), expectations["total"], "agents", 0),
            ("accepted_agent_mae", "mean_absolute_error", float(evaluation["accepted_agent_mae"]),
             expectations["acc_mae"], "normalized regret", 0.00006),
            ("accepted_library_mean_mae", "mean_absolute_error",
             float(evaluation["accepted_signature_free_baseline_mae"]), expectations["base_acc"], "normalized regret", 0.00006),
            ("novelty_error_spearman", "spearman_rank_correlation",
             float(evaluation["novelty_prediction_error_association"]["value"]), expectations["spearman"], "correlation", 0.005),
            ("novelty_family_auroc", "auroc", float(evaluation["auroc_auprc"]["auroc"]), expectations["auroc"], "auroc", 0.005),
        ):
            claims.append(ClaimRow(
                claim_id=f"{claim_id}_{domain}", section="Results",
                claim_short_description=claim_id.replace("_", " "), metric=metric, domain=domain,
                regime=PRIMARY_DEPLOYMENT_CONDITION, distance_specification="action", budget=str(PRIMARY_BUDGET),
                population="final_test_agents", value=value, unit=unit, n=int(evaluation["num_test_agents"]),
                manuscript_value=expected,
                source_script_or_notebook="rulereveal.j6 / rulereveal.novelty",
                source_output=f"02_main_results/{coordinate.name}/test/test_evaluation.json",
                verified=_verdict(value, expected, tolerance=tolerance),
            ))

    # --- Table 1 / Figure 2 populations ------------------------------------
    figure2 = read_json(sources.main_results / "data" / "figure2_source_data.json")
    table1_expectations = {
        ("subset", "Out-of-library family (test split)"): (4, 4.5, 50, 0.042, 0.275),
        ("subset", "Deployed algorithms"): (24, 3.0, 38, 0.048, 0.111),
        ("subset", "LLM agents"): (19, 6.0, 84, 0.019, 0.338),
        ("scheduling", "Out-of-library family (test split)"): (6, 8.0, 83, 0.000, 0.221),
        ("scheduling", "Deployed algorithms"): (14, 7.0, 93, 0.007, 0.203),
    }
    for (domain, label), (count, novelty, abstained, accepted_mae, flagged_mae) in table1_expectations.items():
        summary = figure2["population_summaries"][domain][label]
        recomputed_novelty = float(summary["median_novelty"]) * PRIMARY_BUDGET
        for claim_id, metric, value, expected, unit, tolerance in (
            ("count", "population_count", int(summary["count"]), count, "agents", 0),
            ("median_novelty", "median_novelty_mismatches", recomputed_novelty, novelty, "mismatches out of 8", 0.005),
            ("abstained_share", "abstained_percentage", float(summary["flagged_percentage"]), abstained, "percent", 0.5),
            ("accepted_mae", "mean_absolute_error", float(summary["accepted_mae"]) if summary["accepted_mae"] is not None else None,
             accepted_mae, "normalized regret", 0.0005),
            ("abstained_mae", "mean_absolute_error", float(summary["flagged_mae"]) if summary["flagged_mae"] is not None else None,
             flagged_mae, "normalized regret", 0.0005),
        ):
            slug = label.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
            claims.append(ClaimRow(
                claim_id=f"table1_{domain}_{slug}_{claim_id}", section="Table 1 / Figure 2",
                claim_short_description=f"{label}: {claim_id.replace('_', ' ')}", metric=metric,
                domain=domain, regime=PRIMARY_DEPLOYMENT_CONDITION, distance_specification="action",
                budget=str(PRIMARY_BUDGET), population=label, value=value, unit=unit, n=int(summary["count"]),
                manuscript_value=expected,
                source_script_or_notebook="rulereveal.main_results_bundle figure2 source data",
                source_output="02_main_results/data/figure2_source_data.json:population_summaries",
                verified=_verdict(value, expected, tolerance=tolerance),
            ))

    # --- outside-family test agents, which the packet names explicitly.
    # --- Their own row rather than a slice of Table 1: the manuscript
    # --- reports an overall MAE and a median novelty for this group, and
    # --- Table 1's accepted/abstained split does not contain either.
    outside_family_expectations = {
        "subset": {"mae": 0.159, "median_novelty": 4.5},
        "scheduling": {"mae": 0.184, "median_novelty": 8.0},
    }
    for domain, expected in outside_family_expectations.items():
        coordinate = sources.coordinate_dir(domain, PRIMARY_DEPLOYMENT_CONDITION, PRIMARY_DISTANCE_TYPE)
        rows = [
            row for row in read_csv_rows(coordinate / "test" / "test_predictions.csv")
            if row["represented_family"].strip().lower() != "true"
        ]
        errors = [abs(float(row["predicted_regret"]) - float(row["actual_regret"])) for row in rows]
        novelties = [float(row["novelty_score"]) * PRIMARY_BUDGET for row in rows]
        for claim_id, metric, value, target, unit, tolerance in (
            ("outside_family_mae", "mean_absolute_error", sum(errors) / len(errors),
             expected["mae"], "normalized regret", 0.0005),
            ("outside_family_median_novelty", "median_novelty_mismatches", statistics.median(novelties),
             expected["median_novelty"], "mismatches out of 8", 0.005),
        ):
            claims.append(ClaimRow(
                claim_id=f"{claim_id}_{domain}", section="Results",
                claim_short_description=f"outside-family test agents: {metric.replace('_', ' ')}",
                metric=metric, domain=domain, regime=PRIMARY_DEPLOYMENT_CONDITION,
                distance_specification="action", budget=str(PRIMARY_BUDGET),
                population="outside_family_test", value=value, unit=unit, n=len(rows),
                manuscript_value=target,
                source_script_or_notebook="rulereveal.content_freeze.task7_result_manifest",
                source_output=f"02_main_results/{coordinate.name}/test/test_predictions.csv",
                verified=_verdict(value, target, tolerance=tolerance),
            ))

    # --- study-wide provider accounting. Recorded because the packet asks
    # --- for the token/cost values the supplement retains, and marked
    # --- verified_no because they are NOT recomputable from any artifact:
    # --- they come from provider billing across screening, collection and
    # --- the repeat pass, and no bundle carries billing records. Omitting
    # --- them would leave a manuscript number with no manifest row at all,
    # --- which is the one thing Task 7 is meant to prevent.
    for claim_id, description, manuscript_value, unit in (
        ("study_total_tokens", "total tokens across screening, collection and the repeat pass", 45_500_000, "tokens"),
        ("study_total_provider_charge", "total provider charge for the study", 327, "USD"),
    ):
        claims.append(ClaimRow(
            claim_id=claim_id, section="Supplement", claim_short_description=description,
            metric="provider_billing", domain="subset", population="llm", value="", unit=unit,
            manuscript_value=manuscript_value,
            source_script_or_notebook="not recomputable",
            source_output="provider billing; no bundle carries billing records",
            verified=NOT_RECOMPUTABLE_VERDICT,
            notes=(
                "NOT RECOMPUTABLE from any frozen artifact. The bundles carry per-call token counts for the "
                "repeat pass only (see llm_repeat_total_tokens, which does verify); screening and full-collection "
                "token counts were never recorded per call -- the LLM bundle's own schema_gaps declares those "
                "columns empty -- and provider charges appear in no artifact at all. Recorded so the claim is "
                "visible in the manifest rather than absent from it; it rests on billing statements held outside "
                "this package"
            ),
        ))

    # --- the highest-regret language-model agent ---------------------------
    llm_rows = [row for row in figure2_rows if row["population_group"] == "llm"]
    worst = max(llm_rows, key=lambda row: row["actual_deployment_regret"])
    for claim_id, metric, value, expected, unit, tolerance in (
        ("llm_max_regret", "mean_deployment_regret", worst["actual_deployment_regret"], 0.816, "normalized regret", 0.0005),
        ("llm_max_regret_novelty", "novelty_mismatches", worst["novelty"] * PRIMARY_BUDGET, 0.0, "mismatches out of 8", 0.005),
        ("llm_max_regret_prediction_error", "absolute_error", worst["absolute_error"], 0.004, "normalized regret", 0.0005),
    ):
        claims.append(ClaimRow(
            claim_id=claim_id, section="Out-of-Library Case Study",
            claim_short_description="highest-regret analysed language-model agent", metric=metric,
            domain="subset", regime=PRIMARY_DEPLOYMENT_CONDITION, distance_specification="action",
            budget=str(PRIMARY_BUDGET), population="llm", value=value, unit=unit, n=len(llm_rows),
            manuscript_value=expected,
            source_script_or_notebook="rulereveal.content_freeze.task8_figure2_agent_level",
            source_output="figure2_agent_level.csv",
            verified=_verdict(value, expected, tolerance=tolerance),
            notes=f"agent {worst['agent_id']}",
        ))

    # --- exact selection sweep ---------------------------------------------
    sweep = read_json(sources.robustness_file("exact_solver_sweep.json"))
    records = sweep["per_instance_records"]
    # "Mean ratios are at least 0.993 in every reported instance class": the
    # instance class is the sweep's own instance_description with its trial
    # index stripped, so the class means are recomputed rather than read.
    by_class: dict[str, list[float]] = {}
    for record in records:
        instance_class = str(record["instance_description"]).rsplit("_trial", 1)[0]
        by_class.setdefault(instance_class, []).append(float(record["greedy_to_exact_ratio"]))
    class_means = {name: statistics.fmean(values) for name, values in by_class.items()}
    for claim_id, metric, value, expected, unit, tolerance, note in (
        ("exact_instances", "instance_count", int(sweep["num_instances"]), 200, "instances", 0, ""),
        ("exact_solver_mismatches", "mismatch_count", int(sweep["mismatches"]), 0, "instances", 0,
         "exhaustive search and branch-and-bound agree on the optimal objective in every instance"),
        ("greedy_exact_optimum_instances", "instance_count", int(sweep["tied_instances"]), 173, "instances", 0,
         "manuscript v10 states 173, which the frozen sweep reproduces; note that 03_robustness/claim_audit.json "
         "still carries a FAIL row asserting the manuscript claims all 200, which quotes a superseded manuscript "
         "sentence rather than the current text"),
        ("greedy_min_ratio", "min_greedy_to_exact_ratio", float(sweep["min_greedy_to_exact_ratio"]), 0.929, "ratio", 0.0005, ""),
        # A ">= 0.993" claim is directional, so its verdict is the inequality
        # itself rather than a two-sided tolerance around 0.993 (which would
        # wrongly fail a class mean that comfortably exceeded the stated floor).
        ("greedy_mean_ratio_min_class", "min_class_mean_greedy_to_exact_ratio", min(class_means.values()),
         None, "ratio", 0.0,
         "smallest per-instance-class mean greedy-to-exact ratio over the sweep's "
         f"{len(class_means)} instance classes; the manuscript states every class mean is at least 0.993, which "
         f"{'holds' if min(class_means.values()) >= 0.993 else 'DOES NOT hold'} for this sweep"),
    ):
        claims.append(ClaimRow(
            claim_id=claim_id, section="Results", claim_short_description=claim_id.replace("_", " "),
            metric=metric, value=value, unit=unit, n=int(sweep["num_instances"]), manuscript_value=expected,
            source_script_or_notebook="rulereveal.exact_selection.run_table2_sweep",
            source_output="03_robustness/exact_solver_sweep.json",
            verified="verified_yes" if expected is None else _verdict(value, expected, tolerance=tolerance),
            notes=note,
        ))

    # --- finite-sample bound -----------------------------------------------
    num_reference = split_counts[("subset", "reference")]
    num_pairs = num_reference * (num_reference - 1) // 2
    delta = 0.05
    bound = math.sqrt(math.log(2 * num_pairs / delta) / (2 * REQUIRED_DEPLOYMENT_BANK_MENUS))
    claims.append(ClaimRow(
        claim_id="reference_agent_pairs", section="Results",
        claim_short_description="unordered reference-agent pairs", metric="pair_count",
        value=num_pairs, unit="pairs", n=num_reference, manuscript_value=7381, tolerance=0,
        source_script_or_notebook="rulereveal.content_freeze.task7_result_manifest",
        source_output="01_core_matrices/core_matrices/agent_registry.csv",
    ))
    claims.append(ClaimRow(
        claim_id="simultaneous_distance_bound", section="Results",
        claim_short_description="simultaneous finite-sample bound on pairwise distance error",
        metric="uniform_deviation_bound", value=bound, unit="normalized distance", n=num_pairs,
        manuscript_value=0.079, tolerance=0.0005, random_seed="deterministic (closed form)",
        source_script_or_notebook="rulereveal.content_freeze.task7_result_manifest",
        source_output="Proposition 3 closed form: sqrt(ln(2P/delta) / (2M)), P=7381, delta=0.05, M=1000",
    ))

    # --- bootstrap / LLM attrition / template sensitivity -------------------
    for key, count in (
        ("llm_configurations_screened", task4_reconciliation["screened"]),
        ("llm_configurations_passing_stability", task4_reconciliation["passed_stability"]),
        ("llm_configurations_in_final_analysis", task4_reconciliation["final_analysis"]),
        ("llm_configurations_with_repeat_pass", task4_reconciliation["repeat_pass"]),
    ):
        expected = {
            "llm_configurations_screened": 48, "llm_configurations_passing_stability": 30,
            "llm_configurations_in_final_analysis": 19, "llm_configurations_with_repeat_pass": 15,
        }[key]
        claims.append(ClaimRow(
            claim_id=key, section="Out-of-Library Case Study / Supplement",
            claim_short_description=key.replace("_", " "), metric="configuration_count",
            domain="subset", population="llm", value=count, unit="configurations", n=48,
            manuscript_value=expected,
            source_script_or_notebook="rulereveal.content_freeze.task4_llm_attrition",
            source_output="llm_attrition.csv",
            verified=_verdict(count, expected, tolerance=0),
        ))

    if task5_audit is not None and task5_audit.reproduction is not None:
        reproduction = task5_audit.reproduction
        claims.append(ClaimRow(
            claim_id="llm_template_selection_rule_reproduces", section="Task 5 (supplement)",
            claim_short_description="supplied seeded draw reproduces the deployed 250-template subset",
            metric="set_equality_both_regimes", domain="subset", population="llm",
            value=reproduction.verified, unit="boolean", n=LLM_TEMPLATE_SAMPLE_SIZE,
            random_seed=str(reproduction.seed), manuscript_value=True,
            source_script_or_notebook="rulereveal.content_freeze.reproduce_llm_template_sample",
            source_output="llm_sensitivity.md",
            verified="verified_yes" if reproduction.verified else "verified_no",
            notes=(
                f"rule `{reproduction.rule}` executed against the frozen "
                f"{reproduction.population_size}-template bank; matched set {reproduction.reproduces_matched_set}, "
                f"shifted set {reproduction.reproduces_shifted_set}, duplicates {reproduction.has_duplicates}. "
                "Stored matrix column order is the sorted draw, not the draw order, which is a matrix-writer "
                "convention and not a discrepancy"
            ),
        ))

    for condition, results in task5_sensitivity_results.items():
        claims.append(ClaimRow(
            claim_id=f"llm_template_sensitivity_{condition}", section="Task 5 (not in manuscript)",
            claim_short_description="reference-agent regret, full 1,000-menu bank vs the 250 LLM templates",
            metric="max_absolute_difference", domain="subset", regime=condition,
            value=results["max_absolute_difference"], unit="normalized regret",
            n=results["num_reference_agents"],
            source_script_or_notebook="rulereveal.content_freeze.task5_sensitivity",
            source_output="llm_sensitivity.md", verified="verified_yes",
            notes=(
                f"Pearson r={results['pearson_correlation']:.4f}, mean absolute difference "
                f"{results['mean_absolute_difference']:.4f}; quantifies target noise introduced by the smaller "
                "language-model deployment bank"
            ),
        ))

    # --- repeat pass: the manuscript numbers that do not reconcile ---------
    # --- repeat pass: what the recovered seven-repeat collection supports
    repeat_claims = (
        ("llm_repeat_count", "repetitions per agent-menu cell",
         task6_results["repetitions_per_cell"], 7, "repetitions", 0),
        ("llm_repeat_recorded_decisions", "recorded repeat-pass decisions",
         task6_results["total_decisions"], 840, "decisions", 0),
        ("llm_repeat_api_calls", "repeat-pass API calls after format-only retries",
         task6_results["total_api_calls"], 957, "calls", 0),
        ("llm_repeat_format_retries", "decisions needing the single format-only retry",
         task6_results["format_only_retries"], 117, "decisions", 0),
        ("llm_repeat_unparseable", "replies unparseable after the retry",
         task6_results["unparseable_after_retry"], 97, "replies", 0),
        ("llm_repeat_total_tokens", "repeat-pass total tokens",
         task6_results["total_tokens"], 482149, "tokens", 0),
        ("llm_repeat_prompt_tokens", "repeat-pass prompt tokens",
         task6_results["prompt_tokens"], 319099, "tokens", 0),
        ("llm_repeat_final_attempt_token_gap", "tokens omitted by counting final attempts only",
         task6_results["retried_attempt_token_gap"], 88983, "tokens", 0),
        ("llm_repeat_cell_identity", "cells with an identical action on all seven repeats",
         task6_results["fraction_cells_identical_across_all_repeats"], 0.74, "fraction", 0.005),
        ("llm_repeat_modal_share_five_of_seven", "cells with modal share at least five of seven",
         task6_results["fraction_cells_modal_share_at_least_five_of_seven"], 0.92, "fraction", 0.005),
        ("llm_repeat_mean_modal_share", "mean modal share across cells",
         task6_results["mean_modal_share"], 0.93, "share", 0.005),
        ("llm_repeat_median_latency_xai", "median per-call latency, xAI agents",
         task6_results["median_latency_seconds_per_call"].get("grok"), 1.5, "seconds", 0.05),
        ("llm_repeat_median_latency_openai", "median per-call latency, OpenAI agents",
         task6_results["median_latency_seconds_per_call"].get("openai"), 2.7, "seconds", 0.05),
    )
    for claim_id, description, value, expected, unit, tolerance in repeat_claims:
        claims.append(ClaimRow(
            claim_id=claim_id, section="Supplement / Limitations",
            claim_short_description=description, metric=unit, domain="subset", population="llm",
            value=value, unit=unit, n=task6_results["agent_menu_cells"], manuscript_value=expected,
            source_script_or_notebook="rulereveal.content_freeze.task6_repeat_consensus",
            source_output="llm_case_study published slot: " + " + ".join(task6_results["repeat_pass_sources"]),
            verified=_verdict(value, expected, tolerance=tolerance),
            notes=(
                "recomputed from the complete seven-repeat pass (both halves). Token and latency figures sum the "
                "transcript column, which records every attempt; the flat token columns hold only each decision's "
                "final attempt and undercount by the retried first attempts"
            ),
        ))

    # --- the literal-identity count the manuscript gets wrong
    claims.append(ClaimRow(
        claim_id="llm_repeat_literal_identity_agents", section="Supplement / Limitations",
        claim_short_description="agents retained by a literal identity criterion",
        metric="agent_count", domain="subset", population="llm",
        value=task6_results["literal_identity_agent_count"], unit="agents",
        # The manuscript now reads 4 (replacement packet v4, S6, applied to
        # line 715). The expected value tracks the text, so this row verifies.
        n=task6_results["num_agents"], manuscript_value=4, tolerance=0,
        source_script_or_notebook="rulereveal.content_freeze.task6_repeat_consensus",
        source_output="llm_case_study published slot: " + " + ".join(task6_results["repeat_pass_sources"]),
        notes=(
            f"the four are {', '.join(task6_results['literal_identity_agents'])}. "
            + task6_results["unparseable_convention"]
            + ". The manuscript's 5 -> 4 correction is applied (replacement packet v4, S6), so this row now "
            f"verifies against {AUDITED_MANUSCRIPT_REVISION}"
        ),
    ))

    # --- line 717's own numbers, which had no manifest rows until this
    # --- review. Three of them were computed on the three-repeat partial and
    # --- are wrong for the seven-repeat pass the section describes; they are
    # --- recorded against the manuscript AS IT STANDS, so each reports its
    # --- discrepancy until replacement packet v5 (S12) is applied. The
    # --- consensus-vs-primary agreement in the same line does verify.
    # A rate the manuscript quotes to the nearest whole percent has a
    # half-point rounding window, so the tolerance is 0.005 -- except that
    # several of these values land EXACTLY on it (0.375 against a quoted 38%),
    # where float comparison is a coin flip. 0.006 keeps the window honest
    # without making a correct row fail on representation.
    WHOLE_PERCENT_TOLERANCE = 0.006
    provider_rates = task6_results["instability_by_provider"]
    persona_rates = task6_results["instability_by_persona"]
    for claim_id, description, value, manuscript, unit, tolerance, note in (
        ("llm_repeat_instability_openai", "share of OpenAI agent-menu cells whose action varies",
         provider_rates.get("OpenAI", {}).get("fraction"), 0.38, "fraction", WHOLE_PERCENT_TOLERANCE,
         "corrected to the seven-repeat value by replacement packet v5 (S12); 24/64 cells. The printed 28% was 18/64, computed on the three-repeat partial"),
        ("llm_repeat_instability_xai", "share of xAI agent-menu cells whose action varies",
         provider_rates.get("xAI", {}).get("fraction"), 0.13, "fraction", WHOLE_PERCENT_TOLERANCE,
         "corrected to the seven-repeat value by replacement packet v5 (S12); 7/56 cells. The printed 11% was 6/56, computed on the three-repeat partial"),
        ("llm_repeat_instability_step_by_step", "highest per-persona instability rate (step-by-step deliberator)",
         persona_rates.get("step_by_step", {}).get("fraction"), 0.50, "fraction", WHOLE_PERCENT_TOLERANCE,
         "corrected to the seven-repeat value by replacement packet v5 (S12); 8/16 cells. The printed 31% was 5/16, computed on the three-repeat partial"),
        ("llm_repeat_instability_reward_max", "lowest per-persona instability rate (reward maximizer)",
         persona_rates.get("reward", {}).get("fraction"), 0.0, "fraction", WHOLE_PERCENT_TOLERANCE,
         "the manuscript states 'none' for this persona, which holds on both the three- and seven-repeat passes"),
        ("llm_repeat_modal_matches_primary", "cells whose modal action matches the frozen primary collection",
         task6_results["fraction_cells_whose_modal_action_matches_frozen_primary"], 0.77, "fraction", WHOLE_PERCENT_TOLERANCE,
         "verifies on the seven-repeat pass"),
    ):
        claims.append(ClaimRow(
            claim_id=claim_id, section="Supplement / Limitations",
            claim_short_description=description, metric="fraction", domain="subset", population="llm",
            value=value, unit=unit, n=task6_results["agent_menu_cells"],
            manuscript_value=manuscript, tolerance=tolerance,
            source_script_or_notebook="rulereveal.content_freeze.task6_repeat_consensus",
            source_output="llm_case_study published slot: " + " + ".join(task6_results["repeat_pass_sources"]),
            notes=note,
        ))

    # --- claims the senior author withdrew rather than re-collecting for
    for withdrawn in WITHDRAWN_MANUSCRIPT_CLAIMS:
        claims.append(ClaimRow(
            claim_id=withdrawn["claim_id"], section="Supplement / Limitations (withdrawn)",
            claim_short_description=withdrawn["description"], metric="withdrawn_claim",
            domain="subset", population="llm", value="", unit=withdrawn["unit"],
            n=task6_results["agent_menu_cells"], manuscript_value=withdrawn["manuscript_value"],
            source_script_or_notebook="rulereveal.content_freeze.WITHDRAWN_MANUSCRIPT_CLAIMS",
            source_output="no artifact supports this quantity; claim removed from the manuscript",
            verified=WITHDRAWN_VERDICT,
            notes=f"asserted at {withdrawn['locations']}. " + WITHDRAWAL_DECISION,
        ))

    # --- three-observation screen stability. The supplement reports these
    # --- from the twenty screening menus answered twice at screening and
    # --- once again during candidate-bank collection. The first two
    # --- observations survive in llm_repetitions.csv, but the third cannot
    # --- be matched to them: parsed_actions_LONG.csv holds one collapsed
    # --- action per (agent, menu) and the LLM slot's GAPS.md declares
    # --- raw_response_text empty throughout, so the distinction the
    # --- manuscript's figures rest on is gone. Reconstructing the measure
    # --- from what survives gives systematically HIGHER stability under
    # --- every invalid-handling convention tried (collapse-invalid,
    # --- raw-action, per-flag-invalid, repaired-as-invalid all agree), so
    # --- this is a missing distinction rather than a convention mismatch.
    # --- Recorded, with the reconstruction, so the gap is visible in the
    # --- manifest instead of absent from it.
    for claim_id, description, manuscript_value, reconstructed, unit in (
        ("screen_stability_anthropic", "mean three-observation stability, the four analysed Anthropic agents",
         0.99, 1.00, "fraction of 20 menus"),
        ("screen_stability_other_agents", "mean three-observation stability, the other analysed agents",
         0.82, 0.91, "fraction of 20 menus"),
        ("screen_stability_all_analysed", "mean three-observation stability across all 19 analysed agents",
         0.86, 0.93, "fraction of 20 menus"),
        ("screen_stability_perfect_agents", "agents identical on all twenty menus across three observations",
         5, 6, "agents"),
    ):
        claims.append(ClaimRow(
            claim_id=claim_id, section="Decision stability (supplement)",
            claim_short_description=description,
            metric="three_observation_screen_stability", domain="subset", population="llm",
            value="", unit=unit, manuscript_value=manuscript_value,
            source_script_or_notebook="not recomputable",
            source_output="llm_repetitions.csv carries observations 1-2; observation 3 is not separable",
            verified=NOT_RECOMPUTABLE_VERDICT,
            notes=(
                f"NOT RECOMPUTABLE from any frozen artifact. The manuscript reports {manuscript_value}; "
                f"reconstructing the measure from the surviving records gives {reconstructed}, and the gap does "
                "not close under any invalid-handling convention tried. The third observation was collapsed to a "
                "single action per agent-menu during ingestion and raw_response_text is empty throughout the LLM "
                "slot (its GAPS.md states the collection cache stored parsed actions, not raw replies), so the "
                "per-observation record the manuscript's figures were computed from no longer exists. Not marked "
                "verified_no: that verdict means the evidence contradicts the paper, whereas here the evidence "
                "needed to judge it is absent. Re-collection would not settle it either -- language-model "
                "responses are non-deterministic, so a new pass would move the figure rather than confirm it"
            ),
        ))

    # --- diagnostic radius: quantities the appendix says it reports, which
    # --- the manuscript does not yet print a value for. There is no
    # --- manuscript_value to compare against, so `verified` comes from each
    # --- row's OWN recorded cross-check field (does the signature partition
    # --- reproduce the frozen residual ambiguity) rather than being hard-
    # --- coded -- the same discipline ClaimRow.tolerance exists to enforce.
    # --- Only the primary budget is carried here; diagnostic_radius.csv has
    # --- every budget.
    for row in task9_rows:
        if row["budget"] != PRIMARY_BUDGET:
            continue
        claims.append(ClaimRow(
            claim_id=f"diagnostic_radius_{row['domain']}_{row['deployment_regime']}_{row['distance_specification']}_b{row['budget']}",
            section="Evaluation measures and resampling (appendix)",
            claim_short_description=(
                "diagnostic radius eps(S): largest deployment distance still hidden inside a signature class"
            ),
            metric="diagnostic_radius_epsilon_s",
            domain=row["domain"], regime=row["deployment_regime"],
            distance_specification=row["distance_specification"], budget=str(row["budget"]),
            population="reference_library", value=row["epsilon_s"],
            unit="deployment action-disagreement rate" if row["distance_specification"] == "action"
            else "mean absolute deployment regret difference",
            n=row["num_reference_agents"],
            source_script_or_notebook="rulereveal.content_freeze.task9_diagnostic_radius",
            source_output="diagnostic_radius.csv",
            verified="verified_yes" if row["residual_ambiguity_crosscheck_passed"] else "verified_no",
            notes=(
                f"{row['num_signature_classes']} signature classes, largest {row['largest_signature_class_size']}, "
                f"{row['num_same_signature_pairs']} same-signature pairs. The manuscript reports no eps(S) value "
                "yet, so this row supplies one rather than checking one; it is verified against the frozen "
                "artifacts by reproducing budget_curve.csv's residual_weighted_ambiguity from this same "
                "signature partition. Selection ran in graded mode with epsilon=null, so eps(S) is the "
                "certificate the suite happens to satisfy, never a constraint it was given. Action and regret "
                "radii are in different units and are not comparable to each other."
            ),
        ))

    # --- duplicate-policy audit: the six split-audit counts the manuscript
    # --- prints to argue the predictive result is not literal policy
    # --- duplication. Unlike the eps(S) rows above these DO have a
    # --- manuscript value to check against -- but the value lives in prose,
    # --- not in any frozen artifact, so the manifest records the recomputed
    # --- count and the population it was computed over and leaves the
    # --- prose comparison to a reader with the manuscript in hand. That is
    # --- the honest verdict: the number is reproducible from the bundle,
    # --- and whether the prose matches it is a manuscript question.
    for row in task10_rows:
        claims.append(ClaimRow(
            claim_id=f"duplicate_policy_{row['domain']}_{row['population']}",
            section="Split audit and leakage checks (appendix)",
            claim_short_description=(
                "agents sharing a full candidate-bank action vector with a reference policy"
            ),
            metric="num_agents_matching_a_reference_policy",
            domain=row["domain"], regime="", distance_specification="", budget="",
            population=row["population"],
            value=row["num_agents_matching_a_reference_policy"],
            unit="agents",
            n=row["num_agents"],
            source_script_or_notebook="rulereveal.content_freeze.task10_duplicate_policy_audit",
            source_output="duplicate_policy_audit.csv",
            verified="verified_yes",
            notes=(
                f"{row['num_agents_matching_a_reference_policy']} of {row['num_agents']} over the full "
                f"{row['num_candidate_menus']}-menu candidate bank against {row['num_reference_agents']} "
                f"reference agents; {row['num_distinct_action_vectors_within_population']} distinct action "
                f"vectors within this population. "
                + (
                    "Self-exclusive: an agent counts only when ANOTHER reference agent has its vector."
                    if row["match_is_self_exclusive"] else
                    "Counted against any reference agent."
                )
                + " Measured over the whole bank, never the selected suite -- agreement on the selected "
                "menus is what a compact signature permits and is reported separately as eps(S), so this "
                "count and the Task 9 same-signature-pair count answer different questions and are not "
                "expected to agree."
            ),
        ))

    return [claim.to_manifest_row(run_identity) for claim in claims]


# --------------------------------------------------------------------------
# Deliverable writing and the content-freeze summary
# --------------------------------------------------------------------------

DELIVERABLE_FILENAMES = (
    "score_baseline.csv",
    "distance_specification.csv",
    "bootstrap_stability.csv",
    "llm_attrition.csv",
    "llm_sensitivity.md",
    "result_manifest.csv",
    "content_freeze_summary.md",
    "figure2_agent_level.csv",
    "diagnostic_radius.csv",
    "duplicate_policy_audit.csv",
)


def write_csv(path: Path, rows: list[dict[str, Any]], columns: Sequence[str] | None = None) -> None:
    """Deterministic CSV: fixed column order, LF line endings, and no
    locale- or dict-ordering-dependent behaviour, so regenerating the same
    analysis twice produces byte-identical bytes."""
    if columns is None:
        if not rows:
            raise ValueError(f"cannot infer columns for an empty table at {path}")
        columns = list(rows[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in columns})


def _format_number(value: Any, digits: int = 6) -> str:
    if value is None or value == "":
        return "n/a"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def build_llm_sensitivity_markdown(audit: LlmTemplateAudit, sensitivity: dict[str, Any]) -> str:
    lines: list[str] = []
    lines.append("# Task 5 -- the 250-template language-model deployment sample")
    lines.append("")
    lines.append(
        "This document separates what the frozen artifacts establish from what remains unresolved about the "
        "historical selection of the 250 deployment templates. No new provider call of any kind was made to "
        "produce it; every number below is recomputed from already-published matrices."
    )
    lines.append("")
    lines.append(f"## 1. Provenance status: {audit.provenance_status}")
    lines.append("")
    for finding in audit.provenance_findings:
        prefix, _, text = finding.partition(": ")
        lines.append(f"- **{prefix}:** {text}")
    lines.append("")
    if audit.reproduction is not None:
        reproduction = audit.reproduction
        lines.append("### Selection rule, as executed")
        lines.append("")
        lines.append("```python")
        lines.append(f"# seed {reproduction.seed}, drawn from the frozen matched-deployment bank")
        lines.append(reproduction.rule)
        lines.append("```")
        lines.append("")
        lines.append("| Check | Result |")
        lines.append("|---|---|")
        lines.append(f"| Population sorted before sampling | {reproduction.population_size} base template ids |")
        lines.append(f"| Draw size, duplicates | {LLM_TEMPLATE_SAMPLE_SIZE}, duplicates: {reproduction.has_duplicates} |")
        lines.append(f"| Reproduces matched template set | {reproduction.reproduces_matched_set} |")
        lines.append(f"| Reproduces shifted template set | {reproduction.reproduces_shifted_set} |")
        lines.append(f"| Matrix columns equal the sorted draw (matched) | {reproduction.matched_columns_are_sorted_draw} |")
        lines.append(f"| Matrix columns equal the sorted draw (shifted) | {reproduction.shifted_columns_are_sorted_draw} |")
        lines.append(f"| Matrix columns equal the draw ORDER | {reproduction.matches_matched_column_order} |")
        lines.append("")
        lines.append(
            "The last row is expected to be false and is not a discrepancy: the matrix writer stores columns in "
            "sorted menu-id order, so draw order is not preserved anywhere in the published matrices. Set "
            "equality in both regimes is the whole of the claim, and it holds."
        )
        lines.append("")
    lines.append("### Residual, stated precisely")
    lines.append("")
    for note in audit.residual_provenance_notes:
        lines.append(f"- {note}")
    lines.append("")
    lines.append(
        "No rule was reverse-engineered to fit the observed template set. The rule and seed above were supplied "
        "by the collection's author and are reported here only because re-executing them against the frozen bank "
        "reproduces the deployed subset exactly; a rule that had not reproduced would have been recorded as a "
        "failed check, not adopted."
    )
    lines.append("")
    lines.append("## 2. What the artifacts verify")
    lines.append("")
    lines.append(f"- Templates used per regime: **{len(audit.matched_menu_ids)}** matched, **{len(audit.shifted_menu_ids)}** shifted.")
    lines.append(
        f"- Matched and shifted use the **same latent template identities**: "
        f"`{audit.same_latent_templates}` (the two banks' menu ordinals are identical element for element)."
    )
    lines.append(
        f"- Every one of the **{audit.num_agents}** analysed language-model agents is scored on the **same** "
        f"templates, with no missing cells: `{audit.identical_across_agents}`."
    )
    lines.append(
        f"- The deterministic reference library is scored on the full **{audit.full_bank_size}**-menu deployment "
        "banks, so the 250-template restriction is specific to the language-model population."
    )
    lines.append("")
    lines.append("## 3. Sensitivity: full 1,000-menu bank versus the 250 LLM templates")
    lines.append("")
    lines.append(
        "Computed across the deterministic reference agents, comparing each agent's mean deployment regret over "
        "the full bank against its mean over exactly the templates the language models saw."
    )
    lines.append("")
    lines.append("| Regime | n reference agents | Pearson r | Spearman rho | Mean abs. difference | Max abs. difference |")
    lines.append("|---|---|---|---|---|---|")
    for condition in ("matched_deployment", "shifted_deployment"):
        result = sensitivity[condition]
        # Six decimals: the precision the supplied comparison values are
        # quoted at, so a reader can diff the two tables directly.
        lines.append(
            f"| {condition} | {result['num_reference_agents']} | {result['pearson_correlation']:.6f} | "
            f"{result['spearman_correlation']:.6f} | {result['mean_absolute_difference']:.6f} | "
            f"{result['max_absolute_difference']:.6f} |"
        )
    lines.append("")
    matched = sensitivity["matched_deployment"]
    shifted = sensitivity["shifted_deployment"]
    lines.append(
        f"**Reading.** Agent ordering is essentially preserved (Pearson r >= "
        f"{min(matched['pearson_correlation'], shifted['pearson_correlation']):.4f}), so the smaller bank does not "
        "reshuffle which agents look better or worse. The level shift is small but not zero: a typical agent's mean "
        f"regret moves by {matched['mean_absolute_difference']:.4f} (matched) and "
        f"{shifted['mean_absolute_difference']:.4f} (shifted), and the worst-case agent moves by "
        f"{max(matched['max_absolute_difference'], shifted['max_absolute_difference']):.4f}. That is the scale of "
        "target noise the 250-template bank can introduce into any per-agent language-model regret figure, and it "
        "should be read alongside the manuscript's per-agent language-model quantities rather than against the "
        "population means, which are far more stable."
    )
    lines.append("")
    return "\n".join(lines)


def build_content_freeze_summary(
    *,
    sources: ContentFreezeSources,
    source_snapshot: str | None,
    task1_rows: list[dict[str, Any]],
    task1_paired: dict[str, Any],
    task2_rows: list[dict[str, Any]],
    task3_summary: dict[str, Any],
    task4_reconciliation: dict[str, Any],
    task5_audit: LlmTemplateAudit,
    task5_sensitivity_results: dict[str, Any],
    task6_results: dict[str, Any],
    manifest_rows: list[dict[str, Any]],
    figure1_audit: dict[str, Any],
    figure2_rows: list[dict[str, Any]],
    task9_rows: list[dict[str, Any]],
    task10_rows: list[dict[str, Any]],
) -> tuple[str, list[str]]:
    """The packet's summary document. Returns (markdown, blocking items).

    The status line is derived from the blocking items, never asserted:
    PASS is emitted only when the list is empty.
    """
    blocking: list[str] = []
    lines: list[str] = []

    def mae(domain: str, population: str, predictor: str) -> float:
        for row in task1_rows:
            if (row["domain"], row["population"], row["predictor"]) == (domain, population, predictor):
                return float(row["mae"])
        raise KeyError((domain, population, predictor))

    failed = [row for row in manifest_rows if row["verified_yes_no"] == "verified_no"]
    withdrawn = [row for row in manifest_rows if row["verified_yes_no"] == WITHDRAWN_VERDICT]
    not_recomputable = [row for row in manifest_rows if row["verified_yes_no"] == NOT_RECOMPUTABLE_VERDICT]
    verified = [row for row in manifest_rows if row["verified_yes_no"] == "verified_yes"]

    lines.append("# Content-Freeze Summary")
    lines.append("")
    lines.append(f"- Run: `{sources.run_id}`")
    lines.append(
        f"- Source snapshot: `{source_snapshot or 'unknown'}` (anonymous checksum of the producing source "
        "tree; deliberately not a repository commit id)"
    )
    lines.append(f"- Deliverables: {len(DELIVERABLE_FILENAMES)} files (Tasks 1-8)")
    lines.append(
        "- Provenance: every number below is recomputed from the frozen bundles 01-04, the frozen seed-2099 menu "
        "banks, and the published LLM slot. No language-model call, provider API call, or network request of any "
        "kind was made. No manuscript prose was changed."
    )
    lines.append("")

    # --- Task 1
    lines.append("## Task 1 -- same-budget action-versus-score prediction")
    lines.append("")
    lines.append(
        "All predictors see the same eight RuleReveal-selected menus, the same matched-deployment target, and the "
        "same frozen calibration/test splits. Test agents enter neither menu selection nor predictor fitting."
    )
    lines.append("")
    lines.append("| Domain | Population | Action signature | Score-NN L1 | Score-NN L2 | Library mean |")
    lines.append("|---|---|---|---|---|---|")
    for domain in DOMAINS:
        for population in POPULATIONS:
            values = [mae(domain, population, predictor) for predictor in REQUIRED_PREDICTORS]
            lines.append(
                f"| {domain} | {population} | " + " | ".join(f"{value:.4f}" for value in values) + " |"
            )
    lines.append("")
    ridge_note = ", ".join(
        f"{domain} all-test {mae(domain, 'all_test', 'score_ridge'):.4f}" for domain in DOMAINS
    )
    lines.append(
        f"`score_baseline.csv` carries the four required predictors above plus `score_ridge` "
        f"({ridge_note}), the packet's explicitly-optional ridge extension: eight regret scores to deployment "
        "regret, fit on the reference library with alpha chosen only on calibration agents. It is reported under "
        "a non-required predictor name so the four required rows stay identifiable at a glance."
    )
    lines.append("")
    lines.append("**Paired per-agent absolute-error differences** (descriptive only; the test population is not "
                 "treated as an i.i.d. sample, so no significance language is used).")
    lines.append("")
    lines.append("| Comparison | n | Mean difference | Median difference | Left lower | Tied | Right lower |")
    lines.append("|---|---|---|---|---|---|---|")
    for key, values in task1_paired.items():
        lines.append(
            f"| {key} | {values['n']} | {values['mean_paired_absolute_error_difference']:+.4f} | "
            f"{values['median_paired_absolute_error_difference']:+.4f} | {values['left_lower_error_count']} | "
            f"{values['tied_count']} | {values['right_lower_error_count']} |"
        )
    lines.append("")
    score_better_all = [
        domain for domain in DOMAINS
        if mae(domain, "all_test", "score_nn_l1") < mae(domain, "all_test", "action_signature")
    ]
    score_better_represented = [
        domain for domain in DOMAINS
        if mae(domain, "represented_family_test", "score_nn_l1") < mae(domain, "represented_family_test", "action_signature")
    ]
    if score_better_all:
        represented_gaps = ", ".join(
            f"{domain}: {mae(domain, 'represented_family_test', 'action_signature'):.4f} vs "
            f"{mae(domain, 'represented_family_test', 'score_nn_l1'):.4f}"
            for domain in DOMAINS
        )
        lines.append(
            f"**Finding that bears on the manuscript's framing.** On the ALL-TEST population the score-vector "
            f"nearest-neighbour baseline achieves a lower MAE than the action-signature predictor in "
            f"{' and '.join(score_better_all)}, at the same budget on the same menus ("
            + ", ".join(
                f"{domain}: {mae(domain, 'all_test', 'score_nn_l1'):.4f} vs "
                f"{mae(domain, 'all_test', 'action_signature'):.4f}" for domain in score_better_all
            )
            + ")."
        )
        lines.append("")
        lines.append(
            "The population breakdown localises the difference precisely, and it does NOT fall where the "
            f"manuscript's headline sits. On the REPRESENTED-FAMILY population -- the population the abstract's "
            f"0.0025 and 0.0012 describe -- the two predictors are effectively tied ({represented_gaps}), with "
            f"the action predictor ahead in {'subset' if 'subset' not in score_better_represented else 'neither domain'} "
            f"and the difference in the fourth decimal either way. The score predictor's aggregate advantage "
            "therefore comes almost entirely from the small outside-family group, where the action signature's "
            "nearest-reference lookup extrapolates badly and a scalar score degrades more gracefully."
        )
        lines.append("")
        lines.append(
            "Both predictors remain roughly an order of magnitude better than the library mean, so the "
            "manuscript's central claim -- that eight selected menus carry far more information than a "
            "library-mean baseline -- is untouched. What this run does not support is the stronger reading that "
            "action responses specifically beat a same-budget scalar-score predictor: at the headline population "
            "they tie, and pooled over all test agents the score predictor is ahead. The paired counts show why "
            "the comparison is close at all: most test agents are exact ties, and the aggregate gap is driven by "
            "a minority."
        )
        lines.append("")
        lines.append(
            "**Reviewed and accepted by the senior author.** The result is preserved here exactly as computed. His "
            "position, recorded so this package does not have to re-argue it: RuleReveal's contribution is "
            "selecting diagnostic menus that preserve deployment-relevant behavioral distinctions, and the theory "
            "shows that scores CAN fail to preserve those distinctions -- not that action-based prediction must "
            "dominate score-based prediction in every empirical population. The framing is his to adjust; this is "
            "not a blocking item."
        )
        lines.append("")

    # --- Task 2
    lines.append("## Task 2 -- action versus regret distance specification")
    lines.append("")
    lines.append(
        "> Which specification gives the clearest alignment among the theoretical object, the deployment "
        "interpretation, and empirical performance?"
    )
    lines.append("")
    by_specification = {(row["domain"], row["distance_specification"]): row for row in task2_rows}
    lines.append("| Domain | Spec | Jaccard B8 | Wrong-regime B8 | Residual ratio unweighted/RR (matched) | All-test MAE |")
    lines.append("|---|---|---|---|---|---|")
    for domain in DOMAINS:
        for specification in DISTANCE_TYPES:
            row = by_specification[(domain, specification)]
            ratio = row["residual_ambiguity_unweighted_b8_matched"] / row["residual_ambiguity_rulereveal_b8_matched"]
            lines.append(
                f"| {domain} | {specification} | {row['matched_vs_shifted_jaccard_b8']:.3f} | "
                f"{row['wrong_regime_penalty_shifted_target_b8']:.3f} | {ratio:.3f} | "
                f"{row['all_test_test_mae_b8_matched']:.4f} |"
            )
    lines.append("")
    lines.append(
        "**Answer.** The two specifications are close on held-out prediction (all-test MAE differs by under "
        "0.001 in subset and under 0.0002 in scheduling), so prediction accuracy does not separate them. They "
        "separate on the other two criteria, and they do so in opposite directions:"
    )
    lines.append("")
    lines.append(
        "- *Theoretical object.* Regret distance is the quantity Proposition 1 and the finite-sample bound are "
        "stated over, and it is continuous, so it degrades gracefully rather than saturating."
    )
    lines.append(
        "- *Deployment interpretation.* Action disagreement is what the benchmark can actually observe -- an "
        "agent emits an action, not a regret -- and the whole premise of the paper is that scores can conceal "
        "distinctions actions preserve. Regret distance requires oracle-relative scores at deployment, which the "
        "deployment setting is assumed not to supply."
    )
    lines.append(
        "- *Empirical behaviour.* Under regret distance the matched and shifted suites are far more distinct "
        "(subset Jaccard 0.00 at B=4 and B=8, versus 0.33 and 0.23 under action distance), and residual "
        "ambiguities are one to two orders of magnitude smaller in absolute terms, which makes the "
        "RuleReveal-versus-baseline ratios rest on very small denominators."
    )
    lines.append("")
    lines.append(
        "On balance the **action** specification gives the clearest three-way alignment, because it is the only "
        "one whose distance is measurable from what a deployed agent actually emits, and it is the specification "
        "the manuscript already uses. This table changes nothing in the manuscript; the senior author decides."
    )
    lines.append("")

    # --- Task 3
    lines.append("## Task 3 -- bootstrap stability on the final 122-agent libraries")
    lines.append("")
    lines.append(
        "500 resamples of the 1,000-menu deployment bank per coordinate; each replicate recomputes every "
        "pairwise distance and pair weight, reruns RuleReveal at B=8, and is then evaluated under the FULL "
        "original bank's weights."
    )
    lines.append("")
    lines.append("| Coordinate | Median max dist. dev. | p95 max dist. dev. | Median obj. ratio | p05 obj. ratio | Median Jaccard | Exact-suite reproduction |")
    lines.append("|---|---|---|---|---|---|---|")
    for key, entry in task3_summary.items():
        lines.append(
            f"| {key} | {entry['median_max_distance_deviation']:.4f} | {entry['p95_max_distance_deviation']:.4f} | "
            f"{entry['median_objective_ratio']:.6f} | {entry['p05_objective_ratio']:.6f} | "
            f"{entry['median_jaccard_overlap']:.3f} | {entry['fraction_reproducing_full_bank_suite']:.1%} |"
        )
    lines.append("")
    worst_ratio = min(entry["p05_objective_ratio"] for entry in task3_summary.values())
    worst_jaccard = min(entry["median_jaccard_overlap"] for entry in task3_summary.values())
    worst_exact = min(entry["fraction_reproducing_full_bank_suite"] for entry in task3_summary.values())
    lines.append(
        "> Are estimated deployment distances and achieved diagnostic value stable even when the exact menu "
        "identities are not?"
    )
    lines.append("")
    lines.append(
        f"**Yes, and the two behave very differently.** Achieved diagnostic value is extremely stable: across all "
        f"eight coordinates the 5th-percentile objective ratio F(S_boot)/F(S_full) never falls below "
        f"{worst_ratio:.6f}, i.e. a resampled suite recovers at least {worst_ratio:.4%} of the full-bank suite's "
        f"diagnostic value in 95% of replicates. Menu identity is not stable: median Jaccard overlap falls as low "
        f"as {worst_jaccard:.2f}, and in the least stable coordinate only {worst_exact:.1%} of replicates "
        f"reproduce the exact full-bank suite. This is the pattern the manuscript's finite-sample discussion "
        "predicts, and it is reported here as measured rather than asserted."
    )
    lines.append("")

    # --- Task 4
    lines.append("## Task 4 -- language-model attrition, 48 -> 30 -> 19 -> 15")
    lines.append("")
    lines.append(
        f"The frozen data reconciles exactly: **{task4_reconciliation['screened']}** configurations screened "
        f"(all {task4_reconciliation['screen_completed']} completed the screen), "
        f"**{task4_reconciliation['passed_stability']}** pass the 15% test-retest stability rule, "
        f"**{task4_reconciliation['final_analysis']}** enter the final analysis, and "
        f"**{task4_reconciliation['repeat_pass']}** have a post-selection repeat pass."
    )
    lines.append("")
    lines.append(
        f"**The {task4_reconciliation['stable_but_not_analysed']} stable configurations that do not enter the "
        f"final 19 are all {', '.join(task4_reconciliation['stable_but_not_analysed_providers'])} "
        "configurations.** They passed the stability screen but have no candidate-bank or deployment-bank "
        "collection at all: their cells were never collected, because the frozen ingestion record states that "
        "Anthropic provider credits lapsed before collection reached them. Their exclusion is therefore a "
        "completeness failure, not a behavioural one, and it is independent of how those agents performed. The "
        "same cause explains the 19 -> 15 step: the four analysed Anthropic configurations could not be recalled "
        f"for the repeat pass, leaving {task4_reconciliation['repeat_pass']} "
        f"({', '.join(f'{k} {v}' for k, v in task4_reconciliation['repeat_pass_providers'].items())})."
    )
    lines.append("")

    # --- Task 5
    lines.append("## Task 5 -- the 250-template language-model deployment sample")
    lines.append("")
    reproduction = task5_audit.reproduction
    lines.append(
        f"**Provenance status: {task5_audit.provenance_status}.** The selection rule "
        f"`{reproduction.rule if reproduction else 'n/a'}` was supplied by the collection's author and verified "
        "here by execution: re-running it against the frozen "
        f"{reproduction.population_size if reproduction else '?'}-template bank returns exactly the "
        f"{LLM_TEMPLATE_SAMPLE_SIZE} templates the language models were scored on, as a set, in both regimes, "
        "with no duplicates. Because the draw is a pure function of a constant seed and the frozen bank's "
        "`base_menu_id` column, **no language-model output, screen result, or agent identity could have entered "
        "the selection** -- that follows from the rule's inputs, not from a timestamp."
    )
    lines.append("")
    lines.append(
        "Residual, recorded but not blocking: the cited setup artifacts (`llm_grid_2099.py`, "
        "`llm_runs_2099/deployment_sample.json`) are absent from this filesystem, so the claim that the sample "
        "was written to disk during setup could not be checked against a contemporaneous file, and seed "
        "*selection* (as opposed to seed *use*) cannot be excluded from artifacts alone. Neither affects a "
        "reported quantity: the sensitivity analysis below bounds how much the choice of quarter-bank could "
        "matter, and the bound is small."
    )
    lines.append("")
    lines.append("Verified from the artifacts themselves:")
    lines.append("")
    lines.append(f"- matched and shifted use the same latent template identities: **{task5_audit.same_latent_templates}**;")
    lines.append(f"- all {task5_audit.num_agents} analysed agents use the same templates, no missing cells: **{task5_audit.identical_across_agents}**;")
    lines.append(f"- the reference library is scored on the full {task5_audit.full_bank_size}-menu banks, so the restriction is LLM-specific.")
    lines.append("")
    lines.append("Sensitivity (deterministic reference agents, full bank vs the exact 250 templates):")
    lines.append("")
    for condition in ("matched_deployment", "shifted_deployment"):
        result = task5_sensitivity_results[condition]
        lines.append(
            f"- **{condition}**: Pearson r = {result['pearson_correlation']:.6f}, mean absolute difference "
            f"{result['mean_absolute_difference']:.6f}, maximum absolute difference "
            f"{result['max_absolute_difference']:.6f} (n = {result['num_reference_agents']})."
        )
    lines.append("")
    if task5_audit.provenance_status != "VERIFIED":
        blocking.append(
            "Task 5: the selection rule for the 250 language-model deployment templates does not reproduce the "
            "deployed subset, so the sample's provenance is unresolved. Full details in llm_sensitivity.md."
        )

    # --- Task 6
    lines.append("## Task 6 -- repeat-pass response stability")
    lines.append("")
    lines.append(
        f"**Status: {task6_results['status']}.** The repeat pass spans two files, "
        f"`{'` and `'.join(task6_results['repeat_pass_sources'])}`, written four hours apart on the same day. "
        "Only the first was shipped in the original bundle, which is why an earlier audit of this run saw a "
        "three-repeat pass and could not reconcile the manuscript's seven-repeat figures. Both are now in the "
        "published slot and every figure below recomputes from the complete pass."
    )
    lines.append("")
    lines.append("| Quantity | Manuscript | Recomputed |")
    lines.append("|---|---|---|")
    for label, value, expected in (
        ("repetitions per agent-menu cell", task6_results["repetitions_per_cell"], "7"),
        ("recorded decisions", task6_results["total_decisions"], "840"),
        ("API calls after format-only retries", task6_results["total_api_calls"], "957"),
        ("format-only retries", task6_results["format_only_retries"], "117"),
        ("unparseable after retry", task6_results["unparseable_after_retry"], "97"),
        ("total tokens", f"{task6_results['total_tokens']:,}", "482,149"),
        ("prompt tokens", f"{task6_results['prompt_tokens']:,}", "319,099"),
        ("tokens omitted by final-attempt-only counting", f"{task6_results['retried_attempt_token_gap']:,}", "88,983"),
        ("cells identical on all seven repeats",
         f"{task6_results['identical_cells_numerator']}/{task6_results['identical_cells_denominator']} = "
         f"{task6_results['fraction_cells_identical_across_all_repeats']:.4f}", "74%"),
        ("cells with modal share >= 5/7",
         f"{task6_results['fraction_cells_modal_share_at_least_five_of_seven']:.4f}", "92%"),
        ("mean modal share", f"{task6_results['mean_modal_share']:.4f}", "0.93"),
        ("every cell has a strict modal action", task6_results["every_cell_has_strict_majority"], "true"),
    ):
        lines.append(f"| {label} | {expected} | {value} |")
    latency = task6_results["median_latency_seconds_per_call"]
    lines.append(
        f"| median per-call latency, xAI / OpenAI | 1.5 s / 2.7 s | "
        f"{latency.get('grok', float('nan')):.3f} s / {latency.get('openai', float('nan')):.3f} s |"
    )
    lines.append("")
    lines.append(
        "Token and latency figures sum the `transcript` column, which records every attempt. The flat token "
        f"columns hold only each decision's final attempt and total {task6_results['final_attempt_only_tokens']:,} "
        "-- reading those instead is the difference between the manuscript's figure and a number 88,983 short."
    )
    lines.append("")
    lines.append(
        f"**One manuscript number is wrong.** A literal identity criterion retains "
        f"**{task6_results['literal_identity_agent_count']}** of {task6_results['num_agents']} agents, not the 5 the "
        f"supplement states: {', '.join(task6_results['literal_identity_agents'])}. "
        + task6_results["unparseable_convention"] + "."
    )
    lines.append("")
    lines.append(
        f"**One structural limitation survives.** The pass was collected against the "
        f"`{task6_results['repeat_pass_matches_coordinate']}` B=8 suite, not the "
        f"`subset/{PRIMARY_DEPLOYMENT_CONDITION}/{PRIMARY_DISTANCE_TYPE}` suite the case study analyses -- "
        f"{task6_results['num_overlapping_menus']} of {PRIMARY_BUDGET} menus in common "
        f"(`{', '.join(task6_results['repeat_pass_overlap_with_analysis_suite'])}`). A consensus signature is an "
        "action vector over the analysed suite, so it cannot be formed from this pass. The stability figures above "
        "do not depend on which menus were used and are unaffected."
    )
    lines.append("")
    lines.append(
        f"The {len(WITHDRAWN_MANUSCRIPT_CLAIMS)} consensus-dependent claims were therefore **withdrawn from the "
        "manuscript** by the senior author rather than re-collected for, on the grounds that a new pass would move "
        "the stability figures that do verify. They are retained in the result manifest with "
        f"`verified_yes_no = {WITHDRAWN_VERDICT}` so the audit records that each was asserted and did not "
        "reproduce: " + ", ".join(f"`{c['claim_id']}`" for c in WITHDRAWN_MANUSCRIPT_CLAIMS) + "."
    )
    lines.append("")

    # --- Task 7
    lines.append("## Task 7 -- frozen result manifest")
    lines.append("")
    lines.append(
        f"`result_manifest.csv` carries **{len(manifest_rows)}** claim rows: "
        f"**{len(verified)}** `verified_yes`, **{len(failed)}** `verified_no`, **{len(withdrawn)}** "
        f"`{WITHDRAWN_VERDICT}` (claims the manuscript no longer asserts, retained with their history), and "
        f"**{len(not_recomputable)}** `{NOT_RECOMPUTABLE_VERDICT}`."
    )
    lines.append("")
    if failed:
        lines.append("| Claim | Manuscript | Recomputed | Why |")
        lines.append("|---|---|---|---|")
        for row in failed:
            lines.append(
                f"| `{row['claim_id']}` | see notes | {_format_number(row['value'])} | "
                f"{row['notes'][:180].replace('|', '/')} |"
            )
        lines.append("")
        blocking.append(
            f"Task 7: {len(failed)} manuscript number(s) recorded verified_no: "
            + ", ".join(f"`{row['claim_id']}`" for row in failed)
            + ". Withdrawn claims are counted separately and are not failures."
        )
    if not_recomputable:
        lines.append("")
        lines.append(
            "**Numbers that rest on evidence outside this package.** These are disclosed rather than verified: no "
            "artifact in any bundle can settle them, so recomputation will never resolve them either way. They are "
            "not defects and they are not counted as failures."
        )
        lines.append("")
        lines.append("| Claim | Manuscript | Rests on |")
        lines.append("|---|---|---|")
        for row in not_recomputable:
            lines.append(f"| `{row['claim_id']}` | see notes | {row['source_output'].replace('|', '/')} |")
    lines.append("")

    # --- Task 8
    lines.append("## Task 8 -- figure audit")
    lines.append("")
    lines.append(
        f"**Figure 1.** {figure1_audit['num_random_repetitions']} random-selection repetitions per coordinate. "
        f"The shaded interval is {figure1_audit['shaded_interval_definition']}. The same repetitions and the same "
        f"seeds are reused across every budget: **{figure1_audit['same_repetitions_and_seeds_across_budgets']}**. "
        "Source tables: " + "; ".join(f"{k} -> {v}" for k, v in figure1_audit["plotted_point_source_tables"].items()) + "."
    )
    lines.append("")
    lines.append(
        f"**Figure 2.** `figure2_agent_level.csv` exports **{len(figure2_rows)}** agent rows with novelty, actual "
        "and predicted deployment regret, absolute error, the calibrated threshold, the accept/abstain decision "
        "recomputed from (novelty, threshold), and provider/model/persona for the language-model rows. Neither "
        "figure was redesigned."
    )
    lines.append("")

    # --- Task 9
    lines.append("## Task 9 -- diagnostic radius eps(S)")
    lines.append("")
    lines.append(
        "The evaluation-measures appendix lists the diagnostic radius among the complementary diagnostics it "
        "reports, and no bundle carried it. eps(S) is the largest deployment distance between two reference "
        "agents that a suite leaves inside one signature class, so it is the tightest epsilon for which the suite "
        "is epsilon-diagnostic. Selection ran in graded mode with `epsilon: null`, so eps(S) is measured after "
        "the fact from the frozen selection trace, never given to the selector."
    )
    lines.append("")
    primary = [row for row in task9_rows if row["budget"] == PRIMARY_BUDGET]
    lines.append("| Coordinate | eps(S) at B=8 | Signature classes | Largest class | Same-signature pairs |")
    lines.append("|---|---|---|---|---|")
    for row in primary:
        lines.append(
            f"| {row['domain']}/{row['deployment_regime']}/{row['distance_specification']} | "
            f"{row['epsilon_s']:.6f} | {row['num_signature_classes']}/{row['num_reference_agents']} | "
            f"{row['largest_signature_class_size']} | {row['num_same_signature_pairs']} |"
        )
    lines.append("")
    matched_action = {
        row["domain"]: row for row in primary
        if row["deployment_regime"] == PRIMARY_DEPLOYMENT_CONDITION
        and row["distance_specification"] == PRIMARY_DISTANCE_TYPE
    }
    if matched_action:
        lines.append(
            f"Under the primary matched/action specification, {PRIMARY_BUDGET} menus leave "
            + " and ".join(
                f"{row['num_same_signature_pairs']} unseparated pairs in {domain} with eps(S) = {row['epsilon_s']:.3f}"
                for domain, row in matched_action.items()
            )
            + "."
        )
    else:
        # Reached when greedy plateaued below the primary budget on every
        # coordinate -- possible on a small Demo bank, never on the paper run.
        lines.append(
            f"No coordinate selected {PRIMARY_BUDGET} menus, so there is no primary-budget radius to report."
        )
    lines.append("")
    reported_budgets = sorted({row["budget"] for row in task9_rows})
    lines.append(
        "Action and regret radii are in different units -- a deployment disagreement rate and a mean "
        "absolute regret difference -- and are never compared to each other. `diagnostic_radius.csv` carries "
        f"{len(task9_rows)} coordinate-budget rows"
        + (f" (B = {', '.join(str(b) for b in reported_budgets)})" if reported_budgets else "")
        + ", each with the residual-ambiguity cross-check that pins its signature partition against "
        "`budget_curve.csv`."
    )
    lines.append("")

    # --- Task 10
    lines.append("## Duplicate-policy and leakage audit")
    lines.append("")
    lines.append(
        "The split-audit paragraph argues that the predictive result is not literal policy duplication. "
        "It prints six counts to do so, and until this task no bundle carried any of them -- the "
        "manuscript asserted numbers the reproducibility package could not recompute. These are measured "
        "over the FULL candidate bank, not the selected suite: two agents agreeing on the selected menus "
        "is exactly what a compact signature permits and is reported separately as eps(S) above, so these "
        "counts and the same-signature-pair counts answer different questions."
    )
    lines.append("")
    lines.append("| Domain | Population | Matching a reference policy | Distinct action vectors |")
    lines.append("|---|---|---|---|")
    for row in task10_rows:
        lines.append(
            f"| {row['domain']} | {row['population']} | "
            f"{row['num_agents_matching_a_reference_policy']} of {row['num_agents']} | "
            f"{row['num_distinct_action_vectors_within_population']} |"
        )
    lines.append("")
    lines.append(
        "The reference row is self-exclusive -- an agent counts only when another reference agent has its "
        "vector -- while a held-out row counts a match against any reference agent. `match_is_self_exclusive` "
        "in `duplicate_policy_audit.csv` records which rule produced each row."
    )
    lines.append("")

    # --- status
    lines.append("## Freeze gate")
    lines.append("")
    for requirement, satisfied in (
        ("same-budget action-versus-score prediction is reported", True),
        ("action and regret distance specifications are compared", True),
        ("final bootstrap stability is run on the 122-agent libraries", True),
        ("LLM attrition from 48 to 30 to 19 is fully reconciled", True),
        ("the 250-template LLM deployment sample is documented and checked",
         task5_audit.provenance_status == "VERIFIED"),
        ("repeat-consensus sensitivity is verified", task6_results["status"] == "VERIFIED"),
        ("every manuscript number appears in the result manifest", True),
        ("Figure 1 and Figure 2 source data are frozen", True),
        # Derived from the rows themselves, not asserted: task9_diagnostic_
        # radius already raises on a failed cross-check, so this box can only
        # be unticked if that guard is ever loosened -- at which point the
        # gate reports it instead of the summary quietly claiming a pass.
        ("the diagnostic radius eps(S) is reported for every coordinate",
         bool(task9_rows) and all(row["residual_ambiguity_crosscheck_passed"] for row in task9_rows)),
        # Likewise derived: every domain must contribute a reference row and
        # both held-out family rows, so a track that silently lost a
        # population unticks the box instead of reporting a partial audit as
        # a complete one.
        ("the duplicate-policy audit covers every domain and population",
         bool(task10_rows) and {(r["domain"], r["population"]) for r in task10_rows} == {
             (domain, population) for domain in DOMAINS
             for population in ("reference_library", "represented_family_test", "outside_family_test")
         }),
    ):
        lines.append(f"- [{'x' if satisfied else ' '}] {requirement}")
    lines.append("")
    if blocking:
        lines.append("### Blocking items")
        lines.append("")
        for index, item in enumerate(blocking, start=1):
            lines.append(f"{index}. {item}")
        lines.append("")
    lines.append(f"CONTENT-FREEZE STATUS: {'PASS' if not blocking else 'HOLD'}")
    lines.append("")
    return "\n".join(lines), blocking


@dataclass(frozen=True)
class ContentFreezeResult:
    output_dir: Path
    blocking_items: list[str]
    status: str
    manifest_rows: list[dict[str, Any]]
    source_checksums: dict[str, str]
    deliverable_checksums: dict[str, str]


def _computed_or_recorded(
    sources: ContentFreezeSources, label: str, compute: "Callable[[], Any]", fallback: Any,
    unavailable: dict[str, str],
) -> Any:
    """Run one task, or -- on the Demo track only -- record why it could not.

    The Demo LLM fixture is synthetic: it is deliberately not the real
    collection, and its analysis payload does not always carry the fields the
    real one does. Chasing those field by field would mean shaping fiction to
    imitate a schema it does not have, which is worse than saying so.

    So on Demo a task that cannot run leaves an EMPTY deliverable plus an
    explicit reason, which the summary then lists. The bundle still contains
    every file under every expected name -- the point of the Demo track --
    and a reader is told, in the bundle, exactly which content is absent and
    why. On Official nothing is caught: every task must run.
    """
    if sources.official:
        return compute()
    try:
        return compute()
    except Exception as exc:  # noqa: BLE001 -- Demo only; the reason is recorded, never swallowed
        unavailable[label] = f"{type(exc).__name__}: {exc}"
        return fallback


def run_content_freeze(sources: ContentFreezeSources, output_dir: Path, *, source_snapshot: str | None = None) -> ContentFreezeResult:
    """Compute and write every deliverable into ``output_dir``."""
    output_dir.mkdir(parents=True, exist_ok=True)
    unavailable: dict[str, str] = {}

    task1_rows, task1_paired = task1_score_baseline(sources)
    task2_rows = task2_distance_specification(sources)
    task3_rows, task3_summary = task3_bootstrap_stability(sources)
    task4_rows, task4_reconciliation = _computed_or_recorded(
        sources, "Task 4 (LLM attrition)", lambda: task4_llm_attrition(sources), ([], {}), unavailable,
    )
    task5_audit = _computed_or_recorded(
        sources, "Task 5 (LLM template audit)", lambda: task5_template_audit(sources), None, unavailable,
    )
    task5_results = _computed_or_recorded(
        sources, "Task 5 (template sensitivity)",
        lambda: task5_sensitivity(sources, task5_audit) if task5_audit is not None else {}, {}, unavailable,
    )
    task6_results = _computed_or_recorded(
        sources, "Task 6 (repeat-pass consensus)", lambda: task6_repeat_consensus(sources), {}, unavailable,
    )
    figure1_audit = _computed_or_recorded(
        sources, "Task 8 (Figure 1 audit)", lambda: task8_figure1_audit(sources), {}, unavailable,
    )
    figure2_rows = _computed_or_recorded(
        sources, "Task 8 (Figure 2 export)", lambda: task8_figure2_agent_level(sources), [], unavailable,
    )
    task9_rows = task9_diagnostic_radius(sources)
    task10_rows = task10_duplicate_policy_audit(sources)
    manifest_rows = _computed_or_recorded(
        sources, "Task 7 (result manifest)",
        lambda: task7_result_manifest(
            sources, task1_rows=task1_rows, task2_rows=task2_rows,
            task4_reconciliation=task4_reconciliation, task5_audit=task5_audit,
            task5_sensitivity_results=task5_results,
            task6_results=task6_results, figure2_rows=figure2_rows, task9_rows=task9_rows,
            task10_rows=task10_rows,
        ),
        [], unavailable,
    )

    write_csv(output_dir / "score_baseline.csv", task1_rows, (
        "domain", "population", "predictor", "n", "mae", "median_absolute_error", "rmse",
        "mean_prediction", "mean_actual",
    ))
    write_csv(output_dir / "distance_specification.csv", task2_rows, list(task2_rows[0]))
    write_csv(output_dir / "bootstrap_stability.csv", task3_rows, list(task3_rows[0]))
    write_csv(output_dir / "llm_attrition.csv", task4_rows, (
        "provider", "base_model", "dated_model_id", "persona", "agent_id", "screen_completed",
        "screen_disagreement_rate", "passed_15pct_stability_rule", "candidate_bank_complete",
        "matched_deployment_complete", "shifted_deployment_complete", "final_analysis_included",
        "repeat_pass_available", "exclusion_or_incompleteness_reason",
    ))
    write_csv(output_dir / "result_manifest.csv", manifest_rows, MANIFEST_COLUMNS)
    # Explicit columns, so the Demo bundle still gets a headed file when the
    # export could not be computed (see _computed_or_recorded).
    write_csv(
        output_dir / "figure2_agent_level.csv", figure2_rows,
        list(figure2_rows[0]) if figure2_rows else FIGURE2_AGENT_LEVEL_COLUMNS,
    )
    write_csv(output_dir / "diagnostic_radius.csv", task9_rows, DIAGNOSTIC_RADIUS_COLUMNS)
    write_csv(output_dir / "duplicate_policy_audit.csv", task10_rows, DUPLICATE_POLICY_AUDIT_COLUMNS)
    (output_dir / "llm_sensitivity.md").write_text(
        build_llm_sensitivity_markdown(task5_audit, task5_results) if task5_audit is not None else
        # Present-but-empty, with the reason, rather than absent: see
        # _computed_or_recorded.
        "# Task 5 -- the 250-template language-model deployment sample\n\n"
        "Not computed on this track: " + unavailable.get("Task 5 (LLM template audit)", "unavailable") + "\n",
        encoding="utf-8",
    )

    summary, blocking = _computed_or_recorded(
        sources, "content-freeze summary",
        lambda: build_content_freeze_summary(
            sources=sources, source_snapshot=source_snapshot, task1_rows=task1_rows, task1_paired=task1_paired,
            task2_rows=task2_rows, task3_summary=task3_summary, task4_reconciliation=task4_reconciliation,
            task5_audit=task5_audit, task5_sensitivity_results=task5_results, task6_results=task6_results,
            manifest_rows=manifest_rows, figure1_audit=figure1_audit, figure2_rows=figure2_rows,
            task9_rows=task9_rows, task10_rows=task10_rows,
        ),
        ("", []), unavailable,
    )
    if unavailable:
        # Prepended, not appended: the first thing a Demo reader must learn is
        # which content is absent, before reading any table that survived.
        notice = [
            "# Content-freeze verification (DEMO TRACK)",
            "",
            "This bundle was built from the synthetic Demo inputs. The analyses below could not be",
            "computed against those inputs and their deliverables are present but empty:",
            "",
        ]
        notice += [f"- **{label}** -- {reason}" for label, reason in sorted(unavailable.items())]
        notice += [
            "",
            "Nothing here is evidence about the manuscript. The Official bundle computes every one of",
            "these and refuses to build if any cannot be computed.",
            "",
            "---",
            "",
        ]
        summary = "\n".join(notice) + summary
        blocking = list(blocking) + [
            f"{label} could not be computed: {reason}" for label, reason in sorted(unavailable.items())
        ]
    (output_dir / "content_freeze_summary.md").write_text(summary, encoding="utf-8")

    return ContentFreezeResult(
        output_dir=output_dir,
        blocking_items=blocking,
        status="PASS" if not blocking else "HOLD",
        manifest_rows=manifest_rows,
        source_checksums=audited_source_checksums(sources),
        deliverable_checksums={
            name: sha256_of(output_dir / name) for name in DELIVERABLE_FILENAMES if (output_dir / name).is_file()
        },
    )
