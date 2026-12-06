"""Column contracts and configuration dataclasses for menu banks.

This module is the single source of truth for CSV column names and for the
shape of the YAML configuration files, so generators, validators, and
previews cannot drift apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

DOMAINS = ("subset", "scheduling")
BANKS = ("candidate", "matched_deployment", "shifted_deployment")
CANDIDATE_CONDITIONS = ("standard", "stress")

# --- CSV column contracts -------------------------------------------------

# base_menu_id: for matched_deployment/shifted_deployment menus, the shared
# template ID that produced both the matched and shifted version of this
# menu (see docs/MENU_BANK_DESIGN.md's paired-deployment design). Blank for
# candidate menus, which are not paired with anything.
#
# candidate_condition: "standard" or "stress" for candidate menus (see
# CANDIDATE_CONDITIONS); blank for matched_deployment/shifted_deployment
# menus, which have no such split.
SUBSET_MENU_COLUMNS = [
    "menu_id",
    "domain",
    "bank",
    "bank_menu_index",
    "base_menu_id",
    "candidate_condition",
    "generation_seed",
    "generator_version",
    "num_items",
    "capacity",
    "max_selected",
    "risk_coefficient",
    "category_overlap_penalty",
    "num_categories",
    "num_complementarity_pairs",
    "shift_variable",
]

SUBSET_ITEM_COLUMNS = [
    "menu_id",
    "item_id",
    "item_index",
    "reward",
    "cost",
    "risk",
    "category",
]

SUBSET_COMPLEMENTARITY_COLUMNS = [
    "menu_id",
    "item_id_1",
    "item_id_2",
    "bonus",
]

SCHEDULING_MENU_COLUMNS = [
    "menu_id",
    "domain",
    "bank",
    "bank_menu_index",
    "base_menu_id",
    "candidate_condition",
    "generation_seed",
    "generator_version",
    "num_jobs",
    "time_capacity",
    "max_selected_jobs",
    "num_setup_families",
    "setup_switch_time",
    "setup_switch_penalty",
    "completion_time_coefficient",
    "shift_variable",
]

# menu_summary.csv: one row per *generation attempt* (accepted or rejected)
# across all six banks of a run -- the shared oracle/feasibility diagnostic
# output (see rulereveal.oracle). Rejected attempts are never published as
# menus.csv/items.csv/jobs.csv rows, but are still logged here so rejection
# rates are auditable; their menu_id uses a REJECTED marker (see
# generators.common.format_rejected_menu_id) and is guaranteed never to
# collide with a published menu_id.
MENU_SUMMARY_COLUMNS = [
    "domain",
    "bank",
    "menu_id",
    "base_menu_id",
    "candidate_condition",
    "feasible_action_count",
    "oracle_action_id",
    "oracle_action_size",
    "best_feasible_utility",
    "worst_feasible_utility",
    "utility_range",
    "oracle_tie_count",
    "oracle_tie_fraction",
    "accepted",
    "rejection_reason",
    "generator_version",
    "configuration_hash",
]

SCHEDULING_JOB_COLUMNS = [
    "menu_id",
    "job_id",
    "job_index",
    "reward",
    "processing_time",
    "setup_family",
    "deadline",
    "lateness_penalty",
]

# Candidate-menu structured embeddings (menu_embeddings.csv). Generated only
# for the candidate bank -- never matched_deployment or shifted_deployment,
# since only candidate menus are ever selected from. See
# src/rulereveal/menu_embeddings.py.

SUBSET_EMBEDDING_COLUMNS = [
    "menu_index",
    "menu_id",
    "num_items",
    "capacity",
    "max_selected",
    "capacity_per_item",
    "reward_mean",
    "reward_std",
    "reward_min",
    "reward_max",
    "cost_mean",
    "cost_std",
    "cost_min",
    "cost_max",
    "risk_mean",
    "risk_std",
    "risk_min",
    "risk_max",
    "num_categories",
    "category_concentration",
    "num_complementarity_pairs",
    "complementarity_bonus_mean",
    "complementarity_bonus_std",
    "complementarity_bonus_min",
    "complementarity_bonus_max",
    "risk_coefficient",
    "category_overlap_penalty",
]

SCHEDULING_EMBEDDING_COLUMNS = [
    "menu_index",
    "menu_id",
    "num_jobs",
    "time_capacity",
    "max_selected_jobs",
    "capacity_per_job",
    "reward_mean",
    "reward_std",
    "reward_min",
    "reward_max",
    "processing_time_mean",
    "processing_time_std",
    "processing_time_min",
    "processing_time_max",
    "deadline_mean",
    "deadline_std",
    "deadline_min",
    "deadline_max",
    "lateness_penalty_mean",
    "lateness_penalty_std",
    "lateness_penalty_min",
    "lateness_penalty_max",
    "num_setup_families",
    "setup_family_concentration",
    "setup_switch_time",
    "setup_switch_penalty",
    "completion_time_coefficient",
]

# --- J2 CSV contracts (the matrix producer matrices, deployment weights, results) -----

REFERENCE_AGENT_COLUMNS = ["agent_index", "agent_id", "agent_family", "current_prior"]

# agent_registry.csv (optional companion to reference_agents.csv, shared
# across both domains, one row per agent the matrix producer has -- reference,
# calibration, AND test): richer metadata than reference_agents.csv
# carries. Split usage is strictly scoped:
#   reference   -- may be used for J2 pair distances/weights, candidate
#                  coverage, and RuleReveal/baseline menu selection.
#   calibration -- must never influence menu selection; used only for
#                  novelty, prediction error, risk-coverage, and
#                  abstention-threshold selection.
#   test        -- must influence neither menu selection nor threshold
#                  selection; used only for final evaluation after a
#                  threshold has been explicitly frozen.
# (see docs/J2_DATA_CONTRACT.md). Not required for J2 itself to run -- an
# older matrix export with only reference_agents.csv remains valid.
AGENT_REGISTRY_COLUMNS = [
    "agent_id",
    "domain",
    "split",
    "family",
    "architecture",
    "objective_or_training_regime",
    "seed",
    "represented_family",
    "artifact_version",
]
AGENT_REGISTRY_SPLITS = ("reference", "calibration", "test")

# Legacy (pre-calibration/test) split contract. A registry containing
# split=="held_out" rows is never silently reassigned to calibration/test
# (that would risk leakage) -- see j2_data.detect_legacy_registry_split.
LEGACY_AGENT_REGISTRY_SPLITS = ("reference", "held_out")

# raw_regret.csv (optional companion to regret.csv, one per bank): same
# shape/labeling contract as regret.csv (agent_id first column, menu-id
# headers), but values are raw_regret = best_feasible_utility -
# selected_action_utility -- finite and nonnegative, with no [0, 1] bound
# (regret.csv's normalized_regret = raw_regret / (best_feasible_utility -
# worst_feasible_utility), 0 when that denominator is 0, is the version
# actually required). When both files are present for a bank, J2
# cross-checks them against that bank's menu_summary.csv
# best/worst_feasible_utility for consistency.

# actions.csv / regret.csv (the matrix producer's per-bank matrices): first column is
# always this fixed label; every remaining column header is a generated
# menu ID (variable per bank, so there is no fixed column list to declare
# here the way there is for the other schemas above). See
# docs/J2_DATA_CONTRACT.md.
MATRIX_CSV_AGENT_ID_COLUMN = "agent_id"

# evaluation_actions.csv (optional, one per domain, lives under the
# candidate/ bank only): calibration/test agents' candidate-bank action
# signatures. Same agent_id-first-column + variable-menu-id-header shape
# as actions.csv, but restricted to agents registered split in
# {"calibration", "test"} in agent_registry.csv for this domain (the
# registry, not the filename, determines which rows are calibration vs.
# test). Never contains reference-agent rows -- reference agents' actions
# live only in actions.csv, preserving the leakage guarantee that
# calibration/test data can never reach J2 pair-distance/menu-selection
# code. A partial menu-id column set (a subset of the candidate bank's
# menu ids) is valid, since novelty only ever needs signatures for
# actually-selected menus.

# evaluation_deployment_regret.csv (optional, one per domain per
# deployment bank -- matched_deployment or shifted_deployment, never
# combined): calibration/test agents' own normalized-regret rows on that
# one deployment bank. Same shape as regret.csv, but the menu-id column
# set must exactly equal that bank's full menu set (computing an agent's
# mean deployment regret requires every menu in the bank, since deployment
# banks have no "selected subset" the way the candidate bank does).

# --- Legacy: heldout_actions.csv / heldout_deployment_regret.csv ---------
# These names were used only in ad hoc test fixtures before this contract
# was formalized and were never produced by rulereveal.demo_matrices in
# any released bundle -- there is no real external data using them, so
# the formalized contract uses evaluation_actions.csv /
# evaluation_deployment_regret.csv instead, with no migration needed.

DEPLOYMENT_WEIGHT_COLUMNS = ["menu_index", "menu_id", "weight"]

PAIR_INDEX_COLUMNS = ["pair_bit_index", "agent_i_index", "agent_i_id", "agent_j_index", "agent_j_id"]

MENU_COVERAGE_COLUMNS = ["menu_index", "menu_id", "coverage_bitset_decimal", "num_pairs_covered"]

PAIR_WEIGHTS_COLUMNS = [
    "agent_i_index",
    "agent_i_id",
    "agent_j_index",
    "agent_j_id",
    "distance",
    "prior_i",
    "prior_j",
    "pair_weight",
    "mode",
    "epsilon",
]

# --- Novelty / abstention (calibration / test) contracts --------------------

# Historically the fine-grained partition of a single "held_out" agent
# split; the values happen to coincide with the new top-level
# AGENT_REGISTRY_SPLITS calibration/test names, but that is coincidental,
# not a shared column -- HELDOUT_PARTITIONS/heldout_partition is retained
# only for legacy heldout_predictions.csv support. New code determines an
# agent's split from agent_registry.csv's own "split" column directly.
HELDOUT_PARTITIONS = ("calibration", "test")

# heldout_predictions.csv (legacy, optional): historically the matrix producer's own
# precomputed predicted_regret/actual_regret/prediction_error per held-out
# agent x domain -- rulereveal only imported these, never recomputed them.
# As of the reference/calibration/test workflow, rulereveal computes its
# own predicted_regret (mean deployment regret of the tied-nearest
# reference agents) and actual_regret (from the calibration/test agent's
# own evaluation_deployment_regret.csv row) -- see rulereveal.novelty.
# compute_predictions. heldout_predictions.csv is kept, under its original
# name, strictly for backward-compatible display of OLD results; it is
# never required or consulted for a new calibration/test computation.
HELDOUT_PREDICTIONS_COLUMNS = [
    "agent_id",
    "domain",
    "heldout_partition",
    "predicted_regret",
    "actual_regret",
    "prediction_error",
]

# calibration_novelty_scores.csv (rulereveal-computed, from the confirmed
# formula -- see rulereveal.novelty.compute_novelty_score): one row per
# calibration/test agent x domain x selection (a specific method/budget's
# selected candidate menus). Reused unchanged for both calibration and test
# splits. "split" holds the current reference/calibration/test registry
# terminology directly (never the retired "heldout_partition" name -- that
# name predated the calibration/test split concept and, despite the
# coincidentally-identical string values, was never the same column).
NOVELTY_SCORES_COLUMNS = [
    "agent_id",
    "domain",
    "split",
    "represented_family",
    "novelty_score",
    "nearest_reference_agent_id",
    "nearest_reference_tie_count",
    "selected_menu_count",
    "nearest_reference_tie_ids",  # pipe-joined: the FULL tied set, not just the lexicographic winner + a count
]

# calibration_risk_coverage.csv (rulereveal-computed aggregation over
# calibration_novelty_scores.csv + a prediction_error, swept over a
# threshold grid): one row per (threshold, split). Reused unchanged for
# both calibration and test splits. accepted_percentage/abstained_percentage
# are always shown alongside the raw counts (never percentage alone -- see
# the confirmed risk-coverage-curve requirement); meets_minimum_accepted_
# count and the three eligible_tolerance_* flags describe eligibility under
# the confirmed abstention rule (MIN_ACCEPTED_CALIBRATION_COUNT,
# CALIBRATION_SENSITIVITY_TOLERANCES) at this exact threshold.
RISK_COVERAGE_COLUMNS = [
    "threshold",
    "split",
    "accepted_count",
    "abstained_count",
    "coverage",
    "accepted_percentage",
    "abstained_percentage",
    "prediction_risk",
    "meets_minimum_accepted_count",
    "eligible_tolerance_0025",
    "eligible_tolerance_005",
    "eligible_tolerance_010",
]

# calibration_predictions.csv / test_predictions.csv (rulereveal-computed,
# see rulereveal.novelty.compute_predictions): one row per calibration/test
# agent, carrying both the novelty half (as in NOVELTY_SCORES_COLUMNS) and
# the new prediction half in a single record. deployment_condition/
# selected_menu_checksum/result_id/calibration_analysis_id anchor every
# row's provenance and are always populated (never left blank): on
# calibration_predictions.csv rows, calibration_analysis_id self-references
# the analysis the row itself lives inside; on test_predictions.csv rows,
# it identifies the calibration analysis whose frozen threshold this test
# evaluation applied. frozen_threshold_id/test_evaluation_id are
# deliberately NOT columns here (unlike the file-level JSON payloads that
# carry them) -- a calibration row is written before either artifact
# exists, so there is nothing truthful to populate at that stage; a test
# row's own identity chain is fully recorded in that split's
# test_evaluation.json instead, one level up from the per-agent CSV.
PREDICTION_RECORD_COLUMNS = [
    "agent_id",
    "domain",
    "split",
    "represented_family",
    "novelty_score",
    "nearest_reference_agent_id",
    "nearest_reference_tie_count",
    "predicted_regret",
    "actual_regret",
    "prediction_error",
    "signature_free_baseline_prediction",  # reference-library mean deployment regret -- the null-model baseline predicted_regret must beat
    "signature_free_baseline_error",  # abs(actual_regret - signature_free_baseline_prediction)
    "deployment_condition",
    "selected_menu_checksum",
    "result_id",
    "calibration_analysis_id",
    "nearest_reference_tie_ids",  # pipe-joined: the FULL tied set, not just the lexicographic winner + a count
]

# test_abstention_decisions.csv (rulereveal-computed): one row per test
# agent, applying the frozen threshold's accept/abstain rule.
# frozen_threshold is blank/null and decision is unconditionally "abstain"
# for every row when the frozen artifact's status is "abstain_all" (never
# a "<=" comparison against a null threshold).
TEST_ABSTENTION_DECISIONS_COLUMNS = [
    "agent_id",
    "domain",
    "represented_family",
    "novelty_score",
    "frozen_threshold",
    "decision",
    "predicted_regret",
    "actual_regret",
    "prediction_error",
    "signature_free_baseline_prediction",
    "signature_free_baseline_error",
    "nearest_reference_agent_id",
    "nearest_reference_tie_count",
    "nearest_reference_tie_ids",  # pipe-joined: the FULL tied set, not just the lexicographic winner + a count
]

# abstention_threshold.json field contract. "threshold" is a float except
# when status == "abstain_all", in which case it is null/None -- never 0.0
# or the smallest observed novelty value, so a novelty-zero agent is never
# spuriously accepted by an abstain-all threshold. result_id/
# calibration_analysis_id/frozen_threshold_id anchor the layered identity
# chain (see rulereveal.j6's compute_calibration_analysis_id /
# compute_frozen_threshold_id). "minimum_accepted_count" reflects the
# current contract (present on every artifact frozen since the
# minimum_accepted_count provenance correction) -- artifacts frozen before
# that correction lack it; readers must treat it as optional and fall back
# to MIN_ACCEPTED_CALIBRATION_COUNT, never require it unconditionally.
ABSTENTION_THRESHOLD_REQUIRED_FIELDS = {
    "status",
    "threshold",
    "selection_rule",
    "maximum_calibration_mae",
    "calibration_coverage",
    "calibration_accepted_mae",
    "minimum_accepted_count",
    "budget",
    "method",
    "domain",
    "deployment_condition",
    "distance_type",
    "distance_mode",
    "menu_run_id",
    "result_id",
    "calibration_analysis_id",
    "frozen_threshold_id",
    "selected_menu_checksum",
    "reference_registry_checksum",
    "calibration_registry_checksum",
    "matrix_bundle_checksum",
    "calibration_agent_ids",
    "created_at",
    "rule_status",
}
# THRESHOLD_STATUSES: the FROZEN ARTIFACT's own vocabulary (abstention_
# threshold.json's "status" field) -- "frozen" here is always true, because
# this artifact only exists as the result of an explicit user freeze
# action (see rulereveal.j6.freeze_threshold).
THRESHOLD_STATUSES = ("frozen", "abstain_all")
# THRESHOLD_SELECTION_STATUSES: the SELECTION ALGORITHM's own vocabulary
# (rulereveal.novelty.select_abstention_threshold_by_max_mae's return
# value, and calibration_analysis.json's "suggested_threshold.status") --
# "threshold_found" describes only "a usable threshold exists," before any
# freeze action has happened. Never "frozen": conflating this with
# THRESHOLD_STATUSES was a historical bug (a pre-freeze suggestion
# displaying "frozen"). freeze_threshold explicitly maps
# "threshold_found" -> "frozen" at the one place a real freeze artifact is
# created; nothing else should perform that mapping or treat the two
# vocabularies as interchangeable.
THRESHOLD_SELECTION_STATUSES = ("threshold_found", "abstain_all")
# THRESHOLD_RULE_STATUSES: abstention_threshold.json's "rule_status" field.
# the senior author confirmed all three calibration-MAE tolerances
# (CALIBRATION_SENSITIVITY_TOLERANCES = 0.025, 0.05, 0.10) as legitimate,
# reportable outcomes of the confirmed abstention rule -- 0.05 is the
# confirmed PRIMARY tolerance (freezable for final test evaluation);
# 0.025/0.10 are confirmed SENSITIVITY tolerances (reported alongside the
# primary result, never itself frozen for final test evaluation, and never
# labeled "provisional"). "provisional_pending_approval" is reserved for a
# tolerance outside this confirmed set entirely (unreachable through the
# HTTP freeze endpoint, which only ever accepts the confirmed tolerances).
THRESHOLD_RULE_STATUSES = ("confirmed_primary", "confirmed_sensitivity", "provisional_pending_approval")

# Confirmed abstention rule (the senior author): tau* = max{tau : accepted
# calibration MAE <= CONFIRMED_CALIBRATION_MAE_TOLERANCE and
# accepted_count(tau) >= MIN_ACCEPTED_CALIBRATION_COUNT}; abstain_all
# (threshold=None) if no tau satisfies both. Only this exact tolerance may
# ever be frozen for test evaluation (see rulereveal.j6.freeze_threshold);
# 0.025/0.10 are sensitivity-only (see CALIBRATION_SENSITIVITY_TOLERANCES).
CONFIRMED_CALIBRATION_MAE_TOLERANCE = 0.05
MIN_ACCEPTED_CALIBRATION_COUNT = 10
# Confirmed threshold-sensitivity tolerances (rulereveal.novelty.
# compute_threshold_sensitivity) -- 0.05 is always the primary/freezable one.
CALIBRATION_SENSITIVITY_TOLERANCES = (0.025, 0.05, 0.10)
# Kept for backward compatibility with existing call sites that pass no
# explicit maximum_calibration_mae -- now equal to the confirmed primary
# tolerance rather than the old provisional default of 0.10.
DEFAULT_MAXIMUM_CALIBRATION_MAE = CONFIRMED_CALIBRATION_MAE_TOLERANCE
SELECTION_RULE_LARGEST_COVERAGE_SUBJECT_TO_MAE = "largest_coverage_subject_to_calibration_mae"

# --- Matrix-bundle provenance vocabulary -------------------------------------

DATA_SOURCE_EXTERNAL = "external"
DATA_SOURCE_HYBRID = "hybrid"
SPLITS_FOR_PROVENANCE = ("reference", "calibration", "test")


# --- Configuration dataclasses ---------------------------------------------


@dataclass(frozen=True)
class SubsetDistribution:
    """One bank's worth of subset-generation parameters (a YAML section)."""

    items_per_menu: tuple[int, int]
    reward_range: tuple[int, int]
    cost_range: tuple[int, int]
    risk_range: tuple[float, float]
    capacity_range: tuple[int, int]
    max_selected: int
    number_of_categories: tuple[int, int]
    complementarity_pairs_per_menu: tuple[int, int]
    complementarity_bonus_range: tuple[int, int]
    risk_coefficient: float
    category_overlap_penalty: float
    shift_variable: str = "none"

    @staticmethod
    def from_dict(data: dict) -> "SubsetDistribution":
        return SubsetDistribution(
            items_per_menu=tuple(data["items_per_menu"]),
            reward_range=tuple(data["reward_range"]),
            cost_range=tuple(data["cost_range"]),
            risk_range=tuple(data["risk_range"]),
            capacity_range=tuple(data["capacity_range"]),
            max_selected=int(data["max_selected"]),
            number_of_categories=tuple(data["number_of_categories"]),
            complementarity_pairs_per_menu=tuple(data["complementarity_pairs_per_menu"]),
            complementarity_bonus_range=tuple(data["complementarity_bonus_range"]),
            risk_coefficient=float(data["risk_coefficient"]),
            category_overlap_penalty=float(data["category_overlap_penalty"]),
            shift_variable=str(data.get("shift_variable", "none")),
        )

    def to_comparable_dict(self) -> dict:
        """Dict view excluding shift_variable, used for parity/shift checks."""
        return {
            "items_per_menu": self.items_per_menu,
            "reward_range": self.reward_range,
            "cost_range": self.cost_range,
            "risk_range": self.risk_range,
            "capacity_range": self.capacity_range,
            "max_selected": self.max_selected,
            "number_of_categories": self.number_of_categories,
            "complementarity_pairs_per_menu": self.complementarity_pairs_per_menu,
            "complementarity_bonus_range": self.complementarity_bonus_range,
            "risk_coefficient": self.risk_coefficient,
            "category_overlap_penalty": self.category_overlap_penalty,
        }


@dataclass(frozen=True)
class SchedulingDistribution:
    """One bank's worth of scheduling-generation parameters (a YAML section)."""

    jobs_per_menu: tuple[int, int]
    reward_range: tuple[int, int]
    processing_time_range: tuple[int, int]
    deadline_range: tuple[int, int]
    lateness_penalty_range: tuple[int, int]
    time_capacity_range: tuple[int, int]
    max_selected_jobs: int
    number_of_setup_families: tuple[int, int]
    setup_switch_time: int
    setup_switch_penalty: float
    completion_time_coefficient: float
    shift_variable: str = "none"

    @staticmethod
    def from_dict(data: dict) -> "SchedulingDistribution":
        return SchedulingDistribution(
            jobs_per_menu=tuple(data["jobs_per_menu"]),
            reward_range=tuple(data["reward_range"]),
            processing_time_range=tuple(data["processing_time_range"]),
            deadline_range=tuple(data["deadline_range"]),
            lateness_penalty_range=tuple(data["lateness_penalty_range"]),
            time_capacity_range=tuple(data["time_capacity_range"]),
            max_selected_jobs=int(data["max_selected_jobs"]),
            number_of_setup_families=tuple(data["number_of_setup_families"]),
            setup_switch_time=int(data["setup_switch_time"]),
            setup_switch_penalty=float(data["setup_switch_penalty"]),
            completion_time_coefficient=float(data["completion_time_coefficient"]),
            shift_variable=str(data.get("shift_variable", "none")),
        )

    def to_comparable_dict(self) -> dict:
        """Dict view excluding shift_variable, used for parity/shift checks."""
        return {
            "jobs_per_menu": self.jobs_per_menu,
            "reward_range": self.reward_range,
            "processing_time_range": self.processing_time_range,
            "deadline_range": self.deadline_range,
            "lateness_penalty_range": self.lateness_penalty_range,
            "time_capacity_range": self.time_capacity_range,
            "max_selected_jobs": self.max_selected_jobs,
            "number_of_setup_families": self.number_of_setup_families,
            "setup_switch_time": self.setup_switch_time,
            "setup_switch_penalty": self.setup_switch_penalty,
            "completion_time_coefficient": self.completion_time_coefficient,
        }


@dataclass(frozen=True)
class SubsetDeploymentTemplateDistribution:
    """Parameters for the 1,000 paired subset deployment templates.

    Every field except *_risk_range is shared verbatim by the matched and
    shifted version of a template (see docs/MENU_BANK_DESIGN.md's paired-
    deployment design) -- risk is the one controlled-shift variable, so it
    alone gets two ranges instead of one.
    """

    items_per_menu: tuple[int, int]
    reward_range: tuple[int, int]
    cost_range: tuple[int, int]
    matched_risk_range: tuple[float, float]
    shifted_risk_range: tuple[float, float]
    capacity_range: tuple[int, int]
    max_selected: int
    number_of_categories: tuple[int, int]
    complementarity_pairs_per_menu: tuple[int, int]
    complementarity_bonus_range: tuple[int, int]
    risk_coefficient: float
    category_overlap_penalty: float

    @staticmethod
    def from_dict(data: dict) -> "SubsetDeploymentTemplateDistribution":
        return SubsetDeploymentTemplateDistribution(
            items_per_menu=tuple(data["items_per_menu"]),
            reward_range=tuple(data["reward_range"]),
            cost_range=tuple(data["cost_range"]),
            matched_risk_range=tuple(data["matched_risk_range"]),
            shifted_risk_range=tuple(data["shifted_risk_range"]),
            capacity_range=tuple(data["capacity_range"]),
            max_selected=int(data["max_selected"]),
            number_of_categories=tuple(data["number_of_categories"]),
            complementarity_pairs_per_menu=tuple(data["complementarity_pairs_per_menu"]),
            complementarity_bonus_range=tuple(data["complementarity_bonus_range"]),
            risk_coefficient=float(data["risk_coefficient"]),
            category_overlap_penalty=float(data["category_overlap_penalty"]),
        )


@dataclass(frozen=True)
class SchedulingDeploymentTemplateDistribution:
    """Parameters for the 1,000 paired scheduling deployment templates.

    Every field except *_deadline_range is shared verbatim by the matched
    and shifted version of a template -- deadline is the one controlled-
    shift variable.
    """

    jobs_per_menu: tuple[int, int]
    reward_range: tuple[int, int]
    processing_time_range: tuple[int, int]
    matched_deadline_range: tuple[int, int]
    shifted_deadline_range: tuple[int, int]
    lateness_penalty_range: tuple[int, int]
    time_capacity_range: tuple[int, int]
    max_selected_jobs: int
    number_of_setup_families: tuple[int, int]
    setup_switch_time: int
    setup_switch_penalty: float
    completion_time_coefficient: float

    @staticmethod
    def from_dict(data: dict) -> "SchedulingDeploymentTemplateDistribution":
        return SchedulingDeploymentTemplateDistribution(
            jobs_per_menu=tuple(data["jobs_per_menu"]),
            reward_range=tuple(data["reward_range"]),
            processing_time_range=tuple(data["processing_time_range"]),
            matched_deadline_range=tuple(data["matched_deadline_range"]),
            shifted_deadline_range=tuple(data["shifted_deadline_range"]),
            lateness_penalty_range=tuple(data["lateness_penalty_range"]),
            time_capacity_range=tuple(data["time_capacity_range"]),
            max_selected_jobs=int(data["max_selected_jobs"]),
            number_of_setup_families=tuple(data["number_of_setup_families"]),
            setup_switch_time=int(data["setup_switch_time"]),
            setup_switch_penalty=float(data["setup_switch_penalty"]),
            completion_time_coefficient=float(data["completion_time_coefficient"]),
        )


@dataclass(frozen=True)
class PairingTransformation:
    """The named, versioned transformation used to derive a paired matched/
    shifted value (risk or deadline) from one shared template draw.

    Recorded in configuration/provenance rather than left as an unlabeled
    implementation detail, per the menu-bank spec ("do not turn the exact
    transformation into a user-facing scientific choice[, but] record the
    final transformation name, parameters, and version").
    """

    name: str
    version: str

    @staticmethod
    def from_dict(data: dict) -> "PairingTransformation":
        return PairingTransformation(name=str(data["name"]), version=str(data["version"]))


@dataclass(frozen=True)
class SubsetConfig:
    """Full subset_generation.yaml contents."""

    generator_version: str
    candidate_standard_menus: int
    candidate_stress_menus: int
    deployment_templates: int
    oracle_tie_count_threshold: int
    oracle_tie_fraction_threshold: float
    min_feasible_actions: int
    max_generation_attempts_per_menu: int
    candidate_standard: SubsetDistribution
    candidate_stress: SubsetDistribution
    deployment_template: SubsetDeploymentTemplateDistribution
    pairing_transformation: PairingTransformation

    @staticmethod
    def from_dict(data: dict) -> "SubsetConfig":
        return SubsetConfig(
            generator_version=str(data["generator_version"]),
            candidate_standard_menus=int(data["candidate_standard_menus"]),
            candidate_stress_menus=int(data["candidate_stress_menus"]),
            deployment_templates=int(data["deployment_templates"]),
            oracle_tie_count_threshold=int(data["oracle_tie_count_threshold"]),
            oracle_tie_fraction_threshold=float(data["oracle_tie_fraction_threshold"]),
            min_feasible_actions=int(data["min_feasible_actions"]),
            max_generation_attempts_per_menu=int(data["max_generation_attempts_per_menu"]),
            candidate_standard=SubsetDistribution.from_dict(data["candidate_standard"]),
            candidate_stress=SubsetDistribution.from_dict(data["candidate_stress"]),
            deployment_template=SubsetDeploymentTemplateDistribution.from_dict(data["deployment_template"]),
            pairing_transformation=PairingTransformation.from_dict(data["pairing_transformation"]),
        )


@dataclass(frozen=True)
class SchedulingConfig:
    """Full scheduling_generation.yaml contents."""

    generator_version: str
    candidate_standard_menus: int
    candidate_stress_menus: int
    deployment_templates: int
    oracle_tie_count_threshold: int
    oracle_tie_fraction_threshold: float
    min_feasible_actions: int
    max_generation_attempts_per_menu: int
    candidate_standard: SchedulingDistribution
    candidate_stress: SchedulingDistribution
    deployment_template: SchedulingDeploymentTemplateDistribution
    pairing_transformation: PairingTransformation

    @staticmethod
    def from_dict(data: dict) -> "SchedulingConfig":
        return SchedulingConfig(
            generator_version=str(data["generator_version"]),
            candidate_standard_menus=int(data["candidate_standard_menus"]),
            candidate_stress_menus=int(data["candidate_stress_menus"]),
            deployment_templates=int(data["deployment_templates"]),
            oracle_tie_count_threshold=int(data["oracle_tie_count_threshold"]),
            oracle_tie_fraction_threshold=float(data["oracle_tie_fraction_threshold"]),
            min_feasible_actions=int(data["min_feasible_actions"]),
            max_generation_attempts_per_menu=int(data["max_generation_attempts_per_menu"]),
            candidate_standard=SchedulingDistribution.from_dict(data["candidate_standard"]),
            candidate_stress=SchedulingDistribution.from_dict(data["candidate_stress"]),
            deployment_template=SchedulingDeploymentTemplateDistribution.from_dict(data["deployment_template"]),
            pairing_transformation=PairingTransformation.from_dict(data["pairing_transformation"]),
        )
