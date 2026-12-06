"""The dashboard's dependency-aware recomputation graph.

Encodes exactly which saved artifacts/methods a changed configuration
field invalidates, so the dashboard (and any other caller) can report
"which stages require recomputation" precisely, rather than either
over-invalidating everything on every edit or under-invalidating and
silently showing stale results.

This module only classifies dependencies -- it never recomputes anything
itself and never reruns the matrix producer's agents. A candidate-bank-hash change
whose new hash has no attached matrices yet must be reported as
AWAITING_MATRICES, never silently retried against old matrices or
auto-regenerated (see classify_bank_change).
"""

from __future__ import annotations

# --- Changed-input identifiers (leaves of the dependency graph) --------------

INPUT_PRIORS = "priors"
INPUT_MODE = "mode"
INPUT_EPSILON = "epsilon"
INPUT_DEPLOYMENT_WEIGHTS = "deployment_weights"
INPUT_DEPLOYMENT_CONDITION = "deployment_condition"
INPUT_DISTANCE_TYPE = "distance_type"
INPUT_CANDIDATE_BANK_HASH = "candidate_bank_hash"
INPUT_SEED = "seed"
INPUT_AVERAGING_MODE = "averaging_mode"  # max_average_regret's weighted/unweighted sensitivity switch
INPUT_REFERENCE_SPLIT = "reference_split"  # which agents are reference (part of the matrix export)
INPUT_HELDOUT_IMPORT = "heldout_import"  # legacy -- kept for old-result compatibility, see STAGE_NOVELTY below
INPUT_PARTITION_METADATA = "partition_metadata"  # legacy
INPUT_CALIBRATION_THRESHOLD = "calibration_threshold"  # legacy -- superseded by STAGE_CALIBRATION_THRESHOLD

# Reference/calibration/test workflow inputs (layered identity model --
# see rulereveal.j6's compute_calibration_analysis_id/
# compute_frozen_threshold_id/compute_test_evaluation_id). These are the UI-
# level staleness signals corresponding to "Relevant changes" in the
# calibration/threshold spec; storage itself is content-addressed (an
# unchanged input always reuses its existing artifact, a changed one always
# gets a new one -- this graph only answers "should the currently-displayed
# view flag itself as stale", never anything about what's stored on disk.
INPUT_MAXIMUM_CALIBRATION_MAE = "maximum_calibration_mae"
INPUT_THRESHOLD_SELECTION_RULE = "threshold_selection_rule"
INPUT_CALIBRATION_SPLIT = "calibration_split"  # which agents are calibration
INPUT_TEST_SPLIT = "test_split"  # which agents are test -- affects Stage C only, never the threshold

ALL_INPUTS = {
    INPUT_PRIORS, INPUT_MODE, INPUT_EPSILON, INPUT_DEPLOYMENT_WEIGHTS, INPUT_DEPLOYMENT_CONDITION,
    INPUT_DISTANCE_TYPE, INPUT_CANDIDATE_BANK_HASH, INPUT_SEED, INPUT_AVERAGING_MODE,
    INPUT_REFERENCE_SPLIT, INPUT_HELDOUT_IMPORT, INPUT_PARTITION_METADATA, INPUT_CALIBRATION_THRESHOLD,
    INPUT_MAXIMUM_CALIBRATION_MAE, INPUT_THRESHOLD_SELECTION_RULE, INPUT_CALIBRATION_SPLIT, INPUT_TEST_SPLIT,
}

# --- Derived stages (nodes that can themselves be depended on) ---------------

STAGE_DEPLOYMENT_DISTANCE = "deployment_distance"
STAGE_PAIR_WEIGHTS = "pair_weights"
STAGE_COVERAGE = "coverage"
STAGE_CANDIDATE_EMBEDDINGS = "candidate_embeddings"
STAGE_RULEREVEAL_DIRECT = "rulereveal_direct"
STAGE_RULEREVEAL_LAZY = "rulereveal_lazy"
STAGE_RANDOM = "random"
STAGE_MAX_AVERAGE_REGRET = "max_average_regret"
STAGE_UNWEIGHTED_DISAGREEMENT = "unweighted_disagreement"
STAGE_KCENTER = "kcenter"
STAGE_FACILITY_LOCATION = "facility_location"
STAGE_NOVELTY = "novelty"  # legacy -- see STAGE_CALIBRATION_NOVELTY
STAGE_RISK_COVERAGE = "risk_coverage"  # legacy -- see STAGE_CALIBRATION_THRESHOLD
STAGE_ATTACHED_MATRICES = "attached_matrices"

# Reference/calibration/test workflow stages.
STAGE_CALIBRATION_NOVELTY = "calibration_novelty"
STAGE_CALIBRATION_THRESHOLD = "calibration_threshold"  # the FROZEN artifact's own staleness
STAGE_TEST_EVALUATION = "test_evaluation"

SELECTION_METHOD_STAGES = {
    STAGE_RULEREVEAL_DIRECT, STAGE_RULEREVEAL_LAZY, STAGE_RANDOM, STAGE_MAX_AVERAGE_REGRET,
    STAGE_UNWEIGHTED_DISAGREEMENT, STAGE_KCENTER, STAGE_FACILITY_LOCATION,
}

# --- The dependency table: stage -> its direct dependencies (inputs or other stages) --
#
# Each line below corresponds directly to one bullet in the recomputation
# spec (section 11): budget/candidate-bank-hash are handled as special
# cases elsewhere (see budget_requires_recomputation, classify_bank_change);
# every other bullet is one row here.

DEPENDENCIES: dict[str, set[str]] = {
    # "Priors or graded/threshold/epsilon: recompute pair weights and affected coverage methods."
    # "Deployment weights or matched/shifted condition: recompute deployment distance, pair weights, and affected methods."
    STAGE_DEPLOYMENT_DISTANCE: {INPUT_DEPLOYMENT_WEIGHTS, INPUT_DEPLOYMENT_CONDITION, INPUT_DISTANCE_TYPE},
    # "Distance type: load/recompute the corresponding J2 distance and affected methods."
    STAGE_PAIR_WEIGHTS: {INPUT_PRIORS, INPUT_MODE, INPUT_EPSILON, STAGE_DEPLOYMENT_DISTANCE},
    # "Candidate bank/hash: invalidates coverage, embeddings, regret baseline, all selections, and attached matrices."
    STAGE_COVERAGE: {INPUT_CANDIDATE_BANK_HASH},
    STAGE_CANDIDATE_EMBEDDINGS: {INPUT_CANDIDATE_BANK_HASH},
    STAGE_ATTACHED_MATRICES: {INPUT_CANDIDATE_BANK_HASH},
    # RuleReveal direct/lazy: coverage + pair weights.
    STAGE_RULEREVEAL_DIRECT: {STAGE_COVERAGE, STAGE_PAIR_WEIGHTS, STAGE_ATTACHED_MATRICES},
    STAGE_RULEREVEAL_LAZY: {STAGE_COVERAGE, STAGE_PAIR_WEIGHTS, STAGE_ATTACHED_MATRICES},
    # "Random: depends on candidate IDs and seed."
    STAGE_RANDOM: {INPUT_CANDIDATE_BANK_HASH, INPUT_SEED, STAGE_ATTACHED_MATRICES},
    # "Max-regret: depends on candidate regret, priors/averaging mode, and reference split." -- never deployment weights/distance/pair weights.
    STAGE_MAX_AVERAGE_REGRET: {INPUT_CANDIDATE_BANK_HASH, INPUT_PRIORS, INPUT_AVERAGING_MODE, INPUT_REFERENCE_SPLIT, STAGE_ATTACHED_MATRICES},
    # "Unweighted disagreement: depends on candidate actions and reference split, not deployment weights."
    STAGE_UNWEIGHTED_DISAGREEMENT: {INPUT_CANDIDATE_BANK_HASH, INPUT_REFERENCE_SPLIT, STAGE_ATTACHED_MATRICES},
    # "K-center/facility location: depend on candidate embeddings, not pair weights."
    STAGE_KCENTER: {STAGE_CANDIDATE_EMBEDDINGS},
    STAGE_FACILITY_LOCATION: {STAGE_CANDIDATE_EMBEDDINGS},
    # "Novelty/risk-coverage display: depends on selected-menu sequence, held-out import, partition metadata, and frozen calibration threshold."
    # Legacy stages, kept for old-result compatibility -- new code queries
    # STAGE_CALIBRATION_NOVELTY/STAGE_CALIBRATION_THRESHOLD/STAGE_TEST_EVALUATION instead.
    STAGE_NOVELTY: {INPUT_HELDOUT_IMPORT, INPUT_PARTITION_METADATA, INPUT_CALIBRATION_THRESHOLD} | SELECTION_METHOD_STAGES,
    STAGE_RISK_COVERAGE: {STAGE_NOVELTY},

    # Calibration novelty depends on exactly what selection depends on (the
    # selected menu set, via every selection-method stage) plus which
    # agents are calibration -- never test-split agents.
    STAGE_CALIBRATION_NOVELTY: {INPUT_CALIBRATION_SPLIT} | SELECTION_METHOD_STAGES,
    # The frozen threshold is invalidated by every "Relevant change" in the
    # calibration/threshold spec: selected menu set (via
    # STAGE_CALIBRATION_NOVELTY), method/budget (via SELECTION_METHOD_STAGES,
    # already folded into STAGE_CALIBRATION_NOVELTY), domain/deployment
    # condition/distance type (STAGE_DEPLOYMENT_DISTANCE), reference agents/
    # priors (STAGE_PAIR_WEIGHTS), matrix bundle (STAGE_ATTACHED_MATRICES),
    # error tolerance, and the selection rule itself.
    STAGE_CALIBRATION_THRESHOLD: {
        STAGE_CALIBRATION_NOVELTY, INPUT_MAXIMUM_CALIBRATION_MAE, INPUT_THRESHOLD_SELECTION_RULE,
        STAGE_DEPLOYMENT_DISTANCE, STAGE_PAIR_WEIGHTS, STAGE_ATTACHED_MATRICES,
    },
    # Test evaluation depends on the frozen threshold plus test-specific
    # inputs -- test-agent changes never propagate back to the threshold
    # (no edge from STAGE_TEST_EVALUATION into STAGE_CALIBRATION_THRESHOLD,
    # by construction/omission -- this is the structural proof that test
    # changes cannot invalidate the threshold).
    STAGE_TEST_EVALUATION: {STAGE_CALIBRATION_THRESHOLD, INPUT_TEST_SPLIT},
}


def invalidated_stages(changed: set[str]) -> set[str]:
    """All stages transitively invalidated by a set of changed inputs/stages.

    changed may contain input identifiers (INPUT_*) and/or stage
    identifiers (STAGE_*, e.g. to ask "what does invalidating coverage
    directly cascade to"). Returns the set of every STAGE_* whose
    dependency chain includes at least one entry in `changed` -- never
    includes the INPUT_* leaves themselves.
    """
    unknown = changed - ALL_INPUTS - set(DEPENDENCIES)
    if unknown:
        raise ValueError(f"unknown changed input/stage identifier(s): {sorted(unknown)}")

    invalidated: set[str] = set()
    changed_next = True
    while changed_next:
        changed_next = False
        for stage, deps in DEPENDENCIES.items():
            if stage in invalidated:
                continue
            if deps & changed or deps & invalidated:
                invalidated.add(stage)
                changed_next = True
    return invalidated


def budget_requires_recomputation(new_budget: int, cached_budget_max: int) -> bool:
    """"Budget within cached prefix: no recomputation. Budget above cached
    maximum: extend/recompute only the selected method." -- this function
    answers only the first half (whether *any* recomputation is needed at
    all); which single method to extend is the caller's own selection, not
    something this graph tracks.
    """
    return new_budget > cached_budget_max


def classify_bank_change(candidate_bank_hash_changed: bool, matrices_available_for_new_hash: bool) -> str:
    """"Do not automatically rerun the matrix producer's agents. A changed final bank
    must stop at 'awaiting compatible agent matrices.'"

    Returns "unchanged", "ready" (hash changed, but compatible matrices
    already exist -- e.g. the producer already re-delivered them), or
    "awaiting_matrices" (hash changed and no matching matrices exist yet --
    every stage depending on STAGE_ATTACHED_MATRICES must stop here, never
    silently fall back to the old bank's matrices or trigger agent
    retraining/re-inference).
    """
    if not candidate_bank_hash_changed:
        return "unchanged"
    return "ready" if matrices_available_for_new_hash else "awaiting_matrices"
