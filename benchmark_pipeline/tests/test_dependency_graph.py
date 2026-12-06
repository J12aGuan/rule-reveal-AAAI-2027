"""Tests for rulereveal.dependency_graph: each test corresponds to one
bullet in the recomputation-dependency spec (section 11), verifying both
that the expected stages ARE invalidated and that unrelated stages are NOT.
"""

from __future__ import annotations

import pytest

from rulereveal.dependency_graph import (
    INPUT_AVERAGING_MODE,
    INPUT_CALIBRATION_SPLIT,
    INPUT_CALIBRATION_THRESHOLD,
    INPUT_CANDIDATE_BANK_HASH,
    INPUT_DEPLOYMENT_CONDITION,
    INPUT_DEPLOYMENT_WEIGHTS,
    INPUT_DISTANCE_TYPE,
    INPUT_EPSILON,
    INPUT_HELDOUT_IMPORT,
    INPUT_MAXIMUM_CALIBRATION_MAE,
    INPUT_MODE,
    INPUT_PARTITION_METADATA,
    INPUT_PRIORS,
    INPUT_REFERENCE_SPLIT,
    INPUT_SEED,
    INPUT_TEST_SPLIT,
    INPUT_THRESHOLD_SELECTION_RULE,
    STAGE_ATTACHED_MATRICES,
    STAGE_CALIBRATION_NOVELTY,
    STAGE_CALIBRATION_THRESHOLD,
    STAGE_CANDIDATE_EMBEDDINGS,
    STAGE_COVERAGE,
    STAGE_FACILITY_LOCATION,
    STAGE_KCENTER,
    STAGE_MAX_AVERAGE_REGRET,
    STAGE_NOVELTY,
    STAGE_PAIR_WEIGHTS,
    STAGE_RANDOM,
    STAGE_RISK_COVERAGE,
    STAGE_RULEREVEAL_DIRECT,
    STAGE_RULEREVEAL_LAZY,
    STAGE_TEST_EVALUATION,
    STAGE_UNWEIGHTED_DISAGREEMENT,
    budget_requires_recomputation,
    classify_bank_change,
    invalidated_stages,
)

ALL_SELECTION_STAGES = {
    STAGE_RULEREVEAL_DIRECT, STAGE_RULEREVEAL_LAZY, STAGE_RANDOM, STAGE_MAX_AVERAGE_REGRET,
    STAGE_UNWEIGHTED_DISAGREEMENT, STAGE_KCENTER, STAGE_FACILITY_LOCATION,
}


# --- Budget: within cached prefix vs above cached max ----------------------------


def test_budget_within_cached_prefix_needs_no_recomputation():
    assert budget_requires_recomputation(new_budget=5, cached_budget_max=50) is False
    assert budget_requires_recomputation(new_budget=50, cached_budget_max=50) is False


def test_budget_above_cached_max_needs_recomputation():
    assert budget_requires_recomputation(new_budget=60, cached_budget_max=50) is True


# --- Priors / graded/threshold/epsilon -------------------------------------------


def test_priors_change_invalidates_pair_weights_and_ruleReveal_and_max_regret():
    invalidated = invalidated_stages({INPUT_PRIORS})
    assert STAGE_PAIR_WEIGHTS in invalidated
    assert STAGE_RULEREVEAL_DIRECT in invalidated
    assert STAGE_RULEREVEAL_LAZY in invalidated
    assert STAGE_MAX_AVERAGE_REGRET in invalidated  # priors directly feed its weighted-averaging score


def test_priors_change_does_not_invalidate_diversity_or_disagreement_methods():
    invalidated = invalidated_stages({INPUT_PRIORS})
    assert STAGE_KCENTER not in invalidated
    assert STAGE_FACILITY_LOCATION not in invalidated
    assert STAGE_UNWEIGHTED_DISAGREEMENT not in invalidated
    assert STAGE_RANDOM not in invalidated
    assert STAGE_COVERAGE not in invalidated
    assert STAGE_CANDIDATE_EMBEDDINGS not in invalidated


def test_mode_or_epsilon_change_invalidates_pair_weights_and_ruleReveal_only():
    invalidated = invalidated_stages({INPUT_MODE})
    assert STAGE_PAIR_WEIGHTS in invalidated
    assert STAGE_RULEREVEAL_DIRECT in invalidated
    assert STAGE_RULEREVEAL_LAZY in invalidated
    # mode/epsilon feed pair weights only -- max_average_regret never
    # depends on pair weights, so it must not be invalidated.
    assert STAGE_MAX_AVERAGE_REGRET not in invalidated

    invalidated_eps = invalidated_stages({INPUT_EPSILON})
    assert STAGE_PAIR_WEIGHTS in invalidated_eps
    assert STAGE_MAX_AVERAGE_REGRET not in invalidated_eps


# --- Deployment weights / matched-shifted condition -------------------------------


def test_deployment_weights_change_invalidates_distance_pair_weights_and_ruleReveal():
    invalidated = invalidated_stages({INPUT_DEPLOYMENT_WEIGHTS})
    assert STAGE_PAIR_WEIGHTS in invalidated
    assert STAGE_RULEREVEAL_DIRECT in invalidated
    assert STAGE_RULEREVEAL_LAZY in invalidated


def test_deployment_weights_change_never_touches_regret_or_disagreement_or_diversity_baselines():
    invalidated = invalidated_stages({INPUT_DEPLOYMENT_WEIGHTS})
    assert STAGE_MAX_AVERAGE_REGRET not in invalidated
    assert STAGE_UNWEIGHTED_DISAGREEMENT not in invalidated
    assert STAGE_KCENTER not in invalidated
    assert STAGE_FACILITY_LOCATION not in invalidated
    assert STAGE_RANDOM not in invalidated


def test_deployment_condition_change_same_cascade_as_deployment_weights():
    a = invalidated_stages({INPUT_DEPLOYMENT_WEIGHTS})
    b = invalidated_stages({INPUT_DEPLOYMENT_CONDITION})
    assert a == b


# --- Distance type -----------------------------------------------------------------


def test_distance_type_change_invalidates_distance_and_pair_weights_and_ruleReveal():
    invalidated = invalidated_stages({INPUT_DISTANCE_TYPE})
    assert STAGE_PAIR_WEIGHTS in invalidated
    assert STAGE_RULEREVEAL_DIRECT in invalidated
    assert STAGE_MAX_AVERAGE_REGRET not in invalidated
    assert STAGE_UNWEIGHTED_DISAGREEMENT not in invalidated


# --- Candidate bank / hash: invalidates everything ---------------------------------


def test_candidate_bank_hash_change_invalidates_every_stage():
    invalidated = invalidated_stages({INPUT_CANDIDATE_BANK_HASH})
    assert STAGE_COVERAGE in invalidated
    assert STAGE_CANDIDATE_EMBEDDINGS in invalidated
    assert STAGE_ATTACHED_MATRICES in invalidated
    assert ALL_SELECTION_STAGES <= invalidated
    assert STAGE_NOVELTY in invalidated
    assert STAGE_RISK_COVERAGE in invalidated


# --- K-center / facility location: embeddings only ---------------------------------


def test_kcenter_and_facility_location_depend_only_on_embeddings():
    for changed_input in (INPUT_PRIORS, INPUT_MODE, INPUT_EPSILON, INPUT_DEPLOYMENT_WEIGHTS,
                            INPUT_DEPLOYMENT_CONDITION, INPUT_DISTANCE_TYPE, INPUT_SEED,
                            INPUT_AVERAGING_MODE, INPUT_REFERENCE_SPLIT):
        invalidated = invalidated_stages({changed_input})
        assert STAGE_KCENTER not in invalidated, f"kcenter wrongly invalidated by {changed_input}"
        assert STAGE_FACILITY_LOCATION not in invalidated, f"facility_location wrongly invalidated by {changed_input}"

    invalidated = invalidated_stages({INPUT_CANDIDATE_BANK_HASH})
    assert STAGE_KCENTER in invalidated
    assert STAGE_FACILITY_LOCATION in invalidated


# --- Random: candidate IDs and seed only --------------------------------------------


def test_random_depends_on_candidate_bank_and_seed_only():
    invalidated = invalidated_stages({INPUT_SEED})
    assert STAGE_RANDOM in invalidated
    assert STAGE_RULEREVEAL_DIRECT not in invalidated
    assert STAGE_MAX_AVERAGE_REGRET not in invalidated
    assert STAGE_KCENTER not in invalidated

    for changed_input in (INPUT_PRIORS, INPUT_MODE, INPUT_DEPLOYMENT_WEIGHTS, INPUT_DISTANCE_TYPE):
        assert STAGE_RANDOM not in invalidated_stages({changed_input})


# --- Max-regret: candidate regret, priors/averaging mode, reference split ----------


def test_max_average_regret_dependencies_exact():
    for changed_input in (INPUT_PRIORS, INPUT_AVERAGING_MODE, INPUT_REFERENCE_SPLIT, INPUT_CANDIDATE_BANK_HASH):
        assert STAGE_MAX_AVERAGE_REGRET in invalidated_stages({changed_input}), changed_input


def test_max_average_regret_never_depends_on_deployment_or_pair_weights():
    for changed_input in (INPUT_DEPLOYMENT_WEIGHTS, INPUT_DEPLOYMENT_CONDITION, INPUT_DISTANCE_TYPE, INPUT_MODE, INPUT_EPSILON, INPUT_SEED):
        assert STAGE_MAX_AVERAGE_REGRET not in invalidated_stages({changed_input}), changed_input


# --- Unweighted disagreement: candidate actions + reference split ------------------


def test_unweighted_disagreement_dependencies_exact():
    for changed_input in (INPUT_REFERENCE_SPLIT, INPUT_CANDIDATE_BANK_HASH):
        assert STAGE_UNWEIGHTED_DISAGREEMENT in invalidated_stages({changed_input}), changed_input


def test_unweighted_disagreement_never_depends_on_deployment_weighting():
    for changed_input in (INPUT_DEPLOYMENT_WEIGHTS, INPUT_DEPLOYMENT_CONDITION, INPUT_DISTANCE_TYPE, INPUT_PRIORS, INPUT_MODE, INPUT_EPSILON, INPUT_SEED, INPUT_AVERAGING_MODE):
        assert STAGE_UNWEIGHTED_DISAGREEMENT not in invalidated_stages({changed_input}), changed_input


# --- Novelty / risk-coverage: selection sequence + held-out inputs -----------------


def test_novelty_depends_on_heldout_inputs_and_every_selection_stage():
    for changed_input in (INPUT_HELDOUT_IMPORT, INPUT_PARTITION_METADATA, INPUT_CALIBRATION_THRESHOLD):
        invalidated = invalidated_stages({changed_input})
        assert STAGE_NOVELTY in invalidated
        assert STAGE_RISK_COVERAGE in invalidated
        # But the selection methods themselves are untouched by a held-out-only change.
        assert not (ALL_SELECTION_STAGES & invalidated)


def test_novelty_invalidated_when_its_source_selection_changes():
    invalidated = invalidated_stages({INPUT_PRIORS})  # invalidates rulereveal_direct
    assert STAGE_NOVELTY in invalidated
    assert STAGE_RISK_COVERAGE in invalidated


def test_risk_coverage_always_depends_on_novelty():
    for changed_input in (INPUT_HELDOUT_IMPORT, INPUT_CANDIDATE_BANK_HASH, INPUT_PRIORS):
        invalidated = invalidated_stages({changed_input})
        if STAGE_NOVELTY in invalidated:
            assert STAGE_RISK_COVERAGE in invalidated


# --- Unknown input rejected ---------------------------------------------------------


def test_invalidated_stages_rejects_unknown_identifier():
    with pytest.raises(ValueError, match="unknown"):
        invalidated_stages({"not_a_real_input"})


def test_invalidated_stages_empty_change_invalidates_nothing():
    assert invalidated_stages(set()) == set()


# --- classify_bank_change: never auto-rerun the matrix producer's agents -----------------------


def test_classify_bank_change_unchanged():
    assert classify_bank_change(candidate_bank_hash_changed=False, matrices_available_for_new_hash=False) == "unchanged"


def test_classify_bank_change_ready_when_matrices_already_delivered():
    assert classify_bank_change(candidate_bank_hash_changed=True, matrices_available_for_new_hash=True) == "ready"


def test_classify_bank_change_awaiting_matrices_when_not_yet_delivered():
    assert classify_bank_change(candidate_bank_hash_changed=True, matrices_available_for_new_hash=False) == "awaiting_matrices"


# --- Reference/calibration/test workflow staleness --------------------------------


def test_calibration_novelty_depends_on_calibration_split_and_selection():
    invalidated = invalidated_stages({INPUT_CALIBRATION_SPLIT})
    assert STAGE_CALIBRATION_NOVELTY in invalidated
    assert STAGE_CALIBRATION_THRESHOLD in invalidated  # cascades
    assert STAGE_TEST_EVALUATION in invalidated  # cascades further


def test_calibration_novelty_not_invalidated_by_test_split_alone():
    invalidated = invalidated_stages({INPUT_TEST_SPLIT})
    assert STAGE_CALIBRATION_NOVELTY not in invalidated
    assert STAGE_CALIBRATION_THRESHOLD not in invalidated
    assert STAGE_TEST_EVALUATION in invalidated


def test_calibration_threshold_depends_on_every_relevant_change_bullet():
    for changed_input in (
        INPUT_MAXIMUM_CALIBRATION_MAE, INPUT_THRESHOLD_SELECTION_RULE, INPUT_PRIORS,
        INPUT_DEPLOYMENT_CONDITION, INPUT_DISTANCE_TYPE, INPUT_CANDIDATE_BANK_HASH,
    ):
        assert STAGE_CALIBRATION_THRESHOLD in invalidated_stages({changed_input}), changed_input


def test_test_evaluation_never_invalidates_calibration_threshold():
    # Structural proof: changing only test-split data invalidates test
    # evaluation but never cascades backward into the frozen threshold.
    invalidated = invalidated_stages({INPUT_TEST_SPLIT})
    assert STAGE_TEST_EVALUATION in invalidated
    assert STAGE_CALIBRATION_THRESHOLD not in invalidated
    assert STAGE_CALIBRATION_NOVELTY not in invalidated


def test_reference_change_invalidates_the_whole_calibration_test_chain():
    invalidated = invalidated_stages({INPUT_PRIORS})
    assert STAGE_PAIR_WEIGHTS in invalidated
    assert STAGE_CALIBRATION_THRESHOLD in invalidated
    assert STAGE_TEST_EVALUATION in invalidated
