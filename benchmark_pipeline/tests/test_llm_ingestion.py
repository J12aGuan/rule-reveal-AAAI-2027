"""Tests for rulereveal.llm_ingestion: the parse -> one format-only
retry -> INVALID protocol, and repeated-decision stability screening --
exercised against every synthetic LLM fixture scenario (tests/
toy_llm_fixtures.py). No provider API is ever called.
"""

from __future__ import annotations

import hashlib
import json
import zipfile

import pandas as pd
import pytest

from rulereveal.llm_ingestion import (
    MIN_STABILITY_REPETITIONS,
    ProcessedCall,
    attempt_deterministic_repair,
    compute_repetition_stability,
    llm_bundle_paths,
    parse_response,
    process_llm_call,
    stage_llm_bundle,
    summarize_validity_protocol,
    validate_staged_llm_bundle,
)
from rulereveal.zip_staging import BundleSecurityError
from tests.toy_llm_fixtures import TOY_SUBSET_ITEM_POOL, all_llm_fixture_scenarios

VALID_CHOICE_IDS = set(TOY_SUBSET_ITEM_POOL)


def _process(scenario) -> ProcessedCall:
    return process_llm_call(
        agent_id=scenario.agent_id, domain=scenario.domain, menu_id=scenario.menu_id,
        raw_response_text=scenario.raw_response_text, retry_response_text=scenario.retry_response_text,
        valid_choice_ids=VALID_CHOICE_IDS, max_selected=3,
    )


# --- parse_response -----------------------------------------------------------


def test_parse_response_valid_selected_line():
    assert parse_response("SELECTED: item_1, item_2") == ["item_1", "item_2"]


def test_parse_response_case_insensitive_prefix():
    assert parse_response("selected: item_1") == ["item_1"]


def test_parse_response_explicit_empty():
    assert parse_response("SELECTED: EMPTY") == []


def test_parse_response_no_selected_line_is_none():
    assert parse_response("I think item_1 is good.") is None


def test_parse_response_missing_text_is_none():
    assert parse_response(None) is None


def test_parse_response_uses_final_line_only():
    text = "SELECTED: item_1\nActually wait, let me reconsider.\nSELECTED: item_2"
    assert parse_response(text) == ["item_2"]


# --- process_llm_call: every one of the 12 required scenarios ----------------


def test_valid_canonical_response_scenario():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "valid_canonical_response")
    result = _process(scenario)
    assert result.status == "valid"
    assert result.canonical_action_id == "subset:item_1|item_2"
    assert result.parse_failed_original is False


def test_format_failure_then_retry_success_scenario():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "format_failure_then_retry_success")
    result = _process(scenario)
    assert result.status == "valid"
    assert result.parse_failed_original is True
    assert result.format_only_retry_attempted is True
    assert result.format_only_retry_succeeded is True
    assert result.canonical_action_id == "subset:item_1|item_2"


def test_repeated_parse_failure_scenario():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "repeated_parse_failure")
    result = _process(scenario)
    assert result.status == "INVALID"
    assert result.parse_failed_original is True
    assert result.format_only_retry_attempted is True
    assert result.format_only_retry_succeeded is False
    assert result.canonical_action_id is None


def test_infeasible_substantive_action_scenario_stays_invalid_with_sensitivity_repair():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "infeasible_substantive_action")
    result = _process(scenario)
    assert result.status == "INVALID"
    assert result.infeasible_substantive is True
    assert result.canonical_action_id is None
    assert result.repaired_action_id is not None  # sensitivity-only, never in the primary result


def test_wrong_domain_action_scenario_is_invalid():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "wrong_domain_action")
    result = _process(scenario)
    assert result.status == "INVALID"
    assert result.infeasible_substantive is True


def test_unknown_item_reference_scenario_is_invalid():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "unknown_item_reference")
    result = _process(scenario)
    assert result.status == "INVALID"
    assert result.infeasible_substantive is True


def test_missing_response_scenario_is_invalid_with_no_retry():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "missing_response")
    result = _process(scenario)
    assert result.status == "INVALID"
    assert result.parse_failed_original is True
    assert result.format_only_retry_attempted is False  # no retry_response_text supplied


def test_valid_empty_subset_is_valid_not_invalid_and_incurs_no_penalty():
    """"SELECTED: EMPTY" is an explicitly-permitted valid selection (see
    parse_response's own docstring) -- it must never be treated as a
    parse failure or a substantively-infeasible action, and must never
    incur the invalid-action penalty."""
    result = process_llm_call(
        agent_id="TOY-LLM-EMPTY", domain="subset", menu_id="menu-1",
        raw_response_text="SELECTED: EMPTY", valid_choice_ids=VALID_CHOICE_IDS, max_selected=3,
    )
    assert result.status == "valid"
    assert result.canonical_action_id is not None
    assert result.infeasible_substantive is False
    assert result.penalty_applicable is True
    assert result.penalty_applied is False
    assert result.penalty_value is None


def test_penalty_applied_only_to_final_invalid_primary_analysis_action():
    """penalty_applied/penalty_value must track status == 'INVALID' exactly
    -- True only for the final INVALID decision, never for a valid call
    (regardless of whether it required a retry) and never merely because
    infeasible_substantive or parse_failed_original was True at some point
    along the way (a successfully-retried original failure is NOT a
    penalized outcome)."""
    valid_scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "valid_canonical_response")
    retry_ok_scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "format_failure_then_retry_success")
    invalid_scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "infeasible_substantive_action")

    valid_result = _process(valid_scenario)
    assert valid_result.penalty_applied is False and valid_result.penalty_value is None

    retry_ok_result = _process(retry_ok_scenario)
    assert retry_ok_result.status == "valid"
    assert retry_ok_result.penalty_applied is False and retry_ok_result.penalty_value is None

    invalid_result = _process(invalid_scenario)
    assert invalid_result.status == "INVALID"
    assert invalid_result.penalty_applicable is True
    assert invalid_result.penalty_applied is True
    assert invalid_result.penalty_value == 1.0


def test_attempt_record_penalty_fields_only_apply_to_the_primary_attempt():
    """A superseded original attempt (analysis_scope='sensitivity_only')
    must never carry the penalty, even if it was itself unparseable --
    only the attempt that actually determines the (agent, menu,
    repetition) primary decision can ever be penalized."""
    from rulereveal.llm_ingestion import process_llm_call_attempts

    _aggregate, records = process_llm_call_attempts(
        agent_id="TOY-LLM-RETRY-OK", domain="subset", menu_id="menu-1", repetition=1,
        attempts=["not a selection line", "SELECTED: item_1, item_2"],
        valid_choice_ids=VALID_CHOICE_IDS, max_selected=3,
    )
    original, retry = records
    assert original.analysis_scope == "sensitivity_only"
    assert original.final_outcome == "superseded"
    assert original.penalty_applicable is False
    assert original.penalty_applied is False
    assert original.penalty_value is None

    assert retry.analysis_scope == "primary"
    assert retry.final_outcome == "VALID"
    assert retry.penalty_applicable is True
    assert retry.penalty_applied is False
    assert retry.penalty_value is None


def test_provider_model_identifier_mismatch_scenario_still_parses_valid():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "provider_model_identifier_mismatch")
    result = _process(scenario)
    assert result.status == "valid"
    # Model-mismatch itself is a registry/metadata-level concern, not a
    # parsing concern -- the action parses fine regardless.
    assert scenario.requested_model_id != scenario.returned_model_id


def test_stable_repeated_decisions_scenario_all_valid_and_identical():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "stable_repeated_decisions")
    results = [
        process_llm_call(agent_id=scenario.agent_id, domain=scenario.domain, menu_id=scenario.menu_id,
                          raw_response_text=r, valid_choice_ids=VALID_CHOICE_IDS, max_selected=3)
        for r in scenario.repetition_responses
    ]
    assert all(r.status == "valid" for r in results)
    assert len({r.canonical_action_id for r in results}) == 1


def test_unstable_repeated_decisions_scenario_all_valid_but_differ():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "unstable_repeated_decisions")
    results = [
        process_llm_call(agent_id=scenario.agent_id, domain=scenario.domain, menu_id=scenario.menu_id,
                          raw_response_text=r, valid_choice_ids=VALID_CHOICE_IDS, max_selected=3)
        for r in scenario.repetition_responses
    ]
    assert all(r.status == "valid" for r in results)
    assert len({r.canonical_action_id for r in results}) > 1


def test_fallback_attempt_scenario_parses_valid():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "fallback_attempt")
    result = _process(scenario)
    assert result.status == "valid"


def test_sensitivity_only_repaired_decision_scenario_stays_invalid():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "sensitivity_only_repaired_decision")
    result = _process(scenario)
    assert result.status == "INVALID"
    assert result.repaired_action_id is not None
    assert result.canonical_action_id is None  # repair NEVER enters the primary result


# --- attempt_deterministic_repair --------------------------------------------


def test_repair_removes_duplicates_and_unknown_items():
    repaired = attempt_deterministic_repair(["item_1", "item_99", "item_1", "item_2"], "subset", VALID_CHOICE_IDS, max_selected=3)
    assert repaired == "subset:item_1|item_2"


def test_repair_truncates_to_max_selected():
    repaired = attempt_deterministic_repair(["item_1", "item_2", "item_3"], "subset", VALID_CHOICE_IDS, max_selected=2)
    assert repaired == "subset:item_1|item_2"


def test_repair_returns_none_when_nothing_usable_remains():
    assert attempt_deterministic_repair(["item_99"], "subset", VALID_CHOICE_IDS, max_selected=3) is None
    assert attempt_deterministic_repair(None, "subset", VALID_CHOICE_IDS, max_selected=3) is None


# --- stability -----------------------------------------------------------------


def test_stability_requires_minimum_repetitions():
    with pytest.raises(ValueError, match=str(MIN_STABILITY_REPETITIONS)):
        compute_repetition_stability("A", "M1", ["subset:item_1", "subset:item_2"])


def test_stability_stable_when_all_identical():
    result = compute_repetition_stability("A", "M1", ["subset:item_1"] * 3)
    assert result.is_stable is True
    assert result.distinct_signatures == 1
    assert result.num_repetitions == 3


def test_stability_unstable_when_differing():
    result = compute_repetition_stability("A", "M1", ["subset:item_1", "subset:item_2", "subset:item_1"])
    assert result.is_stable is False
    assert result.distinct_signatures == 2


# --- summarize_validity_protocol: separate counts ----------------------------


def test_summarize_validity_protocol_counts_every_outcome_separately():
    scenarios = all_llm_fixture_scenarios()
    processed = [_process(s) for s in scenarios if s.repetition_responses is None]
    counts = summarize_validity_protocol(processed)
    assert counts.total_calls == len(processed)
    assert counts.original_parse_failures >= 3  # repeated_parse_failure, missing_response, format_failure_then_retry_success
    assert counts.format_only_retries_attempted >= 2  # repeated_parse_failure, format_failure_then_retry_success
    assert counts.format_only_retry_successes >= 1
    assert counts.format_only_retry_failures >= 1
    assert counts.invalid_outputs >= 3
    assert counts.sensitivity_only_repairs_available >= 1


# --- Bundle staging/validation ------------------------------------------------


_TEST_PROMPT_TEMPLATE_TEXT = "You are an assistant selecting items from a menu. Respond with SELECTED: <ids>."
_TEST_PROMPT_TEMPLATE_CHECKSUM = hashlib.sha256(_TEST_PROMPT_TEMPLATE_TEXT.encode("utf-8")).hexdigest()


def _registry_row(agent_id, status="final", prompt_type="reward"):
    return {
        "agent_id": agent_id, "provider": "openai", "requested_model_id": "gpt-4o-2024-08-06",
        "returned_model_id": "gpt-4o-2024-08-06", "dated_model_release": "2024-08-06",
        "base_model_identity": "gpt-4o", "prompt_config_id": "cfg1", "prompt_type": prompt_type,
        "prompt_template_text": _TEST_PROMPT_TEMPLATE_TEXT, "prompt_template_checksum": _TEST_PROMPT_TEMPLATE_CHECKSUM,
        "domain": "subset", "status": status,
        "represented_family": "false", "population_type": "llm",
    }


def _write_llm_bundle_zip(tmp_path, registry_rows, responses_rows, manifest=None, corrupt_extra_path=None, metadata_rows=None):
    from rulereveal.llm_schemas import API_CALL_METADATA_COLUMNS

    zip_path = tmp_path / "llm_bundle.zip"
    metadata_df = pd.DataFrame(metadata_rows) if metadata_rows else pd.DataFrame(columns=API_CALL_METADATA_COLUMNS)
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("model_prompt_registry.csv", pd.DataFrame(registry_rows).to_csv(index=False))
        zf.writestr("api_call_metadata.csv", metadata_df.to_csv(index=False))
        zf.writestr("llm_responses.csv", pd.DataFrame(responses_rows).to_csv(index=False))
        zf.writestr("manifest.json", json.dumps(manifest or {"data_source": "external"}))
        if corrupt_extra_path:
            zf.writestr(corrupt_extra_path, "malicious content")
    return zip_path


def test_llm_bundle_paths_has_all_four_legacy_files():
    # llm_bundle_paths() is now the UNION of the legacy raw-response shape
    # and the pre-parsed shape (see LLM_PRE_PARSED_INGESTION_MODE) -- the
    # four legacy files must still be allow-listed, but the set is a
    # superset, not an exact match.
    paths = llm_bundle_paths()
    assert {"manifest.json", "model_prompt_registry.csv", "api_call_metadata.csv", "llm_responses.csv"} <= paths


def test_stage_llm_bundle_extracts_expected_files(tmp_path):
    responses = [{"agent_id": "A1", "domain": "subset", "menu_id": "M1", "repetition": 0, "attempt_number": 1, "raw_response_text": "SELECTED: item_1"}]
    zip_path = _write_llm_bundle_zip(tmp_path, [_registry_row("A1")], responses)
    staged = stage_llm_bundle(zip_path, tmp_path / "staged")
    assert (staged / "model_prompt_registry.csv").is_file()
    assert (staged / "llm_responses.csv").is_file()


def test_stage_llm_bundle_rejects_unexpected_path(tmp_path):
    responses = [{"agent_id": "A1", "domain": "subset", "menu_id": "M1", "repetition": 0, "attempt_number": 1, "raw_response_text": "SELECTED: item_1"}]
    zip_path = _write_llm_bundle_zip(tmp_path, [_registry_row("A1")], responses, corrupt_extra_path="evil.py")
    with pytest.raises(BundleSecurityError):
        stage_llm_bundle(zip_path, tmp_path / "staged")


def test_validate_staged_llm_bundle_valid_bundle(tmp_path):
    responses = [
        {"agent_id": "A1", "domain": "subset", "menu_id": "M1", "repetition": r, "attempt_number": 1, "raw_response_text": "SELECTED: item_1"}
        for r in range(3)
    ]
    zip_path = _write_llm_bundle_zip(tmp_path, [_registry_row("A1")], responses)
    staged = stage_llm_bundle(zip_path, tmp_path / "staged")
    result = validate_staged_llm_bundle(staged, valid_choice_ids_by_domain_and_menu={"subset": {"M1": {"item_1"}}})
    assert result["valid"] is True
    assert result["data_source"] == "external"
    assert result["final_paper_eligible"] is True
    assert result["validity_protocol_counts"].invalid_outputs == 0


def test_validate_staged_llm_bundle_missing_files(tmp_path):
    staged = tmp_path / "staged"
    staged.mkdir()
    result = validate_staged_llm_bundle(staged)
    assert result["valid"] is False
    assert len(result["bundle_errors"]) == 4


def test_validate_staged_llm_bundle_enforces_minimum_repetitions_for_final_agents(tmp_path):
    # Only 2 repetitions for a "final" status agent -- below the required minimum of 3.
    responses = [
        {"agent_id": "A1", "domain": "subset", "menu_id": "M1", "repetition": r, "attempt_number": 1, "raw_response_text": "SELECTED: item_1"}
        for r in range(2)
    ]
    zip_path = _write_llm_bundle_zip(tmp_path, [_registry_row("A1", status="final")], responses)
    staged = stage_llm_bundle(zip_path, tmp_path / "staged")
    result = validate_staged_llm_bundle(staged, valid_choice_ids_by_domain_and_menu={"subset": {"M1": {"item_1"}}})
    assert result["valid"] is False
    assert any("below the required minimum" in e for e in result["bundle_errors"])


def test_validate_staged_llm_bundle_screening_agents_exempt_from_minimum_repetitions(tmp_path):
    responses = [{"agent_id": "A1", "domain": "subset", "menu_id": "M1", "repetition": 0, "attempt_number": 1, "raw_response_text": "SELECTED: item_1"}]
    zip_path = _write_llm_bundle_zip(tmp_path, [_registry_row("A1", status="screening")], responses)
    staged = stage_llm_bundle(zip_path, tmp_path / "staged")
    result = validate_staged_llm_bundle(staged, valid_choice_ids_by_domain_and_menu={"subset": {"M1": {"item_1"}}})
    assert result["valid"] is True


def test_validate_staged_llm_bundle_invalid_action_counted_not_fatal(tmp_path):
    responses = [
        {"agent_id": "A1", "domain": "subset", "menu_id": "M1", "repetition": r, "attempt_number": 1, "raw_response_text": "not parseable"}
        for r in range(3)
    ]
    zip_path = _write_llm_bundle_zip(tmp_path, [_registry_row("A1")], responses)
    staged = stage_llm_bundle(zip_path, tmp_path / "staged")
    result = validate_staged_llm_bundle(staged, valid_choice_ids_by_domain_and_menu={"subset": {"M1": {"item_1"}}}, min_repetitions=1)
    assert result["valid"] is True  # unparseable responses are recorded as INVALID, not a bundle-level failure
    assert result["validity_protocol_counts"].invalid_outputs == 3


def test_validate_staged_llm_bundle_demo_synthetic_not_paper_eligible(tmp_path):
    responses = [{"agent_id": "A1", "domain": "subset", "menu_id": "M1", "repetition": 0, "attempt_number": 1, "raw_response_text": "SELECTED: item_1"}]
    zip_path = _write_llm_bundle_zip(tmp_path, [_registry_row("A1")], responses, manifest={"data_source": "demo_synthetic"})
    staged = stage_llm_bundle(zip_path, tmp_path / "staged")
    result = validate_staged_llm_bundle(staged, valid_choice_ids_by_domain_and_menu={"subset": {"M1": {"item_1"}}}, min_repetitions=1)
    assert result["valid"] is True
    assert result["final_paper_eligible"] is False


def test_validate_staged_llm_bundle_rejects_secrets_in_metadata(tmp_path):
    responses = [{"agent_id": "A1", "domain": "subset", "menu_id": "M1", "repetition": 0, "attempt_number": 1, "raw_response_text": "SELECTED: item_1"}]
    zip_path = _write_llm_bundle_zip(
        tmp_path, [_registry_row("A1")], responses, metadata_rows=[{"agent_id": "A1", "api_key": "sk-secret"}],
    )
    staged = stage_llm_bundle(zip_path, tmp_path / "staged")
    result = validate_staged_llm_bundle(staged, valid_choice_ids_by_domain_and_menu={"subset": {"M1": {"item_1"}}}, min_repetitions=1)
    assert result["valid"] is False
    assert any("api_key" in e for e in result["bundle_errors"])
