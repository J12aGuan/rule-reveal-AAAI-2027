"""Tests for rulereveal.llm_schemas: model-prompt registry validation,
secret/credential rejection, and the "randomness minimized, never
deterministic" framing requirement.
"""

from __future__ import annotations

import hashlib

from rulereveal.llm_schemas import (
    MODEL_PROMPT_REGISTRY_COLUMNS,
    validate_model_prompt_registry_row,
    validate_no_secrets,
    validate_randomness_statement,
)


def _valid_row(**overrides):
    row = {c: "x" for c in MODEL_PROMPT_REGISTRY_COLUMNS}
    row.update({
        "represented_family": "false", "prompt_type": "reward", "status": "screening", "population_type": "llm",
        "prompt_template_text": "You are an assistant selecting items from a menu.",
        "prompt_template_checksum": hashlib.sha256(b"You are an assistant selecting items from a menu.").hexdigest(),
    })
    row.update(overrides)
    return row


def test_valid_row_has_no_errors():
    assert validate_model_prompt_registry_row(_valid_row()) == []


def test_missing_columns_reported():
    row = {"agent_id": "A1"}
    errors = validate_model_prompt_registry_row(row)
    assert len(errors) == 1
    assert "missing required column" in errors[0]


def test_represented_family_must_be_false():
    row = _valid_row(represented_family="true")
    errors = validate_model_prompt_registry_row(row)
    assert any("represented_family must be" in e for e in errors)


def test_population_type_must_be_llm():
    row = _valid_row(population_type="deployed_algorithm")
    errors = validate_model_prompt_registry_row(row)
    assert any("population_type must be" in e for e in errors)


def test_invalid_prompt_type_rejected():
    row = _valid_row(prompt_type="not_a_type")
    errors = validate_model_prompt_registry_row(row)
    assert any("prompt_type" in e for e in errors)


def test_objective_and_protocol_changing_prompt_types_both_valid():
    for prompt_type in ("reward", "risk", "cost", "satisficing", "step_by_step", "terse"):
        row = _valid_row(prompt_type=prompt_type)
        assert validate_model_prompt_registry_row(row) == []


def test_invalid_status_rejected():
    row = _valid_row(status="in_progress")
    errors = validate_model_prompt_registry_row(row)
    assert any("status" in e for e in errors)


def test_validate_no_secrets_accepts_clean_record():
    assert validate_no_secrets({"agent_id": "A1", "menu_id": "M1", "cost": 0.01}) == []


def test_validate_no_secrets_rejects_api_key():
    errors = validate_no_secrets({"agent_id": "A1", "api_key": "sk-123"})
    assert len(errors) == 1
    assert "api_key" in errors[0]


def test_validate_no_secrets_rejects_authorization_header_case_insensitive():
    errors = validate_no_secrets({"Authorization": "Bearer xyz"})
    assert len(errors) == 1


def test_validate_no_secrets_rejects_multiple_forbidden_keys():
    errors = validate_no_secrets({"api_key": "x", "auth_token": "y", "agent_id": "A1"})
    assert len(errors) == 2


def test_validate_randomness_statement_rejects_deterministic_claim():
    errors = validate_randomness_statement("deterministic")
    assert len(errors) == 1
    assert "determinism" in errors[0]


def test_validate_randomness_statement_accepts_minimized_framing():
    assert validate_randomness_statement("randomness minimized where supported") == []
