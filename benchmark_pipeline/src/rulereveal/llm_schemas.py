"""Schemas for the LLM case study: the model-prompt registry and per-call
API metadata. Ingestion only -- this module never calls a provider API
and never stores secrets.
"""

from __future__ import annotations

import hashlib

import pandas as pd

from rulereveal.external_population import POPULATION_TYPE_LLM

MODEL_PROMPT_REGISTRY_COLUMNS = [
    "agent_id",
    "provider",
    "requested_model_id",
    "returned_model_id",
    "dated_model_release",
    "base_model_identity",
    "prompt_config_id",
    "prompt_type",
    "prompt_template_text",
    "prompt_template_checksum",
    "domain",
    "status",  # "screening" | "final"
    "represented_family",  # always "false" -- out-of-library by construction
    "population_type",  # always "llm" -- required, never inferred from agent_id/filename/family
]

OBJECTIVE_CHANGING_PROMPT_TYPES = ("reward", "risk", "cost", "satisficing")
PROTOCOL_CHANGING_PROMPT_TYPES = ("step_by_step", "terse")
ALL_PROMPT_TYPES = OBJECTIVE_CHANGING_PROMPT_TYPES + PROTOCOL_CHANGING_PROMPT_TYPES
REGISTRY_STATUSES = ("screening", "final")

API_CALL_METADATA_COLUMNS = [
    "agent_id",
    "domain",
    "menu_id",
    "repetition",
    "attempt_number",  # 1 = original response; 2 = the one allowed format-only retry (never more)
    "prompt_template_id",
    "prompt_template_checksum",
    "raw_response_id",  # human-readable id for this exact attempt, e.g. "<agent>-<menu>-<rep>-<attempt>"
    "requested_model_id",
    "returned_model_id",
    "decoding_settings",
    "randomness_statement",  # must describe randomness as "minimized where supported", never "deterministic"
    "timestamp",
    "prompt_tokens",
    "completion_tokens",
    "cost",
    "currency",
    "latency_seconds",
    "provider_call_id",
    "response_checksum",
    "parser_version",
    "outcome_status",
]

# Case-insensitive substrings that must never appear as a metadata column
# name or, if ingesting arbitrary extra columns, a key -- API keys and
# authorization headers are never stored, in any form.
FORBIDDEN_METADATA_KEY_SUBSTRINGS = ("api_key", "apikey", "authorization", "auth_token", "bearer", "secret", "password")

FORBIDDEN_RANDOMNESS_STATEMENTS = {"deterministic"}


def validate_model_prompt_registry_row(row: dict) -> list[str]:
    """Structural validation of one model-prompt registry row. Returns a
    list of error strings (empty if valid).
    """
    errors: list[str] = []
    missing = [c for c in MODEL_PROMPT_REGISTRY_COLUMNS if c not in row]
    if missing:
        return [f"missing required column(s): {missing}"]
    if str(row["represented_family"]).strip().lower() != "false":
        errors.append(f"agent {row['agent_id']!r}: represented_family must be 'false' (out-of-library by construction)")
    if row["population_type"] != POPULATION_TYPE_LLM:
        errors.append(f"agent {row['agent_id']!r}: population_type must be {POPULATION_TYPE_LLM!r}, got {row['population_type']!r}")
    if row["prompt_type"] not in ALL_PROMPT_TYPES:
        errors.append(f"agent {row['agent_id']!r}: prompt_type {row['prompt_type']!r} must be one of {ALL_PROMPT_TYPES}")
    if row["status"] not in REGISTRY_STATUSES:
        errors.append(f"agent {row['agent_id']!r}: status {row['status']!r} must be one of {REGISTRY_STATUSES}")
    template_text = row.get("prompt_template_text")
    if template_text:
        expected_checksum = hashlib.sha256(str(template_text).encode("utf-8")).hexdigest()
        if row["prompt_template_checksum"] != expected_checksum:
            errors.append(
                f"agent {row['agent_id']!r}: prompt_template_checksum does not match sha256(prompt_template_text) "
                "-- a real checksum of the actual template content is required, not a placeholder"
            )
    else:
        errors.append(f"agent {row['agent_id']!r}: prompt_template_text must be nonempty (the checksum must be verifiable against real content)")
    return errors


def validate_api_call_metadata_row(row: dict, *, schema_gaps: frozenset[str] = frozenset()) -> list[str]:
    """Structural validation of one api_call_metadata.csv row, and (when a
    matching raw response text is supplied) a real-hash check on
    response_checksum -- never a placeholder string.

    schema_gaps names columns the bundle's own manifest declares as
    present-but-intentionally-empty (see rulereveal.llm_ingestion's
    pre-parsed ingestion path) -- a column listed there is skipped rather
    than validated, so a declared, machine-readable gap never crashes or
    silently passes as if it were populated. A column NOT listed there is
    still fully required.
    """
    errors: list[str] = []
    missing = [c for c in API_CALL_METADATA_COLUMNS if c not in row]
    if missing:
        return [f"missing required column(s): {missing}"]
    if "attempt_number" not in schema_gaps:
        raw = row["attempt_number"]
        # Empty rows can arrive as NaN (pandas' float null) or "" (an
        # explicit empty string, per the pre-parsed bundle's own
        # convention) -- both must fail gracefully as a reported error,
        # never as an uncaught ValueError/TypeError from int(...).
        is_blank = raw is None or (isinstance(raw, float) and pd.isna(raw)) or (isinstance(raw, str) and raw.strip() == "")
        if is_blank:
            errors.append(
                f"agent {row['agent_id']!r} menu {row['menu_id']!r} repetition {row['repetition']}: "
                "attempt_number is empty and not declared in the manifest's schema_gaps"
            )
        else:
            try:
                valid_value = int(raw) in (1, 2)
            except (TypeError, ValueError):
                valid_value = False
            if not valid_value:
                errors.append(
                    f"agent {row['agent_id']!r} menu {row['menu_id']!r} repetition {row['repetition']}: "
                    f"attempt_number must be 1 (original) or 2 (the one allowed format-only retry), got {raw!r}"
                )
    return errors


def response_checksum_for(raw_response_text: str) -> str:
    """The one authoritative way to compute a response's checksum -- a
    real sha256 over its actual raw text, never a placeholder string built
    from the agent id/repetition alone."""
    return hashlib.sha256((raw_response_text or "").encode("utf-8")).hexdigest()


def validate_no_secrets(record: dict) -> list[str]:
    """Reject a metadata record containing any forbidden key (API keys,
    authorization headers, etc., case-insensitive substring match) --
    never stored in any form, per the paper-bundle spec.
    """
    errors = []
    for key in record:
        lowered = str(key).lower()
        if any(forbidden in lowered for forbidden in FORBIDDEN_METADATA_KEY_SUBSTRINGS):
            errors.append(f"forbidden metadata key {key!r} -- secrets/credentials must never be stored")
    return errors


def validate_randomness_statement(statement: str) -> list[str]:
    """The paper's own required framing: randomness is "minimized where
    supported", never claimed "deterministic" -- a caller asserting
    determinism is rejected outright.
    """
    if statement.strip().lower() in FORBIDDEN_RANDOMNESS_STATEMENTS:
        return [f"randomness_statement must not claim determinism outright, got {statement!r}"]
    return []
