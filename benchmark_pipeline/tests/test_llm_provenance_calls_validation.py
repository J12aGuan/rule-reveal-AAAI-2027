"""Validation of the post-selection repeat pass on ingest."""
from __future__ import annotations
import pytest
from rulereveal.llm_ingestion import (
    PROVENANCE_CALLS_FILES, llm_bundle_paths, validate_provenance_calls,
)


def _rows(agents=2, menus=2, repeats=7):
    return [
        {"agent_id": f"A{a}", "menu_id": f"M{m}", "repetition": str(r), "attempt_number": "1",
         "action": "act", "flags": "", "provider_call_id": f"{a}-{m}-{r}"}
        for a in range(agents) for m in range(menus) for r in range(repeats)
    ]


def test_both_repeat_pass_files_are_allow_listed():
    assert set(PROVENANCE_CALLS_FILES) <= llm_bundle_paths()


def test_a_well_formed_pass_validates_clean():
    assert validate_provenance_calls(_rows(), context="ctx") == []


def test_missing_required_column_is_reported():
    rows = _rows()
    for r in rows:
        del r["attempt_number"]
    errs = validate_provenance_calls(rows, context="ctx")
    assert errs and "attempt_number" in errs[0]


def test_uneven_repetition_counts_are_rejected():
    """An uneven pass cannot support a modal-action summary -- some cells
    would have a different denominator from others."""
    rows = _rows()
    rows.pop()
    errs = validate_provenance_calls(rows, context="ctx")
    assert any("same repetition count" in e for e in errs)


def test_non_contiguous_repetitions_are_rejected():
    rows = _rows(agents=1, menus=1, repeats=3)
    rows[2]["repetition"] = "9"
    errs = validate_provenance_calls(rows, context="ctx")
    assert any("non-contiguous" in e for e in errs)


def test_duplicated_provider_call_id_is_rejected():
    """The cheapest way to fake a longer pass is to concatenate a shorter one
    onto itself, which duplicates every call id."""
    rows = _rows()
    rows[1]["provider_call_id"] = rows[0]["provider_call_id"]
    errs = validate_provenance_calls(rows, context="ctx")
    assert any("duplicated provider_call_id" in e for e in errs)


def test_non_positive_attempt_number_is_rejected():
    rows = _rows()
    rows[0]["attempt_number"] = "0"
    errs = validate_provenance_calls(rows, context="ctx")
    assert any("attempt_number" in e for e in errs)


def test_manifest_declaration_is_checked_against_the_rows_not_trusted():
    """The seed-2099 bundle shipped provenance_pass.repeats = 3 beside a
    seven-repeat collection and nothing caught it. This is that check."""
    rows = _rows(agents=15, menus=8, repeats=7)
    errs = validate_provenance_calls(rows, context="ctx", declared={"repeats": 3, "agents": 15, "menus": 8})
    assert any("declares 3" in e and "contains 7" in e for e in errs)


def test_a_correct_manifest_declaration_passes():
    rows = _rows(agents=15, menus=8, repeats=7)
    assert validate_provenance_calls(
        rows, context="ctx", declared={"repeats": 7, "agents": 15, "menus": 8, "cells": 120},
    ) == []


def test_empty_record_is_reported_rather_than_silently_passing():
    assert validate_provenance_calls([], context="ctx") == ["ctx: repeat-pass record is empty"]


def test_a_computed_summary_is_never_promoted_into_the_validated_set():
    """A supplier's own summary must stay in the un-consumed optional set:
    reading it would launder their claim as this repository's verification."""
    from rulereveal.llm_ingestion import LLM_PRE_PARSED_OPTIONAL_FILES

    assert "PROVENANCE_SUMMARY_2099.json" in LLM_PRE_PARSED_OPTIONAL_FILES
    assert "PROVENANCE_SUMMARY_2099.json" not in PROVENANCE_CALLS_FILES
