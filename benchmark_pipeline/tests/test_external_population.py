"""Tests for rulereveal.external_population: the shared population_type
vocabulary and the safety helper for a hypothetical merged master
registry, which must always force split="test" while preserving
population_type distinctly.
"""

from __future__ import annotations

import pytest

from rulereveal.external_population import (
    EXTERNAL_POPULATION_TYPES,
    MASTER_REGISTRY_SPLIT_FOR_EXTERNAL_POPULATIONS,
    POPULATION_TYPE_DEPLOYED_ALGORITHM,
    POPULATION_TYPE_LLM,
    merged_master_registry_row,
)


def test_population_type_constants():
    assert POPULATION_TYPE_DEPLOYED_ALGORITHM == "deployed_algorithm"
    assert POPULATION_TYPE_LLM == "llm"
    assert set(EXTERNAL_POPULATION_TYPES) == {"deployed_algorithm", "llm"}


def test_master_registry_split_is_always_test():
    assert MASTER_REGISTRY_SPLIT_FOR_EXTERNAL_POPULATIONS == "test"


def test_merged_row_forces_split_test_and_preserves_population_type():
    row = merged_master_registry_row("ALG-1", "subset", "deployed_algorithm")
    assert row["split"] == "test"
    assert row["population_type"] == "deployed_algorithm"
    assert row["agent_id"] == "ALG-1"
    assert row["domain"] == "subset"


def test_merged_row_llm_population():
    row = merged_master_registry_row("LLM-1", "subset", "llm")
    assert row["split"] == "test"
    assert row["population_type"] == "llm"


def test_merged_row_rejects_unknown_population_type():
    with pytest.raises(ValueError, match="population_type"):
        merged_master_registry_row("X-1", "subset", "reference")


def test_merged_row_passes_through_extra_fields():
    row = merged_master_registry_row("ALG-1", "subset", "deployed_algorithm", algorithm_family="greedy")
    assert row["algorithm_family"] == "greedy"
