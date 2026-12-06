"""Tests for src/rulereveal/run_identity.py: canonical config hashing and
run-ID construction/parsing/validation.
"""

from __future__ import annotations

from dataclasses import replace

import pytest
import yaml

from rulereveal.run_identity import (
    build_run_id,
    compute_config_hash,
    is_valid_run_id,
    parse_run_id,
)
from rulereveal.schemas import SubsetConfig
from tests.conftest import SUBSET_CONFIG_PATH


def test_run_id_is_deterministic_across_repeated_calls(subset_config, scheduling_config):
    hash_a = compute_config_hash(subset_config, scheduling_config, "1.0.0")
    hash_b = compute_config_hash(subset_config, scheduling_config, "1.0.0")
    assert hash_a == hash_b
    assert build_run_id(2027, hash_a) == build_run_id(2027, hash_b)


def test_configuration_canonicalization_ignores_source_key_order(subset_config, scheduling_config):
    # Build a second SubsetConfig from a dict with every key insertion order
    # reversed at every level -- the resulting hash must be identical, since
    # canonicalization sorts keys and doesn't depend on source ordering.
    with open(SUBSET_CONFIG_PATH, "r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)

    def reversed_dict(d: dict) -> dict:
        return {k: (reversed_dict(v) if isinstance(v, dict) else v) for k, v in reversed(list(d.items()))}

    reordered_raw = reversed_dict(raw)
    reordered_config = SubsetConfig.from_dict(reordered_raw)

    hash_original = compute_config_hash(subset_config, scheduling_config, "1.0.0")
    hash_reordered = compute_config_hash(reordered_config, scheduling_config, "1.0.0")
    assert hash_original == hash_reordered


def test_same_seed_and_config_gives_same_run_id(subset_config, scheduling_config):
    config_hash = compute_config_hash(subset_config, scheduling_config, "1.0.0")
    assert build_run_id(2027, config_hash) == build_run_id(2027, config_hash)


def test_different_seed_gives_different_run_id(subset_config, scheduling_config):
    config_hash = compute_config_hash(subset_config, scheduling_config, "1.0.0")
    assert build_run_id(2027, config_hash) != build_run_id(2028, config_hash)


def test_different_subset_config_gives_different_run_id(subset_config, scheduling_config):
    hash_a = compute_config_hash(subset_config, scheduling_config, "1.0.0")
    changed_subset_config = replace(
        subset_config, candidate_standard=replace(subset_config.candidate_standard, risk_coefficient=999.0)
    )
    hash_b = compute_config_hash(changed_subset_config, scheduling_config, "1.0.0")
    assert hash_a != hash_b
    assert build_run_id(2027, hash_a) != build_run_id(2027, hash_b)


def test_different_scheduling_config_gives_different_run_id(subset_config, scheduling_config):
    hash_a = compute_config_hash(subset_config, scheduling_config, "1.0.0")
    changed_scheduling_config = replace(
        scheduling_config, candidate_standard=replace(scheduling_config.candidate_standard, setup_switch_penalty=999.0)
    )
    hash_b = compute_config_hash(subset_config, changed_scheduling_config, "1.0.0")
    assert hash_a != hash_b
    assert build_run_id(2027, hash_a) != build_run_id(2027, hash_b)


def test_different_generator_version_gives_different_run_id(subset_config, scheduling_config):
    hash_a = compute_config_hash(subset_config, scheduling_config, "1.0.0")
    hash_b = compute_config_hash(subset_config, scheduling_config, "1.0.1")
    assert hash_a != hash_b
    assert build_run_id(2027, hash_a) != build_run_id(2027, hash_b)


def test_config_hash_excludes_root_seed_by_construction(subset_config, scheduling_config):
    # compute_config_hash never takes a seed argument at all; build_run_id is
    # what folds the seed in afterward. Two different seeds must still share
    # the same config hash for an unchanged configuration.
    config_hash = compute_config_hash(subset_config, scheduling_config, "1.0.0")
    run_id_a = build_run_id(2027, config_hash)
    run_id_b = build_run_id(2028, config_hash)
    _, short_hash_a = parse_run_id(run_id_a)
    _, short_hash_b = parse_run_id(run_id_b)
    assert short_hash_a == short_hash_b == config_hash[:12]


def test_build_run_id_format():
    run_id = build_run_id(2027, "19f89a80c421deadbeef00000000000000000000000000000000000000000000")
    assert run_id == "seed_2027_cfg_19f89a80c421"


def test_is_valid_run_id():
    assert is_valid_run_id("seed_2027_cfg_19f89a80c421")
    assert not is_valid_run_id("seed_2027_cfg_short")
    assert not is_valid_run_id(".tmp-seed_2027_cfg_19f89a80c421")
    assert not is_valid_run_id("seed_abc_cfg_19f89a80c421")
    assert not is_valid_run_id("random_directory_name")


def test_parse_run_id_roundtrip():
    seed, short_hash = parse_run_id("seed_2027_cfg_19f89a80c421")
    assert seed == 2027
    assert short_hash == "19f89a80c421"


def test_parse_run_id_rejects_malformed_input():
    with pytest.raises(ValueError, match="Malformed run ID"):
        parse_run_id("not-a-run-id")
