"""Tests for validators, HTML preview generation, invalid-config handling,
and the presence/content of the design document.
"""

from __future__ import annotations

import subprocess
import sys

import pandas as pd
import pytest

from rulereveal.generators.common import GENERATOR_VERSION
from rulereveal.generators.scheduling import generate_candidate_scheduling_bank
from rulereveal.generators.subset import generate_candidate_subset_bank
from rulereveal.schemas import SchedulingConfig, SubsetConfig
from rulereveal.validation import (
    ValidationError,
    compare_distributions,
    validate_global_menu_id_uniqueness,
    validate_scheduling_bank,
    validate_subset_bank,
)
from rulereveal.visualization import RunContext, render_scheduling_preview, render_subset_preview
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SMALL_NUM_MENUS, SUBSET_CONFIG_PATH


def _gen_subset_candidate(subset_config, seed=2027):
    return generate_candidate_subset_bank(
        subset_config.candidate_standard, subset_config.candidate_stress, SMALL_NUM_MENUS, SMALL_NUM_MENUS, seed,
        GENERATOR_VERSION, subset_config.oracle_tie_count_threshold, subset_config.oracle_tie_fraction_threshold,
        subset_config.min_feasible_actions, subset_config.max_generation_attempts_per_menu,
    )


def _gen_scheduling_candidate(scheduling_config, seed=2027):
    return generate_candidate_scheduling_bank(
        scheduling_config.candidate_standard, scheduling_config.candidate_stress, SMALL_NUM_MENUS, SMALL_NUM_MENUS, seed,
        GENERATOR_VERSION, scheduling_config.oracle_tie_count_threshold, scheduling_config.oracle_tie_fraction_threshold,
        scheduling_config.min_feasible_actions, scheduling_config.max_generation_attempts_per_menu,
    )


def test_valid_subset_bank_passes_validation(subset_config):
    menus_df, items_df, comps_df, _, _ = _gen_subset_candidate(subset_config)
    for condition, dist in (("standard", subset_config.candidate_standard), ("stress", subset_config.candidate_stress)):
        sub_menus = menus_df[menus_df["candidate_condition"] == condition]
        sub_items = items_df[items_df["menu_id"].isin(sub_menus["menu_id"])]
        sub_comps = comps_df[comps_df["menu_id"].isin(sub_menus["menu_id"])]
        validate_subset_bank(sub_menus, sub_items, sub_comps, dist, f"candidate/{condition}", SMALL_NUM_MENUS)


def test_valid_scheduling_bank_passes_validation(scheduling_config):
    menus_df, jobs_df, _, _ = _gen_scheduling_candidate(scheduling_config)
    for condition, dist in (("standard", scheduling_config.candidate_standard), ("stress", scheduling_config.candidate_stress)):
        sub_menus = menus_df[menus_df["candidate_condition"] == condition]
        sub_jobs = jobs_df[jobs_df["menu_id"].isin(sub_menus["menu_id"])]
        validate_scheduling_bank(sub_menus, sub_jobs, dist, f"candidate/{condition}", SMALL_NUM_MENUS)


def test_validation_rejects_wrong_menu_count(subset_config):
    menus_df, items_df, comps_df, _, _ = _gen_subset_candidate(subset_config)
    standard = menus_df[menus_df["candidate_condition"] == "standard"]
    items = items_df[items_df["menu_id"].isin(standard["menu_id"])]
    comps = comps_df[comps_df["menu_id"].isin(standard["menu_id"])]
    with pytest.raises(ValidationError, match="Expected"):
        validate_subset_bank(standard, items, comps, subset_config.candidate_standard, "candidate/standard", SMALL_NUM_MENUS + 1)


def test_validation_rejects_missing_item_column(subset_config):
    menus_df, items_df, comps_df, _, _ = _gen_subset_candidate(subset_config)
    standard = menus_df[menus_df["candidate_condition"] == "standard"]
    items = items_df[items_df["menu_id"].isin(standard["menu_id"])]
    comps = comps_df[comps_df["menu_id"].isin(standard["menu_id"])]
    broken_items = items.drop(columns=["risk"])
    with pytest.raises(ValidationError, match="missing required columns"):
        validate_subset_bank(standard, broken_items, comps, subset_config.candidate_standard, "candidate/standard", SMALL_NUM_MENUS)


def test_validation_rejects_dangling_foreign_key(subset_config):
    menus_df, items_df, comps_df, _, _ = _gen_subset_candidate(subset_config)
    standard = menus_df[menus_df["candidate_condition"] == "standard"]
    items = items_df[items_df["menu_id"].isin(standard["menu_id"])]
    comps = comps_df[comps_df["menu_id"].isin(standard["menu_id"])]
    bad_items = pd.concat(
        [items, pd.DataFrame([{**items.iloc[0].to_dict(), "menu_id": "SUB-CAND-999999"}])],
        ignore_index=True,
    )
    with pytest.raises(ValidationError, match="unknown menu_id"):
        validate_subset_bank(standard, bad_items, comps, subset_config.candidate_standard, "candidate/standard", SMALL_NUM_MENUS)


def test_global_menu_id_uniqueness_detects_duplicates():
    ids = pd.Series(["SUB-CAND-000001", "SUB-CAND-000002", "SUB-CAND-000001"])
    with pytest.raises(ValidationError, match="Duplicate menu_id"):
        validate_global_menu_id_uniqueness(ids)


def _replace_dist_field(dist, **overrides):
    from dataclasses import replace
    return replace(dist, **overrides)


def test_invalid_subset_config_fails_with_clear_error(subset_config):
    # Mutate deployment_template's matched_risk_range so it no longer matches
    # candidate_standard's risk_range.
    tampered = _replace_dist_field(subset_config.candidate_standard, risk_range=(0.10, 0.50))
    with pytest.raises(ValidationError, match="unexpected parameter differences"):
        compare_distributions(
            "candidate_standard", subset_config.candidate_standard,
            "candidate_stress", tampered, allowed_diff_keys=set(),
        )


def test_invalid_shift_that_changes_nothing_fails_with_clear_error(subset_config):
    # A "stress" candidate distribution whose risk_range equals standard's is not a valid shift.
    tampered = _replace_dist_field(
        subset_config.candidate_stress, risk_range=subset_config.candidate_standard.risk_range
    )
    with pytest.raises(ValidationError, match="are identical"):
        compare_distributions(
            "candidate_standard", subset_config.candidate_standard,
            "candidate_stress", tampered, allowed_diff_keys={"risk_range"},
        )


def test_generate_cli_rejects_config_with_mismatched_deployment_template(tmp_path):
    subset_yaml = tmp_path / "subset_generation.yaml"
    text = SUBSET_CONFIG_PATH.read_text(encoding="utf-8")
    # Break parity: deployment_template's cost_range no longer matches candidate_standard's.
    broken = text.replace(
        "deployment_template:\n  items_per_menu: [5, 8]\n  reward_range: [5, 20]\n  cost_range: [1, 8]",
        "deployment_template:\n  items_per_menu: [5, 8]\n  reward_range: [5, 20]\n  cost_range: [1, 6]",
    )
    assert broken != text, "test setup failed to locate the target block"
    subset_yaml.write_text(broken, encoding="utf-8")

    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(subset_yaml),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(tmp_path / "out"),
            "--seed", "1",
            "--num-menus", str(SMALL_NUM_MENUS),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode != 0
    assert "unexpected differences" in result.stderr
    assert not (tmp_path / "out").exists()


def test_html_previews_created_from_small_banks(subset_config, scheduling_config):
    run_context = RunContext(run_id="seed_2027_cfg_deadbeef0000", root_seed=2027, short_config_hash="deadbeef0000")

    menus_df, items_df, comps_df, _, _ = _gen_subset_candidate(subset_config)
    html = render_subset_preview(
        "Candidate Subset Menus", "test", menus_df, items_df, comps_df, 3, run_context, "candidate", "subset"
    )
    assert "<html>" in html
    assert menus_df.iloc[0]["menu_id"] in html
    assert "Capacity" in html

    sched_menus_df, jobs_df, _, _ = _gen_scheduling_candidate(scheduling_config)
    sched_html = render_scheduling_preview(
        "Candidate Scheduling Menus", "test", sched_menus_df, jobs_df, 3, run_context, "candidate", "scheduling"
    )
    assert "<html>" in sched_html
    assert sched_menus_df.iloc[0]["menu_id"] in sched_html
    assert "Time capacity" in sched_html


def test_menu_bank_design_doc_exists_and_covers_required_content():
    doc_path = REPO_ROOT / "docs" / "MENU_BANK_DESIGN.md"
    assert doc_path.exists()
    text = doc_path.read_text(encoding="utf-8")

    required_bank_mentions = [
        "candidate subset", "candidate schedule", "matched deployment subset",
        "matched deployment schedule", "shifted deployment subset", "shifted deployment schedule",
    ]
    lowered = text.lower()
    for mention in required_bank_mentions:
        assert mention in lowered, f"design doc missing mention of: {mention}"

    assert "subset_utility" in text
    assert "schedule_utility" in text
    assert "total_reward" in text
    assert "risk_coefficient * total_risk" in text
    assert "setup_switch_penalty * number_of_setup_switches" in text
    assert "regret" in lowered
