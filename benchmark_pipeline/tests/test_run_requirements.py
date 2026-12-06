"""Tests for rulereveal.run_requirements: the post-generation structured
requirements validator and its editable evaluation profile."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rulereveal.generators.common import sha256_of_file
from rulereveal.run_requirements import (
    DEFAULT_VALIDATION_PROFILE,
    evaluate_run_requirements,
    profile_differs_from_defaults,
    resolve_validation_profile,
)
from rulereveal.schemas import BANKS, DOMAINS
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH


def _patch_checksum(run_dir: Path, domain: str, bank: str, file_key: str, rel_path: str) -> None:
    """After hand-editing a bank CSV for a test, recompute and patch its
    manifest.json checksum so evaluate_run_requirements's own
    checksum-validity check does not itself fail and mask the specific
    check the test wants to exercise.
    """
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["banks"][domain][bank]["checksums"][file_key] = sha256_of_file(run_dir / rel_path)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 6


@pytest.fixture(scope="module")
def small_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("requirements_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "31415", "--num-menus", str(NUM_MENUS), "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


def test_resolve_validation_profile_defaults_when_no_overrides():
    assert resolve_validation_profile(None) == DEFAULT_VALIDATION_PROFILE
    assert resolve_validation_profile({}) == DEFAULT_VALIDATION_PROFILE


def test_resolve_validation_profile_applies_overrides_only_to_known_keys():
    resolved = resolve_validation_profile({"min_feasible_subset_actions": 1, "not_a_real_key": 999})
    assert resolved["min_feasible_subset_actions"] == 1
    assert "not_a_real_key" not in resolved
    assert resolved["max_oracle_action_size_share"] == DEFAULT_VALIDATION_PROFILE["max_oracle_action_size_share"]


def test_profile_differs_from_defaults():
    assert profile_differs_from_defaults(DEFAULT_VALIDATION_PROFILE) == {}
    changed = resolve_validation_profile({"min_feasible_schedules": 1})
    assert profile_differs_from_defaults(changed) == {"min_feasible_schedules": 1}


def test_evaluate_run_requirements_returns_structured_checks(small_run_dir):
    result = evaluate_run_requirements(small_run_dir)
    assert set(result.keys()) == {"valid", "profile", "checks", "paired_deployment_shift", "empty_oracle_share"}
    assert isinstance(result["valid"], bool)
    assert result["profile"] == DEFAULT_VALIDATION_PROFILE
    assert len(result["checks"]) > 20
    for check in result["checks"]:
        assert set(check.keys()) == {"requirement", "target", "actual", "status", "explanation", "domain", "bank"}
        assert check["status"] in ("pass", "warn", "fail")


def test_evaluate_run_requirements_small_run_fails_on_counts(small_run_dir):
    # This fixture was generated with --num-menus 6, so it can never match
    # the confirmed 500/250/250/1000/1000 targets -- exactly the gap the
    # confirmed-defaults check exists to catch.
    result = evaluate_run_requirements(small_run_dir)
    assert result["valid"] is False
    count_fails = [c for c in result["checks"] if c["status"] == "fail" and "count" in c["requirement"].lower()]
    assert len(count_fails) > 0


def test_evaluate_run_requirements_manifest_and_pairing_and_id_checks_present(small_run_dir):
    result = evaluate_run_requirements(small_run_dir)
    requirements = {c["requirement"] for c in result["checks"]}
    for expected in (
        "Manifest, checksums, generator version, schema version, and configuration hash are valid",
        "Subset matched/shifted pairing is a 1:1 bijection and differs only in risk",
        "Scheduling matched/shifted pairing is a 1:1 bijection and differs only in deadline",
        "Complementarity pair identities and bonuses are identical across paired subset menus",
        "IDs are unique across all six banks",
        "Every accepted menu passes its per-menu requirements",
        "Deterministic bank_menu_index ordering",
        "Excessive oracle ties",
        "Largest oracle-action-size share",
        "Utility variation",
    ):
        assert any(expected in r for r in requirements), f"missing requirement: {expected}"


def test_relaxed_profile_makes_small_run_pass_counts_but_not_change_files(small_run_dir):
    # --num-menus overrides candidate_standard_menus AND candidate_stress_menus
    # each to NUM_MENUS, so the candidate bank total is 2 * NUM_MENUS.
    manifest_before = (small_run_dir / "manifest.json").read_text(encoding="utf-8")
    relaxed = {
        "candidate_menus_per_domain": NUM_MENUS * 2, "candidate_standard_menus": NUM_MENUS,
        "candidate_stress_menus": NUM_MENUS, "matched_deployment_menus_per_domain": NUM_MENUS,
        "shifted_deployment_menus_per_domain": NUM_MENUS,
    }
    result = evaluate_run_requirements(small_run_dir, profile_overrides=relaxed)
    count_fails = [c for c in result["checks"] if c["status"] == "fail" and "count" in c["requirement"].lower()]
    assert count_fails == []
    # Files on disk are completely untouched by evaluation.
    assert (small_run_dir / "manifest.json").read_text(encoding="utf-8") == manifest_before


def test_complementarity_bonus_mismatch_is_reported_as_failure(small_run_dir, tmp_path):
    import shutil

    # Must keep the same directory *name* as the original run_id --
    # load_and_validate_run_manifest checks manifest["run_id"] against the
    # directory name itself.
    corrupted_run = tmp_path / "comp_bonus_test" / small_run_dir.name
    shutil.copytree(small_run_dir, corrupted_run)
    comps_path = corrupted_run / "shifted_deployment" / "subset" / "complementarities.csv"
    comps_df = pd.read_csv(comps_path)
    if comps_df.empty:
        pytest.skip("fixture has no complementarity pairs to corrupt")
    comps_df.loc[comps_df.index[0], "bonus"] = comps_df.loc[comps_df.index[0], "bonus"] + 999
    comps_df.to_csv(comps_path, index=False)
    _patch_checksum(corrupted_run, "subset", "shifted_deployment", "complementarities_csv", "shifted_deployment/subset/complementarities.csv")

    result = evaluate_run_requirements(corrupted_run)
    comp_checks = [c for c in result["checks"] if "complementarity" in c["requirement"].lower()]
    assert any(c["status"] == "fail" for c in comp_checks)


def test_oracle_size_share_excess_is_a_strict_failure(small_run_dir, tmp_path):
    # Confirmed default is a strict 0.60 -- exceeding it is a hard failure
    # (it blocks freezing), not merely advisory.
    import shutil

    corrupted_run = tmp_path / "oracle_share_test" / small_run_dir.name
    shutil.copytree(small_run_dir, corrupted_run)
    summary_path = corrupted_run / "candidate" / "subset" / "menu_summary.csv"
    summary_df = pd.read_csv(summary_path, keep_default_na=False)
    accepted_mask = summary_df["accepted"].astype(str) == "True"
    # Force every accepted menu to the same oracle_action_size -> 100% share.
    summary_df.loc[accepted_mask, "oracle_action_size"] = 1
    summary_df.to_csv(summary_path, index=False)
    _patch_checksum(corrupted_run, "subset", "candidate", "menu_summary_csv", "candidate/subset/menu_summary.csv")

    result = evaluate_run_requirements(corrupted_run)
    share_checks = [c for c in result["checks"] if "largest oracle-action-size share" in c["requirement"].lower() and c["domain"] == "subset" and c["bank"] == "candidate"]
    assert len(share_checks) == 1
    assert share_checks[0]["status"] == "fail"
    assert result["valid"] is False


def test_oracle_size_share_default_target_is_exactly_060():
    assert DEFAULT_VALIDATION_PROFILE["max_oracle_action_size_share"] == 0.60


def test_paired_deployment_shift_and_empty_oracle_share_structure(small_run_dir):
    result = evaluate_run_requirements(small_run_dir)
    assert {row["domain"] for row in result["paired_deployment_shift"]} == set(DOMAINS)
    for row in result["paired_deployment_shift"]:
        assert set(row.keys()) == {
            "domain", "valid_pairs", "oracle_action_changed_count", "oracle_action_changed_rate",
            "oracle_size_changed_count", "oracle_size_changed_rate", "pairing_problems", "status",
        }
        assert row["status"] in ("pass", "fail")
    assert len(result["empty_oracle_share"]) == len(DOMAINS) * len(BANKS)
    for row in result["empty_oracle_share"]:
        assert set(row.keys()) == {
            "domain", "bank", "empty_oracle_count", "total_menus", "share", "required_max_share", "status",
        }
        assert row["status"] in ("pass", "fail")


def test_default_profile_has_confirmed_new_check_targets():
    assert DEFAULT_VALIDATION_PROFILE["min_paired_oracle_action_change_rate"] == 0.35
    assert DEFAULT_VALIDATION_PROFILE["max_paired_oracle_action_change_rate"] == 0.75
    assert DEFAULT_VALIDATION_PROFILE["min_paired_oracle_size_change_rate"] == 0.20
    assert DEFAULT_VALIDATION_PROFILE["max_paired_oracle_size_change_rate"] == 0.65
    assert DEFAULT_VALIDATION_PROFILE["max_empty_oracle_share"] == 0.10


def test_paired_oracle_action_change_rate_computed_correctly(small_run_dir, tmp_path):
    import shutil

    run = tmp_path / "action_change_test" / small_run_dir.name
    shutil.copytree(small_run_dir, run)
    shifted_path = run / "shifted_deployment" / "subset" / "menu_summary.csv"
    shifted_df = pd.read_csv(shifted_path, keep_default_na=False)
    accepted_idx = shifted_df.index[shifted_df["accepted"].astype(str) == "True"]
    if len(accepted_idx) < 2:
        pytest.skip("fixture too small")
    # Force every shifted oracle action to differ from its matched pair --
    # a deterministic 100% paired oracle-action change rate for this domain.
    shifted_df.loc[accepted_idx, "oracle_action_id"] = "subset:FORCED_DIFFERENT_MARKER"
    shifted_df.to_csv(shifted_path, index=False)
    _patch_checksum(run, "subset", "shifted_deployment", "menu_summary_csv", "shifted_deployment/subset/menu_summary.csv")

    result = evaluate_run_requirements(run)
    row = next(r for r in result["paired_deployment_shift"] if r["domain"] == "subset")
    assert row["valid_pairs"] == len(accepted_idx)
    assert row["oracle_action_changed_count"] == len(accepted_idx)
    assert row["oracle_action_changed_rate"] == pytest.approx(1.0)
    # 100% is outside the confirmed 35%-75% target -> a hard failure, not silently accepted.
    action_checks = [c for c in result["checks"] if c["requirement"] == "Paired oracle-action change rate" and c["domain"] == "subset"]
    assert action_checks[0]["status"] == "fail"


def test_paired_oracle_size_change_rate_computed_correctly(small_run_dir, tmp_path):
    import shutil

    run = tmp_path / "size_change_test" / small_run_dir.name
    shutil.copytree(small_run_dir, run)
    matched_path = run / "matched_deployment" / "subset" / "menu_summary.csv"
    shifted_path = run / "shifted_deployment" / "subset" / "menu_summary.csv"
    matched_df = pd.read_csv(matched_path, keep_default_na=False)
    shifted_df = pd.read_csv(shifted_path, keep_default_na=False)
    matched_idx = matched_df.index[matched_df["accepted"].astype(str) == "True"]
    shifted_idx = shifted_df.index[shifted_df["accepted"].astype(str) == "True"]
    if len(matched_idx) < 2:
        pytest.skip("fixture too small")
    matched_df.loc[matched_idx, "oracle_action_size"] = 0
    shifted_df.loc[shifted_idx, "oracle_action_size"] = 99
    matched_df.to_csv(matched_path, index=False)
    shifted_df.to_csv(shifted_path, index=False)
    _patch_checksum(run, "subset", "matched_deployment", "menu_summary_csv", "matched_deployment/subset/menu_summary.csv")
    _patch_checksum(run, "subset", "shifted_deployment", "menu_summary_csv", "shifted_deployment/subset/menu_summary.csv")

    result = evaluate_run_requirements(run)
    row = next(r for r in result["paired_deployment_shift"] if r["domain"] == "subset")
    assert row["oracle_size_changed_rate"] == pytest.approx(1.0)
    size_checks = [c for c in result["checks"] if c["requirement"] == "Paired oracle-size change rate" and c["domain"] == "subset"]
    assert size_checks[0]["status"] == "fail"


def test_empty_oracle_share_computed_correctly(small_run_dir, tmp_path):
    import shutil

    run = tmp_path / "empty_share_test" / small_run_dir.name
    shutil.copytree(small_run_dir, run)
    summary_path = run / "candidate" / "subset" / "menu_summary.csv"
    summary_df = pd.read_csv(summary_path, keep_default_na=False)
    accepted_idx = summary_df.index[summary_df["accepted"].astype(str) == "True"]
    total = len(accepted_idx)
    if total < 2:
        pytest.skip("fixture too small")
    summary_df.loc[accepted_idx[0], "oracle_action_id"] = "subset:EMPTY"
    summary_df.to_csv(summary_path, index=False)
    _patch_checksum(run, "subset", "candidate", "menu_summary_csv", "candidate/subset/menu_summary.csv")

    result = evaluate_run_requirements(run)
    row = next(r for r in result["empty_oracle_share"] if r["domain"] == "subset" and r["bank"] == "candidate")
    assert row["empty_oracle_count"] == 1
    assert row["total_menus"] == total
    assert row["share"] == pytest.approx(1.0 / total)


def test_empty_oracle_share_never_inferred_from_blank_cell(small_run_dir, tmp_path):
    import shutil

    run = tmp_path / "blank_cell_test" / small_run_dir.name
    shutil.copytree(small_run_dir, run)
    summary_path = run / "candidate" / "subset" / "menu_summary.csv"
    summary_df = pd.read_csv(summary_path, keep_default_na=False)
    accepted_idx = summary_df.index[summary_df["accepted"].astype(str) == "True"]
    if len(accepted_idx) < 1:
        pytest.skip("fixture too small")
    # A blank/malformed oracle_action_id cell must never count as empty-oracle.
    summary_df.loc[accepted_idx[0], "oracle_action_id"] = ""
    summary_df.to_csv(summary_path, index=False)
    _patch_checksum(run, "subset", "candidate", "menu_summary_csv", "candidate/subset/menu_summary.csv")

    result = evaluate_run_requirements(run)
    row = next(r for r in result["empty_oracle_share"] if r["domain"] == "subset" and r["bank"] == "candidate")
    assert row["empty_oracle_count"] == 0


def test_duplicate_base_menu_id_makes_pairing_ambiguous_and_fails(small_run_dir, tmp_path):
    import shutil

    run = tmp_path / "dup_base_id_test" / small_run_dir.name
    shutil.copytree(small_run_dir, run)
    matched_path = run / "matched_deployment" / "subset" / "menu_summary.csv"
    matched_df = pd.read_csv(matched_path, keep_default_na=False)
    accepted_idx = matched_df.index[matched_df["accepted"].astype(str) == "True"]
    if len(accepted_idx) < 2:
        pytest.skip("fixture too small")
    # Duplicate the first accepted row's base_menu_id onto the second row.
    matched_df.loc[accepted_idx[1], "base_menu_id"] = matched_df.loc[accepted_idx[0], "base_menu_id"]
    matched_df.to_csv(matched_path, index=False)
    _patch_checksum(run, "subset", "matched_deployment", "menu_summary_csv", "matched_deployment/subset/menu_summary.csv")

    result = evaluate_run_requirements(run)
    row = next(r for r in result["paired_deployment_shift"] if r["domain"] == "subset")
    assert row["status"] == "fail"
    assert any("duplicate base_menu_id" in p for p in row["pairing_problems"])
    assert result["valid"] is False


def test_incomplete_base_menu_id_pairing_fails(small_run_dir, tmp_path):
    import shutil

    run = tmp_path / "incomplete_pairing_test" / small_run_dir.name
    shutil.copytree(small_run_dir, run)
    shifted_path = run / "shifted_deployment" / "subset" / "menu_summary.csv"
    shifted_df = pd.read_csv(shifted_path, keep_default_na=False)
    accepted_idx = shifted_df.index[shifted_df["accepted"].astype(str) == "True"]
    if len(accepted_idx) < 2:
        pytest.skip("fixture too small")
    shifted_df.loc[accepted_idx[0], "base_menu_id"] = "SUB-TEMPLATE-NOT-REAL"
    shifted_df.to_csv(shifted_path, index=False)
    _patch_checksum(run, "subset", "shifted_deployment", "menu_summary_csv", "shifted_deployment/subset/menu_summary.csv")

    result = evaluate_run_requirements(run)
    row = next(r for r in result["paired_deployment_shift"] if r["domain"] == "subset")
    assert row["status"] == "fail"
    assert row["valid_pairs"] == len(accepted_idx) - 1
    assert any("missing from" in p for p in row["pairing_problems"])
    assert result["valid"] is False


def test_oracle_size_share_at_exactly_060_passes(small_run_dir, tmp_path):
    import shutil

    boundary_run = tmp_path / "oracle_share_boundary" / small_run_dir.name
    shutil.copytree(small_run_dir, boundary_run)
    summary_path = boundary_run / "candidate" / "subset" / "menu_summary.csv"
    summary_df = pd.read_csv(summary_path, keep_default_na=False)
    accepted_mask = summary_df["accepted"].astype(str) == "True"
    accepted_idx = summary_df.index[accepted_mask]
    # Set exactly 60% of accepted candidate/subset menus to one size, the
    # rest to a different size -- share == 0.60 exactly must still pass
    # ("<=", not "<").
    n = len(accepted_idx)
    cut = round(n * 0.60)
    summary_df.loc[accepted_idx[:cut], "oracle_action_size"] = 1
    summary_df.loc[accepted_idx[cut:], "oracle_action_size"] = 2
    summary_df.to_csv(summary_path, index=False)
    _patch_checksum(boundary_run, "subset", "candidate", "menu_summary_csv", "candidate/subset/menu_summary.csv")

    result = evaluate_run_requirements(boundary_run)
    share_checks = [c for c in result["checks"] if "largest oracle-action-size share" in c["requirement"].lower() and c["domain"] == "subset" and c["bank"] == "candidate"]
    assert len(share_checks) == 1
    assert share_checks[0]["status"] == "pass", share_checks[0]
