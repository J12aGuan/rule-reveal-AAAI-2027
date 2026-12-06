"""Tests for deterministic, reproducible generation."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from rulereveal.generators.common import GENERATOR_VERSION
from rulereveal.generators.scheduling import generate_candidate_scheduling_bank, generate_paired_deployment_scheduling_banks
from rulereveal.generators.subset import generate_candidate_subset_bank, generate_paired_deployment_subset_banks
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SMALL_NUM_MENUS, SUBSET_CONFIG_PATH


def _gen_candidate_subset(subset_config, seed):
    return generate_candidate_subset_bank(
        subset_config.candidate_standard, subset_config.candidate_stress, SMALL_NUM_MENUS, SMALL_NUM_MENUS, seed,
        GENERATOR_VERSION, subset_config.oracle_tie_count_threshold, subset_config.oracle_tie_fraction_threshold,
        subset_config.min_feasible_actions, subset_config.max_generation_attempts_per_menu,
    )


def _gen_candidate_scheduling(scheduling_config, seed):
    return generate_candidate_scheduling_bank(
        scheduling_config.candidate_standard, scheduling_config.candidate_stress, SMALL_NUM_MENUS, SMALL_NUM_MENUS, seed,
        GENERATOR_VERSION, scheduling_config.oracle_tie_count_threshold, scheduling_config.oracle_tie_fraction_threshold,
        scheduling_config.min_feasible_actions, scheduling_config.max_generation_attempts_per_menu,
    )


def test_same_seed_same_config_produces_identical_subset_output(subset_config):
    menus_a, items_a, comps_a, summary_a, seed_a = _gen_candidate_subset(subset_config, 2027)
    menus_b, items_b, comps_b, summary_b, seed_b = _gen_candidate_subset(subset_config, 2027)
    assert seed_a == seed_b
    pd.testing.assert_frame_equal(menus_a, menus_b)
    pd.testing.assert_frame_equal(items_a, items_b)
    pd.testing.assert_frame_equal(comps_a, comps_b)
    pd.testing.assert_frame_equal(summary_a, summary_b)


def test_different_seeds_produce_different_subset_output(subset_config):
    menus_a, items_a, _, _, seed_a = _gen_candidate_subset(subset_config, 2027)
    menus_b, items_b, _, _, seed_b = _gen_candidate_subset(subset_config, 999)
    assert seed_a != seed_b
    assert not items_a["cost"].tolist() == items_b["cost"].tolist()


def test_different_seeds_produce_different_scheduling_output(scheduling_config):
    _, jobs_a, _, seed_a = _gen_candidate_scheduling(scheduling_config, 2027)
    _, jobs_b, _, seed_b = _gen_candidate_scheduling(scheduling_config, 999)
    assert seed_a != seed_b
    assert not jobs_a["processing_time"].tolist() == jobs_b["processing_time"].tolist()


def test_candidate_and_matched_deployment_independently_generated(subset_config):
    root_seed = 2027
    cand_menus, cand_items, _, _, cand_seed = _gen_candidate_subset(subset_config, root_seed)
    match_menus, match_items, _, _, _, _, _, match_seed, _ = generate_paired_deployment_subset_banks(
        subset_config.deployment_template, SMALL_NUM_MENUS, root_seed, GENERATOR_VERSION,
        subset_config.oracle_tie_count_threshold, subset_config.oracle_tie_fraction_threshold,
        subset_config.min_feasible_actions, subset_config.max_generation_attempts_per_menu,
    )
    # Different derived seeds -> independent random streams.
    assert cand_seed != match_seed
    # No candidate menu_id appears in the matched bank (disjoint ID namespaces).
    assert set(cand_menus["menu_id"]).isdisjoint(set(match_menus["menu_id"]))
    # The generated item content itself differs (not a copy).
    assert cand_items["cost"].tolist() != match_items["cost"].tolist()


def _run_generate_cli(output_dir: Path, seed: int) -> None:
    # --skip-previews: this helper only exercises CSV/manifest reproducibility.
    # Preview regeneration is covered separately in tests/test_previews.py, and
    # skipping it here also avoids writing into the repo's real previews/ dir
    # (--preview-output-dir defaults to a cwd-relative path).
    subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(output_dir),
            "--seed", str(seed),
            "--num-menus", str(SMALL_NUM_MENUS),
            "--skip-previews",
        ],
        check=True,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )


def _only_run_dir(runs_root: Path) -> Path:
    run_dirs = [p for p in runs_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1, run_dirs
    return run_dirs[0]


def test_full_pipeline_same_seed_produces_byte_identical_csvs(tmp_path):
    out_a = tmp_path / "run_a"
    out_b = tmp_path / "run_b"
    _run_generate_cli(out_a, seed=4242)
    _run_generate_cli(out_b, seed=4242)

    run_dir_a = _only_run_dir(out_a / "runs")
    run_dir_b = _only_run_dir(out_b / "runs")
    assert run_dir_a.name == run_dir_b.name  # same seed + config -> same run ID

    csv_files = sorted(p.relative_to(run_dir_a) for p in run_dir_a.rglob("*.csv"))
    assert csv_files, "expected generated CSV files"
    for rel_path in csv_files:
        content_a = (run_dir_a / rel_path).read_bytes()
        content_b = (run_dir_b / rel_path).read_bytes()
        assert content_a == content_b, f"{rel_path} differs between identical-seed runs"

    manifest_a = json.loads((run_dir_a / "manifest.json").read_text())
    manifest_b = json.loads((run_dir_b / "manifest.json").read_text())
    # Checksums (and everything else content-derived) must match even though
    # the wall-clock generation_timestamp is not required to be identical.
    assert manifest_a["banks"] == manifest_b["banks"]
    assert manifest_a["full_config_hash"] == manifest_b["full_config_hash"]


def test_new_seed_creates_sibling_run_directory_without_replacing_old_one(tmp_path):
    output_dir = tmp_path / "data"
    _run_generate_cli(output_dir, seed=100)
    run_dir_a = _only_run_dir(output_dir / "runs")
    checksum_a = json.loads((run_dir_a / "manifest.json").read_text())["banks"]

    _run_generate_cli(output_dir, seed=200)
    run_dirs = sorted(p.name for p in (output_dir / "runs").iterdir())
    assert len(run_dirs) == 2
    assert run_dir_a.name in run_dirs

    # The first run's manifest/content is untouched by generating the second seed.
    checksum_a_after = json.loads((run_dir_a / "manifest.json").read_text())["banks"]
    assert checksum_a == checksum_a_after


def test_existing_valid_run_is_reused_without_force(tmp_path):
    output_dir = tmp_path / "data"
    _run_generate_cli(output_dir, seed=500)
    run_dir = _only_run_dir(output_dir / "runs")
    original_mtime = (run_dir / "manifest.json").stat().st_mtime_ns

    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(output_dir),
            "--seed", "500",
            "--num-menus", str(SMALL_NUM_MENUS),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "already exists and is valid; reusing" in result.stdout
    assert (run_dir / "manifest.json").stat().st_mtime_ns == original_mtime


def test_corrupted_existing_run_is_rejected_without_force(tmp_path):
    output_dir = tmp_path / "data"
    _run_generate_cli(output_dir, seed=600)
    run_dir = _only_run_dir(output_dir / "runs")
    menus_csv = run_dir / "candidate" / "subset" / "menus.csv"
    menus_csv.write_text(menus_csv.read_text() + "\ntampered\n")

    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(output_dir),
            "--seed", "600",
            "--num-menus", str(SMALL_NUM_MENUS),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "failed validation" in result.stderr
    assert "--force" in result.stderr


def test_force_replaces_only_the_selected_run(tmp_path):
    output_dir = tmp_path / "data"
    _run_generate_cli(output_dir, seed=700)
    _run_generate_cli(output_dir, seed=800)
    run_dirs = {p.name: p for p in (output_dir / "runs").iterdir()}
    assert len(run_dirs) == 2

    other_run_id, other_run_dir = [(k, v) for k, v in run_dirs.items() if "700" not in k][0]
    other_manifest_before = (other_run_dir / "manifest.json").read_text()
    target_run_id, target_run_dir = [(k, v) for k, v in run_dirs.items() if "700" in k][0]
    target_manifest_before = (target_run_dir / "manifest.json").read_text()

    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(output_dir),
            "--seed", "700",
            "--num-menus", str(SMALL_NUM_MENUS),
            "--skip-previews",
            "--force",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Replacing existing run" in result.stdout

    # The untouched run's manifest text is byte-identical to before.
    assert (other_run_dir / "manifest.json").read_text() == other_manifest_before
    # The forced run's run_id is unchanged (still resolves to the same directory);
    # its generation_timestamp changes since it was genuinely regenerated.
    new_manifest = json.loads((target_run_dir / "manifest.json").read_text())
    old_manifest = json.loads(target_manifest_before)
    assert new_manifest["run_id"] == old_manifest["run_id"]
    assert new_manifest["generation_timestamp"] != old_manifest["generation_timestamp"]
    # No other run directories were created or removed by --force.
    assert sorted(p.name for p in (output_dir / "runs").iterdir()) == sorted(run_dirs.keys())


def test_failed_generation_leaves_no_partial_run_early_config_parity_failure(tmp_path):
    # This config fails _check_config_parity before any run is even resolved:
    # deployment_template's cost_range no longer matches candidate_standard's
    # (an unexpected, non-shift-variable difference).
    subset_yaml = tmp_path / "subset_generation.yaml"
    text = SUBSET_CONFIG_PATH.read_text(encoding="utf-8")
    broken = text.replace(
        "deployment_template:\n  items_per_menu: [5, 8]\n  reward_range: [5, 20]\n  cost_range: [1, 8]",
        "deployment_template:\n  items_per_menu: [5, 8]\n  reward_range: [5, 20]\n  cost_range: [1, 6]",
    )
    assert broken != text
    subset_yaml.write_text(broken, encoding="utf-8")

    output_dir = tmp_path / "data"
    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(subset_yaml),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(output_dir),
            "--seed", "900",
            "--num-menus", str(SMALL_NUM_MENUS),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert not output_dir.exists()


def test_failed_generation_leaves_no_partial_run_late_generation_failure(tmp_path):
    # This config passes _check_config_parity (cost_range is identical across
    # all three subset distributions) but fails deep inside generation, after
    # a run directory has begun to be resolved: cost_range's minimum exceeds
    # every possible sampled capacity, so no item could ever be affordable --
    # every generation attempt is rejected, and the bounded retry loop raises
    # once max_generation_attempts_per_menu is exhausted.
    subset_yaml = tmp_path / "subset_generation.yaml"
    text = SUBSET_CONFIG_PATH.read_text(encoding="utf-8")
    broken = text.replace("cost_range: [1, 8]", "cost_range: [20, 20]")
    assert text.count("cost_range: [1, 8]") == 3
    assert broken.count("cost_range: [20, 20]") == 3
    subset_yaml.write_text(broken, encoding="utf-8")

    output_dir = tmp_path / "data"
    result = subprocess.run(
        [
            sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
            "--subset-config", str(subset_yaml),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(output_dir),
            "--seed", "901",
            "--num-menus", str(SMALL_NUM_MENUS),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "exceeded" in result.stderr and "generation attempts" in result.stderr
    # No run directory (partial or otherwise) and no leftover temp directory:
    # runs/ may exist as an empty scaffold directory (created by mkdir(parents=True)
    # before generation was attempted), but it must contain no entries at all.
    runs_root = output_dir / "runs"
    if runs_root.exists():
        assert list(runs_root.iterdir()) == []


def test_one_seed_with_several_configurations_creates_distinct_sibling_runs(tmp_path):
    # Same root seed, two different subset configs -> two run IDs that share
    # the seed_<N> prefix but differ in their cfg_<hash> suffix.
    subset_yaml = tmp_path / "subset_generation_variant.yaml"
    text = SUBSET_CONFIG_PATH.read_text(encoding="utf-8")
    variant = text.replace("risk_coefficient: 36.0", "risk_coefficient: 37.0")
    assert variant != text
    subset_yaml.write_text(variant, encoding="utf-8")

    output_dir = tmp_path / "data"

    def _run(subset_config_path: Path) -> subprocess.CompletedProcess:
        return subprocess.run(
            [
                sys.executable, str(REPO_ROOT / "scripts" / "generate_menu_banks.py"),
                "--subset-config", str(subset_config_path),
                "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
                "--output-dir", str(output_dir),
                "--seed", "3030",
                "--num-menus", str(SMALL_NUM_MENUS),
                "--skip-previews",
            ],
            cwd=REPO_ROOT, capture_output=True, text=True,
        )

    result_a = _run(SUBSET_CONFIG_PATH)
    assert result_a.returncode == 0, result_a.stderr
    result_b = _run(subset_yaml)
    assert result_b.returncode == 0, result_b.stderr

    run_ids = sorted(p.name for p in (output_dir / "runs").iterdir())
    assert len(run_ids) == 2
    assert all(run_id.startswith("seed_3030_cfg_") for run_id in run_ids)
    assert run_ids[0] != run_ids[1]

    catalog = json.loads((output_dir / "catalog.json").read_text())
    catalog_run_ids = sorted(r["run_id"] for r in catalog["runs"])
    assert catalog_run_ids == run_ids
    assert all(r["root_seed"] == 3030 for r in catalog["runs"])
