"""Tests for src/rulereveal/run_catalog.py: manifest-driven run discovery,
checksum verification, and catalog assembly.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from rulereveal import run_catalog
from rulereveal.validation import ValidationError
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SMALL_NUM_MENUS, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"


def _generate(output_dir: Path, seed: int, preview_dir: Path | None = None) -> None:
    args = [
        sys.executable, str(GENERATE_SCRIPT),
        "--subset-config", str(SUBSET_CONFIG_PATH),
        "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
        "--output-dir", str(output_dir),
        "--seed", str(seed),
        "--num-menus", str(SMALL_NUM_MENUS),
        "--skip-previews",
    ]
    if preview_dir is not None:
        args += ["--preview-output-dir", str(preview_dir)]
    result = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_catalog_contains_all_valid_runs_exactly_once(tmp_path):
    data_dir = tmp_path / "data"
    _generate(data_dir, seed=1)
    _generate(data_dir, seed=2)
    _generate(data_dir, seed=3)

    records = run_catalog.discover_runs(data_dir / "runs")
    assert len(records) == 3
    run_ids = [r.run_id for r in records]
    assert len(run_ids) == len(set(run_ids))


def test_catalog_sorting_is_deterministic(tmp_path):
    data_dir = tmp_path / "data"
    _generate(data_dir, seed=30)
    _generate(data_dir, seed=10)
    _generate(data_dir, seed=20)

    records_a = run_catalog.discover_runs(data_dir / "runs")
    records_b = run_catalog.discover_runs(data_dir / "runs")
    assert [r.run_id for r in records_a] == [r.run_id for r in records_b]
    seeds = [r.root_seed for r in records_a]
    assert seeds == sorted(seeds)


def test_temporary_directories_are_excluded_from_discovery(tmp_path):
    data_dir = tmp_path / "data"
    _generate(data_dir, seed=1)
    runs_root = data_dir / "runs"
    (runs_root / ".tmp-seed_1_cfg_leftover").mkdir()

    records = run_catalog.discover_runs(runs_root)
    assert len(records) == 1
    assert not any(".tmp" in r.run_id for r in records)


def test_corrupted_run_is_excluded_from_discovery(tmp_path):
    data_dir = tmp_path / "data"
    _generate(data_dir, seed=1)
    runs_root = data_dir / "runs"
    run_dir = next(runs_root.iterdir())

    menus_csv = run_dir / "candidate" / "subset" / "menus.csv"
    menus_csv.write_text(menus_csv.read_text() + "\ntampered,row,data\n")

    records = run_catalog.discover_runs(runs_root)
    assert records == []


def test_corrupted_run_raises_when_loaded_directly(tmp_path):
    data_dir = tmp_path / "data"
    _generate(data_dir, seed=1)
    runs_root = data_dir / "runs"
    run_dir = next(runs_root.iterdir())

    manifest_path = run_dir / "manifest.json"
    manifest_path.write_text("not valid json{{{")

    with pytest.raises(ValidationError, match="corrupt manifest"):
        run_catalog.load_and_validate_run_manifest(run_dir)


def test_run_with_missing_file_raises_when_loaded_directly(tmp_path):
    data_dir = tmp_path / "data"
    _generate(data_dir, seed=1)
    runs_root = data_dir / "runs"
    run_dir = next(runs_root.iterdir())
    (run_dir / "candidate" / "subset" / "items.csv").unlink()

    with pytest.raises(ValidationError, match="Missing recorded file"):
        run_catalog.load_and_validate_run_manifest(run_dir)


def test_build_data_catalog_uses_relative_manifest_paths(tmp_path):
    data_dir = tmp_path / "data"
    _generate(data_dir, seed=1)
    records = run_catalog.discover_runs(data_dir / "runs")
    catalog = run_catalog.build_data_catalog(records)

    assert catalog["catalog_version"] == run_catalog.CATALOG_VERSION
    assert len(catalog["runs"]) == 1
    entry = catalog["runs"][0]
    assert entry["manifest_path"].startswith("runs/")
    assert not entry["manifest_path"].startswith("/")
    assert str(tmp_path) not in entry["manifest_path"]


def test_build_preview_catalog_excludes_runs_without_previews(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, seed=1)  # --skip-previews: no preview files exist for this run
    records = run_catalog.discover_runs(data_dir / "runs")

    preview_catalog = run_catalog.build_preview_catalog(records, preview_dir / "runs")
    assert preview_catalog["runs"] == []


def test_write_catalog_produces_valid_json(tmp_path):
    catalog = {"catalog_version": 1, "runs": []}
    path = tmp_path / "nested" / "catalog.json"
    run_catalog.write_catalog(catalog, path)
    assert json.loads(path.read_text()) == catalog
