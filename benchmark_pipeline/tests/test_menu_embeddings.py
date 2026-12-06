"""Tests for src/rulereveal/menu_embeddings.py and its wiring into
scripts/generate_menu_banks.py: schema, row alignment, statistic
correctness, determinism, and manifest/checksum integration.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from rulereveal.generators.common import GENERATOR_VERSION
from rulereveal.generators.scheduling import generate_candidate_scheduling_bank
from rulereveal.generators.subset import generate_candidate_subset_bank
from rulereveal.menu_embeddings import compute_scheduling_menu_embeddings, compute_subset_menu_embeddings
from rulereveal.schemas import SCHEDULING_EMBEDDING_COLUMNS, SUBSET_EMBEDDING_COLUMNS
from rulereveal.validation import ValidationError, validate_menu_embeddings
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SMALL_NUM_MENUS, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"


@pytest.fixture(scope="module")
def subset_bank(subset_config):
    menus_df, items_df, comps_df, _summary_df, seed = generate_candidate_subset_bank(
        subset_config.candidate_standard, subset_config.candidate_stress, SMALL_NUM_MENUS, SMALL_NUM_MENUS, 2027,
        GENERATOR_VERSION, subset_config.oracle_tie_count_threshold, subset_config.oracle_tie_fraction_threshold,
        subset_config.min_feasible_actions, subset_config.max_generation_attempts_per_menu,
    )
    return menus_df, items_df, comps_df, seed


@pytest.fixture(scope="module")
def scheduling_bank(scheduling_config):
    menus_df, jobs_df, _summary_df, seed = generate_candidate_scheduling_bank(
        scheduling_config.candidate_standard, scheduling_config.candidate_stress, SMALL_NUM_MENUS, SMALL_NUM_MENUS, 2027,
        GENERATOR_VERSION, scheduling_config.oracle_tie_count_threshold, scheduling_config.oracle_tie_fraction_threshold,
        scheduling_config.min_feasible_actions, scheduling_config.max_generation_attempts_per_menu,
    )
    return menus_df, jobs_df, seed


@pytest.fixture(scope="module")
def subset_embeddings(subset_bank):
    menus_df, items_df, comps_df, _ = subset_bank
    return compute_subset_menu_embeddings(menus_df, items_df, comps_df)


@pytest.fixture(scope="module")
def scheduling_embeddings(scheduling_bank):
    menus_df, jobs_df, _ = scheduling_bank
    return compute_scheduling_menu_embeddings(menus_df, jobs_df)


# --- Row alignment ------------------------------------------------------------


def test_subset_embeddings_have_one_row_per_menu(subset_bank, subset_embeddings):
    menus_df, _, _, _ = subset_bank
    assert len(subset_embeddings) == len(menus_df)


def test_scheduling_embeddings_have_one_row_per_menu(scheduling_bank, scheduling_embeddings):
    menus_df, _, _ = scheduling_bank
    assert len(scheduling_embeddings) == len(menus_df)


def test_subset_embedding_order_matches_menus_csv(subset_bank, subset_embeddings):
    menus_df, _, _, _ = subset_bank
    expected = menus_df.sort_values("bank_menu_index")["menu_id"].tolist()
    assert subset_embeddings["menu_id"].tolist() == expected
    assert subset_embeddings["menu_index"].tolist() == list(range(len(expected)))


def test_scheduling_embedding_order_matches_menus_csv(scheduling_bank, scheduling_embeddings):
    menus_df, _, _ = scheduling_bank
    expected = menus_df.sort_values("bank_menu_index")["menu_id"].tolist()
    assert scheduling_embeddings["menu_id"].tolist() == expected
    assert scheduling_embeddings["menu_index"].tolist() == list(range(len(expected)))


def test_subset_embedding_columns_exactly_match_schema(subset_embeddings):
    assert list(subset_embeddings.columns) == SUBSET_EMBEDDING_COLUMNS


def test_scheduling_embedding_columns_exactly_match_schema(scheduling_embeddings):
    assert list(scheduling_embeddings.columns) == SCHEDULING_EMBEDDING_COLUMNS


def test_subset_embeddings_pass_validate_menu_embeddings(subset_bank, subset_embeddings):
    menus_df, _, _, _ = subset_bank
    validate_menu_embeddings(menus_df, subset_embeddings, SUBSET_EMBEDDING_COLUMNS, "subset/candidate")


def test_scheduling_embeddings_pass_validate_menu_embeddings(scheduling_bank, scheduling_embeddings):
    menus_df, _, _ = scheduling_bank
    validate_menu_embeddings(menus_df, scheduling_embeddings, SCHEDULING_EMBEDDING_COLUMNS, "scheduling/candidate")


def test_validate_menu_embeddings_rejects_reordered_rows(subset_bank, subset_embeddings):
    menus_df, _, _, _ = subset_bank
    shuffled = subset_embeddings.iloc[::-1].reset_index(drop=True)
    with pytest.raises(ValidationError, match="order"):
        validate_menu_embeddings(menus_df, shuffled, SUBSET_EMBEDDING_COLUMNS, "subset/candidate")


def test_validate_menu_embeddings_rejects_missing_row(subset_bank, subset_embeddings):
    menus_df, _, _, _ = subset_bank
    truncated = subset_embeddings.iloc[:-1]
    with pytest.raises(ValidationError):
        validate_menu_embeddings(menus_df, truncated, SUBSET_EMBEDDING_COLUMNS, "subset/candidate")


# --- Determinism ---------------------------------------------------------------


def test_subset_embeddings_are_deterministic(subset_bank):
    menus_df, items_df, comps_df, _ = subset_bank
    a = compute_subset_menu_embeddings(menus_df, items_df, comps_df)
    b = compute_subset_menu_embeddings(menus_df, items_df, comps_df)
    pd.testing.assert_frame_equal(a, b)


def test_scheduling_embeddings_are_deterministic(scheduling_bank):
    menus_df, jobs_df, _ = scheduling_bank
    a = compute_scheduling_menu_embeddings(menus_df, jobs_df)
    b = compute_scheduling_menu_embeddings(menus_df, jobs_df)
    pd.testing.assert_frame_equal(a, b)


# --- Statistic correctness (small hand-crafted menus) --------------------------


def _one_menu_subset_frame():
    menus_df = pd.DataFrame(
        [
            {
                "menu_id": "SUB-CAND-000001",
                "bank_menu_index": 1,
                "num_items": 5,
                "capacity": 10,
                "max_selected": 2,
                "num_categories": 2,
                "num_complementarity_pairs": 1,
                "risk_coefficient": 8.0,
                "category_overlap_penalty": 2.0,
            }
        ]
    )
    items_df = pd.DataFrame(
        [
            {"menu_id": "SUB-CAND-000001", "item_id": "I01", "reward": 10, "cost": 2, "risk": 0.1, "category": "CAT1"},
            {"menu_id": "SUB-CAND-000001", "item_id": "I02", "reward": 10, "cost": 4, "risk": 0.2, "category": "CAT1"},
            {"menu_id": "SUB-CAND-000001", "item_id": "I03", "reward": 10, "cost": 6, "risk": 0.3, "category": "CAT2"},
            {"menu_id": "SUB-CAND-000001", "item_id": "I04", "reward": 10, "cost": 8, "risk": 0.4, "category": "CAT2"},
            {"menu_id": "SUB-CAND-000001", "item_id": "I05", "reward": 10, "cost": 1, "risk": 0.5, "category": "CAT2"},
        ]
    )
    comps_df = pd.DataFrame([{"menu_id": "SUB-CAND-000001", "item_id_1": "I01", "item_id_2": "I02", "bonus": 3}])
    return menus_df, items_df, comps_df


def test_category_concentration_hand_computed():
    # 5 items: CAT1 x2, CAT2 x3. Same-category pairs: C(2,2)=1 + C(3,2)=3 = 4.
    # Total pairs: C(5,2) = 10. Expected concentration = 4/10 = 0.4.
    menus_df, items_df, comps_df = _one_menu_subset_frame()
    embeddings = compute_subset_menu_embeddings(menus_df, items_df, comps_df)
    assert embeddings.loc[0, "category_concentration"] == pytest.approx(0.4)


def test_constant_reward_feature_has_zero_std():
    # All five items in the fixture share reward=10.
    menus_df, items_df, comps_df = _one_menu_subset_frame()
    embeddings = compute_subset_menu_embeddings(menus_df, items_df, comps_df)
    assert embeddings.loc[0, "reward_std"] == 0.0
    assert embeddings.loc[0, "reward_mean"] == 10.0


def test_single_complementarity_pair_has_zero_std():
    menus_df, items_df, comps_df = _one_menu_subset_frame()
    embeddings = compute_subset_menu_embeddings(menus_df, items_df, comps_df)
    assert embeddings.loc[0, "num_complementarity_pairs"] == 1
    assert embeddings.loc[0, "complementarity_bonus_std"] == 0.0
    assert embeddings.loc[0, "complementarity_bonus_mean"] == 3.0


def test_no_complementarity_pairs_uses_zero_not_nan():
    menus_df, items_df, comps_df = _one_menu_subset_frame()
    empty_comps = comps_df.iloc[0:0]
    embeddings = compute_subset_menu_embeddings(menus_df, items_df, empty_comps)
    row = embeddings.loc[0]
    assert row["num_complementarity_pairs"] == 1  # declared count unaffected; bonus stats default to 0
    for col in ("complementarity_bonus_mean", "complementarity_bonus_std", "complementarity_bonus_min", "complementarity_bonus_max"):
        assert row[col] == 0.0
        assert not np.isnan(row[col])


def test_population_std_matches_numpy_ddof0(subset_bank, subset_embeddings):
    menus_df, items_df, _, _ = subset_bank
    first_menu_id = menus_df.sort_values("bank_menu_index")["menu_id"].iloc[0]
    rewards = items_df.loc[items_df["menu_id"] == first_menu_id, "reward"].to_numpy(dtype=float)
    expected_std = float(np.std(rewards, ddof=0))
    actual_std = subset_embeddings.loc[subset_embeddings["menu_id"] == first_menu_id, "reward_std"].iloc[0]
    assert actual_std == pytest.approx(expected_std)


def test_setup_family_concentration_hand_computed():
    # 4 jobs: FAM1 x3, FAM2 x1. Same-family pairs: C(3,2)=3. Total pairs C(4,2)=6.
    menus_df = pd.DataFrame(
        [
            {
                "menu_id": "SCH-CAND-000001",
                "bank_menu_index": 1,
                "num_jobs": 4,
                "time_capacity": 10,
                "max_selected_jobs": 2,
                "num_setup_families": 2,
                "setup_switch_time": 1,
                "setup_switch_penalty": 1.0,
                "completion_time_coefficient": 0.25,
            }
        ]
    )
    jobs_df = pd.DataFrame(
        [
            {"menu_id": "SCH-CAND-000001", "job_id": "J01", "reward": 5, "processing_time": 1, "setup_family": "FAM1", "deadline": 5, "lateness_penalty": 1},
            {"menu_id": "SCH-CAND-000001", "job_id": "J02", "reward": 5, "processing_time": 2, "setup_family": "FAM1", "deadline": 5, "lateness_penalty": 1},
            {"menu_id": "SCH-CAND-000001", "job_id": "J03", "reward": 5, "processing_time": 3, "setup_family": "FAM1", "deadline": 5, "lateness_penalty": 1},
            {"menu_id": "SCH-CAND-000001", "job_id": "J04", "reward": 5, "processing_time": 4, "setup_family": "FAM2", "deadline": 5, "lateness_penalty": 1},
        ]
    )
    embeddings = compute_scheduling_menu_embeddings(menus_df, jobs_df)
    assert embeddings.loc[0, "setup_family_concentration"] == pytest.approx(0.5)


# --- Manifest / checksum / generator-version integration -----------------------


def _generate(output_dir, preview_dir, seed):
    args = [
        sys.executable, str(GENERATE_SCRIPT),
        "--subset-config", str(SUBSET_CONFIG_PATH),
        "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
        "--output-dir", str(output_dir),
        "--seed", str(seed),
        "--num-menus", str(SMALL_NUM_MENUS),
        "--preview-output-dir", str(preview_dir),
        "--skip-previews",
    ]
    result = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result


def _only_run_dir(runs_root):
    run_dirs = [p for p in runs_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1, run_dirs
    return run_dirs[0]


def test_generator_writes_candidate_embedding_files(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    run_dir = _only_run_dir(data_dir / "runs")

    assert (run_dir / "candidate" / "subset" / "menu_embeddings.csv").exists()
    assert (run_dir / "candidate" / "scheduling" / "menu_embeddings.csv").exists()


def test_matched_and_shifted_deployment_have_no_embeddings(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    run_dir = _only_run_dir(data_dir / "runs")

    for bank in ("matched_deployment", "shifted_deployment"):
        for domain in ("subset", "scheduling"):
            assert not (run_dir / bank / domain / "menu_embeddings.csv").exists()


def test_manifest_records_embedding_checksums(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    run_dir = _only_run_dir(data_dir / "runs")
    manifest = json.loads((run_dir / "manifest.json").read_text())

    subset_entry = manifest["banks"]["subset"]["candidate"]
    assert "menu_embeddings_csv" in subset_entry["files"]
    assert "menu_embeddings_csv" in subset_entry["checksums"]

    scheduling_entry = manifest["banks"]["scheduling"]["candidate"]
    assert "menu_embeddings_csv" in scheduling_entry["files"]
    assert "menu_embeddings_csv" in scheduling_entry["checksums"]

    for bank in ("matched_deployment", "shifted_deployment"):
        assert "menu_embeddings_csv" not in manifest["banks"]["subset"][bank]["files"]
        assert "menu_embeddings_csv" not in manifest["banks"]["scheduling"][bank]["files"]


def test_manifest_generator_version_is_bumped(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    run_dir = _only_run_dir(data_dir / "runs")
    manifest = json.loads((run_dir / "manifest.json").read_text())
    assert manifest["generator_version"] == GENERATOR_VERSION
    assert GENERATOR_VERSION != "1.0.0"


def test_run_reuse_revalidates_embeddings(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    result_first = _generate(data_dir, preview_dir, seed=1)
    run_dir = _only_run_dir(data_dir / "runs")
    assert "Creating new run" in result_first.stdout

    result_second = _generate(data_dir, preview_dir, seed=1)
    assert "already exists and is valid; reusing it" in result_second.stdout
    assert (run_dir / "candidate" / "subset" / "menu_embeddings.csv").exists()


def test_corrupted_embeddings_file_breaks_reuse(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    run_dir = _only_run_dir(data_dir / "runs")
    embeddings_path = run_dir / "candidate" / "subset" / "menu_embeddings.csv"
    embeddings_path.write_text(embeddings_path.read_text() + "\ntampered,row\n")

    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir),
            "--seed", "1",
            "--num-menus", str(SMALL_NUM_MENUS),
            "--preview-output-dir", str(preview_dir),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode != 0
    assert "failed validation" in result.stderr
