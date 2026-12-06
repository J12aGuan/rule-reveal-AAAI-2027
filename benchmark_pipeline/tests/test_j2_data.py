"""Tests for src/rulereveal/j2_data.py: the J2 data-contract loader and
validator. Uses a small generated menu run plus small synthetic
(tests/toy_matrices.py) labeled actions.csv/regret.csv matrices -- never
the matrix producer's real data.

the matrix producer's per-bank matrix contract is exactly two labeled CSV files
(actions.csv, regret.csv; first column agent_id, remaining columns the
bank's menu IDs) -- there is no menu_ids.csv and no the matrix producer-facing .npy
input; several tests below assert those are specifically *not* required.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rulereveal.j2_data import (
    detect_legacy_registry_split,
    load_reference_agents_csv,
    load_rule_reveal_data,
    validate_agent_registry,
    validate_rule_reveal_data,
)
from rulereveal.validation import ValidationError
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH
from tests.toy_matrices import (
    write_toy_agent_registry,
    write_toy_legacy_held_out_agent_registry,
    write_toy_matrices,
    write_toy_raw_regret,
)

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 5
NUM_AGENTS = 4


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir),
            "--seed", "42",
            "--num-menus", str(NUM_MENUS),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture()
def matrix_run_dir(tmp_path, menu_run_dir) -> Path:
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=7)
    return matrix_dir


def _actions_path(matrix_run_dir: Path, domain: str = "subset", bank: str = "candidate") -> Path:
    return matrix_run_dir / domain / bank / "actions.csv"


def _regret_path(matrix_run_dir: Path, domain: str = "subset", bank: str = "candidate") -> Path:
    return matrix_run_dir / domain / bank / "regret.csv"


# --- Happy path ---------------------------------------------------------------


def test_valid_contract_loads_and_validates(menu_run_dir, matrix_run_dir):
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)
    assert summary["validated"] is True
    assert summary["num_agents"] == NUM_AGENTS
    assert set(summary["domains"].keys()) == {"subset", "scheduling"}
    for domain_summary in summary["domains"].values():
        assert set(domain_summary["banks"].keys()) == {"candidate", "matched_deployment", "shifted_deployment"}


def test_matrices_are_labeled_csv_not_npy_or_menu_ids_csv(matrix_run_dir):
    bank_dir = matrix_run_dir / "subset" / "candidate"
    assert (bank_dir / "actions.csv").exists()
    assert (bank_dir / "regret.csv").exists()
    assert not (bank_dir / "actions.npy").exists()
    assert not (bank_dir / "regret.npy").exists()
    assert not (bank_dir / "menu_ids.csv").exists()


def test_loading_does_not_require_menu_ids_csv(menu_run_dir, matrix_run_dir):
    # Sanity: no menu_ids.csv exists anywhere in the fixture, yet loading succeeds.
    assert not any(matrix_run_dir.rglob("menu_ids.csv"))
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    validate_rule_reveal_data(data, verify_oracle_recompute=False)


def test_loading_does_not_require_producer_facing_npy(menu_run_dir, matrix_run_dir):
    assert not any(matrix_run_dir.rglob("actions.npy"))
    assert not any(matrix_run_dir.rglob("regret.npy"))
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    validate_rule_reveal_data(data, verify_oracle_recompute=False)


def test_13_files_total_for_two_domain_six_bank_contract(matrix_run_dir):
    csv_files = list(matrix_run_dir.rglob("*.csv"))
    assert len(csv_files) == 13  # 1 reference_agents.csv + 6 actions.csv + 6 regret.csv


# --- Alignment -------------------------------------------------------------


def test_matrix_rows_align_with_agent_index(menu_run_dir, matrix_run_dir):
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    agents = data["reference_agents"]
    assert agents["agent_index"].tolist() == list(range(NUM_AGENTS))
    actions = data["domains"]["subset"]["banks"]["candidate"]["actions"]
    assert actions.shape[0] == len(agents)


def test_matrix_columns_align_with_bank_menu_order(menu_run_dir, matrix_run_dir):
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    bank = data["domains"]["subset"]["banks"]["candidate"]
    expected_menu_ids = data["domains"]["subset"]["menu_bank_menu_ids"]["candidate"]
    assert bank["actions"].shape[1] == len(bank["menu_ids"])
    assert bank["menu_ids"] == expected_menu_ids


def test_exact_agent_row_order_required_not_just_same_set(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    df = df.iloc[[1, 0, 2, 3]].reset_index(drop=True)  # same agents, swapped rows
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="reordered agents"):
        validate_rule_reveal_data(data)


def test_exact_menu_column_order_required_not_just_same_set(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    cols = [df.columns[0]] + list(df.columns[1:][::-1])  # reverse menu column order
    df = df[cols]
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="reordered menus"):
        validate_rule_reveal_data(data)


# --- Agent rejections: missing / extra / duplicate / out-of-order ------------


def test_missing_agent_row_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    df.iloc[:-1].to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="does not exactly match reference_agents.csv"):
        validate_rule_reveal_data(data)


def test_extra_agent_row_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    extra = df.iloc[[0]].copy()
    extra["agent_id"] = "AGENT-EXTRA"
    df = pd.concat([df, extra], ignore_index=True)
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="does not exactly match reference_agents.csv"):
        validate_rule_reveal_data(data)


def test_duplicate_agent_id_in_actions_csv_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    df.loc[1, "agent_id"] = df.loc[0, "agent_id"]
    df.to_csv(path, index=False)
    with pytest.raises(ValidationError, match="duplicate agent_id"):
        load_rule_reveal_data(menu_run_dir, matrix_run_dir)


def test_duplicate_agent_id_in_reference_agents_csv_rejected(menu_run_dir, matrix_run_dir):
    path = matrix_run_dir / "reference_agents.csv"
    df = pd.read_csv(path)
    df.loc[1, "agent_id"] = df.loc[0, "agent_id"]
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="duplicate agent_id"):
        validate_rule_reveal_data(data)


def test_out_of_order_agent_rows_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    df = df.iloc[::-1].reset_index(drop=True)
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="reordered agents"):
        validate_rule_reveal_data(data)


# --- load_reference_agents_csv float precision (regression: an exact
# greedy-selection tie between two real seed-2099 candidate menus,
# SUB-CAND-000005 and SUB-CAND-000029, was resolved inconsistently across
# pipelines because one path parsed current_prior with pandas' default
# (not correctly rounded) C-engine float converter, recovering a value 1
# ULP away from the written double, while a second path computed 1.0/n
# fresh at runtime -- the resulting pair weights differed by 1 ULP, enough
# to tip which of two exactly-tied candidates the deterministic
# smaller-menu-index tie-break saw as the leader.) -----------------------


def test_load_reference_agents_csv_recovers_exact_written_prior(tmp_path):
    """18 reference agents (the real seed-2099 subset domain's actual
    count) at uniform prior 1/18 is exactly the scenario that trips
    pandas' default float parser -- round_trip precision must recover the
    bit-identical double that was written, matching a fresh runtime
    1.0/n computation exactly, not merely approximately."""
    n = 18
    prior = 1.0 / n
    rows = "\n".join(f"{i},A{i},fam,{prior!r}" for i in range(n))
    csv_text = f"agent_index,agent_id,agent_family,current_prior\n{rows}\n"
    path = tmp_path / "reference_agents.csv"
    path.write_text(csv_text, encoding="utf-8")

    # Sanity check: the default (non-round-trip) parser genuinely loses
    # precision on this exact input -- if this ever stops being true (a
    # future pandas/numpy release changes the default converter), this
    # assertion should fail loudly rather than let the regression test
    # silently test nothing.
    default_df = pd.read_csv(path)
    assert not (default_df["current_prior"] == prior).all()

    loaded_df = load_reference_agents_csv(path)
    assert (loaded_df["current_prior"] == prior).all()


# --- Menu rejections: missing / extra / duplicate / out-of-order -------------


def test_missing_menu_column_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    df = df.drop(columns=[df.columns[-1]])
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="reordered menus"):
        validate_rule_reveal_data(data)


def test_extra_menu_column_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    df["EXTRA-MENU-ID"] = df[df.columns[1]]
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="reordered menus"):
        validate_rule_reveal_data(data)


def test_duplicate_menu_column_header_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    new_columns = list(df.columns)
    new_columns[2] = new_columns[1]  # duplicate an existing menu-id header
    df.columns = new_columns
    df.to_csv(path, index=False)
    with pytest.raises(ValidationError, match="duplicate menu-id column headers"):
        load_rule_reveal_data(menu_run_dir, matrix_run_dir)


def test_out_of_order_menu_columns_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    cols = [df.columns[0], df.columns[2], df.columns[1]] + list(df.columns[3:])
    df = df[cols]
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="reordered menus"):
        validate_rule_reveal_data(data)


# --- actions.csv / regret.csv label disagreement -----------------------------


def test_action_regret_agent_label_disagreement_rejected(menu_run_dir, matrix_run_dir):
    regret_path = _regret_path(matrix_run_dir)
    df = pd.read_csv(regret_path)
    df = df.iloc[::-1].reset_index(drop=True)  # regret.csv agent order now differs from actions.csv
    df.to_csv(regret_path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="does not match actions.csv"):
        validate_rule_reveal_data(data)


def test_action_regret_menu_label_disagreement_rejected(menu_run_dir, matrix_run_dir):
    regret_path = _regret_path(matrix_run_dir)
    df = pd.read_csv(regret_path)
    cols = [df.columns[0]] + list(df.columns[1:][::-1])
    df = df[cols]
    df.to_csv(regret_path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="do not match actions.csv"):
        validate_rule_reveal_data(data)


# --- Cell-content rejections ---------------------------------------------------


def test_empty_action_cell_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    df.iloc[0, 1] = ""
    df.to_csv(path, index=False)
    with pytest.raises(ValidationError, match="empty action cell"):
        load_rule_reveal_data(menu_run_dir, matrix_run_dir)


def _doctor_regret_cell(path: Path, value: str) -> None:
    # Read as plain strings first so writing back an out-of-range/non-numeric/
    # empty sentinel doesn't get coerced or rejected by pandas' own dtype
    # inference before the file is even written (that's a pandas quirk, not
    # part of the contract under test).
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.iloc[0, 1] = value
    df.to_csv(path, index=False)


def test_regret_above_one_rejected(menu_run_dir, matrix_run_dir):
    _doctor_regret_cell(_regret_path(matrix_run_dir), "1.5")
    with pytest.raises(ValidationError, match=r"\[0, 1\]"):
        load_rule_reveal_data(menu_run_dir, matrix_run_dir)


def test_regret_negative_rejected(menu_run_dir, matrix_run_dir):
    _doctor_regret_cell(_regret_path(matrix_run_dir), "-0.1")
    with pytest.raises(ValidationError, match=r"\[0, 1\]"):
        load_rule_reveal_data(menu_run_dir, matrix_run_dir)


def test_regret_nan_text_rejected(menu_run_dir, matrix_run_dir):
    # "nan" parses to an actual NaN, caught by the missing-value check before
    # the separate finite check ever runs -- still rejected either way.
    _doctor_regret_cell(_regret_path(matrix_run_dir), "nan")
    with pytest.raises(ValidationError, match="missing or non-numeric"):
        load_rule_reveal_data(menu_run_dir, matrix_run_dir)


def test_regret_infinite_text_rejected(menu_run_dir, matrix_run_dir):
    _doctor_regret_cell(_regret_path(matrix_run_dir), "inf")
    with pytest.raises(ValidationError, match="NaN or infinite"):
        load_rule_reveal_data(menu_run_dir, matrix_run_dir)


def test_regret_non_numeric_text_rejected(menu_run_dir, matrix_run_dir):
    _doctor_regret_cell(_regret_path(matrix_run_dir), "not-a-number")
    with pytest.raises(ValidationError, match="missing or non-numeric"):
        load_rule_reveal_data(menu_run_dir, matrix_run_dir)


def test_regret_missing_cell_rejected(menu_run_dir, matrix_run_dir):
    _doctor_regret_cell(_regret_path(matrix_run_dir), "")
    with pytest.raises(ValidationError, match="missing or non-numeric"):
        load_rule_reveal_data(menu_run_dir, matrix_run_dir)


# --- Quoted CSV parsing --------------------------------------------------------


def test_quoted_action_cells_with_embedded_commas_parse_correctly(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path)
    menu_col = df.columns[1]
    # A value containing a comma requires RFC4180 quoting; pandas' writer
    # quotes it automatically, and load_actions_csv's reader (also pandas)
    # must parse it back intact rather than splitting on the embedded comma.
    doctored_value = "subset:has,an,embedded,comma"
    df.loc[0, menu_col] = doctored_value
    df.to_csv(path, index=False)
    raw_text = path.read_text()
    assert f'"{doctored_value}"' in raw_text  # confirms the fixture actually exercises quoting

    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    actions_df = data["domains"]["subset"]["banks"]["candidate"]["actions_df"]
    assert actions_df.loc[0, menu_col] == doctored_value


# --- Priors ---------------------------------------------------------------------


def test_priors_not_summing_to_one_rejected(menu_run_dir, matrix_run_dir):
    path = matrix_run_dir / "reference_agents.csv"
    df = pd.read_csv(path)
    df["current_prior"] = 0.1
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="expected 1.0"):
        validate_rule_reveal_data(data)


def test_negative_priors_rejected(menu_run_dir, matrix_run_dir):
    path = matrix_run_dir / "reference_agents.csv"
    df = pd.read_csv(path)
    df.loc[0, "current_prior"] = -0.5
    df.loc[1, "current_prior"] = df.loc[1, "current_prior"] + 0.5
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="nonnegative"):
        validate_rule_reveal_data(data)


# --- Run identity -----------------------------------------------------------


def test_matrix_run_id_mismatch_rejected(menu_run_dir, tmp_path):
    matrix_dir = tmp_path / "matrices" / "seed_999_cfg_deadbeef0000"
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=1)
    data = load_rule_reveal_data(menu_run_dir, matrix_dir)
    with pytest.raises(ValidationError, match="does not match"):
        validate_rule_reveal_data(data)


def test_candidate_embeddings_are_loaded_for_both_domains(menu_run_dir, matrix_run_dir):
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    for domain in ("subset", "scheduling"):
        embeddings = data["domains"][domain]["candidate_menu_embeddings"]
        # --num-menus overrides candidate_standard_menus/candidate_stress_menus
        # uniformly, so the candidate bank ends up with 2 * NUM_MENUS menus.
        assert len(embeddings) == NUM_MENUS * 2


# --- Canonical action-ID format enforcement at the loader/validator level ----


def test_wrong_domain_prefix_in_actions_csv_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = df.loc[0, menu_col].replace("subset:", "schedule:")
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="must start with"):
        validate_rule_reveal_data(data)


def test_unsorted_subset_action_id_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    # Find (or construct) a multi-item cell and deliberately unsort it.
    df.loc[0, menu_col] = "subset:item_9|item_1"  # unsorted regardless of real menu contents
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="must be sorted"):
        validate_rule_reveal_data(data)


def test_duplicate_component_in_action_id_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = "subset:item_1|item_1"
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="duplicate components"):
        validate_rule_reveal_data(data)


def test_action_referencing_item_not_on_that_menu_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir)
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = "subset:NOT-A-REAL-ITEM"
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="unknown component"):
        validate_rule_reveal_data(data)


def test_scheduling_action_referencing_job_not_on_that_menu_rejected(menu_run_dir, matrix_run_dir):
    path = _actions_path(matrix_run_dir, domain="scheduling")
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = "schedule:NOT-A-REAL-JOB"
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="unknown component"):
        validate_rule_reveal_data(data)


def test_valid_toy_fixture_actions_reference_real_menu_items(menu_run_dir, matrix_run_dir):
    # The toy fixture itself must pass the membership check (it samples
    # from each menu's real item_id pool) -- this is a sanity check on the
    # fixture, not just the validator.
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    validate_rule_reveal_data(data, verify_oracle_recompute=False)  # no raise


def test_empty_action_sentinel_passes_full_validation(menu_run_dir, matrix_run_dir):
    # The empty action is universally feasible in the current generator (no
    # per-menu opt-out -- see rulereveal.oracle.enumerate_feasible_subset_actions
    # / enumerate_feasible_schedules), so writing the reserved sentinel for
    # one agent on one real menu must still pass full J2 validation, exactly
    # like any other real action on that menu.
    subset_path = _actions_path(matrix_run_dir, domain="subset")
    subset_df = pd.read_csv(subset_path, dtype=str, keep_default_na=False)
    subset_df.loc[0, subset_df.columns[1]] = "subset:EMPTY"
    subset_df.to_csv(subset_path, index=False)

    scheduling_path = _actions_path(matrix_run_dir, domain="scheduling")
    scheduling_df = pd.read_csv(scheduling_path, dtype=str, keep_default_na=False)
    scheduling_df.loc[0, scheduling_df.columns[1]] = "schedule:EMPTY"
    scheduling_df.to_csv(scheduling_path, index=False)

    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)  # no raise
    assert summary["validated"] is True


# --- Agent registry (optional) --------------------------------------------------


def _reference_agent_ids(matrix_run_dir: Path) -> list[str]:
    df = pd.read_csv(matrix_run_dir / "reference_agents.csv")
    return df.sort_values("agent_index")["agent_id"].tolist()


def test_missing_agent_registry_is_not_an_error(menu_run_dir, matrix_run_dir):
    # agent_registry.csv is optional -- an older matrix export without it
    # (exactly what write_toy_matrices produces by default) remains valid.
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    assert data["agent_registry"] is None
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)
    assert summary["has_agent_registry"] is False


def test_valid_agent_registry_loads_and_validates(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_agent_registry(
        matrix_run_dir, agent_ids, calibration_agent_ids=["CAL-001", "CAL-002"], test_agent_ids=["TEST-001"],
    )
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    assert data["agent_registry"] is not None
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)
    assert summary["has_agent_registry"] is True


def test_agent_registry_rejects_invalid_split(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_agent_registry(matrix_run_dir, agent_ids)
    path = matrix_run_dir / "agent_registry.csv"
    df = pd.read_csv(path)
    df.loc[0, "split"] = "bogus_split"
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="split must be one of"):
        validate_rule_reveal_data(data)


def test_agent_registry_rejects_reference_agent_missing_from_registry(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_agent_registry(matrix_run_dir, agent_ids)
    path = matrix_run_dir / "agent_registry.csv"
    df = pd.read_csv(path)
    df = df[df["agent_id"] != agent_ids[0]]
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="missing from agent_registry.csv"):
        validate_rule_reveal_data(data)


def test_agent_registry_rejects_reference_agent_mislabeled_as_calibration(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_agent_registry(matrix_run_dir, agent_ids)
    path = matrix_run_dir / "agent_registry.csv"
    df = pd.read_csv(path)
    df.loc[df["agent_id"] == agent_ids[0], "split"] = "calibration"
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="non-'reference' split"):
        validate_rule_reveal_data(data)


def test_validate_agent_registry_rejects_legacy_held_out_split_by_default(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_legacy_held_out_agent_registry(matrix_run_dir, agent_ids, held_out_agent_ids=["HELDOUT-001"])
    registry_df = pd.read_csv(matrix_run_dir / "agent_registry.csv")
    with pytest.raises(ValidationError, match="legacy split='held_out'"):
        validate_agent_registry(registry_df, agent_ids)


def test_validate_rule_reveal_data_tolerates_legacy_held_out_and_reports_it(menu_run_dir, matrix_run_dir):
    # Stage A (reference-only) must keep working even for a legacy bundle
    # that also happens to include held_out rows -- only selective
    # (calibration/test) evaluation is blocked, never the base validation.
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_legacy_held_out_agent_registry(matrix_run_dir, agent_ids, held_out_agent_ids=["HELDOUT-001"])
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)  # no raise
    assert summary["requires_split_assignment"] is True
    assert summary["legacy_held_out_agent_ids"] == ["HELDOUT-001"]


def test_detect_legacy_registry_split_reports_held_out_without_raising(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_legacy_held_out_agent_registry(matrix_run_dir, agent_ids, held_out_agent_ids=["HELDOUT-001", "HELDOUT-002"])
    path = matrix_run_dir / "agent_registry.csv"
    registry_df = pd.read_csv(path)
    info = detect_legacy_registry_split(registry_df)
    assert info["is_legacy"] is True
    assert info["requires_explicit_assignment"] is True
    assert set(info["held_out_agent_ids"]) == {"HELDOUT-001", "HELDOUT-002"}
    # Never auto-assigned to calibration or test:
    assert "calibration" not in registry_df["split"].unique()
    assert "test" not in registry_df["split"].unique()


def test_detect_legacy_registry_split_reports_not_legacy_for_current_format(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_agent_registry(matrix_run_dir, agent_ids, calibration_agent_ids=["CAL-001"])
    registry_df = pd.read_csv(matrix_run_dir / "agent_registry.csv")
    info = detect_legacy_registry_split(registry_df)
    assert info["is_legacy"] is False
    assert info["requires_explicit_assignment"] is False


def test_agent_registry_rejects_bad_represented_family_value(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_agent_registry(matrix_run_dir, agent_ids)
    path = matrix_run_dir / "agent_registry.csv"
    df = pd.read_csv(path, dtype={"represented_family": str})
    df.loc[0, "represented_family"] = "maybe"
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="represented_family"):
        validate_rule_reveal_data(data)


def test_agent_registry_calibration_and_test_agents_never_appear_in_reference_agents(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_agent_registry(matrix_run_dir, agent_ids, calibration_agent_ids=["CAL-001"], test_agent_ids=["TEST-001"])
    assert "CAL-001" not in agent_ids and "TEST-001" not in agent_ids  # never part of reference_agents.csv
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    validate_rule_reveal_data(data, verify_oracle_recompute=False)  # no raise -- calibration/test extras are fine, not required elsewhere


# --- Raw regret (optional) -------------------------------------------------------


def test_missing_raw_regret_is_not_an_error(menu_run_dir, matrix_run_dir):
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    for domain_data in data["domains"].values():
        for bank_entry in domain_data["banks"].values():
            assert bank_entry["raw_regret"] is None
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)
    for domain_summary in summary["domains"].values():
        for bank_summary in domain_summary["banks"].values():
            assert bank_summary["has_raw_regret"] is False


def test_valid_raw_regret_loads_and_validates(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_raw_regret(menu_run_dir, matrix_run_dir, NUM_AGENTS, agent_ids)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    for domain_data in data["domains"].values():
        for bank_entry in domain_data["banks"].values():
            assert bank_entry["raw_regret"] is not None
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)
    for domain_summary in summary["domains"].values():
        for bank_summary in domain_summary["banks"].values():
            assert bank_summary["has_raw_regret"] is True


def test_raw_regret_rejects_negative_values(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_raw_regret(menu_run_dir, matrix_run_dir, NUM_AGENTS, agent_ids)
    path = matrix_run_dir / "subset" / "candidate" / "raw_regret.csv"
    df = pd.read_csv(path)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = -1.0
    df.to_csv(path, index=False)
    with pytest.raises(ValidationError, match="nonnegative"):
        load_rule_reveal_data(menu_run_dir, matrix_run_dir)


def test_missing_heldout_predictions_is_not_available_not_an_error(menu_run_dir, matrix_run_dir):
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    assert data["heldout_predictions"] is None
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)
    assert summary["has_heldout_predictions"] is False


def test_valid_heldout_predictions_loads_and_validates(menu_run_dir, matrix_run_dir):
    import pandas as pd

    df = pd.DataFrame(
        [
            {"agent_id": "HELDOUT-001", "domain": "subset", "heldout_partition": "calibration",
             "predicted_regret": 0.1, "actual_regret": 0.12, "prediction_error": 0.02},
            {"agent_id": "HELDOUT-002", "domain": "subset", "heldout_partition": "test",
             "predicted_regret": 0.3, "actual_regret": 0.25, "prediction_error": 0.05},
        ]
    )
    df.to_csv(matrix_run_dir / "heldout_predictions.csv", index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    assert data["heldout_predictions"] is not None
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)
    assert summary["has_heldout_predictions"] is True


def test_heldout_predictions_rejects_bad_partition(menu_run_dir, matrix_run_dir):
    import pandas as pd

    df = pd.DataFrame(
        [{"agent_id": "HELDOUT-001", "domain": "subset", "heldout_partition": "bogus",
          "predicted_regret": 0.1, "actual_regret": 0.1, "prediction_error": 0.0}]
    )
    df.to_csv(matrix_run_dir / "heldout_predictions.csv", index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="heldout_partition must be one of"):
        validate_rule_reveal_data(data)


def test_raw_regret_inconsistent_with_normalized_regret_rejected(menu_run_dir, matrix_run_dir):
    agent_ids = _reference_agent_ids(matrix_run_dir)
    write_toy_raw_regret(menu_run_dir, matrix_run_dir, NUM_AGENTS, agent_ids)
    path = matrix_run_dir / "subset" / "candidate" / "raw_regret.csv"
    df = pd.read_csv(path)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = df.loc[0, menu_col] + 1000.0  # break consistency with regret.csv/menu_summary.csv
    df.to_csv(path, index=False)
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    with pytest.raises(ValidationError, match="does not match raw_regret"):
        validate_rule_reveal_data(data)


# --- Matrix provenance (manifest.json is mandatory) ----------------------------


def test_missing_matrix_manifest_is_a_hard_load_failure(menu_run_dir, tmp_path):
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=1, include_manifest=False)
    with pytest.raises(ValidationError, match="manifest.json"):
        load_rule_reveal_data(menu_run_dir, matrix_dir)


def test_matrix_manifest_missing_required_key_rejected(menu_run_dir, tmp_path):
    import json

    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=1)
    manifest_path = matrix_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["matrix_schema_version"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    data = load_rule_reveal_data(menu_run_dir, matrix_dir)
    with pytest.raises(ValidationError, match="missing required keys"):
        validate_rule_reveal_data(data)


def test_matrix_manifest_wrong_full_config_hash_rejected(menu_run_dir, tmp_path):
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(
        menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=1,
        manifest_overrides={"full_config_hash": "0" * 64},
    )
    data = load_rule_reveal_data(menu_run_dir, matrix_dir)
    with pytest.raises(ValidationError, match="provenance mismatch"):
        validate_rule_reveal_data(data)


def test_matrix_manifest_wrong_run_id_rejected(menu_run_dir, tmp_path):
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(
        menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=1,
        manifest_overrides={"run_id": "seed_1_cfg_000000000000"},
    )
    data = load_rule_reveal_data(menu_run_dir, matrix_dir)
    with pytest.raises(ValidationError, match="does not match"):
        validate_rule_reveal_data(data)


def test_matrix_manifest_invalid_timestamp_rejected(menu_run_dir, tmp_path):
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=1, manifest_overrides={"generated_at": "not-a-timestamp"})
    data = load_rule_reveal_data(menu_run_dir, matrix_dir)
    with pytest.raises(ValidationError, match="ISO-8601"):
        validate_rule_reveal_data(data)


def test_valid_matrix_manifest_passes(menu_run_dir, matrix_run_dir):
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)
    assert summary["validated"] is True


def test_agent_registry_checksum_mismatch_rejected(menu_run_dir, tmp_path):
    import hashlib

    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=1)
    agent_ids = _reference_agent_ids(matrix_dir)
    write_toy_agent_registry(matrix_dir, agent_ids)

    import json

    manifest_path = matrix_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["agent_registry_checksum"] = "0" * 64  # deliberately wrong
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    data = load_rule_reveal_data(menu_run_dir, matrix_dir)
    with pytest.raises(ValidationError, match="agent_registry_checksum"):
        validate_rule_reveal_data(data)


def test_agent_registry_checksum_match_passes(menu_run_dir, tmp_path):
    import hashlib
    import json

    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=1)
    agent_ids = _reference_agent_ids(matrix_dir)
    write_toy_agent_registry(matrix_dir, agent_ids)

    registry_path = matrix_dir / "agent_registry.csv"
    manifest_path = matrix_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["agent_registry_checksum"] = hashlib.sha256(registry_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    data = load_rule_reveal_data(menu_run_dir, matrix_dir)
    summary = validate_rule_reveal_data(data, verify_oracle_recompute=False)
    assert summary["validated"] is True
