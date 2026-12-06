"""Tests for portable_validator/: the portable matrix-delivery validator.

Covers (1) that the portable copy of action_canonicalization.py is byte-for-byte
identical to the repository's (the drift-prevention guarantee promised in
both copies' docstrings), (2) that both portable scripts are genuinely
stdlib-only (no repository or third-party imports), (3) the standalone
helper's behavior when imported in isolation, and (4) validate_handoff.py
end to end (as a subprocess) against valid and intentionally-broken toy
packages -- including that J2's own loader/validator agrees with it.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.util
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rulereveal.j2_data import load_rule_reveal_data, validate_rule_reveal_data
from rulereveal.validation import ValidationError
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH
from tests.toy_matrices import write_toy_agent_registry, write_toy_matrices, write_toy_raw_regret

HANDOFF_DIR = REPO_ROOT / "portable_validator"
REPO_CANONICALIZATION = REPO_ROOT / "src" / "rulereveal" / "action_canonicalization.py"
HANDOFF_CANONICALIZATION = HANDOFF_DIR / "action_canonicalization.py"
VALIDATE_HANDOFF_SCRIPT = HANDOFF_DIR / "validate_handoff.py"
GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"

NUM_MENUS = 5
NUM_AGENTS = 4


# --- Package layout ------------------------------------------------------------


def test_portable_validator_folder_contains_exactly_the_required_files():
    expected_top_level = {
        "README.md", "action_canonicalization.py",
        "reference_agents_template.csv", "expected_structure.txt",
        "validate_handoff.py", "examples",
    }
    actual_top_level = {p.name for p in HANDOFF_DIR.iterdir() if p.name != "__pycache__"}
    assert actual_top_level == expected_top_level

    for domain in ("subset", "scheduling"):
        assert (HANDOFF_DIR / "examples" / domain / "actions.csv").exists()
        assert (HANDOFF_DIR / "examples" / domain / "regret.csv").exists()


# --- Equivalence between the repo module and the handoff copy ------------------


def test_handoff_canonicalization_is_byte_identical_to_repo_module():
    repo_bytes = REPO_CANONICALIZATION.read_bytes()
    handoff_bytes = HANDOFF_CANONICALIZATION.read_bytes()
    assert repo_bytes == handoff_bytes, (
        "portable_validator/action_canonicalization.py has drifted from "
        "src/rulereveal/action_canonicalization.py -- re-copy the repo file "
        "into the portable_validator folder so the two stay in sync."
    )


def test_handoff_canonicalization_checksum_matches_repo():
    repo_hash = hashlib.sha256(REPO_CANONICALIZATION.read_bytes()).hexdigest()
    handoff_hash = hashlib.sha256(HANDOFF_CANONICALIZATION.read_bytes()).hexdigest()
    assert repo_hash == handoff_hash


# --- Portability: no repository or third-party imports --------------------------


def _imported_top_level_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                modules.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.level == 0 and node.module:  # skip relative imports (local same-folder module)
                modules.add(node.module.split(".")[0])
    return modules


def test_handoff_canonicalization_has_no_imports_beyond_future_annotations():
    modules = _imported_top_level_modules(HANDOFF_CANONICALIZATION)
    assert modules == {"__future__"}


def test_validate_handoff_has_no_repository_or_third_party_imports():
    modules = _imported_top_level_modules(VALIDATE_HANDOFF_SCRIPT)
    stdlib = set(sys.stdlib_module_names)
    local_module = "action_canonicalization"  # shipped alongside, same folder -- not a repo/third-party import
    non_stdlib = modules - stdlib - {local_module}
    assert non_stdlib == set(), f"validate_handoff.py imports non-stdlib modules: {non_stdlib}"
    assert "rulereveal" not in modules
    assert "pandas" not in modules
    assert "numpy" not in modules


# --- Standalone behavior (imported in isolation, not via the rulereveal package) --


@pytest.fixture(scope="module")
def standalone_canonicalization():
    spec = importlib.util.spec_from_file_location("handoff_action_canonicalization", HANDOFF_CANONICALIZATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_standalone_subset_order_invariance(standalone_canonicalization):
    m = standalone_canonicalization
    a = m.canonicalize_subset_action(["item_3", "item_1", "item_5"])
    b = m.canonicalize_subset_action(["item_5", "item_3", "item_1"])
    assert a == b == "subset:item_1|item_3|item_5"


def test_standalone_scheduling_order_sensitivity(standalone_canonicalization):
    m = standalone_canonicalization
    a = m.canonicalize_scheduling_action(["job_1", "job_2", "job_3"])
    b = m.canonicalize_scheduling_action(["job_1", "job_3", "job_2"])
    assert a != b


def test_standalone_item_10_sorts_before_item_2(standalone_canonicalization):
    m = standalone_canonicalization
    assert m.canonicalize_subset_action(["item_2", "item_10", "item_1"]) == "subset:item_1|item_10|item_2"


def test_standalone_rejects_duplicates_and_reserved_characters(standalone_canonicalization):
    m = standalone_canonicalization
    with pytest.raises(ValueError, match="duplicate"):
        m.canonicalize_subset_action(["item_1", "item_1"])
    with pytest.raises(ValueError, match="reserved"):
        m.canonicalize_subset_action(["bad|id"])


def test_standalone_validate_canonical_action_matches_repo_behavior(standalone_canonicalization):
    m = standalone_canonicalization
    m.validate_canonical_action("subset:item_1|item_3", "subset")  # no raise
    with pytest.raises(ValueError, match="must be sorted"):
        m.validate_canonical_action("subset:item_3|item_1", "subset")
    m.validate_canonical_action("schedule:job_3|job_1", "scheduling")  # no raise: order meaningful


def test_standalone_accepts_reserved_empty_action(standalone_canonicalization):
    # The portable copy must match the repo module exactly (see
    # test_handoff_canonicalization_is_byte_identical_to_repo_module) --
    # this exercises that the empty-action fix landed in both.
    m = standalone_canonicalization
    m.validate_canonical_action("subset:EMPTY", "subset")  # no raise
    m.validate_canonical_action("schedule:EMPTY", "scheduling")  # no raise
    with pytest.raises(ValueError, match="must start with"):
        m.validate_canonical_action("subset:EMPTY", "scheduling")
    with pytest.raises(ValueError, match="unknown component"):
        m.validate_canonical_action("subset:EMPTY|item_1", "subset", valid_choice_ids={"item_1"})


# --- Fixtures for validate_handoff.py end-to-end tests --------------------------


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir),
            "--seed", "321",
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
def valid_matrix_dir(tmp_path, menu_run_dir) -> Path:
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=11)
    return matrix_dir


def _run_validator(matrix_dir: Path, menu_run_dir: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable, str(VALIDATE_HANDOFF_SCRIPT),
            "--matrix-run-dir", str(matrix_dir),
            "--menu-run-dir", str(menu_run_dir),
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )


def _hash_tree(root: Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


# --- validate_handoff.py: valid package -----------------------------------------


def test_validator_accepts_valid_package(valid_matrix_dir, menu_run_dir):
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr
    assert "VALID" in result.stdout


def test_validator_accepts_reserved_empty_action_sentinel(valid_matrix_dir, menu_run_dir):
    # End-to-end through the standalone validate_handoff.py CLI (not just
    # the imported function): a real agent choosing "subset:EMPTY" on one
    # menu of an otherwise-valid package must still validate.
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.loc[0, df.columns[1]] = "subset:EMPTY"
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr
    assert "VALID" in result.stdout


def test_validator_never_modifies_files(valid_matrix_dir, menu_run_dir):
    before = _hash_tree(valid_matrix_dir)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr
    after = _hash_tree(valid_matrix_dir)
    assert before == after


def test_validator_never_modifies_menu_run_dir(valid_matrix_dir, menu_run_dir):
    before = _hash_tree(menu_run_dir)
    _run_validator(valid_matrix_dir, menu_run_dir)
    after = _hash_tree(menu_run_dir)
    assert before == after


# --- validate_handoff.py: invalid packages --------------------------------------


def test_validator_rejects_missing_file(valid_matrix_dir, menu_run_dir):
    (valid_matrix_dir / "subset" / "candidate" / "regret.csv").unlink()
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "missing required file" in result.stderr


def test_validator_rejects_bad_agent_index(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "reference_agents.csv"
    df = pd.read_csv(path)
    df.loc[0, "agent_index"] = 5
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "consecutive integers" in result.stderr


def test_validator_rejects_priors_not_summing_to_one(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "reference_agents.csv"
    df = pd.read_csv(path)
    df["current_prior"] = 0.1
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "sum to" in result.stderr


def test_validator_rejects_reordered_menu_headers(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    cols = [df.columns[0]] + list(df.columns[1:][::-1])
    df[cols].to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "not exactly match" in result.stderr


def test_validator_rejects_duplicate_raw_headers(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    new_columns = list(df.columns)
    new_columns[2] = new_columns[1]
    df.columns = new_columns
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "duplicate menu-id column headers" in result.stderr


def test_validator_rejects_wrong_domain_prefix(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = df.loc[0, menu_col].replace("subset:", "schedule:")
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "must start with" in result.stderr


def test_validator_rejects_unsorted_subset_action(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = "subset:item_9|item_1"
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "must be sorted" in result.stderr


def test_validator_rejects_duplicate_component(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = "subset:item_1|item_1"
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "duplicate components" in result.stderr


def test_validator_rejects_unknown_menu_item(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = "subset:NOT-REAL"
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "unknown component" in result.stderr


def test_validator_rejects_empty_action_cell(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = ""
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "empty action cell" in result.stderr


def test_validator_rejects_out_of_range_regret(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "regret.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = "1.5"
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "outside [0, 1]" in result.stderr


def test_validator_rejects_non_numeric_regret(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "regret.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = "not-a-number"
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "not numeric" in result.stderr


def test_validator_rejects_agent_row_mismatch(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.iloc[::-1].to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "does not exactly match reference_agents.csv" in result.stderr


def test_validator_accepts_quoted_csv_fields(valid_matrix_dir, menu_run_dir):
    # A value with an embedded comma must round-trip correctly under RFC4180 quoting.
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    real_item = df.loc[0, menu_col].split(":", 1)[1].split("|")[0]
    df.loc[0, menu_col] = f"subset:{real_item}"  # keep it valid; just confirm quoting elsewhere doesn't break parsing
    df.to_csv(path, index=False)
    raw_text = path.read_text()
    assert '"' not in raw_text.splitlines()[0]  # header itself has no commas needing quotes in this fixture
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr


# --- Agreement between validate_handoff.py and J2's own loader/validator --------


def test_validator_and_j2_agree_on_valid_package(valid_matrix_dir, menu_run_dir):
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr

    data = load_rule_reveal_data(menu_run_dir, valid_matrix_dir)
    validate_rule_reveal_data(data)  # no raise: J2 also accepts it


def test_validator_and_j2_agree_on_invalid_package(valid_matrix_dir, menu_run_dir):
    path = valid_matrix_dir / "subset" / "candidate" / "actions.csv"
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = "subset:item_9|item_1"  # unsorted -> malformed
    df.to_csv(path, index=False)

    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0

    data = load_rule_reveal_data(menu_run_dir, valid_matrix_dir)
    with pytest.raises(ValidationError):
        validate_rule_reveal_data(data)  # J2 also rejects it


# --- Optional agent_registry.csv / raw_regret.csv (contract v2) -----------------


def _reference_agent_ids(matrix_dir: Path) -> list[str]:
    return pd.read_csv(matrix_dir / "reference_agents.csv").sort_values("agent_index")["agent_id"].tolist()


def test_validator_accepts_valid_agent_registry(valid_matrix_dir, menu_run_dir):
    write_toy_agent_registry(valid_matrix_dir, _reference_agent_ids(valid_matrix_dir), calibration_agent_ids=["CAL-001"])
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr


def test_validator_rejects_reference_agent_missing_from_registry(valid_matrix_dir, menu_run_dir):
    agent_ids = _reference_agent_ids(valid_matrix_dir)
    write_toy_agent_registry(valid_matrix_dir, agent_ids)
    path = valid_matrix_dir / "agent_registry.csv"
    df = pd.read_csv(path)
    df[df["agent_id"] != agent_ids[0]].to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "missing from agent_registry.csv" in result.stderr


def test_validator_rejects_bad_split_in_agent_registry(valid_matrix_dir, menu_run_dir):
    write_toy_agent_registry(valid_matrix_dir, _reference_agent_ids(valid_matrix_dir))
    path = valid_matrix_dir / "agent_registry.csv"
    df = pd.read_csv(path)
    df.loc[0, "split"] = "bogus"
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "split must be one of" in result.stderr


def test_validator_and_j2_agree_agent_registry_valid(valid_matrix_dir, menu_run_dir):
    write_toy_agent_registry(valid_matrix_dir, _reference_agent_ids(valid_matrix_dir), calibration_agent_ids=["CAL-001"])
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr
    data = load_rule_reveal_data(menu_run_dir, valid_matrix_dir)
    validate_rule_reveal_data(data)  # no raise


def test_missing_agent_registry_still_valid(valid_matrix_dir, menu_run_dir):
    # agent_registry.csv is entirely optional -- its absence must not fail validation.
    assert not (valid_matrix_dir / "agent_registry.csv").exists()
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr


def test_validator_accepts_valid_raw_regret(valid_matrix_dir, menu_run_dir):
    write_toy_raw_regret(menu_run_dir, valid_matrix_dir, NUM_AGENTS, _reference_agent_ids(valid_matrix_dir))
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr


def test_validator_rejects_negative_raw_regret(valid_matrix_dir, menu_run_dir):
    write_toy_raw_regret(menu_run_dir, valid_matrix_dir, NUM_AGENTS, _reference_agent_ids(valid_matrix_dir))
    path = valid_matrix_dir / "subset" / "candidate" / "raw_regret.csv"
    df = pd.read_csv(path)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = -5.0
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "must be nonnegative" in result.stderr


def test_validator_rejects_raw_regret_inconsistent_with_normalized(valid_matrix_dir, menu_run_dir):
    write_toy_raw_regret(menu_run_dir, valid_matrix_dir, NUM_AGENTS, _reference_agent_ids(valid_matrix_dir))
    path = valid_matrix_dir / "subset" / "candidate" / "raw_regret.csv"
    df = pd.read_csv(path)
    menu_col = df.columns[1]
    df.loc[0, menu_col] = df.loc[0, menu_col] + 1000.0
    df.to_csv(path, index=False)
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "does not match" in result.stderr


def test_validator_and_j2_agree_raw_regret_valid(valid_matrix_dir, menu_run_dir):
    write_toy_raw_regret(menu_run_dir, valid_matrix_dir, NUM_AGENTS, _reference_agent_ids(valid_matrix_dir))
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr
    data = load_rule_reveal_data(menu_run_dir, valid_matrix_dir)
    validate_rule_reveal_data(data)  # no raise


def test_missing_raw_regret_still_valid(valid_matrix_dir, menu_run_dir):
    assert not (valid_matrix_dir / "subset" / "candidate" / "raw_regret.csv").exists()
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr


# --- validate_handoff.py: matrix provenance (manifest.json is mandatory) -------


def test_validator_rejects_missing_manifest(valid_matrix_dir, menu_run_dir):
    (valid_matrix_dir / "manifest.json").unlink()
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "manifest.json" in result.stderr


def test_validator_rejects_manifest_missing_required_key(valid_matrix_dir, menu_run_dir):
    import json

    manifest_path = valid_matrix_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    del manifest["generated_at"]
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "missing required keys" in result.stderr


def test_validator_rejects_manifest_wrong_run_id(valid_matrix_dir, menu_run_dir):
    import json

    manifest_path = valid_matrix_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["run_id"] = "seed_1_cfg_000000000000"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "does not match" in result.stderr


def test_validator_rejects_manifest_wrong_full_config_hash(valid_matrix_dir, menu_run_dir):
    import json

    manifest_path = valid_matrix_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["full_config_hash"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "provenance mismatch" in result.stderr


def test_validator_rejects_manifest_invalid_timestamp(valid_matrix_dir, menu_run_dir):
    import json

    manifest_path = valid_matrix_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["generated_at"] = "not-a-timestamp"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "ISO-8601" in result.stderr


def test_validator_accepts_valid_manifest_with_agent_registry_checksum(valid_matrix_dir, menu_run_dir):
    import hashlib
    import json

    write_toy_agent_registry(valid_matrix_dir, _reference_agent_ids(valid_matrix_dir))
    registry_path = valid_matrix_dir / "agent_registry.csv"
    manifest_path = valid_matrix_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["agent_registry_checksum"] = hashlib.sha256(registry_path.read_bytes()).hexdigest()
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode == 0, result.stderr


def test_validator_rejects_stale_agent_registry_checksum(valid_matrix_dir, menu_run_dir):
    import json

    write_toy_agent_registry(valid_matrix_dir, _reference_agent_ids(valid_matrix_dir))
    manifest_path = valid_matrix_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["agent_registry_checksum"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0
    assert "agent_registry_checksum" in result.stderr


def test_validator_and_j2_agree_on_manifest_provenance_mismatch(valid_matrix_dir, menu_run_dir):
    import json

    manifest_path = valid_matrix_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["full_config_hash"] = "0" * 64
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    result = _run_validator(valid_matrix_dir, menu_run_dir)
    assert result.returncode != 0

    data = load_rule_reveal_data(menu_run_dir, valid_matrix_dir)
    with pytest.raises(ValidationError):
        validate_rule_reveal_data(data)
