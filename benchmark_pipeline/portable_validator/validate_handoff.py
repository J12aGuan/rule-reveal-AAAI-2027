#!/usr/bin/env python3
"""Standalone validator for a portable matrix delivery.

Runs with NO repository imports -- only the Python standard library, plus
the local action_canonicalization.py shipped alongside this script (same
directory). Never modifies, reorders, or normalizes anything it reads; it
only reports problems, exactly as they exist on disk. Exit code 0 means
the delivery is valid; nonzero means invalid (every problem found is
printed, not just the first).

Usage:
    python validate_handoff.py \\
        --matrix-run-dir /path/to/matrices/<run_id> \\
        --menu-run-dir /path/to/generated/run/<run_id>

--matrix-run-dir is the delivery you are about to send back (or one
you've already unpacked) -- reference_agents.csv plus six
actions.csv/regret.csv pairs (see expected_structure.txt).
--menu-run-dir is the generated-run folder supplied separately
(the one containing menus.csv/items.csv/jobs.csv for each of the six
banks) -- required, so this validator can confirm your menu headers and
item/job references are exactly right, not just "well-formed."

This script checks the data; it does not fix it. If it reports a problem,
the fix is in whatever produced your actions.csv/regret.csv/
reference_agents.csv, not in this script.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from action_canonicalization import validate_canonical_action  # noqa: E402

DOMAINS = ("subset", "scheduling")
BANKS = ("candidate", "matched_deployment", "shifted_deployment")
REFERENCE_AGENT_COLUMNS = ("agent_index", "agent_id", "agent_family", "current_prior")
AGENT_ID_COLUMN = "agent_id"
PRIOR_SUM_TOLERANCE = 1e-6
_CHOICE_FILE_BY_DOMAIN = {"subset": ("items.csv", "item_id"), "scheduling": ("jobs.csv", "job_id")}
_MAX_CELL_ERRORS_PER_BANK = 20

# Matrix provenance is mandatory: matrices/<run_id>/manifest.json must exist
# and its run_id/full_config_hash must match the menu run it was exported
# against -- see J2_DATA_CONTRACT.md "Required: manifest.json". Without
# this, matrices delivered against a stale or different menu configuration
# under the same run_id directory name could otherwise pass silently.
REQUIRED_MATRIX_MANIFEST_KEYS = ("run_id", "full_config_hash", "matrix_schema_version", "generated_at")

# Optional companion files -- see docs/J2_DATA_CONTRACT.md "Optional:
# agent_registry.csv" / "Optional: raw_regret.csv". Neither is required;
# when present, both are validated.
AGENT_REGISTRY_COLUMNS = (
    "agent_id", "domain", "split", "family", "architecture",
    "objective_or_training_regime", "seed", "represented_family", "artifact_version",
)
AGENT_REGISTRY_SPLITS = ("reference", "calibration", "test")
# Legacy pre-calibration/test split value -- rejected with an explicit,
# actionable message (never silently accepted as calibration or test).
_LEGACY_HELD_OUT_SPLIT = "held_out"
RAW_REGRET_CONSISTENCY_TOLERANCE = 1e-4


class ErrorLog:
    """Accumulates error strings; never raises. Caller checks `.items` at the end."""

    def __init__(self) -> None:
        self.items: list[str] = []

    def add(self, message: str) -> None:
        self.items.append(message)

    def __bool__(self) -> bool:
        return bool(self.items)


def read_raw_header(path: Path) -> list[str]:
    """First row exactly as written, via the stdlib csv module (no dedup mangling)."""
    with open(path, "r", newline="", encoding="utf-8") as handle:
        try:
            return next(csv.reader(handle))
        except StopIteration:
            return []


def read_csv_dicts(path: Path) -> list[dict]:
    with open(path, "r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def read_labeled_matrix(path: Path, filename: str, errors: ErrorLog, context: str) -> tuple[list[str], list[str], list[list[str]]] | None:
    """Read one actions.csv/regret.csv: returns (menu_ids, agent_ids, rows) or None on structural failure.

    rows[i] is agent i's list of cell values, one per menu_ids entry (same
    order). Never reorders anything; a genuine structural problem (missing
    agent_id column, duplicate headers) aborts this file's checks (nothing
    downstream would be meaningful) but does not abort the whole run.
    """
    if not path.exists():
        errors.add(f"{context}: missing file {path}")
        return None

    header = read_raw_header(path)
    if len(header) < 2:
        errors.add(f"{context}: {filename} must have an 'agent_id' column plus at least one menu column")
        return None
    if header[0] != AGENT_ID_COLUMN:
        errors.add(f"{context}: {filename} first column must be 'agent_id', got {header[0]!r}")
        return None
    menu_ids = header[1:]
    if len(set(menu_ids)) != len(menu_ids):
        dupes = sorted({m for m in menu_ids if menu_ids.count(m) > 1})
        errors.add(f"{context}: {filename} has duplicate menu-id column headers: {dupes}")
        return None
    if any(not m.strip() for m in menu_ids):
        errors.add(f"{context}: {filename} has an empty menu-id column header")
        return None

    with open(path, "r", newline="", encoding="utf-8") as handle:
        reader = csv.reader(handle)
        next(reader)  # header already read above
        data_rows = list(reader)

    agent_ids: list[str] = []
    rows: list[list[str]] = []
    for row in data_rows:
        if len(row) != len(header):
            errors.add(f"{context}: {filename} has a row with {len(row)} cells, expected {len(header)}")
            continue
        agent_ids.append(row[0])
        rows.append(row[1:])

    if len(set(agent_ids)) != len(agent_ids):
        dupes = sorted({a for a in agent_ids if agent_ids.count(a) > 1})
        errors.add(f"{context}: {filename} has duplicate agent_id values: {dupes}")
        return None
    if any(not a.strip() for a in agent_ids):
        errors.add(f"{context}: {filename} has an empty agent_id value")
        return None

    return menu_ids, agent_ids, rows


def validate_reference_agents(path: Path, errors: ErrorLog) -> list[str] | None:
    """Returns the ordered agent_id list on success, None on structural failure."""
    if not path.exists():
        errors.add(f"reference_agents.csv: missing file {path}")
        return None
    rows = read_csv_dicts(path)
    missing_cols = [c for c in REFERENCE_AGENT_COLUMNS if rows and c not in rows[0]]
    if not rows:
        errors.add("reference_agents.csv: file is empty")
        return None
    if missing_cols:
        errors.add(f"reference_agents.csv: missing required columns: {missing_cols}")
        return None

    local_errors: list[str] = []
    agent_ids: list[str] = []
    seen_ids: set[str] = set()
    prior_sum = 0.0
    priors_ok = True
    for i, row in enumerate(rows):
        if row["agent_index"] != str(i):
            local_errors.append(f"agent_index must be consecutive integers starting at 0, in row order (row {i}: {row['agent_index']!r})")
        agent_id = row["agent_id"]
        if not agent_id.strip():
            local_errors.append(f"row {i}: agent_id must be nonempty")
        elif agent_id in seen_ids:
            local_errors.append(f"duplicate agent_id value: {agent_id!r}")
        seen_ids.add(agent_id)
        agent_ids.append(agent_id)
        if not row["agent_family"].strip():
            local_errors.append(f"row {i}: agent_family must be nonempty")
        try:
            prior = float(row["current_prior"])
        except ValueError:
            local_errors.append(f"row {i}: current_prior must be numeric, got {row['current_prior']!r}")
            priors_ok = False
        else:
            if prior < 0:
                local_errors.append(f"row {i}: current_prior must be nonnegative, got {prior}")
            prior_sum += prior

    if priors_ok and abs(prior_sum - 1.0) > PRIOR_SUM_TOLERANCE:
        local_errors.append(f"current_prior values sum to {prior_sum}, expected 1.0 within tolerance {PRIOR_SUM_TOLERANCE}")

    if local_errors:
        for msg in local_errors:
            errors.add(f"reference_agents.csv: {msg}")
        return None
    return agent_ids


def validate_agent_registry(path: Path, errors: ErrorLog, expected_agent_ids: list[str]) -> None:
    """Validate the optional agent_registry.csv. No-op if the file is absent."""
    if not path.exists():
        return
    rows = read_csv_dicts(path)
    if not rows:
        errors.add("agent_registry.csv: file is empty")
        return
    missing_cols = [c for c in AGENT_REGISTRY_COLUMNS if c not in rows[0]]
    if missing_cols:
        errors.add(f"agent_registry.csv: missing required columns: {missing_cols}")
        return

    local: list[str] = []
    seen_pairs: set[tuple[str, str]] = set()
    registered_ids: set[str] = set()
    reference_split_ids: set[str] = set()
    for row in rows:
        pair = (row["agent_id"], row["domain"])
        if pair in seen_pairs:
            local.append(f"duplicate (agent_id, domain) row: {pair}")
        seen_pairs.add(pair)
        registered_ids.add(row["agent_id"])
        if row["split"] == _LEGACY_HELD_OUT_SPLIT:
            local.append(
                f"legacy split='held_out' for agent_id {row['agent_id']!r}; requires explicit reassignment to "
                "'calibration' or 'test' before this registry can be used"
            )
        elif row["split"] not in AGENT_REGISTRY_SPLITS:
            local.append(f"split must be one of {AGENT_REGISTRY_SPLITS}, got {row['split']!r} for agent_id {row['agent_id']!r}")
        elif row["split"] == "reference":
            reference_split_ids.add(row["agent_id"])
        for col in ("family", "architecture", "objective_or_training_regime", "artifact_version"):
            if not row[col].strip():
                local.append(f"{col} must be nonempty for agent_id {row['agent_id']!r}")
        if row["represented_family"].strip().lower() not in ("true", "false"):
            local.append(f"represented_family must be 'true' or 'false', got {row['represented_family']!r} for agent_id {row['agent_id']!r}")

    missing_reference = [a for a in expected_agent_ids if a not in registered_ids]
    if missing_reference:
        local.append(f"reference agent(s) missing from agent_registry.csv: {missing_reference}")
    mislabeled = [a for a in expected_agent_ids if a in registered_ids and a not in reference_split_ids]
    if mislabeled:
        local.append(f"agent(s) in reference_agents.csv but registered with a non-'reference' split: {mislabeled}")

    for msg in local:
        errors.add(f"agent_registry.csv: {msg}")


def load_menu_summary(menu_run_dir: Path, bank: str, domain: str) -> dict[str, dict[str, float]] | None:
    """menu_id -> {"best": ..., "worst": ...} from that bank's menu_summary.csv, or None if absent."""
    path = menu_run_dir / bank / domain / "menu_summary.csv"
    if not path.exists():
        return None
    out: dict[str, dict[str, float]] = {}
    for row in read_csv_dicts(path):
        try:
            out[row["menu_id"]] = {
                "best": float(row["best_feasible_utility"]), "worst": float(row["worst_feasible_utility"]),
            }
        except (KeyError, ValueError):
            return None
    return out


def validate_raw_regret(
    path: Path, domain: str, bank: str, expected_agent_ids: list[str], expected_menu_ids: list[str] | None,
    regret_agent_ids: list[str], regret_menu_ids: list[str], regret_rows: list[list[str]],
    menu_summary: dict[str, dict[str, float]] | None, errors: ErrorLog,
) -> None:
    """Validate the optional raw_regret.csv for one bank. No-op if absent."""
    if not path.exists():
        return
    context = f"{domain}/{bank}"
    result = read_labeled_matrix(path, "raw_regret.csv", errors, context)
    if result is None:
        return
    menu_ids, agent_ids, rows = result

    if agent_ids != regret_agent_ids:
        errors.add(f"{context}: raw_regret.csv agent_id column {agent_ids} does not match regret.csv's {regret_agent_ids}")
    if menu_ids != regret_menu_ids:
        errors.add(f"{context}: raw_regret.csv menu-id columns {menu_ids} do not match regret.csv's {regret_menu_ids}")

    error_count = 0
    for row_idx, (agent_id, row) in enumerate(zip(agent_ids, rows)):
        for col_idx, (menu_id, cell) in enumerate(zip(menu_ids, row)):
            try:
                value = float(cell)
            except ValueError:
                error_count += 1
                if error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: menu {menu_id}, agent {agent_id}: raw_regret.csv value {cell!r} is not numeric")
                continue
            if value != value or value in (float("inf"), float("-inf")):
                error_count += 1
                if error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: menu {menu_id}, agent {agent_id}: raw_regret.csv value is NaN or infinite")
                continue
            if value < 0.0:
                error_count += 1
                if error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: menu {menu_id}, agent {agent_id}: raw_regret.csv value {value} must be nonnegative")
                continue
            if menu_summary is not None and menu_id in menu_summary and row_idx < len(regret_rows) and col_idx < len(regret_rows[row_idx]):
                try:
                    normalized = float(regret_rows[row_idx][col_idx])
                except ValueError:
                    continue
                denom = menu_summary[menu_id]["best"] - menu_summary[menu_id]["worst"]
                expected = 0.0 if abs(denom) < 1e-9 else value / denom
                if abs(expected - normalized) > RAW_REGRET_CONSISTENCY_TOLERANCE:
                    error_count += 1
                    if error_count <= _MAX_CELL_ERRORS_PER_BANK:
                        errors.add(
                            f"{context}: menu {menu_id}, agent {agent_id}: normalized regret does not match "
                            "raw_regret / (best - worst) from menu_summary.csv"
                        )
    if error_count > _MAX_CELL_ERRORS_PER_BANK:
        errors.add(f"{context}: ... and {error_count - _MAX_CELL_ERRORS_PER_BANK} more raw_regret.csv problem(s)")


def load_expected_menu_ids(menu_run_dir: Path, bank: str, domain: str, errors: ErrorLog) -> list[str] | None:
    path = menu_run_dir / bank / domain / "menus.csv"
    if not path.exists():
        errors.add(f"{domain}/{bank}: menu-run menus.csv not found at {path}")
        return None
    rows = read_csv_dicts(path)
    try:
        rows.sort(key=lambda r: int(r["bank_menu_index"]))
    except (KeyError, ValueError) as exc:
        errors.add(f"{domain}/{bank}: menus.csv missing/invalid bank_menu_index column: {exc}")
        return None
    return [r["menu_id"] for r in rows]


def load_menu_choice_ids(menu_run_dir: Path, bank: str, domain: str) -> dict[str, set[str]]:
    filename, id_column = _CHOICE_FILE_BY_DOMAIN[domain]
    path = menu_run_dir / bank / domain / filename
    if not path.exists():
        return {}
    choice_ids: dict[str, set[str]] = {}
    for row in read_csv_dicts(path):
        choice_ids.setdefault(row["menu_id"], set()).add(row[id_column])
    return choice_ids


def validate_bank(matrix_run_dir: Path, menu_run_dir: Path, domain: str, bank: str, expected_agent_ids: list[str], errors: ErrorLog) -> None:
    context = f"{domain}/{bank}"
    actions_path = matrix_run_dir / domain / bank / "actions.csv"
    regret_path = matrix_run_dir / domain / bank / "regret.csv"

    actions_result = read_labeled_matrix(actions_path, "actions.csv", errors, context)
    regret_result = read_labeled_matrix(regret_path, "regret.csv", errors, context)
    if actions_result is None or regret_result is None:
        return

    actions_menu_ids, actions_agent_ids, actions_rows = actions_result
    regret_menu_ids, regret_agent_ids, regret_rows = regret_result

    expected_menu_ids = load_expected_menu_ids(menu_run_dir, bank, domain, errors)

    if actions_agent_ids != expected_agent_ids:
        errors.add(
            f"{context}: actions.csv agent_id column does not exactly match reference_agents.csv order "
            f"(missing, extra, duplicated, or reordered agents): expected {expected_agent_ids}, got {actions_agent_ids}"
        )
    if expected_menu_ids is not None and actions_menu_ids != expected_menu_ids:
        errors.add(
            f"{context}: actions.csv menu-id columns do not exactly match the generated bank's menu order "
            f"(missing, extra, duplicated, or reordered menus): expected {expected_menu_ids}, got {actions_menu_ids}"
        )
    if regret_agent_ids != actions_agent_ids:
        errors.add(f"{context}: regret.csv agent_id column {regret_agent_ids} does not match actions.csv's {actions_agent_ids}")
    if regret_menu_ids != actions_menu_ids:
        errors.add(f"{context}: regret.csv menu-id columns {regret_menu_ids} do not match actions.csv's {actions_menu_ids}")

    menu_choice_ids = load_menu_choice_ids(menu_run_dir, bank, domain)

    cell_error_count = 0
    for agent_id, row in zip(actions_agent_ids, actions_rows):
        for menu_id, cell in zip(actions_menu_ids, row):
            if not cell.strip():
                cell_error_count += 1
                if cell_error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: menu {menu_id}, agent {agent_id}: actions.csv contains an empty action cell")
                continue
            try:
                validate_canonical_action(cell, domain, valid_choice_ids=menu_choice_ids.get(menu_id))
            except ValueError as exc:
                cell_error_count += 1
                if cell_error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: menu {menu_id}, agent {agent_id}: {exc}")
    if cell_error_count > _MAX_CELL_ERRORS_PER_BANK:
        errors.add(f"{context}: ... and {cell_error_count - _MAX_CELL_ERRORS_PER_BANK} more malformed action cell(s)")

    regret_error_count = 0
    for agent_id, row in zip(regret_agent_ids, regret_rows):
        for menu_id, cell in zip(regret_menu_ids, row):
            try:
                value = float(cell)
            except ValueError:
                regret_error_count += 1
                if regret_error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: menu {menu_id}, agent {agent_id}: regret.csv value {cell!r} is not numeric")
                continue
            if value != value or value in (float("inf"), float("-inf")):  # NaN or +/-inf
                regret_error_count += 1
                if regret_error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: menu {menu_id}, agent {agent_id}: regret.csv value is NaN or infinite")
                continue
            if value < 0.0 or value > 1.0:
                regret_error_count += 1
                if regret_error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: menu {menu_id}, agent {agent_id}: regret.csv value {value} is outside [0, 1]")
    if regret_error_count > _MAX_CELL_ERRORS_PER_BANK:
        errors.add(f"{context}: ... and {regret_error_count - _MAX_CELL_ERRORS_PER_BANK} more invalid regret value(s)")

    raw_regret_path = matrix_run_dir / domain / bank / "raw_regret.csv"
    menu_summary = load_menu_summary(menu_run_dir, bank, domain)
    validate_raw_regret(
        raw_regret_path, domain, bank, expected_agent_ids, expected_menu_ids,
        regret_agent_ids, regret_menu_ids, regret_rows, menu_summary, errors,
    )

    # Optional calibration/test (evaluation) agent files -- see
    # J2_DATA_CONTRACT.md "Optional: evaluation_actions.csv" /
    # "Optional: evaluation_deployment_regret.csv". The producer may deliver
    # reference agents first and these later.
    if bank == "candidate":
        validate_evaluation_actions(
            matrix_run_dir / domain / bank / "evaluation_actions.csv", domain, expected_menu_ids, menu_choice_ids, errors,
        )
    if bank in ("matched_deployment", "shifted_deployment"):
        validate_evaluation_deployment_regret(
            matrix_run_dir / domain / bank / "evaluation_deployment_regret.csv", domain, bank, expected_menu_ids, errors,
        )


def validate_evaluation_actions(
    path: Path, domain: str, expected_menu_ids: list[str] | None, menu_choice_ids: dict[str, set[str]], errors: ErrorLog,
) -> None:
    """Validate the optional evaluation_actions.csv (calibration/test
    agents' candidate-bank action signatures). No-op if absent -- a
    calibration/test delivery may arrive later than the reference split.
    A partial menu-id column set is valid here (a subset of the candidate
    bank's menus), unlike actions.csv.
    """
    if not path.exists():
        return
    context = f"{domain}/candidate"
    result = read_labeled_matrix(path, "evaluation_actions.csv", errors, context)
    if result is None:
        return
    menu_ids, agent_ids, rows = result
    if expected_menu_ids is not None:
        extra = [m for m in menu_ids if m not in expected_menu_ids]
        if extra:
            errors.add(f"{context}: evaluation_actions.csv references unknown candidate menu id(s): {extra}")

    error_count = 0
    for agent_id, row in zip(agent_ids, rows):
        for menu_id, cell in zip(menu_ids, row):
            if not cell.strip():
                error_count += 1
                if error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: evaluation_actions.csv menu {menu_id}, agent {agent_id}: empty action cell")
                continue
            try:
                validate_canonical_action(cell, domain, valid_choice_ids=menu_choice_ids.get(menu_id))
            except ValueError as exc:
                error_count += 1
                if error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: evaluation_actions.csv menu {menu_id}, agent {agent_id}: {exc}")
    if error_count > _MAX_CELL_ERRORS_PER_BANK:
        errors.add(f"{context}: ... and {error_count - _MAX_CELL_ERRORS_PER_BANK} more malformed evaluation action cell(s)")


def validate_evaluation_deployment_regret(
    path: Path, domain: str, bank: str, expected_menu_ids: list[str] | None, errors: ErrorLog,
) -> None:
    """Validate the optional evaluation_deployment_regret.csv for one
    deployment bank (calibration/test agents' own normalized-regret rows).
    No-op if absent. Unlike evaluation_actions.csv, the menu-id column set
    must exactly match the bank's full menu set (mean deployment regret
    needs every menu).
    """
    if not path.exists():
        return
    context = f"{domain}/{bank}"
    result = read_labeled_matrix(path, "evaluation_deployment_regret.csv", errors, context)
    if result is None:
        return
    menu_ids, agent_ids, rows = result
    if expected_menu_ids is not None and menu_ids != expected_menu_ids:
        errors.add(
            f"{context}: evaluation_deployment_regret.csv menu-id columns do not exactly match this bank's "
            f"full menu set (expected {expected_menu_ids}, got {menu_ids})"
        )

    error_count = 0
    for agent_id, row in zip(agent_ids, rows):
        for menu_id, cell in zip(menu_ids, row):
            try:
                value = float(cell)
            except ValueError:
                error_count += 1
                if error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: evaluation_deployment_regret.csv menu {menu_id}, agent {agent_id}: value {cell!r} is not numeric")
                continue
            if value != value or value in (float("inf"), float("-inf")):
                error_count += 1
                if error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: evaluation_deployment_regret.csv menu {menu_id}, agent {agent_id}: value is NaN or infinite")
                continue
            if value < 0.0 or value > 1.0:
                error_count += 1
                if error_count <= _MAX_CELL_ERRORS_PER_BANK:
                    errors.add(f"{context}: evaluation_deployment_regret.csv menu {menu_id}, agent {agent_id}: value {value} is outside [0, 1]")
    if error_count > _MAX_CELL_ERRORS_PER_BANK:
        errors.add(f"{context}: ... and {error_count - _MAX_CELL_ERRORS_PER_BANK} more invalid evaluation regret value(s)")


def validate_directory_structure(matrix_run_dir: Path, errors: ErrorLog) -> None:
    if not (matrix_run_dir / "reference_agents.csv").exists():
        errors.add(f"missing required file: {matrix_run_dir / 'reference_agents.csv'}")
    if not (matrix_run_dir / "manifest.json").exists():
        errors.add(f"missing required file: {matrix_run_dir / 'manifest.json'} (matrix provenance is mandatory)")
    for domain in DOMAINS:
        for bank in BANKS:
            for filename in ("actions.csv", "regret.csv"):
                path = matrix_run_dir / domain / bank / filename
                if not path.exists():
                    errors.add(f"missing required file: {path}")


def validate_matrix_manifest(matrix_run_dir: Path, menu_run_dir: Path, errors: ErrorLog) -> None:
    """Validate matrices/<run_id>/manifest.json: required keys present, and
    its run_id/full_config_hash match the menu run this delivery was
    exported against -- this is the check that catches stale matrices
    silently reused under the same run_id directory name after the menu
    run was regenerated with a different configuration.
    """
    path = matrix_run_dir / "manifest.json"
    if not path.exists():
        return  # already reported by validate_directory_structure

    try:
        matrix_manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        errors.add(f"manifest.json: not valid JSON: {exc}")
        return

    missing = [k for k in REQUIRED_MATRIX_MANIFEST_KEYS if k not in matrix_manifest]
    if missing:
        errors.add(f"manifest.json: missing required keys: {missing}")
        return

    if matrix_manifest["run_id"] != matrix_run_dir.name:
        errors.add(
            f"manifest.json: run_id {matrix_manifest['run_id']!r} does not match the matrix directory name {matrix_run_dir.name!r}"
        )

    menu_manifest_path = menu_run_dir / "manifest.json"
    if menu_manifest_path.exists():
        try:
            menu_manifest = json.loads(menu_manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            menu_manifest = None
        if menu_manifest is not None:
            if matrix_manifest["run_id"] != menu_manifest.get("run_id"):
                errors.add(
                    f"manifest.json: run_id {matrix_manifest['run_id']!r} does not match the menu run's "
                    f"run_id {menu_manifest.get('run_id')!r}"
                )
            if matrix_manifest["full_config_hash"] != menu_manifest.get("full_config_hash"):
                errors.add(
                    f"manifest.json: full_config_hash {matrix_manifest['full_config_hash']!r} does not match the menu "
                    f"run's full_config_hash {menu_manifest.get('full_config_hash')!r} -- these matrices were exported "
                    "against a different menu configuration than the one currently published for this run_id "
                    "(provenance mismatch; the menu run may have been regenerated since this export was produced)"
                )

    try:
        datetime.fromisoformat(str(matrix_manifest["generated_at"]))
    except ValueError:
        errors.add(f"manifest.json: generated_at {matrix_manifest['generated_at']!r} is not a valid ISO-8601 timestamp")

    registry_path = matrix_run_dir / "agent_registry.csv"
    if registry_path.exists() and "agent_registry_checksum" in matrix_manifest:
        actual = hashlib.sha256(registry_path.read_bytes()).hexdigest()
        if actual != matrix_manifest["agent_registry_checksum"]:
            errors.add("manifest.json: agent_registry_checksum does not match agent_registry.csv contents")


def run_validation(matrix_run_dir: Path, menu_run_dir: Path) -> ErrorLog:
    errors = ErrorLog()

    if not matrix_run_dir.is_dir():
        errors.add(f"--matrix-run-dir does not exist or is not a directory: {matrix_run_dir}")
        return errors
    if not menu_run_dir.is_dir():
        errors.add(f"--menu-run-dir does not exist or is not a directory: {menu_run_dir}")
        return errors

    validate_directory_structure(matrix_run_dir, errors)
    validate_matrix_manifest(matrix_run_dir, menu_run_dir, errors)

    expected_agent_ids = validate_reference_agents(matrix_run_dir / "reference_agents.csv", errors)
    if expected_agent_ids is None:
        return errors  # nothing meaningful to check per-bank without a valid agent list

    validate_agent_registry(matrix_run_dir / "agent_registry.csv", errors, expected_agent_ids)

    for domain in DOMAINS:
        for bank in BANKS:
            validate_bank(matrix_run_dir, menu_run_dir, domain, bank, expected_agent_ids, errors)

    return errors


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--matrix-run-dir", type=Path, required=True, help="Your delivery: matrices/<run_id>/")
    parser.add_argument("--menu-run-dir", type=Path, required=True, help="The supplied generated run: <run_id>/")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    errors = run_validation(args.matrix_run_dir, args.menu_run_dir)

    if errors:
        print(f"INVALID: {len(errors.items)} problem(s) found in {args.matrix_run_dir}\n", file=sys.stderr)
        for message in errors.items:
            print(f"  - {message}", file=sys.stderr)
        sys.exit(1)

    print(f"VALID: {args.matrix_run_dir} matches the expected contract.")
    print("All six banks present, agent/menu order matches, canonical action IDs well-formed, regret in [0, 1].")
    sys.exit(0)


if __name__ == "__main__":
    main()
