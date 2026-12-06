"""J2 data loader and validator: the matrix producer's exported matrices + the menu run.

Loads and validates the full J2 data contract (see
docs/J2_DATA_CONTRACT.md): a menu-bank run (data/generated/runs/<run_id>/,
already generated and validated by scripts/generate_menu_banks.py) plus a
matching matrix run (matrices/<run_id>/, exported by the matrix producer). This module
never enumerates actions or computes regret -- it only loads and validates
what the matrix producer already computed.

the matrix producer's per-bank matrices are two labeled CSV files, `actions.csv` and
`regret.csv` -- not `.npy` arrays, and there is no separate `menu_ids.csv`
(menu IDs are the matrix column headers). Each file's first column is
`agent_id`; every remaining column header is a menu ID. This is the *only*
the matrix producer-facing input format; there is no legacy `.npy`/`menu_ids.csv` path
to fall back to. (J2's own *result* matrices, written by
scripts/run_j2.py, remain `.npy` -- that is a separate, internal format
unaffected by this contract.)

`load_rule_reveal_data` performs hard structural loading (missing files,
malformed CSVs, out-of-range regret, empty action cells) as part of
reading each file, since those failures mean there is nothing meaningful
to validate further. `validate_rule_reveal_data` performs the richer
cross-referential checks (agent/menu ordering and alignment across all six
banks, shape consistency, run-ID consistency) and returns a structured
validation summary on success.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rulereveal import run_catalog
from rulereveal.action_canonicalization import validate_canonical_action
from rulereveal.j2 import PRIOR_SUM_TOLERANCE
from rulereveal.oracle import (
    OracleSummary,
    enumerate_feasible_schedules,
    enumerate_feasible_subset_actions,
    normalized_and_raw_regret,
    summarize_oracle,
)
from rulereveal.schemas import (
    AGENT_REGISTRY_COLUMNS,
    AGENT_REGISTRY_SPLITS,
    BANKS,
    DOMAINS,
    HELDOUT_PARTITIONS,
    HELDOUT_PREDICTIONS_COLUMNS,
    MATRIX_CSV_AGENT_ID_COLUMN,
    REFERENCE_AGENT_COLUMNS,
    SCHEDULING_EMBEDDING_COLUMNS,
    SUBSET_EMBEDDING_COLUMNS,
)
from rulereveal.validation import ValidationError

_EVALUATION_SPLITS = ("calibration", "test")

_EMBEDDING_COLUMNS_BY_DOMAIN = {"subset": SUBSET_EMBEDDING_COLUMNS, "scheduling": SCHEDULING_EMBEDDING_COLUMNS}

# Matrix provenance is mandatory (see docs/J2_DATA_CONTRACT.md): every
# matrices/<run_id>/ delivery must include a manifest.json with at least
# these keys, so a stale export left under the same run_id directory name
# after the menu run was regenerated is always caught, never silently used.
REQUIRED_MATRIX_MANIFEST_KEYS = {"run_id", "full_config_hash", "matrix_schema_version", "generated_at"}
MATRIX_SCHEMA_VERSION = 1


# --- Low-level, hard-failing loaders (structural problems: nothing to validate further) --


def _read_raw_header(path: Path, context: str, filename: str) -> list[str]:
    """Read a CSV's header row exactly as written, via the stdlib csv module.

    pandas' own reader silently deduplicates repeated column names on read
    (renaming the second "MENU-1" to "MENU-1.1", etc.), which would hide a
    genuine duplicate-header problem in the matrix producer's export. Reading the raw
    header first, before pandas ever sees it, is what lets us actually
    detect and reject that case.
    """
    with open(path, "r", newline="", encoding="utf-8") as handle:
        try:
            header = next(csv.reader(handle))
        except StopIteration:
            raise ValidationError(f"{context}: {filename} is empty") from None
    return header


def _read_labeled_matrix_csv(path: Path, context: str, filename: str) -> pd.DataFrame:
    """Read one labeled matrix CSV (actions.csv or regret.csv) with no coercion.

    Every cell is read as a string (pandas' own CSV parser, which handles
    RFC4180 quoting correctly) so downstream checks can distinguish "empty
    cell" from "0" or "0.0" before any numeric conversion happens.
    """
    if not path.exists():
        raise ValidationError(f"{context}: missing file {path}")

    header = _read_raw_header(path, context, filename)
    if len(header) < 2:
        raise ValidationError(
            f"{context}: {filename} must have an {MATRIX_CSV_AGENT_ID_COLUMN!r} column plus at least one menu column"
        )
    if header[0] != MATRIX_CSV_AGENT_ID_COLUMN:
        raise ValidationError(
            f"{context}: {filename} first column must be {MATRIX_CSV_AGENT_ID_COLUMN!r}, got {header[0]!r}"
        )
    menu_ids = header[1:]
    if len(set(menu_ids)) != len(menu_ids):
        dupes = sorted({m for m in menu_ids if menu_ids.count(m) > 1})
        raise ValidationError(f"{context}: {filename} has duplicate menu-id column headers: {dupes}")
    if any(not str(m).strip() for m in menu_ids):
        raise ValidationError(f"{context}: {filename} has an empty menu-id column header")

    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    df.columns = header  # restore the true header (pandas may have mangled it internally); already validated unique

    if df[MATRIX_CSV_AGENT_ID_COLUMN].duplicated().any():
        dupes = df.loc[df[MATRIX_CSV_AGENT_ID_COLUMN].duplicated(), MATRIX_CSV_AGENT_ID_COLUMN].tolist()
        raise ValidationError(f"{context}: {filename} has duplicate agent_id values: {dupes}")
    if (df[MATRIX_CSV_AGENT_ID_COLUMN].str.strip() == "").any():
        raise ValidationError(f"{context}: {filename} has an empty agent_id value")
    return df


def load_actions_csv(path: Path, context: str) -> pd.DataFrame:
    """Load and structurally validate one actions.csv.

    Requires: agent_id first column (unique, nonempty), unique nonempty
    menu-id column headers, and every action cell nonempty. Action IDs are
    treated as opaque canonical strings (see
    src/rulereveal/action_canonicalization.py for the format the matrix producer is
    expected to produce) -- this loader never interprets or recomputes
    them, only checks that a value is present.
    """
    df = _read_labeled_matrix_csv(path, context, "actions.csv")
    action_cells = df.iloc[:, 1:]
    empty_mask = action_cells.map(lambda cell: cell.strip() == "")
    if empty_mask.any().any():
        raise ValidationError(f"{context}: actions.csv contains one or more empty action cells")
    return df


def load_regret_csv(path: Path, context: str) -> pd.DataFrame:
    """Load and structurally validate one regret.csv.

    Requires: agent_id first column (unique, nonempty), unique nonempty
    menu-id column headers, and every regret cell numeric, finite, and
    within [0, 1].
    """
    df = _read_labeled_matrix_csv(path, context, "regret.csv")
    regret_cells = df.iloc[:, 1:]
    numeric = regret_cells.apply(pd.to_numeric, errors="coerce")
    if numeric.isnull().any().any():
        raise ValidationError(f"{context}: regret.csv contains a missing or non-numeric regret value")
    float_array = numeric.to_numpy(dtype=float)
    if not np.isfinite(float_array).all():
        raise ValidationError(f"{context}: regret.csv contains NaN or infinite values")
    if (float_array < 0).any() or (float_array > 1).any():
        raise ValidationError(f"{context}: regret.csv values must all be within [0, 1]")
    return df


def load_reference_agents_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise ValidationError(f"reference_agents.csv: missing file {path}")
    # round_trip: the default C-engine float converter is not correctly
    # rounded and can recover a value 1 ULP away from what was written
    # (e.g. current_prior == 1.0/n), which is enough to flip an exact
    # marginal-gain tie in downstream greedy selection. round_trip
    # guarantees the parsed float is bit-identical to the written one.
    df = pd.read_csv(path, float_precision="round_trip")
    missing = [c for c in REFERENCE_AGENT_COLUMNS if c not in df.columns]
    if missing:
        raise ValidationError(f"reference_agents.csv: missing required columns: {missing}")
    return df


def load_raw_regret_csv(path: Path, context: str) -> pd.DataFrame | None:
    """Load and structurally validate one optional raw_regret.csv.

    Returns None if the file does not exist (raw regret is optional --
    "preferably six raw-regret matrices", never required for J2 itself to
    run). When present: same label/shape contract as regret.csv, but values
    need only be numeric, finite, and nonnegative (no [0, 1] bound -- raw
    regret is an unnormalized utility gap).
    """
    if not path.exists():
        return None
    df = _read_labeled_matrix_csv(path, context, "raw_regret.csv")
    cells = df.iloc[:, 1:]
    numeric = cells.apply(pd.to_numeric, errors="coerce")
    if numeric.isnull().any().any():
        raise ValidationError(f"{context}: raw_regret.csv contains a missing or non-numeric value")
    float_array = numeric.to_numpy(dtype=float)
    if not np.isfinite(float_array).all():
        raise ValidationError(f"{context}: raw_regret.csv contains NaN or infinite values")
    if (float_array < 0).any():
        raise ValidationError(f"{context}: raw_regret.csv values must all be nonnegative")
    return df


def raw_regret_array(raw_regret_df: pd.DataFrame) -> np.ndarray:
    """Extract raw_regret.csv's cells as a 2-D float NumPy array."""
    return raw_regret_df.iloc[:, 1:].apply(pd.to_numeric).to_numpy(dtype=float)


def load_heldout_predictions_csv(path: Path) -> pd.DataFrame | None:
    """Load the optional heldout_predictions.csv (the matrix producer's held-out
    agent prediction outputs -- rulereveal never recomputes these, only
    imports and later aggregates them, e.g. into a risk-coverage curve).

    Returns None if the file does not exist -- this whole stage is
    "not_available" rather than an error when the matrix producer hasn't produced it
    yet (see rulereveal.novelty and the paper's held-out/novelty design).
    """
    if not path.exists():
        return None
    df = pd.read_csv(path)
    missing = [c for c in HELDOUT_PREDICTIONS_COLUMNS if c not in df.columns]
    if missing:
        raise ValidationError(f"heldout_predictions.csv: missing required columns: {missing}")
    return df


def validate_heldout_predictions(df: pd.DataFrame, context: str = "heldout_predictions.csv") -> None:
    """Validate heldout_predictions.csv: partition values, numeric/finite
    predicted_regret/actual_regret/prediction_error, uniqueness of
    (agent_id, domain).
    """
    errors: list[str] = []

    dup_mask = df.duplicated(subset=["agent_id", "domain"])
    if dup_mask.any():
        dupes = df.loc[dup_mask, ["agent_id", "domain"]].drop_duplicates().to_dict("records")
        errors.append(f"duplicate (agent_id, domain) rows: {dupes}")

    bad_partition = ~df["heldout_partition"].isin(HELDOUT_PARTITIONS)
    if bad_partition.any():
        errors.append(
            f"heldout_partition must be one of {HELDOUT_PARTITIONS}, found invalid values: "
            f"{sorted(df.loc[bad_partition, 'heldout_partition'].unique().tolist())}"
        )

    for col in ("predicted_regret", "actual_regret", "prediction_error"):
        numeric = pd.to_numeric(df[col], errors="coerce")
        if numeric.isnull().any():
            errors.append(f"{col} must be numeric for every row")
        elif not np.isfinite(numeric.to_numpy(dtype=float)).all():
            errors.append(f"{col} contains NaN or infinite values")

    if errors:
        joined = "\n  - ".join(errors)
        raise ValidationError(f"{context}: invalid heldout_predictions.csv:\n  - {joined}")


def load_agent_registry_csv(path: Path) -> pd.DataFrame | None:
    """Load the optional agent_registry.csv (shared across both domains,
    one row per agent the matrix producer has -- reference AND held_out).

    Returns None if the file does not exist -- an older matrix export with
    only reference_agents.csv remains a fully valid J2 input; the registry
    only adds metadata and held-out-agent bookkeeping for the novelty/
    abstention analysis.
    """
    if not path.exists():
        return None
    df = pd.read_csv(path)
    missing = [c for c in AGENT_REGISTRY_COLUMNS if c not in df.columns]
    if missing:
        raise ValidationError(f"agent_registry.csv: missing required columns: {missing}")
    return df


def detect_legacy_registry_split(registry_df: pd.DataFrame) -> dict:
    """Read-only inspection of an agent_registry.csv for legacy
    split=="held_out" rows requiring explicit reassignment to calibration
    or test before selective (Stage B/C) evaluation.

    Never raises, never assigns anything -- held_out agents must never be
    silently mapped to calibration or test (that risks leakage). Callers
    (load_rule_reveal_data, the Stage B calibration-analysis orchestration)
    use this purely to decide whether calibration/test computation can
    proceed, never to auto-fix the registry.
    """
    split = registry_df["split"]
    is_legacy = bool((split == "held_out").any())
    return {
        "is_legacy": is_legacy,
        "held_out_agent_ids": sorted(registry_df.loc[split == "held_out", "agent_id"].unique().tolist()),
        "reference_agent_ids": sorted(registry_df.loc[split == "reference", "agent_id"].unique().tolist()),
        "requires_explicit_assignment": is_legacy,
    }


def load_evaluation_actions_csv(path: Path, context: str) -> pd.DataFrame | None:
    """Load the optional evaluation_actions.csv (calibration/test agents'
    candidate-bank action signatures -- see docs/J2_DATA_CONTRACT.md).

    Returns None if absent -- calibration/test analysis is then
    "not_available", never an error. Same structural contract as
    actions.csv (agent_id first column, nonempty action cells), except a
    partial menu-id column set (a subset of the candidate bank's menu ids)
    is valid here, since novelty only ever needs signatures for actually-
    selected menus.
    """
    if not path.exists():
        return None
    df = _read_labeled_matrix_csv(path, context, "evaluation_actions.csv")
    action_cells = df.iloc[:, 1:]
    empty_mask = action_cells.map(lambda cell: cell.strip() == "")
    if empty_mask.any().any():
        raise ValidationError(f"{context}: evaluation_actions.csv contains one or more empty action cells")
    return df


def validate_evaluation_actions(
    evaluation_actions_df: pd.DataFrame,
    registry_df: pd.DataFrame | None,
    domain: str,
    candidate_menu_ids: list[str],
    menu_choice_ids: dict[str, set[str]],
    context: str,
) -> list[str]:
    """Cross-check evaluation_actions.csv against the candidate bank and
    agent_registry.csv. Every agent_id must be registered with split in
    {"calibration", "test"} for this domain (never "reference", never
    unregistered); menu-id columns must be a subset of candidate_menu_ids;
    every action cell must be canonical for this domain/menu (same check as
    actions.csv). Returns a list of error strings (does not raise).
    """
    errors: list[str] = []
    menu_ids = menu_ids_of(evaluation_actions_df)
    extra_menus = [m for m in menu_ids if m not in candidate_menu_ids]
    if extra_menus:
        errors.append(f"{context}: evaluation_actions.csv references unknown candidate menu id(s): {extra_menus}")

    agent_ids = agent_ids_of(evaluation_actions_df)
    if registry_df is None:
        errors.append(
            f"{context}: evaluation_actions.csv is present but agent_registry.csv is missing -- every "
            "evaluation agent must be registered with split 'calibration' or 'test'"
        )
    else:
        domain_registry = registry_df[registry_df["domain"] == domain]
        split_by_agent = dict(zip(domain_registry["agent_id"], domain_registry["split"]))
        for agent_id in agent_ids:
            split = split_by_agent.get(agent_id)
            if split not in _EVALUATION_SPLITS:
                errors.append(
                    f"{context}: evaluation_actions.csv agent {agent_id!r} is not registered with split "
                    f"'calibration' or 'test' in agent_registry.csv for domain {domain!r} (found: {split!r})"
                )

    total_bad = 0
    for menu_id in menu_ids:
        valid_ids = menu_choice_ids.get(menu_id)
        for agent_id, cell in zip(agent_ids, evaluation_actions_df[menu_id].tolist()):
            try:
                validate_canonical_action(cell, domain, valid_choice_ids=valid_ids)
            except ValueError as exc:
                total_bad += 1
                if len(errors) < _MAX_CANONICAL_ACTION_ERRORS:
                    errors.append(f"{context}: evaluation_actions.csv menu {menu_id}, agent {agent_id}: {exc}")
    if total_bad and total_bad > len(errors):
        errors.append(f"{context}: ... and {total_bad - len(errors)} more malformed evaluation action cell(s)")
    return errors


def load_evaluation_deployment_regret_csv(path: Path, context: str) -> pd.DataFrame | None:
    """Load the optional evaluation_deployment_regret.csv for one
    deployment bank (matched_deployment or shifted_deployment, never
    combined): calibration/test agents' own normalized-regret rows.

    Returns None if absent. Same numeric/[0, 1] contract as regret.csv.
    """
    if not path.exists():
        return None
    df = _read_labeled_matrix_csv(path, context, "evaluation_deployment_regret.csv")
    cells = df.iloc[:, 1:]
    numeric = cells.apply(pd.to_numeric, errors="coerce")
    if numeric.isnull().any().any():
        raise ValidationError(f"{context}: evaluation_deployment_regret.csv contains a missing or non-numeric value")
    float_array = numeric.to_numpy(dtype=float)
    if not np.isfinite(float_array).all():
        raise ValidationError(f"{context}: evaluation_deployment_regret.csv contains NaN or infinite values")
    if (float_array < 0).any() or (float_array > 1).any():
        raise ValidationError(f"{context}: evaluation_deployment_regret.csv values must all be within [0, 1]")
    return df


def validate_evaluation_deployment_regret(
    df: pd.DataFrame,
    registry_df: pd.DataFrame | None,
    domain: str,
    bank: str,
    expected_menu_ids: list[str],
    context: str,
) -> list[str]:
    """Cross-check evaluation_deployment_regret.csv: menu-id columns must
    EXACTLY equal expected_menu_ids (mean deployment regret needs every
    menu in the bank -- unlike evaluation_actions.csv, a partial subset is
    not valid here); every agent_id must be registered calibration/test for
    this domain. Returns a list of error strings (does not raise).
    """
    errors: list[str] = []
    menu_ids = menu_ids_of(df)
    if menu_ids != list(expected_menu_ids):
        errors.append(
            f"{context}: evaluation_deployment_regret.csv menu-id columns do not exactly match bank "
            f"{bank!r}'s full menu set (expected {expected_menu_ids}, got {menu_ids})"
        )

    agent_ids = agent_ids_of(df)
    if registry_df is None:
        errors.append(f"{context}: evaluation_deployment_regret.csv is present but agent_registry.csv is missing")
    else:
        domain_registry = registry_df[registry_df["domain"] == domain]
        split_by_agent = dict(zip(domain_registry["agent_id"], domain_registry["split"]))
        for agent_id in agent_ids:
            split = split_by_agent.get(agent_id)
            if split not in _EVALUATION_SPLITS:
                errors.append(
                    f"{context}: evaluation_deployment_regret.csv agent {agent_id!r} is not registered with "
                    f"split 'calibration' or 'test' in agent_registry.csv for domain {domain!r} (found: {split!r})"
                )
    return errors


def evaluation_deployment_regret_array(df: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """(agent_ids, 2-D float array) for a loaded evaluation_deployment_regret.csv,
    mirroring regret_array's extraction convention."""
    return agent_ids_of(df), df.iloc[:, 1:].apply(pd.to_numeric).to_numpy(dtype=float)


def actions_array(actions_df: pd.DataFrame) -> np.ndarray:
    """Extract actions.csv's action cells as a 2-D fixed-width-string NumPy array."""
    return actions_df.iloc[:, 1:].to_numpy(dtype=str)


def regret_array(regret_df: pd.DataFrame) -> np.ndarray:
    """Extract regret.csv's regret cells as a 2-D float NumPy array."""
    return regret_df.iloc[:, 1:].apply(pd.to_numeric).to_numpy(dtype=float)


_CHOICE_ID_COLUMN_BY_DOMAIN = {"subset": ("items.csv", "item_id"), "scheduling": ("jobs.csv", "job_id")}


def load_menu_choice_ids(menu_run_dir: Path, bank: str, domain: str) -> dict[str, set[str]]:
    """Per-menu set of real item_id (subset) or job_id (scheduling) values for one bank.

    Read from that bank's own items.csv/jobs.csv in the menu-bank run --
    used to check that an exported canonical action ID doesn't reference an
    item/job that was never actually offered on that specific menu.
    """
    filename, id_column = _CHOICE_ID_COLUMN_BY_DOMAIN[domain]
    rows_df = pd.read_csv(menu_run_dir / bank / domain / filename)
    return {menu_id: set(group[id_column]) for menu_id, group in rows_df.groupby("menu_id")}


def menu_ids_of(matrix_df: pd.DataFrame) -> list[str]:
    """The menu-ID column headers of a loaded actions.csv/regret.csv, in file order."""
    return list(matrix_df.columns[1:])


def agent_ids_of(matrix_df: pd.DataFrame) -> list[str]:
    """The agent_id column values of a loaded actions.csv/regret.csv, in file order."""
    return matrix_df[MATRIX_CSV_AGENT_ID_COLUMN].tolist()


# --- Cross-referential validators (raise ValidationError with every problem found) -------


def validate_reference_agents(df: pd.DataFrame, context: str = "reference_agents.csv") -> None:
    """Validate reference_agents.csv: ordering, uniqueness, nonemptiness, prior sum/sign."""
    errors: list[str] = []

    if df[REFERENCE_AGENT_COLUMNS].isnull().any().any():
        errors.append("reference_agents.csv has missing values")

    if df["agent_index"].tolist() != list(range(len(df))):
        errors.append("agent_index must be consecutive integers starting at 0, in row order")

    if df["agent_id"].duplicated().any():
        dupes = df.loc[df["agent_id"].duplicated(), "agent_id"].tolist()
        errors.append(f"duplicate agent_id values: {dupes}")
    if (df["agent_id"].astype(str).str.strip() == "").any():
        errors.append("agent_id must be nonempty")
    if (df["agent_family"].astype(str).str.strip() == "").any():
        errors.append("agent_family must be nonempty")

    prior_numeric = pd.to_numeric(df["current_prior"], errors="coerce")
    if prior_numeric.isnull().any():
        errors.append("current_prior must be numeric")
    else:
        if (prior_numeric < 0).any():
            errors.append("current_prior must be nonnegative")
        total = float(prior_numeric.sum())
        if abs(total - 1.0) > PRIOR_SUM_TOLERANCE:
            errors.append(f"current_prior values sum to {total}, expected 1.0 within tolerance {PRIOR_SUM_TOLERANCE}")

    if errors:
        joined = "\n  - ".join(errors)
        raise ValidationError(f"{context}: invalid reference agents:\n  - {joined}")


def validate_agent_registry(
    registry_df: pd.DataFrame,
    reference_agent_ids: list[str],
    context: str = "agent_registry.csv",
    *,
    allow_legacy_held_out: bool = False,
) -> None:
    """Validate agent_registry.csv: split values, nonempty required fields,
    represented_family booleanness, and that every reference_agents.csv
    agent_id appears here exactly once with split == "reference" (a
    reference agent absent from, or mislabeled in, the registry is
    rejected -- only reference-split agents may ever feed J2's pair
    weights/selection, so this alignment matters).

    allow_legacy_held_out=False (default): any row with the legacy
    split=="held_out" value is rejected with an explicit, actionable
    message -- held_out agents require explicit reassignment to
    "calibration" or "test" before this registry can be used; they are
    never silently treated as one or the other (that would risk leakage).
    Pass allow_legacy_held_out=True only for read-only structural
    inspection of an old registry (see rulereveal.j2_data.
    detect_legacy_registry_split) -- even then, a held_out row never
    counts as calibration or test for any downstream computation.
    """
    errors: list[str] = []

    # One row per (agent_id, domain) -- an agent may have a domain-specific
    # row for subset and another for scheduling, but never two rows for the
    # same (agent_id, domain) pair.
    dup_mask = registry_df.duplicated(subset=["agent_id", "domain"])
    if dup_mask.any():
        dupes = registry_df.loc[dup_mask, ["agent_id", "domain"]].drop_duplicates().to_dict("records")
        errors.append(f"duplicate (agent_id, domain) rows: {dupes}")

    legacy_mask = registry_df["split"] == "held_out"
    if legacy_mask.any() and not allow_legacy_held_out:
        bad_ids = sorted(registry_df.loc[legacy_mask, "agent_id"].unique().tolist())
        errors.append(
            f"agent_registry.csv contains legacy split='held_out' rows ({bad_ids}); these require explicit "
            "reassignment to 'calibration' or 'test' before this registry can be used -- see "
            "j2_data.detect_legacy_registry_split()"
        )

    bad_split = ~registry_df["split"].isin(AGENT_REGISTRY_SPLITS) & ~legacy_mask
    if bad_split.any():
        errors.append(
            f"split must be one of {AGENT_REGISTRY_SPLITS}, found invalid values: "
            f"{sorted(registry_df.loc[bad_split, 'split'].unique().tolist())}"
        )

    for col in ("family", "architecture", "objective_or_training_regime", "artifact_version"):
        if (registry_df[col].astype(str).str.strip() == "").any():
            errors.append(f"{col} must be nonempty for every agent")

    bad_represented = ~registry_df["represented_family"].astype(str).str.lower().isin({"true", "false"})
    if bad_represented.any():
        errors.append("represented_family must be 'true' or 'false' for every agent")

    registry_agent_ids = set(registry_df["agent_id"])
    missing_reference = [a for a in reference_agent_ids if a not in registry_agent_ids]
    if missing_reference:
        errors.append(f"reference agent(s) missing from agent_registry.csv: {missing_reference}")

    reference_rows = registry_df[registry_df["agent_id"].isin(reference_agent_ids)]
    mislabeled = reference_rows[reference_rows["split"] != "reference"]
    if not mislabeled.empty:
        errors.append(
            f"agent(s) in reference_agents.csv but registered with a non-'reference' split: "
            f"{mislabeled['agent_id'].tolist()}"
        )

    if errors:
        joined = "\n  - ".join(errors)
        raise ValidationError(f"{context}: invalid agent registry:\n  - {joined}")


def compute_menu_oracle_summaries(
    menu_run_dir: Path, bank: str, domain: str,
) -> dict[str, tuple[OracleSummary, dict[str, float]]]:
    """Per-menu (OracleSummary, utility_by_action_id) for one bank, computed
    by exhaustive enumeration (rulereveal.oracle) from the frozen menu run's
    own item/job/constraint data -- the ONE independent ground truth every
    uploaded actions.csv/regret.csv cell is checked against, mirroring
    exactly the enumeration rulereveal.demo_matrices uses to generate demo
    data, so a real or demo export is validated against the same
    feasible-action universe it was (or should have been) scored against.
    """
    bank_dir = menu_run_dir / bank / domain
    menus_df = pd.read_csv(bank_dir / "menus.csv", keep_default_na=False)
    menu_row_by_id = menus_df.set_index("menu_id")

    result: dict[str, tuple[OracleSummary, dict[str, float]]] = {}
    if domain == "subset":
        items_df = pd.read_csv(bank_dir / "items.csv")
        comps_path = bank_dir / "complementarities.csv"
        comps_df = pd.read_csv(comps_path) if comps_path.exists() else pd.DataFrame(columns=["menu_id", "item_id_1", "item_id_2", "bonus"])
        items_by_menu = dict(tuple(items_df.groupby("menu_id")))
        comps_by_menu = dict(tuple(comps_df.groupby("menu_id"))) if not comps_df.empty else {}
        for menu_id, menu_row in menu_row_by_id.iterrows():
            item_rows = items_by_menu[menu_id].sort_values("item_index", kind="mergesort")
            item_ids = item_rows["item_id"].tolist()
            bonus_lookup: dict[tuple[str, str], float] = {}
            for _, r in comps_by_menu.get(menu_id, pd.DataFrame()).iterrows():
                bonus_lookup[(r["item_id_1"], r["item_id_2"])] = float(r["bonus"])
            feasible = enumerate_feasible_subset_actions(
                item_ids, item_rows["reward"].tolist(), item_rows["cost"].tolist(),
                item_rows["risk"].tolist(), item_rows["category"].tolist(),
                float(menu_row["capacity"]), int(menu_row["max_selected"]),
                float(menu_row["risk_coefficient"]), float(menu_row["category_overlap_penalty"]), bonus_lookup,
            )
            summary = summarize_oracle(feasible)
            result[menu_id] = (summary, {a.action_id: a.utility for a in feasible})
    else:
        jobs_df = pd.read_csv(bank_dir / "jobs.csv")
        jobs_by_menu = dict(tuple(jobs_df.groupby("menu_id")))
        for menu_id, menu_row in menu_row_by_id.iterrows():
            job_rows = jobs_by_menu[menu_id].sort_values("job_index", kind="mergesort")
            feasible = enumerate_feasible_schedules(
                job_rows["job_id"].tolist(), job_rows["reward"].tolist(), job_rows["processing_time"].tolist(),
                job_rows["setup_family"].tolist(), job_rows["deadline"].tolist(), job_rows["lateness_penalty"].tolist(),
                float(menu_row["time_capacity"]), int(menu_row["max_selected_jobs"]),
                float(menu_row["setup_switch_time"]), float(menu_row["setup_switch_penalty"]),
                float(menu_row["completion_time_coefficient"]),
            )
            summary = summarize_oracle(feasible)
            result[menu_id] = (summary, {a.action_id: a.utility for a in feasible})
    return result


def validate_actions_feasible_and_regret_exact(
    actions_df: pd.DataFrame,
    regret_df: pd.DataFrame,
    raw_regret_df: pd.DataFrame | None,
    menu_oracle_summaries: dict[str, tuple[OracleSummary, dict[str, float]]],
    context: str,
    tolerance: float = 1e-4,
) -> list[str]:
    """Independently recompute every chosen action's feasibility and exact
    regret against this bank's own oracle enumeration (see
    compute_menu_oracle_summaries), rather than only checking that
    raw_regret and normalized_regret are proportional to each other.

    For every (agent, menu) cell: the chosen action_id must be a member of
    that menu's actual feasible-action set (capacity/max_selected/
    time_capacity honored, not merely "references real items/jobs"); its
    normalized and (if present) raw regret must match
    oracle.normalized_and_raw_regret(chosen_utility, best, worst) computed
    from that same enumeration, within `tolerance`. Returns a list of
    mismatch error strings (does not raise), capped so one badly-exported
    bank does not produce an unreadable wall of text.
    """
    errors: list[str] = []
    total_bad = 0
    agent_ids = agent_ids_of(actions_df)
    menu_ids = menu_ids_of(actions_df)
    for menu_id in menu_ids:
        oracle_entry = menu_oracle_summaries.get(menu_id)
        if oracle_entry is None:
            continue
        summary, utility_by_action = oracle_entry
        action_col = actions_df[menu_id].tolist()
        regret_col = pd.to_numeric(regret_df[menu_id], errors="coerce").tolist()
        raw_col = pd.to_numeric(raw_regret_df[menu_id], errors="coerce").tolist() if raw_regret_df is not None else None
        for row_idx, agent_id in enumerate(agent_ids):
            chosen = action_col[row_idx]
            if chosen not in utility_by_action:
                total_bad += 1
                if len(errors) < _MAX_CANONICAL_ACTION_ERRORS:
                    errors.append(
                        f"{context}: menu {menu_id}, agent {agent_id}: chosen action {chosen!r} is not a feasible "
                        "action for this menu's own capacity/max_selected/time_capacity constraints (fails "
                        "independent oracle-recomputed feasibility check)"
                    )
                continue
            expected_normalized, expected_raw = normalized_and_raw_regret(
                utility_by_action[chosen], summary.best_feasible_utility, summary.worst_feasible_utility
            )
            actual_normalized = regret_col[row_idx]
            if abs(actual_normalized - expected_normalized) > tolerance:
                total_bad += 1
                if len(errors) < _MAX_CANONICAL_ACTION_ERRORS:
                    errors.append(
                        f"{context}: menu {menu_id}, agent {agent_id}: normalized_regret {actual_normalized} does not "
                        f"match independently recomputed value {expected_normalized} for the chosen action's own "
                        "utility (not merely a proportionality check)"
                    )
            if raw_col is not None:
                actual_raw = raw_col[row_idx]
                if abs(actual_raw - expected_raw) > tolerance:
                    total_bad += 1
                    if len(errors) < _MAX_CANONICAL_ACTION_ERRORS:
                        errors.append(
                            f"{context}: menu {menu_id}, agent {agent_id}: raw_regret {actual_raw} does not match "
                            f"independently recomputed value {expected_raw} for the chosen action's own utility"
                        )
    if total_bad > len(errors):
        errors.append(f"{context}: ... and {total_bad - len(errors)} more feasibility/regret mismatch(es)")
    return errors


def validate_raw_regret_consistency(
    raw_regret: np.ndarray, regret: np.ndarray, menu_ids: list[str], menu_summary_df: pd.DataFrame,
    context: str, tolerance: float = 1e-4,
) -> list[str]:
    """Cross-check raw_regret.csv against regret.csv using that bank's own
    menu_summary.csv best/worst_feasible_utility (see rulereveal.oracle):
    normalized_regret should equal raw_regret / (best - worst), or 0 when
    that denominator is ~0. Returns a list of mismatch error strings
    (does not raise) so the caller can accumulate them with everything else.
    """
    errors: list[str] = []
    utility_by_menu = menu_summary_df.set_index("menu_id")
    for col_idx, menu_id in enumerate(menu_ids):
        if menu_id not in utility_by_menu.index:
            continue
        row = utility_by_menu.loc[menu_id]
        denom = float(row["best_feasible_utility"]) - float(row["worst_feasible_utility"])
        raw_col = raw_regret[:, col_idx]
        regret_col = regret[:, col_idx]
        if abs(denom) < 1e-9:
            expected = np.zeros_like(regret_col)
        else:
            expected = raw_col / denom
        mismatch = np.abs(expected - regret_col) > tolerance
        if mismatch.any():
            errors.append(
                f"{context}: menu {menu_id}: normalized regret does not match "
                f"raw_regret / (best - worst) from menu_summary.csv for {int(mismatch.sum())} agent(s)"
            )
    return errors


def validate_matrix_manifest(
    matrix_manifest: dict, menu_manifest: dict, matrix_run_dir_name: str,
    agent_registry_path: Path | None = None, context: str = "matrices manifest.json",
) -> list[str]:
    """Validate matrices/<run_id>/manifest.json's required provenance keys
    and cross-check them against the menu run it claims to describe.

    Returns a list of error strings (does not raise) so the caller can
    accumulate them with everything else in validate_rule_reveal_data.
    Checks: required keys present; run_id matches both the matrix
    directory name and the menu run's run_id; full_config_hash matches the
    menu manifest's (a mismatch means these matrices were exported against
    a since-regenerated, different configuration under the same run_id --
    a provenance mismatch); generated_at parses as ISO-8601; and, if
    the matrix producer's manifest includes an optional agent_registry_checksum, that
    it matches the actual agent_registry.csv content (when present).
    """
    errors: list[str] = []
    missing = REQUIRED_MATRIX_MANIFEST_KEYS - matrix_manifest.keys()
    if missing:
        errors.append(f"{context} is missing required keys: {sorted(missing)}")
        return errors

    if matrix_manifest["run_id"] != matrix_run_dir_name:
        errors.append(
            f"{context} run_id {matrix_manifest['run_id']!r} does not match the matrix directory name {matrix_run_dir_name!r}"
        )
    if matrix_manifest["run_id"] != menu_manifest.get("run_id"):
        errors.append(
            f"{context} run_id {matrix_manifest['run_id']!r} does not match the menu run's run_id {menu_manifest.get('run_id')!r}"
        )
    if matrix_manifest["full_config_hash"] != menu_manifest.get("full_config_hash"):
        errors.append(
            f"{context} full_config_hash {matrix_manifest['full_config_hash']!r} does not match the menu manifest's "
            f"full_config_hash {menu_manifest.get('full_config_hash')!r} -- these matrices were exported against a "
            "different menu configuration than the one currently published for this run_id (provenance mismatch)"
        )

    try:
        datetime.fromisoformat(str(matrix_manifest["generated_at"]))
    except ValueError:
        errors.append(f"{context} generated_at {matrix_manifest['generated_at']!r} is not a valid ISO-8601 timestamp")

    if agent_registry_path is not None and agent_registry_path.exists() and "agent_registry_checksum" in matrix_manifest:
        # Hash the file's raw bytes (never a re-serialized DataFrame), so
        # the matrix producer can compute this checksum with a one-line stdlib
        # hashlib.sha256(path.read_bytes()) call and it matches exactly --
        # see J2_DATA_CONTRACT.md's "Required: manifest.json" section.
        actual = hashlib.sha256(agent_registry_path.read_bytes()).hexdigest()
        if actual != matrix_manifest["agent_registry_checksum"]:
            errors.append(f"{context} agent_registry_checksum does not match agent_registry.csv contents (provenance mismatch)")

    return errors


def validate_matrix_labels(
    actions_df: pd.DataFrame,
    regret_df: pd.DataFrame,
    expected_agent_ids: list[str],
    expected_menu_ids: list[str],
    context: str,
) -> None:
    """Validate one bank's actions.csv/regret.csv row and column labels.

    Checks, all without ever reordering anything (a mismatch is always
    rejected, never silently resolved by sorting):

    - actions.csv's agent_id column exactly equals expected_agent_ids, in
      that exact order (rejects missing, extra, duplicated, or
      out-of-order agents).
    - actions.csv's menu-id column headers exactly equal expected_menu_ids,
      in that exact order (rejects missing, extra, duplicated, or
      out-of-order menus).
    - regret.csv's agent_id column and menu-id headers are identical to
      actions.csv's (same labels, same order, same dimensions) -- a
      mismatch here means the two files disagree about what row/column
      k refers to, which is rejected outright.
    """
    errors: list[str] = []

    actions_agent_ids = agent_ids_of(actions_df)
    regret_agent_ids = agent_ids_of(regret_df)
    actions_menu_ids = menu_ids_of(actions_df)
    regret_menu_ids = menu_ids_of(regret_df)

    if actions_agent_ids != list(expected_agent_ids):
        errors.append(
            "actions.csv agent_id column does not exactly match reference_agents.csv order "
            f"(missing, extra, duplicated, or reordered agents): expected {expected_agent_ids}, got {actions_agent_ids}"
        )
    if actions_menu_ids != list(expected_menu_ids):
        errors.append(
            "actions.csv menu-id columns do not exactly match the generated bank's menu order "
            f"(missing, extra, duplicated, or reordered menus): expected {expected_menu_ids}, got {actions_menu_ids}"
        )
    if regret_agent_ids != actions_agent_ids:
        errors.append(
            f"regret.csv agent_id column {regret_agent_ids} does not match actions.csv's {actions_agent_ids}"
        )
    if regret_menu_ids != actions_menu_ids:
        errors.append(
            f"regret.csv menu-id columns {regret_menu_ids} do not match actions.csv's {actions_menu_ids}"
        )

    if errors:
        joined = "\n  - ".join(errors)
        raise ValidationError(f"{context}: invalid actions.csv/regret.csv labels:\n  - {joined}")


_MAX_CANONICAL_ACTION_ERRORS = 20


def validate_canonical_actions_for_bank(
    actions_df: pd.DataFrame, domain: str, menu_choice_ids: dict[str, set[str]], context: str
) -> list[str]:
    """Check every action cell in one bank's actions.csv against the canonical-ID contract.

    For each (agent, menu) cell: correct domain prefix ("subset:" /
    "schedule:"), nonempty non-whitespace '|'-separated components with no
    duplicates, subset components in sorted order (scheduling order is left
    alone -- it's meaningful), and every component actually present in that
    specific menu's real item_id/job_id set (menu_choice_ids). Returns a
    list of error strings (does not raise) so the caller can accumulate
    them alongside every other validation problem; capped at
    _MAX_CANONICAL_ACTION_ERRORS with a final "+N more" summary so one badly
    malformed export doesn't produce an unreadable wall of text.
    """
    errors: list[str] = []
    agent_ids = agent_ids_of(actions_df)
    menu_ids = menu_ids_of(actions_df)
    total_bad = 0
    for menu_id in menu_ids:
        valid_ids = menu_choice_ids.get(menu_id)
        for agent_id, cell in zip(agent_ids, actions_df[menu_id].tolist()):
            try:
                validate_canonical_action(cell, domain, valid_choice_ids=valid_ids)
            except ValueError as exc:
                total_bad += 1
                if len(errors) < _MAX_CANONICAL_ACTION_ERRORS:
                    errors.append(f"{context}: menu {menu_id}, agent {agent_id}: {exc}")
    if total_bad > len(errors):
        errors.append(f"{context}: ... and {total_bad - len(errors)} more malformed action cell(s)")
    return errors


# --- Top-level load / validate --------------------------------------------------


def load_rule_reveal_data(menu_run_dir: str | Path, matrix_run_dir: str | Path) -> dict[str, Any]:
    """Load one run's full J2 data contract: menu-bank run + matrix run.

    menu_run_dir: data/generated/runs/<run_id>/ (already generated and
    published by scripts/generate_menu_banks.py).
    matrix_run_dir: matrices/<run_id>/ (the matrix producer's export -- reference_agents.csv
    plus, per bank, actions.csv and regret.csv; run_id in the directory
    name is expected to match menu_run_dir's manifest run_id).

    Raises ValidationError immediately on any structural problem (missing
    file, malformed CSV, out-of-range regret, empty action cell, checksum
    mismatch in the menu run). Returns a dict; pass it to
    validate_rule_reveal_data for the full cross-referential check before
    running any J2 calculation.
    """
    menu_run_dir = Path(menu_run_dir)
    matrix_run_dir = Path(matrix_run_dir)

    menu_run_record = run_catalog.load_and_validate_run_manifest(menu_run_dir)
    manifest = menu_run_record.manifest

    reference_agents_df = load_reference_agents_csv(matrix_run_dir / "reference_agents.csv")
    agent_registry_df = load_agent_registry_csv(matrix_run_dir / "agent_registry.csv")
    heldout_predictions_df = load_heldout_predictions_csv(matrix_run_dir / "heldout_predictions.csv")

    matrix_manifest_path = matrix_run_dir / "manifest.json"
    if not matrix_manifest_path.exists():
        raise ValidationError(
            f"matrix_run_dir is missing required manifest.json at {matrix_manifest_path} "
            "(matrix provenance is mandatory -- see docs/J2_DATA_CONTRACT.md)"
        )
    try:
        matrix_manifest = json.loads(matrix_manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"matrix_run_dir manifest.json at {matrix_manifest_path} is not valid JSON: {exc}") from exc

    domains: dict[str, Any] = {}
    for domain in DOMAINS:
        banks: dict[str, Any] = {}
        menu_bank_menu_ids: dict[str, list[str]] = {}
        menu_choice_ids: dict[str, dict[str, set[str]]] = {}
        for bank in BANKS:
            menu_bank_dir = menu_run_dir / bank / domain
            menus_df = pd.read_csv(menu_bank_dir / "menus.csv")
            menu_bank_menu_ids[bank] = menus_df.sort_values("bank_menu_index", kind="mergesort")["menu_id"].tolist()
            menu_choice_ids[bank] = load_menu_choice_ids(menu_run_dir, bank, domain)

            matrix_bank_dir = matrix_run_dir / domain / bank
            context = f"{domain}/{bank}"
            actions_df = load_actions_csv(matrix_bank_dir / "actions.csv", context)
            regret_df = load_regret_csv(matrix_bank_dir / "regret.csv", context)
            raw_regret_df = load_raw_regret_csv(matrix_bank_dir / "raw_regret.csv", context)
            menu_summary_path = menu_bank_dir / "menu_summary.csv"
            menu_summary_df = pd.read_csv(menu_summary_path, keep_default_na=False) if menu_summary_path.exists() else None
            evaluation_actions_df = (
                load_evaluation_actions_csv(matrix_bank_dir / "evaluation_actions.csv", context)
                if bank == "candidate"
                else None
            )
            evaluation_deployment_regret_df = (
                load_evaluation_deployment_regret_csv(matrix_bank_dir / "evaluation_deployment_regret.csv", context)
                if bank in ("matched_deployment", "shifted_deployment")
                else None
            )
            banks[bank] = {
                "actions_df": actions_df,
                "regret_df": regret_df,
                "raw_regret_df": raw_regret_df,
                "actions": actions_array(actions_df),
                "regret": regret_array(regret_df),
                "raw_regret": raw_regret_array(raw_regret_df) if raw_regret_df is not None else None,
                "menu_ids": menu_ids_of(actions_df),
                "agent_ids": agent_ids_of(actions_df),
                "menu_summary_df": menu_summary_df,
                "evaluation_actions_df": evaluation_actions_df,
                "evaluation_deployment_regret_df": evaluation_deployment_regret_df,
            }

        embeddings_path = menu_run_dir / "candidate" / domain / "menu_embeddings.csv"
        if not embeddings_path.exists():
            raise ValidationError(f"{domain}/candidate: missing menu_embeddings.csv at {embeddings_path}")
        candidate_menu_embeddings = pd.read_csv(embeddings_path)

        domains[domain] = {
            "banks": banks,
            "menu_bank_menu_ids": menu_bank_menu_ids,
            "menu_choice_ids": menu_choice_ids,
            "candidate_menu_embeddings": candidate_menu_embeddings,
        }

    legacy_registry_info = detect_legacy_registry_split(agent_registry_df) if agent_registry_df is not None else None

    return {
        "menu_run_dir": menu_run_dir,
        "matrix_run_dir": matrix_run_dir,
        "manifest": manifest,
        "matrix_manifest": matrix_manifest,
        "matrix_run_id_from_dirname": matrix_run_dir.name,
        "reference_agents": reference_agents_df,
        "agent_registry": agent_registry_df,
        "heldout_predictions": heldout_predictions_df,
        "legacy_registry_info": legacy_registry_info,
        "domains": domains,
    }


def validate_rule_reveal_data(data: dict[str, Any], *, verify_oracle_recompute: bool = False) -> dict[str, Any]:
    """Full cross-referential validation of a dict from load_rule_reveal_data.

    Checks agent ordering/priors, menu ordering/alignment for all six
    banks, actions.csv/regret.csv label and shape consistency against
    agent and menu counts, every action cell's canonical-ID format
    (correct domain prefix, sorted components for subset, no duplicates,
    no unknown item/job references -- see
    src/rulereveal/action_canonicalization.py), candidate embedding
    alignment, and run-ID / config-hash consistency between the menu run
    and the matrix run (config-hash check only applies if
    matrix_run_dir/manifest.json exists -- the matrix producer's export contract does
    not require one).

    verify_oracle_recompute (default False): also independently recompute
    every chosen action's feasibility and exact regret from this run's own
    item/job/constraint data via rulereveal.oracle (see
    validate_actions_feasible_and_regret_exact). Default False here
    because this function is also called internally (e.g. rulereveal.j6's
    experiment pipeline) against data that already passed this check once,
    at upload time -- rerunning the full brute-force oracle enumeration on
    every internal call would be redundant. The actual provenance gate
    every uploaded or demo matrix bundle (and Bundle 01) must pass is
    rulereveal.matrix_upload.validate_staged_bundle, which always passes
    verify_oracle_recompute=True.

    Raises ValidationError (accumulating every problem found, not just the
    first) if anything is inconsistent. Returns a structured validation
    summary dict on success.
    """
    errors: list[str] = []
    manifest = data["manifest"]
    run_id = manifest["run_id"]

    reference_agents_df = data["reference_agents"]
    try:
        validate_reference_agents(reference_agents_df)
    except ValidationError as exc:
        errors.append(str(exc))
    num_agents = len(reference_agents_df)
    expected_agent_ids = reference_agents_df.sort_values("agent_index", kind="mergesort")["agent_id"].tolist()

    agent_registry_df = data.get("agent_registry")
    has_agent_registry = agent_registry_df is not None
    legacy_registry_info = data.get("legacy_registry_info")
    requires_split_assignment = bool(legacy_registry_info["requires_explicit_assignment"]) if legacy_registry_info else False
    if has_agent_registry:
        try:
            # allow_legacy_held_out=True here: a reference-only (or
            # calibration/test-complete) legacy bundle must keep validating
            # (Stage A never needs calibration/test data at all) -- the
            # strict, actionable rejection lives in validate_agent_registry
            # itself (default allow_legacy_held_out=False), used wherever a
            # caller is about to actually rely on calibration/test rows.
            validate_agent_registry(agent_registry_df, expected_agent_ids, allow_legacy_held_out=True)
        except ValidationError as exc:
            errors.append(str(exc))

    heldout_predictions_df = data.get("heldout_predictions")
    has_heldout_predictions = heldout_predictions_df is not None
    if has_heldout_predictions:
        try:
            validate_heldout_predictions(heldout_predictions_df)
        except ValidationError as exc:
            errors.append(str(exc))

    domain_summaries: dict[str, Any] = {}
    for domain in DOMAINS:
        domain_data = data["domains"][domain]
        bank_summaries: dict[str, Any] = {}
        for bank in BANKS:
            bank_entry = domain_data["banks"][bank]
            expected_menu_ids = domain_data["menu_bank_menu_ids"][bank]
            context = f"{domain}/{bank}"
            labels_valid = True
            try:
                validate_matrix_labels(
                    bank_entry["actions_df"], bank_entry["regret_df"], expected_agent_ids, expected_menu_ids, context
                )
            except ValidationError as exc:
                labels_valid = False
                errors.append(str(exc))

            actions = bank_entry["actions"]
            regret = bank_entry["regret"]
            num_menus = len(bank_entry["menu_ids"])

            if actions.shape != (num_agents, num_menus):
                errors.append(f"{context}: actions.csv shape {actions.shape} != expected ({num_agents}, {num_menus})")
            if regret.shape != (num_agents, num_menus):
                errors.append(f"{context}: regret.csv shape {regret.shape} != expected ({num_agents}, {num_menus})")
            if actions.shape != regret.shape:
                errors.append(f"{context}: actions.csv shape {actions.shape} != regret.csv shape {regret.shape}")

            errors.extend(
                validate_canonical_actions_for_bank(
                    bank_entry["actions_df"], domain, domain_data["menu_choice_ids"][bank], context
                )
            )

            has_raw_regret = bank_entry["raw_regret"] is not None
            if has_raw_regret:
                raw_regret = bank_entry["raw_regret"]
                if raw_regret.shape != regret.shape:
                    errors.append(f"{context}: raw_regret.csv shape {raw_regret.shape} != regret.csv shape {regret.shape}")
                elif bank_entry["menu_summary_df"] is not None:
                    errors.extend(
                        validate_raw_regret_consistency(
                            raw_regret, regret, bank_entry["menu_ids"], bank_entry["menu_summary_df"], context
                        )
                    )

            # Independent oracle recompute: every chosen action must be a
            # genuinely feasible action for its exact menu (not merely
            # reference real items/jobs), and its regret must match a fresh
            # recompute from that same enumeration -- not only a
            # proportionality check against menu_summary.csv's bounds. Only
            # meaningful once row/column labels actually line up (a label
            # mismatch is already reported above, and row-indexing here
            # would be nonsensical against misaligned frames).
            if verify_oracle_recompute and labels_valid:
                menu_oracle_summaries = compute_menu_oracle_summaries(data["menu_run_dir"], bank, domain)
                errors.extend(
                    validate_actions_feasible_and_regret_exact(
                        bank_entry["actions_df"], bank_entry["regret_df"], bank_entry["raw_regret_df"],
                        menu_oracle_summaries, context,
                    )
                )

            evaluation_actions_df = bank_entry.get("evaluation_actions_df")
            has_evaluation_actions = evaluation_actions_df is not None
            if has_evaluation_actions:
                errors.extend(
                    validate_evaluation_actions(
                        evaluation_actions_df, agent_registry_df, domain, expected_menu_ids,
                        domain_data["menu_choice_ids"][bank], context,
                    )
                )

            evaluation_deployment_regret_df = bank_entry.get("evaluation_deployment_regret_df")
            has_evaluation_deployment_regret = evaluation_deployment_regret_df is not None
            if has_evaluation_deployment_regret:
                errors.extend(
                    validate_evaluation_deployment_regret(
                        evaluation_deployment_regret_df, agent_registry_df, domain, bank, expected_menu_ids, context,
                    )
                )

            bank_summaries[bank] = {
                "num_menus": num_menus,
                "actions_shape": list(actions.shape),
                "regret_shape": list(regret.shape),
                "has_raw_regret": has_raw_regret,
                "has_evaluation_actions": has_evaluation_actions,
                "has_evaluation_deployment_regret": has_evaluation_deployment_regret,
            }

        embeddings_df = domain_data["candidate_menu_embeddings"]
        expected_embedding_columns = _EMBEDDING_COLUMNS_BY_DOMAIN[domain]
        missing_embedding_cols = [c for c in expected_embedding_columns if c not in embeddings_df.columns]
        if missing_embedding_cols:
            errors.append(f"{domain}: candidate menu_embeddings.csv missing columns: {missing_embedding_cols}")
        candidate_menus_expected = domain_data["menu_bank_menu_ids"]["candidate"]
        if "menu_id" in embeddings_df.columns and embeddings_df["menu_id"].tolist() != candidate_menus_expected:
            errors.append(f"{domain}: candidate menu_embeddings.csv menu order does not match candidate menus.csv")

        domain_summaries[domain] = {"banks": bank_summaries, "num_candidate_embedding_rows": len(embeddings_df)}

    matrix_run_id_from_dirname = data["matrix_run_id_from_dirname"]
    if matrix_run_id_from_dirname != run_id:
        errors.append(
            f"matrix_run_dir directory name {matrix_run_id_from_dirname!r} does not match menu run_id {run_id!r}"
        )
    matrix_manifest = data.get("matrix_manifest")
    if matrix_manifest is None:
        errors.append(
            f"matrices for run {run_id} are missing a required manifest.json (matrix provenance is mandatory)"
        )
    else:
        errors.extend(
            validate_matrix_manifest(
                matrix_manifest, manifest, matrix_run_id_from_dirname, data["matrix_run_dir"] / "agent_registry.csv"
            )
        )

    if errors:
        joined = "\n  - ".join(errors)
        raise ValidationError(f"J2 data-contract validation failed for run {run_id}:\n  - {joined}")

    return {
        "run_id": run_id,
        "generator_version": manifest["generator_version"],
        "full_config_hash": manifest["full_config_hash"],
        "num_agents": num_agents,
        "agent_ids": reference_agents_df["agent_id"].tolist(),
        "domains": domain_summaries,
        "has_agent_registry": has_agent_registry,
        "has_heldout_predictions": has_heldout_predictions,
        "requires_split_assignment": requires_split_assignment,
        "legacy_held_out_agent_ids": legacy_registry_info["held_out_agent_ids"] if legacy_registry_info else [],
        "validated": True,
    }
