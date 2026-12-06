"""Deployment-menu weighting for J2 distance calculations.

The paper permits deployment menus to follow a nonuniform deployment
distribution. Default behavior is always **uniform**
(`1 / number_of_deployment_menus`); a custom CSV may override this, but is
never silently normalized -- an invalid or non-summing custom file is
rejected outright, with `normalize_deployment_weights` available as an
explicit, separate opt-in helper.

Matched-deployment and shifted-deployment weights are always separate
files/DataFrames and must never be combined into one distance calculation;
likewise subset and scheduling weights are always separate. This module
never reaches across that boundary -- callers pass in exactly one
deployment bank's menu IDs at a time.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rulereveal.schemas import DEPLOYMENT_WEIGHT_COLUMNS
from rulereveal.validation import ValidationError

DEPLOYMENT_WEIGHT_SUM_TOLERANCE = 1e-6


def uniform_deployment_weights(menu_ids: list[str]) -> pd.DataFrame:
    """Build the default uniform weighting: 1 / len(menu_ids) for every menu."""
    n = len(menu_ids)
    if n == 0:
        raise ValidationError("Cannot build deployment weights for zero deployment menus")
    weight = 1.0 / n
    return pd.DataFrame(
        {"menu_index": list(range(n)), "menu_id": list(menu_ids), "weight": [weight] * n},
        columns=DEPLOYMENT_WEIGHT_COLUMNS,
    )


def load_custom_deployment_weights(path: Path) -> pd.DataFrame:
    """Read a custom deployment-weight CSV as-is (no validation, no normalization)."""
    return pd.read_csv(path)


def validate_deployment_weights(weights_df: pd.DataFrame, expected_menu_ids: list[str], context: str) -> None:
    """Validate a deployment-weight DataFrame against one deployment bank's menus.csv order.

    Rejects (never repairs): missing columns, missing values, duplicate or
    non-numeric/negative weights, and any mismatch between the weight
    file's (menu_index, menu_id) pairs and expected_menu_ids -- including
    missing menus, extra menus, and reordering. Also rejects weights that
    do not sum to 1 within DEPLOYMENT_WEIGHT_SUM_TOLERANCE.
    """
    errors: list[str] = []

    missing_cols = [c for c in DEPLOYMENT_WEIGHT_COLUMNS if c not in weights_df.columns]
    if missing_cols:
        raise ValidationError(f"{context}: deployment weights CSV is missing required columns: {missing_cols}")

    if weights_df[DEPLOYMENT_WEIGHT_COLUMNS].isnull().any().any():
        errors.append("deployment weights CSV has missing values")

    if weights_df["menu_id"].duplicated().any():
        dupes = weights_df.loc[weights_df["menu_id"].duplicated(), "menu_id"].tolist()
        errors.append(f"duplicate menu_id values: {dupes}")

    ordered = weights_df.sort_values("menu_index", kind="mergesort")
    expected_index = list(range(len(expected_menu_ids)))
    if ordered["menu_index"].tolist() != expected_index:
        errors.append("menu_index is not consecutive starting at 0, or row count does not match the deployment bank")
    elif ordered["menu_id"].tolist() != list(expected_menu_ids):
        errors.append(
            "menu_id values (in menu_index order) do not exactly match the deployment bank's menus.csv -- "
            "missing, extra, or reordered menus"
        )

    weight_numeric = pd.to_numeric(weights_df["weight"], errors="coerce")
    if weight_numeric.isnull().any():
        errors.append("weight column contains non-numeric values")
    else:
        if (weight_numeric < 0).any():
            errors.append("weight values must be nonnegative")
        total = float(weight_numeric.sum())
        if abs(total - 1.0) > DEPLOYMENT_WEIGHT_SUM_TOLERANCE:
            errors.append(
                f"weights sum to {total}, expected 1.0 within tolerance {DEPLOYMENT_WEIGHT_SUM_TOLERANCE}"
            )

    if errors:
        joined = "\n  - ".join(errors)
        raise ValidationError(f"{context}: invalid deployment weights:\n  - {joined}")


def normalize_deployment_weights(weights_df: pd.DataFrame) -> pd.DataFrame:
    """Explicit, separate normalization helper -- never applied automatically.

    Divides every weight by the current sum. Raises ValidationError if the
    sum is zero or negative (cannot normalize).
    """
    total = float(weights_df["weight"].sum())
    if total <= 0:
        raise ValidationError(f"Cannot normalize deployment weights: sum is {total} (must be positive)")
    out = weights_df.copy()
    out["weight"] = out["weight"] / total
    return out


def resolve_deployment_weights(
    menu_ids: list[str], custom_path: Path | None, context: str
) -> pd.DataFrame:
    """Resolve the deployment weights to use: uniform by default, or a validated custom CSV.

    Returns a DataFrame sorted by menu_index (== the deployment matrix's
    column order), with exactly DEPLOYMENT_WEIGHT_COLUMNS.
    """
    if custom_path is None:
        return uniform_deployment_weights(menu_ids)
    weights_df = load_custom_deployment_weights(custom_path)
    validate_deployment_weights(weights_df, menu_ids, context)
    return weights_df.sort_values("menu_index", kind="mergesort").reset_index(drop=True)[DEPLOYMENT_WEIGHT_COLUMNS]


def weight_vector(weights_df: pd.DataFrame) -> np.ndarray:
    """Extract the weight column as a float array, in menu_index order.

    Callers must pass a DataFrame already sorted by menu_index (as
    resolve_deployment_weights and uniform_deployment_weights both return).
    """
    return weights_df.sort_values("menu_index", kind="mergesort")["weight"].to_numpy(dtype=float)
