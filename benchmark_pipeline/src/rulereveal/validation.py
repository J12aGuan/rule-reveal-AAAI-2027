"""Validators for generated menu banks.

Validators check schema, referential integrity, numeric ranges, feasibility
guarantees, row counts, and cross-bank configuration parity/shift rules.
They never repair data: any problem is reported as a ValidationError with a
clear, specific message.
"""

from __future__ import annotations

from typing import Union

import pandas as pd

from rulereveal.schemas import (
    CANDIDATE_CONDITIONS,
    MENU_SUMMARY_COLUMNS,
    SCHEDULING_JOB_COLUMNS,
    SCHEDULING_MENU_COLUMNS,
    SUBSET_COMPLEMENTARITY_COLUMNS,
    SUBSET_ITEM_COLUMNS,
    SUBSET_MENU_COLUMNS,
    SchedulingDistribution,
    SubsetDistribution,
)

RISK_TOLERANCE = 0.005


class ValidationError(Exception):
    """Raised when generated data fails validation. Never repaired silently."""


def _require_columns(df: pd.DataFrame, required: list[str], df_name: str, errors: list[str]) -> None:
    missing = [c for c in required if c not in df.columns]
    if missing:
        errors.append(f"{df_name} is missing required columns: {missing}")


def _require_no_missing_values(df: pd.DataFrame, columns: list[str], df_name: str, errors: list[str]) -> None:
    present_columns = [c for c in columns if c in df.columns]
    if not present_columns:
        return
    null_counts = df[present_columns].isnull().sum()
    bad = null_counts[null_counts > 0]
    if not bad.empty:
        errors.append(f"{df_name} has missing values in columns: {bad.to_dict()}")


def _raise_if_errors(errors: list[str], context: str) -> None:
    if errors:
        joined = "\n  - ".join(errors)
        raise ValidationError(f"Validation failed for {context}:\n  - {joined}")


def _validate_base_menu_id_and_condition(menus_df: pd.DataFrame, bank: str, df_name: str, errors: list[str]) -> None:
    """candidate_condition and base_menu_id must match bank type exactly:

    - candidate: candidate_condition in CANDIDATE_CONDITIONS, base_menu_id blank.
    - matched_deployment/shifted_deployment: candidate_condition blank,
      base_menu_id nonempty (the shared template ID).
    """
    if "candidate_condition" not in menus_df.columns or "base_menu_id" not in menus_df.columns:
        return  # already reported by the required-columns check

    if bank.startswith("candidate"):
        bad_condition = ~menus_df["candidate_condition"].isin(CANDIDATE_CONDITIONS)
        if bad_condition.any():
            errors.append(
                f"{df_name}: candidate rows must have candidate_condition in {CANDIDATE_CONDITIONS}, "
                f"found invalid values: {sorted(menus_df.loc[bad_condition, 'candidate_condition'].unique().tolist())}"
            )
        nonblank_base = menus_df["base_menu_id"].astype(str).str.len() > 0
        if nonblank_base.any():
            errors.append(f"{df_name}: candidate rows must have a blank base_menu_id (candidate menus are not paired)")
    else:
        nonblank_condition = menus_df["candidate_condition"].astype(str).str.len() > 0
        if nonblank_condition.any():
            errors.append(f"{df_name}: {bank} rows must have a blank candidate_condition")
        blank_base = menus_df["base_menu_id"].astype(str).str.len() == 0
        if blank_base.any():
            errors.append(f"{df_name}: {bank} rows must have a nonempty base_menu_id (the shared template ID)")


# --- Subset bank validation --------------------------------------------------


def validate_subset_bank(
    menus_df: pd.DataFrame,
    items_df: pd.DataFrame,
    comps_df: pd.DataFrame,
    dist: SubsetDistribution,
    bank: str,
    expected_num_menus: int,
) -> None:
    """Validate one subset menu bank. Raises ValidationError on any problem."""
    errors: list[str] = []
    context = f"subset/{bank}"

    _require_columns(menus_df, SUBSET_MENU_COLUMNS, "menus.csv", errors)
    _require_columns(items_df, SUBSET_ITEM_COLUMNS, "items.csv", errors)
    _require_columns(comps_df, SUBSET_COMPLEMENTARITY_COLUMNS, "complementarities.csv", errors)
    if errors:
        _raise_if_errors(errors, context)

    _require_no_missing_values(menus_df, SUBSET_MENU_COLUMNS, "menus.csv", errors)
    _require_no_missing_values(items_df, SUBSET_ITEM_COLUMNS, "items.csv", errors)
    if not comps_df.empty:
        _require_no_missing_values(comps_df, SUBSET_COMPLEMENTARITY_COLUMNS, "complementarities.csv", errors)

    if menus_df["menu_id"].duplicated().any():
        dupes = menus_df.loc[menus_df["menu_id"].duplicated(), "menu_id"].tolist()
        errors.append(f"Duplicate menu_id values in menus.csv: {dupes}")

    if len(menus_df) != expected_num_menus:
        errors.append(f"Expected {expected_num_menus} menus, found {len(menus_df)}")

    _validate_base_menu_id_and_condition(menus_df, bank, "menus.csv", errors)

    known_menu_ids = set(menus_df["menu_id"])
    bad_item_menus = set(items_df["menu_id"]) - known_menu_ids
    if bad_item_menus:
        errors.append(f"items.csv references unknown menu_id values: {sorted(bad_item_menus)}")
    if not comps_df.empty:
        bad_comp_menus = set(comps_df["menu_id"]) - known_menu_ids
        if bad_comp_menus:
            errors.append(
                f"complementarities.csv references unknown menu_id values: {sorted(bad_comp_menus)}"
            )

    if items_df.duplicated(subset=["menu_id", "item_id"]).any():
        errors.append("items.csv contains duplicate (menu_id, item_id) pairs")

    # Per-menu item count matches declared num_items.
    actual_counts = items_df.groupby("menu_id").size()
    declared_counts = menus_df.set_index("menu_id")["num_items"]
    mismatched = declared_counts[declared_counts != actual_counts.reindex(declared_counts.index).fillna(0)]
    if not mismatched.empty:
        errors.append(f"num_items mismatch for menus: {mismatched.index.tolist()}")

    # Numeric ranges.
    if (items_df["reward"] < dist.reward_range[0]).any() or (items_df["reward"] > dist.reward_range[1]).any():
        errors.append(f"item reward outside configured range {dist.reward_range}")
    if (items_df["cost"] < dist.cost_range[0]).any():
        errors.append(f"item cost below configured minimum {dist.cost_range[0]}")
    if (items_df["cost"] <= 0).any():
        errors.append("item cost must be positive")
    if (items_df["risk"] < dist.risk_range[0] - RISK_TOLERANCE).any() or (
        items_df["risk"] > dist.risk_range[1] + RISK_TOLERANCE
    ).any():
        errors.append(f"item risk outside configured range {dist.risk_range}")
    if (items_df["risk"] < 0).any() or (items_df["risk"] > 1).any():
        errors.append("item risk must be between 0 and 1")
    if (menus_df["capacity"] <= 0).any():
        errors.append("menu capacity must be positive")

    # Every item cost must not exceed its menu's capacity.
    merged = items_df.merge(menus_df[["menu_id", "capacity", "max_selected"]], on="menu_id")
    over_capacity = merged[merged["cost"] > merged["capacity"]]
    if not over_capacity.empty:
        errors.append(
            f"Items exceed menu capacity: {over_capacity[['menu_id', 'item_id']].to_dict('records')}"
        )

    # Feasibility: >=2 feasible nonempty subsets (every affordable single item counts),
    # and >=1 infeasible combination via cardinality or capacity.
    for menu_id, group in merged.groupby("menu_id"):
        capacity = group["capacity"].iloc[0]
        max_selected = group["max_selected"].iloc[0]
        num_items = len(group)
        feasible_singletons = int((group["cost"] <= capacity).sum())
        if feasible_singletons < 2:
            errors.append(f"Menu {menu_id} has fewer than two feasible nonempty subsets")
        if num_items <= max_selected and group["cost"].sum() <= capacity:
            errors.append(f"Menu {menu_id} has no infeasible combination")

    # Category checks: >=2 categories, >=1 same-category pair.
    for menu_id, group in items_df.groupby("menu_id"):
        cat_counts = group["category"].value_counts()
        if cat_counts.shape[0] < 2:
            errors.append(f"Menu {menu_id} has fewer than two categories")
        if not (cat_counts >= 2).any():
            errors.append(f"Menu {menu_id} has no pair of items sharing a category")

    # Complementarity pairs: canonical order, uniqueness, valid item references.
    if not comps_df.empty:
        if (comps_df["item_id_1"] >= comps_df["item_id_2"]).any():
            errors.append("complementarities.csv has pairs not in canonical (item_id_1 < item_id_2) order")
        if comps_df.duplicated(subset=["menu_id", "item_id_1", "item_id_2"]).any():
            errors.append("complementarities.csv contains duplicate pairs")
        items_by_menu = items_df.groupby("menu_id")["item_id"].apply(set)
        for _, row in comps_df.iterrows():
            valid_items = items_by_menu.get(row["menu_id"], set())
            if row["item_id_1"] not in valid_items or row["item_id_2"] not in valid_items:
                errors.append(
                    f"complementarities.csv pair ({row['item_id_1']}, {row['item_id_2']}) "
                    f"references an item not present in menu {row['menu_id']}"
                )

    _raise_if_errors(errors, context)


# --- Scheduling bank validation ----------------------------------------------


def validate_scheduling_bank(
    menus_df: pd.DataFrame,
    jobs_df: pd.DataFrame,
    dist: SchedulingDistribution,
    bank: str,
    expected_num_menus: int,
) -> None:
    """Validate one scheduling menu bank. Raises ValidationError on any problem."""
    errors: list[str] = []
    context = f"scheduling/{bank}"

    _require_columns(menus_df, SCHEDULING_MENU_COLUMNS, "menus.csv", errors)
    _require_columns(jobs_df, SCHEDULING_JOB_COLUMNS, "jobs.csv", errors)
    if errors:
        _raise_if_errors(errors, context)

    _require_no_missing_values(menus_df, SCHEDULING_MENU_COLUMNS, "menus.csv", errors)
    _require_no_missing_values(jobs_df, SCHEDULING_JOB_COLUMNS, "jobs.csv", errors)

    if menus_df["menu_id"].duplicated().any():
        dupes = menus_df.loc[menus_df["menu_id"].duplicated(), "menu_id"].tolist()
        errors.append(f"Duplicate menu_id values in menus.csv: {dupes}")

    if len(menus_df) != expected_num_menus:
        errors.append(f"Expected {expected_num_menus} menus, found {len(menus_df)}")

    _validate_base_menu_id_and_condition(menus_df, bank, "menus.csv", errors)

    known_menu_ids = set(menus_df["menu_id"])
    bad_job_menus = set(jobs_df["menu_id"]) - known_menu_ids
    if bad_job_menus:
        errors.append(f"jobs.csv references unknown menu_id values: {sorted(bad_job_menus)}")

    if jobs_df.duplicated(subset=["menu_id", "job_id"]).any():
        errors.append("jobs.csv contains duplicate (menu_id, job_id) pairs")

    actual_counts = jobs_df.groupby("menu_id").size()
    declared_counts = menus_df.set_index("menu_id")["num_jobs"]
    mismatched = declared_counts[declared_counts != actual_counts.reindex(declared_counts.index).fillna(0)]
    if not mismatched.empty:
        errors.append(f"num_jobs mismatch for menus: {mismatched.index.tolist()}")

    if (jobs_df["reward"] < dist.reward_range[0]).any() or (jobs_df["reward"] > dist.reward_range[1]).any():
        errors.append(f"job reward outside configured range {dist.reward_range}")
    if (jobs_df["processing_time"] < dist.processing_time_range[0]).any():
        errors.append(f"job processing_time below configured minimum {dist.processing_time_range[0]}")
    if (jobs_df["processing_time"] <= 0).any():
        errors.append("job processing_time must be positive")
    if (jobs_df["deadline"] < dist.deadline_range[0]).any() or (jobs_df["deadline"] > dist.deadline_range[1]).any():
        errors.append(f"job deadline outside configured range {dist.deadline_range}")
    if (jobs_df["deadline"] <= 0).any():
        errors.append("job deadline must be positive")
    if (jobs_df["lateness_penalty"] < dist.lateness_penalty_range[0]).any() or (
        jobs_df["lateness_penalty"] > dist.lateness_penalty_range[1]
    ).any():
        errors.append(f"job lateness_penalty outside configured range {dist.lateness_penalty_range}")
    if (menus_df["time_capacity"] <= 0).any():
        errors.append("menu time_capacity must be positive")

    merged = jobs_df.merge(
        menus_df[["menu_id", "time_capacity", "max_selected_jobs"]], on="menu_id"
    )
    over_capacity = merged[merged["processing_time"] > merged["time_capacity"]]
    if not over_capacity.empty:
        errors.append(
            f"Jobs exceed time_capacity: {over_capacity[['menu_id', 'job_id']].to_dict('records')}"
        )

    for menu_id, group in merged.groupby("menu_id"):
        capacity = group["time_capacity"].iloc[0]
        max_selected_jobs = group["max_selected_jobs"].iloc[0]
        num_jobs = len(group)
        feasible_singletons = int((group["processing_time"] <= capacity).sum())
        if feasible_singletons < 2:
            errors.append(f"Menu {menu_id} has fewer than two feasible nonempty schedules")
        cardinality_infeasible = num_jobs > max_selected_jobs
        capacity_infeasible = group["processing_time"].sum() > capacity
        if not (cardinality_infeasible or capacity_infeasible):
            errors.append(f"Menu {menu_id} has no infeasible schedule")

    for menu_id, group in jobs_df.groupby("menu_id"):
        family_counts = group["setup_family"].value_counts()
        if family_counts.shape[0] < 2:
            errors.append(f"Menu {menu_id} has fewer than two setup families")
        if not (family_counts >= 2).any():
            errors.append(f"Menu {menu_id} has no pair of jobs sharing a setup family")

    _raise_if_errors(errors, context)


# --- Cross-bank checks --------------------------------------------------------


def validate_global_menu_id_uniqueness(menu_ids: pd.Series) -> None:
    """Check that menu IDs are unique across every bank in a domain (or overall)."""
    if menu_ids.duplicated().any():
        dupes = menu_ids[menu_ids.duplicated()].tolist()
        raise ValidationError(f"Duplicate menu_id values across banks: {dupes}")


# --- Candidate menu-embedding validation --------------------------------------


def validate_menu_embeddings(
    menus_df: pd.DataFrame, embeddings_df: pd.DataFrame, expected_columns: list[str], context: str
) -> None:
    """Validate one bank's menu_embeddings.csv against its menus.csv.

    Checks column presence, no missing values, exactly one embedding row per
    menu (no duplicates, no missing menus), a consecutive 0-based
    menu_index, and that embedding row order exactly matches menus.csv's own
    order (sorted by bank_menu_index). Never repairs or reorders; any
    mismatch is a ValidationError.
    """
    errors: list[str] = []

    _require_columns(embeddings_df, expected_columns, "menu_embeddings.csv", errors)
    if errors:
        _raise_if_errors(errors, context)

    _require_no_missing_values(embeddings_df, expected_columns, "menu_embeddings.csv", errors)

    if len(embeddings_df) != len(menus_df):
        errors.append(
            f"menu_embeddings.csv has {len(embeddings_df)} rows but menus.csv has {len(menus_df)} menus"
        )

    if embeddings_df["menu_id"].duplicated().any():
        dupes = embeddings_df.loc[embeddings_df["menu_id"].duplicated(), "menu_id"].tolist()
        errors.append(f"menu_embeddings.csv has duplicate menu_id values: {dupes}")

    expected_index = list(range(len(embeddings_df)))
    if embeddings_df["menu_index"].tolist() != expected_index:
        errors.append("menu_embeddings.csv menu_index is not consecutive starting at 0")

    expected_menu_ids = menus_df.sort_values("bank_menu_index", kind="mergesort")["menu_id"].tolist()
    if embeddings_df["menu_id"].tolist() != expected_menu_ids:
        errors.append("menu_embeddings.csv menu order does not match menus.csv order")

    _raise_if_errors(errors, context)


def _validate_pairing_common(
    matched_menus_df: pd.DataFrame, shifted_menus_df: pd.DataFrame, shift_field: str, context: str,
) -> list[str]:
    """Shared pairing checks: same base_menu_id set in the same
    bank_menu_index order, and no row where base_menu_id repeats within a
    bank (each template must pair with exactly one matched and one shifted
    menu).
    """
    errors: list[str] = []
    matched_ordered = matched_menus_df.sort_values("bank_menu_index", kind="mergesort")
    shifted_ordered = shifted_menus_df.sort_values("bank_menu_index", kind="mergesort")

    if len(matched_ordered) != len(shifted_ordered):
        errors.append(
            f"{context}: matched_deployment has {len(matched_ordered)} menus but "
            f"shifted_deployment has {len(shifted_ordered)} -- paired banks must be the same size"
        )
        return errors

    if matched_ordered["base_menu_id"].duplicated().any() or shifted_ordered["base_menu_id"].duplicated().any():
        errors.append(f"{context}: base_menu_id must be unique within each of matched_deployment and shifted_deployment")
        return errors

    if matched_ordered["base_menu_id"].tolist() != shifted_ordered["base_menu_id"].tolist():
        errors.append(
            f"{context}: matched_deployment and shifted_deployment base_menu_id values (in bank_menu_index "
            "order) do not correspond 1:1 -- paired banks must share templates in the same order"
        )
        return errors

    return errors


def validate_deployment_pairing_subset(
    matched_menus_df: pd.DataFrame, matched_items_df: pd.DataFrame,
    shifted_menus_df: pd.DataFrame, shifted_items_df: pd.DataFrame, context: str,
) -> None:
    """Every field must be identical between a template's matched and
    shifted subset menu/items except menu_id, bank, base_menu_id-derived
    identifiers, and item risk. Raises ValidationError listing every
    mismatch found, never repairs.
    """
    errors = _validate_pairing_common(matched_menus_df, shifted_menus_df, "risk", context)
    if errors:
        _raise_if_errors(errors, context)

    invariant_menu_fields = [
        "num_items", "capacity", "max_selected", "risk_coefficient", "category_overlap_penalty",
        "num_categories", "num_complementarity_pairs",
    ]
    m = matched_menus_df.sort_values("bank_menu_index", kind="mergesort").reset_index(drop=True)
    s = shifted_menus_df.sort_values("bank_menu_index", kind="mergesort").reset_index(drop=True)
    for field_name in invariant_menu_fields:
        mismatched = m[field_name] != s[field_name]
        if mismatched.any():
            errors.append(f"{context}: menus.csv field {field_name!r} differs between matched/shifted for base_menu_id(s): "
                           f"{m.loc[mismatched, 'base_menu_id'].tolist()}")

    m_items = matched_items_df.merge(m[["menu_id", "base_menu_id"]], on="menu_id")
    s_items = shifted_items_df.merge(s[["menu_id", "base_menu_id"]], on="menu_id")
    merged = m_items.merge(s_items, on=["base_menu_id", "item_id"], suffixes=("_matched", "_shifted"))
    expected_pairs = len(m_items)
    if len(merged) != expected_pairs:
        errors.append(f"{context}: matched/shifted item rows do not align 1:1 by (base_menu_id, item_id)")
    for field_name in ("reward", "cost", "category"):
        mismatched = merged[f"{field_name}_matched"] != merged[f"{field_name}_shifted"]
        if mismatched.any():
            errors.append(f"{context}: items.csv field {field_name!r} differs between matched/shifted for a paired item (must be identical)")

    _raise_if_errors(errors, context)


def validate_deployment_pairing_scheduling(
    matched_menus_df: pd.DataFrame, matched_jobs_df: pd.DataFrame,
    shifted_menus_df: pd.DataFrame, shifted_jobs_df: pd.DataFrame, context: str,
) -> None:
    """Every field must be identical between a template's matched and
    shifted scheduling menu/jobs except menu_id, bank, base_menu_id-derived
    identifiers, and job deadline.
    """
    errors = _validate_pairing_common(matched_menus_df, shifted_menus_df, "deadline", context)
    if errors:
        _raise_if_errors(errors, context)

    invariant_menu_fields = [
        "num_jobs", "time_capacity", "max_selected_jobs", "num_setup_families",
        "setup_switch_time", "setup_switch_penalty", "completion_time_coefficient",
    ]
    m = matched_menus_df.sort_values("bank_menu_index", kind="mergesort").reset_index(drop=True)
    s = shifted_menus_df.sort_values("bank_menu_index", kind="mergesort").reset_index(drop=True)
    for field_name in invariant_menu_fields:
        mismatched = m[field_name] != s[field_name]
        if mismatched.any():
            errors.append(f"{context}: menus.csv field {field_name!r} differs between matched/shifted for base_menu_id(s): "
                           f"{m.loc[mismatched, 'base_menu_id'].tolist()}")

    m_jobs = matched_jobs_df.merge(m[["menu_id", "base_menu_id"]], on="menu_id")
    s_jobs = shifted_jobs_df.merge(s[["menu_id", "base_menu_id"]], on="menu_id")
    merged = m_jobs.merge(s_jobs, on=["base_menu_id", "job_id"], suffixes=("_matched", "_shifted"))
    expected_pairs = len(m_jobs)
    if len(merged) != expected_pairs:
        errors.append(f"{context}: matched/shifted job rows do not align 1:1 by (base_menu_id, job_id)")
    for field_name in ("reward", "processing_time", "setup_family", "lateness_penalty"):
        mismatched = merged[f"{field_name}_matched"] != merged[f"{field_name}_shifted"]
        if mismatched.any():
            errors.append(f"{context}: jobs.csv field {field_name!r} differs between matched/shifted for a paired job (must be identical)")

    _raise_if_errors(errors, context)


def validate_complementarity_pairing_subset(
    matched_menus_df: pd.DataFrame, matched_comps_df: pd.DataFrame,
    shifted_menus_df: pd.DataFrame, shifted_comps_df: pd.DataFrame, context: str,
) -> None:
    """Every complementarity pair (and its bonus) must be identical between
    a template's matched and shifted subset menu.

    validate_deployment_pairing_subset only compares menus.csv's
    num_complementarity_pairs *count*; this checks the actual pair
    identities (item_id_1, item_id_2) and their bonus values, keyed by the
    shared base_menu_id, since risk is the only field allowed to differ
    between a matched/shifted pair.
    """
    errors: list[str] = []
    m = matched_menus_df[["menu_id", "base_menu_id"]]
    s = shifted_menus_df[["menu_id", "base_menu_id"]]

    m_comps = matched_comps_df.merge(m, on="menu_id")
    s_comps = shifted_comps_df.merge(s, on="menu_id")

    m_keys = set(zip(m_comps["base_menu_id"], m_comps["item_id_1"], m_comps["item_id_2"]))
    s_keys = set(zip(s_comps["base_menu_id"], s_comps["item_id_1"], s_comps["item_id_2"]))
    if m_keys != s_keys:
        only_matched = sorted(m_keys - s_keys)
        only_shifted = sorted(s_keys - m_keys)
        errors.append(
            f"{context}: complementarity pairs differ between matched and shifted "
            f"(only in matched: {only_matched}, only in shifted: {only_shifted})"
        )
    else:
        merged = m_comps.merge(
            s_comps, on=["base_menu_id", "item_id_1", "item_id_2"], suffixes=("_matched", "_shifted"),
        )
        mismatched = merged[merged["bonus_matched"] != merged["bonus_shifted"]]
        if not mismatched.empty:
            errors.append(
                f"{context}: complementarity bonus differs between matched and shifted for pair(s): "
                f"{mismatched[['base_menu_id', 'item_id_1', 'item_id_2']].to_dict('records')}"
            )

    _raise_if_errors(errors, context)


def validate_menu_summary(summary_df: pd.DataFrame, menus_df: pd.DataFrame, bank: str, context: str) -> None:
    """Validate one bank's menu_summary.csv rows against its published menus.csv.

    Checks: required columns present; every accepted summary row's menu_id
    appears exactly once in menus.csv (and vice versa -- no published menu
    missing a summary row); rejected rows never appear in menus.csv;
    oracle_tie_fraction in [0, 1]; feasible_action_count nonnegative.
    """
    errors: list[str] = []
    _require_columns(summary_df, MENU_SUMMARY_COLUMNS, "menu_summary.csv", errors)
    if errors:
        _raise_if_errors(errors, context)

    accepted = summary_df[summary_df["accepted"] == True]  # noqa: E712
    published_ids = set(menus_df["menu_id"])
    accepted_ids = set(accepted["menu_id"])
    if accepted_ids != published_ids:
        errors.append(
            f"{context}: menu_summary.csv accepted menu_id values do not exactly match menus.csv "
            f"(missing: {sorted(published_ids - accepted_ids)}, extra: {sorted(accepted_ids - published_ids)})"
        )

    rejected_in_published = set(summary_df.loc[~summary_df["accepted"], "menu_id"]) & published_ids
    if rejected_in_published:
        errors.append(f"{context}: menu_summary.csv marks published menu_id(s) as rejected: {sorted(rejected_in_published)}")

    bad_fraction = (summary_df["oracle_tie_fraction"] < 0) | (summary_df["oracle_tie_fraction"] > 1)
    if bad_fraction.any():
        errors.append(f"{context}: menu_summary.csv oracle_tie_fraction outside [0, 1]")

    if (summary_df["feasible_action_count"] < 0).any():
        errors.append(f"{context}: menu_summary.csv feasible_action_count must be nonnegative")

    _raise_if_errors(errors, context)


Distribution = Union[SubsetDistribution, SchedulingDistribution]


def compare_distributions(
    label_a: str,
    dist_a: Distribution,
    label_b: str,
    dist_b: Distribution,
    allowed_diff_keys: set[str],
) -> None:
    """Compare two distributions' comparable parameters.

    Raises ValidationError if any key outside allowed_diff_keys differs, or
    if a key inside allowed_diff_keys is unexpectedly identical (a "shift"
    that changed nothing is not a valid shift).
    """
    dict_a = dist_a.to_comparable_dict()
    dict_b = dist_b.to_comparable_dict()
    unexpected_diffs = []
    unchanged_expected_diffs = []
    for key in dict_a:
        equal = dict_a[key] == dict_b[key]
        if key in allowed_diff_keys:
            if equal:
                unchanged_expected_diffs.append(key)
        elif not equal:
            unexpected_diffs.append((key, dict_a[key], dict_b[key]))

    errors = []
    if unexpected_diffs:
        errors.append(
            f"{label_a} vs {label_b}: unexpected parameter differences: {unexpected_diffs}"
        )
    if unchanged_expected_diffs:
        errors.append(
            f"{label_a} vs {label_b}: expected shifted keys {unchanged_expected_diffs} "
            "are identical, but a controlled shift must change them"
        )
    if errors:
        raise ValidationError("; ".join(errors))
