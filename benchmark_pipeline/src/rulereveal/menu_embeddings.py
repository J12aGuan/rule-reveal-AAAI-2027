"""Structured numerical embeddings for candidate menus.

Produces one fixed-length, interpretable feature vector per candidate menu
(never matched_deployment or shifted_deployment -- current baselines only
select from candidate menus). These are *not* learned or LLM embeddings:
every column is a directly interpretable summary statistic computed from
that menu's own rows (items or jobs, plus complementarity pairs for
subset). Values are saved raw and unstandardized; standardization is a
concern for the K-center/facility-location baselines that consume this
file later, not for generation.

Row order always follows each bank's own bank_menu_index (the same order
menus.csv itself is written in), recorded explicitly via menu_index so
downstream consumers never have to re-derive it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from rulereveal.schemas import SCHEDULING_EMBEDDING_COLUMNS, SUBSET_EMBEDDING_COLUMNS


def _pair_concentration(labels: pd.Series) -> float:
    """Fraction of unordered pairs (of rows) that share a label.

    0 if fewer than two rows. Computed via value_counts (sum of C(count, 2)
    per label, divided by C(n, 2)) rather than iterating pairs directly, so
    it stays cheap even for larger menus.
    """
    n = len(labels)
    if n < 2:
        return 0.0
    counts = labels.value_counts()
    same_label_pairs = int((counts * (counts - 1) // 2).sum())
    total_pairs = n * (n - 1) // 2
    return same_label_pairs / total_pairs


def _stats(values: np.ndarray) -> tuple[float, float, float, float]:
    """(mean, population std [ddof=0], min, max) for a nonempty numeric array."""
    return (
        float(values.mean()),
        float(values.std(ddof=0)),
        float(values.min()),
        float(values.max()),
    )


def compute_subset_menu_embeddings(
    menus_df: pd.DataFrame, items_df: pd.DataFrame, comps_df: pd.DataFrame
) -> pd.DataFrame:
    """Compute one embedding row per subset menu, in menus_df's own order.

    menus_df/items_df/comps_df must already be one bank's published CSVs
    (candidate only, by convention of the caller). Returns a DataFrame with
    exactly SUBSET_EMBEDDING_COLUMNS, one row per menu in menus_df.
    """
    ordered_menus = menus_df.sort_values("bank_menu_index", kind="mergesort").reset_index(drop=True)
    items_by_menu = {menu_id: group for menu_id, group in items_df.groupby("menu_id")}
    comps_by_menu = {menu_id: group for menu_id, group in comps_df.groupby("menu_id")} if not comps_df.empty else {}

    rows: list[dict] = []
    for menu_index, menu in enumerate(ordered_menus.itertuples()):
        menu_id = menu.menu_id
        item_group = items_by_menu[menu_id]
        reward_mean, reward_std, reward_min, reward_max = _stats(item_group["reward"].to_numpy(dtype=float))
        cost_mean, cost_std, cost_min, cost_max = _stats(item_group["cost"].to_numpy(dtype=float))
        risk_mean, risk_std, risk_min, risk_max = _stats(item_group["risk"].to_numpy(dtype=float))

        comp_group = comps_by_menu.get(menu_id)
        if comp_group is not None and not comp_group.empty:
            bonus = comp_group["bonus"].to_numpy(dtype=float)
            bonus_mean, bonus_std, bonus_min, bonus_max = _stats(bonus)
        else:
            bonus_mean = bonus_std = bonus_min = bonus_max = 0.0

        rows.append(
            {
                "menu_index": menu_index,
                "menu_id": menu_id,
                "num_items": int(menu.num_items),
                "capacity": float(menu.capacity),
                "max_selected": int(menu.max_selected),
                "capacity_per_item": float(menu.capacity) / int(menu.num_items),
                "reward_mean": reward_mean,
                "reward_std": reward_std,
                "reward_min": reward_min,
                "reward_max": reward_max,
                "cost_mean": cost_mean,
                "cost_std": cost_std,
                "cost_min": cost_min,
                "cost_max": cost_max,
                "risk_mean": risk_mean,
                "risk_std": risk_std,
                "risk_min": risk_min,
                "risk_max": risk_max,
                "num_categories": int(menu.num_categories),
                "category_concentration": _pair_concentration(item_group["category"]),
                "num_complementarity_pairs": int(menu.num_complementarity_pairs),
                "complementarity_bonus_mean": bonus_mean,
                "complementarity_bonus_std": bonus_std,
                "complementarity_bonus_min": bonus_min,
                "complementarity_bonus_max": bonus_max,
                "risk_coefficient": float(menu.risk_coefficient),
                "category_overlap_penalty": float(menu.category_overlap_penalty),
            }
        )

    return pd.DataFrame(rows, columns=SUBSET_EMBEDDING_COLUMNS)


def compute_scheduling_menu_embeddings(menus_df: pd.DataFrame, jobs_df: pd.DataFrame) -> pd.DataFrame:
    """Compute one embedding row per scheduling menu, in menus_df's own order.

    Returns a DataFrame with exactly SCHEDULING_EMBEDDING_COLUMNS, one row
    per menu in menus_df.
    """
    ordered_menus = menus_df.sort_values("bank_menu_index", kind="mergesort").reset_index(drop=True)
    jobs_by_menu = {menu_id: group for menu_id, group in jobs_df.groupby("menu_id")}

    rows: list[dict] = []
    for menu_index, menu in enumerate(ordered_menus.itertuples()):
        menu_id = menu.menu_id
        job_group = jobs_by_menu[menu_id]
        reward_mean, reward_std, reward_min, reward_max = _stats(job_group["reward"].to_numpy(dtype=float))
        proc_mean, proc_std, proc_min, proc_max = _stats(job_group["processing_time"].to_numpy(dtype=float))
        deadline_mean, deadline_std, deadline_min, deadline_max = _stats(job_group["deadline"].to_numpy(dtype=float))
        late_mean, late_std, late_min, late_max = _stats(job_group["lateness_penalty"].to_numpy(dtype=float))

        rows.append(
            {
                "menu_index": menu_index,
                "menu_id": menu_id,
                "num_jobs": int(menu.num_jobs),
                "time_capacity": float(menu.time_capacity),
                "max_selected_jobs": int(menu.max_selected_jobs),
                "capacity_per_job": float(menu.time_capacity) / int(menu.num_jobs),
                "reward_mean": reward_mean,
                "reward_std": reward_std,
                "reward_min": reward_min,
                "reward_max": reward_max,
                "processing_time_mean": proc_mean,
                "processing_time_std": proc_std,
                "processing_time_min": proc_min,
                "processing_time_max": proc_max,
                "deadline_mean": deadline_mean,
                "deadline_std": deadline_std,
                "deadline_min": deadline_min,
                "deadline_max": deadline_max,
                "lateness_penalty_mean": late_mean,
                "lateness_penalty_std": late_std,
                "lateness_penalty_min": late_min,
                "lateness_penalty_max": late_max,
                "num_setup_families": int(menu.num_setup_families),
                "setup_family_concentration": _pair_concentration(job_group["setup_family"]),
                "setup_switch_time": float(menu.setup_switch_time),
                "setup_switch_penalty": float(menu.setup_switch_penalty),
                "completion_time_coefficient": float(menu.completion_time_coefficient),
            }
        )

    return pd.DataFrame(rows, columns=SCHEDULING_EMBEDDING_COLUMNS)
