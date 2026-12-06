"""Tests for the subset-selection generator: constraints, FKs, ranges, counts,
candidate standard/stress split, and paired matched/shifted deployment."""

from __future__ import annotations

import itertools

from rulereveal.generators.common import GENERATOR_VERSION
from rulereveal.generators.subset import (
    generate_candidate_subset_bank,
    generate_paired_deployment_subset_banks,
)
from rulereveal.validation import compare_distributions
from tests.conftest import SMALL_NUM_MENUS


def _generate_candidate(subset_config, seed: int = 2027, num_standard: int = SMALL_NUM_MENUS, num_stress: int = SMALL_NUM_MENUS):
    return generate_candidate_subset_bank(
        subset_config.candidate_standard, subset_config.candidate_stress, num_standard, num_stress, seed,
        GENERATOR_VERSION, subset_config.oracle_tie_count_threshold, subset_config.oracle_tie_fraction_threshold,
        subset_config.min_feasible_actions, subset_config.max_generation_attempts_per_menu,
    )


def _generate_deployment(subset_config, seed: int = 2027, num_templates: int = SMALL_NUM_MENUS):
    return generate_paired_deployment_subset_banks(
        subset_config.deployment_template, num_templates, seed, GENERATOR_VERSION,
        subset_config.oracle_tie_count_threshold, subset_config.oracle_tie_fraction_threshold,
        subset_config.min_feasible_actions, subset_config.max_generation_attempts_per_menu,
    )


def _check_feasibility_and_ranges(menus_df, items_df):
    for _, menu in menus_df.iterrows():
        items = items_df[items_df["menu_id"] == menu["menu_id"]]
        capacity = menu["capacity"]
        max_selected = menu["max_selected"]
        num_items = len(items)

        assert (items["cost"] <= capacity).all()
        assert items["item_id"].is_unique
        assert (items["cost"] <= capacity).sum() >= 2

        cardinality_infeasible = num_items > max_selected
        capacity_infeasible = any(
            items["cost"].iloc[list(combo)].sum() > capacity
            for size in range(1, min(num_items, max_selected) + 1)
            for combo in itertools.combinations(range(num_items), size)
        )
        assert cardinality_infeasible or capacity_infeasible

        cat_counts = items["category"].value_counts()
        assert cat_counts.shape[0] >= 2
        assert (cat_counts >= 2).any()

        assert (items["risk"] >= 0).all()
        assert (items["risk"] <= 1).all()
        assert (items["cost"] > 0).all()
        assert (items["reward"] > 0).all()


# --- Candidate: standard/stress split ---------------------------------------


def test_candidate_bank_has_requested_standard_and_stress_counts(subset_config):
    menus_df, _, _, summary_df, _ = _generate_candidate(subset_config, num_standard=4, num_stress=5)
    assert len(menus_df) == 9
    assert menus_df["menu_id"].nunique() == 9
    assert (menus_df["candidate_condition"] == "standard").sum() == 4
    assert (menus_df["candidate_condition"] == "stress").sum() == 5


def test_candidate_menus_have_blank_base_menu_id(subset_config):
    menus_df, _, _, _, _ = _generate_candidate(subset_config)
    assert (menus_df["base_menu_id"] == "").all()


def test_candidate_row_counts_match_declared_num_items(subset_config):
    menus_df, items_df, _, _, _ = _generate_candidate(subset_config)
    counts = items_df.groupby("menu_id").size()
    for _, row in menus_df.iterrows():
        assert counts[row["menu_id"]] == row["num_items"]


def test_candidate_foreign_keys_valid(subset_config):
    menus_df, items_df, comps_df, _, _ = _generate_candidate(subset_config)
    known_menu_ids = set(menus_df["menu_id"])
    assert set(items_df["menu_id"]) <= known_menu_ids
    assert set(comps_df["menu_id"]) <= known_menu_ids

    items_by_menu = items_df.groupby("menu_id")["item_id"].apply(set)
    for _, row in comps_df.iterrows():
        valid_items = items_by_menu[row["menu_id"]]
        assert row["item_id_1"] in valid_items
        assert row["item_id_2"] in valid_items


def test_candidate_constraints_satisfied(subset_config):
    menus_df, items_df, _, _, _ = _generate_candidate(subset_config)
    _check_feasibility_and_ranges(menus_df, items_df)


def test_candidate_complementarity_pairs_unique_and_canonical(subset_config):
    menus_df, _, comps_df, _, _ = _generate_candidate(subset_config)
    assert (comps_df["item_id_1"] < comps_df["item_id_2"]).all()
    assert not comps_df.duplicated(subset=["menu_id", "item_id_1", "item_id_2"]).any()

    counts = comps_df.groupby("menu_id").size()
    for menu_id in menus_df["menu_id"]:
        n = counts.get(menu_id, 0)
        assert 1 <= n <= 3


def test_menu_summary_includes_every_accepted_and_rejected_attempt(subset_config):
    menus_df, _, _, summary_df, _ = _generate_candidate(subset_config)
    assert set(summary_df.loc[summary_df["accepted"], "menu_id"]) == set(menus_df["menu_id"])
    assert (summary_df.loc[~summary_df["accepted"], "rejection_reason"] != "").all()


def test_candidate_standard_and_stress_differ_only_in_risk_range(subset_config):
    compare_distributions(
        "candidate_standard", subset_config.candidate_standard,
        "candidate_stress", subset_config.candidate_stress, allowed_diff_keys={"risk_range"},
    )
    assert subset_config.candidate_standard.risk_range != subset_config.candidate_stress.risk_range
    assert subset_config.candidate_stress.shift_variable == "risk"


# --- Paired matched/shifted deployment ---------------------------------------


def test_deployment_banks_have_requested_template_count(subset_config):
    matched_menus, _, _, shifted_menus, _, _, summary_df, _, _ = _generate_deployment(subset_config, num_templates=7)
    assert len(matched_menus) == 7
    assert len(shifted_menus) == 7


def test_deployment_menus_share_base_menu_id_pairwise(subset_config):
    matched_menus, _, _, shifted_menus, _, _, _, _, _ = _generate_deployment(subset_config)
    m = matched_menus.sort_values("bank_menu_index")
    s = shifted_menus.sort_values("bank_menu_index")
    assert m["base_menu_id"].tolist() == s["base_menu_id"].tolist()
    assert (m["base_menu_id"] != "").all()
    assert m["base_menu_id"].is_unique


def test_deployment_pair_differs_only_in_risk(subset_config):
    matched_menus, matched_items, _, shifted_menus, shifted_items, _, _, _, _ = _generate_deployment(subset_config)
    for menu_field in ("num_items", "capacity", "max_selected", "num_categories", "num_complementarity_pairs"):
        assert matched_menus.sort_values("bank_menu_index")[menu_field].tolist() == \
            shifted_menus.sort_values("bank_menu_index")[menu_field].tolist()

    m_items = matched_items.merge(matched_menus[["menu_id", "base_menu_id"]], on="menu_id")
    s_items = shifted_items.merge(shifted_menus[["menu_id", "base_menu_id"]], on="menu_id")
    merged = m_items.merge(s_items, on=["base_menu_id", "item_id"], suffixes=("_m", "_s"))
    assert len(merged) == len(m_items)
    for field_name in ("reward", "cost", "category"):
        assert (merged[f"{field_name}_m"] == merged[f"{field_name}_s"]).all()
    assert (merged["risk_m"] != merged["risk_s"]).any()


def test_deployment_risk_within_configured_ranges(subset_config):
    matched_menus, matched_items, _, shifted_menus, shifted_items, _, _, _, _ = _generate_deployment(subset_config, num_templates=25)
    dt = subset_config.deployment_template
    assert matched_items["risk"].min() >= dt.matched_risk_range[0] - 0.01
    assert matched_items["risk"].max() <= dt.matched_risk_range[1] + 0.01
    assert shifted_items["risk"].min() >= dt.shifted_risk_range[0] - 0.01
    assert shifted_items["risk"].max() <= dt.shifted_risk_range[1] + 0.01


def test_deployment_menus_have_blank_candidate_condition(subset_config):
    matched_menus, _, _, shifted_menus, _, _, _, _, _ = _generate_deployment(subset_config)
    assert (matched_menus["candidate_condition"] == "").all()
    assert (shifted_menus["candidate_condition"] == "").all()


def test_deployment_summary_covers_both_banks(subset_config):
    matched_menus, _, _, shifted_menus, _, _, summary_df, _, _ = _generate_deployment(subset_config)
    accepted = summary_df[summary_df["accepted"]]
    assert set(accepted.loc[accepted["bank"] == "matched_deployment", "menu_id"]) == set(matched_menus["menu_id"])
    assert set(accepted.loc[accepted["bank"] == "shifted_deployment", "menu_id"]) == set(shifted_menus["menu_id"])
