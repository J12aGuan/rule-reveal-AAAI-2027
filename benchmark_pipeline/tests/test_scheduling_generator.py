"""Tests for the scheduling generator: constraints, FKs, ranges, counts,
candidate standard/stress split, and paired matched/shifted deployment."""

from __future__ import annotations

from rulereveal.generators.common import GENERATOR_VERSION
from rulereveal.generators.scheduling import (
    generate_candidate_scheduling_bank,
    generate_paired_deployment_scheduling_banks,
)
from rulereveal.validation import compare_distributions
from tests.conftest import SMALL_NUM_MENUS


def _generate_candidate(scheduling_config, seed: int = 2027, num_standard: int = SMALL_NUM_MENUS, num_stress: int = SMALL_NUM_MENUS):
    return generate_candidate_scheduling_bank(
        scheduling_config.candidate_standard, scheduling_config.candidate_stress, num_standard, num_stress, seed,
        GENERATOR_VERSION, scheduling_config.oracle_tie_count_threshold, scheduling_config.oracle_tie_fraction_threshold,
        scheduling_config.min_feasible_actions, scheduling_config.max_generation_attempts_per_menu,
    )


def _generate_deployment(scheduling_config, seed: int = 2027, num_templates: int = SMALL_NUM_MENUS):
    return generate_paired_deployment_scheduling_banks(
        scheduling_config.deployment_template, num_templates, seed, GENERATOR_VERSION,
        scheduling_config.oracle_tie_count_threshold, scheduling_config.oracle_tie_fraction_threshold,
        scheduling_config.min_feasible_actions, scheduling_config.max_generation_attempts_per_menu,
    )


def _check_feasibility_and_ranges(menus_df, jobs_df):
    for _, menu in menus_df.iterrows():
        jobs = jobs_df[jobs_df["menu_id"] == menu["menu_id"]]
        capacity = menu["time_capacity"]
        max_selected_jobs = menu["max_selected_jobs"]
        num_jobs = len(jobs)

        assert (jobs["processing_time"] <= capacity).all()
        assert jobs["job_id"].is_unique
        assert (jobs["processing_time"] <= capacity).sum() >= 2

        cardinality_infeasible = num_jobs > max_selected_jobs
        capacity_infeasible = jobs["processing_time"].sum() > capacity
        assert cardinality_infeasible or capacity_infeasible

        family_counts = jobs["setup_family"].value_counts()
        assert family_counts.shape[0] >= 2
        assert (family_counts >= 2).any()

        assert (jobs["processing_time"] > 0).all()
        assert (jobs["reward"] > 0).all()
        assert (jobs["deadline"] > 0).all()
        assert capacity > 0


# --- Candidate: standard/stress split ---------------------------------------


def test_candidate_bank_has_requested_standard_and_stress_counts(scheduling_config):
    menus_df, _, _, _ = _generate_candidate(scheduling_config, num_standard=4, num_stress=5)
    assert len(menus_df) == 9
    assert menus_df["menu_id"].nunique() == 9
    assert (menus_df["candidate_condition"] == "standard").sum() == 4
    assert (menus_df["candidate_condition"] == "stress").sum() == 5


def test_candidate_menus_have_blank_base_menu_id(scheduling_config):
    menus_df, _, _, _ = _generate_candidate(scheduling_config)
    assert (menus_df["base_menu_id"] == "").all()


def test_candidate_row_counts_match_declared_num_jobs(scheduling_config):
    menus_df, jobs_df, _, _ = _generate_candidate(scheduling_config)
    counts = jobs_df.groupby("menu_id").size()
    for _, row in menus_df.iterrows():
        assert counts[row["menu_id"]] == row["num_jobs"]


def test_candidate_foreign_keys_valid(scheduling_config):
    menus_df, jobs_df, _, _ = _generate_candidate(scheduling_config)
    known_menu_ids = set(menus_df["menu_id"])
    assert set(jobs_df["menu_id"]) <= known_menu_ids
    assert not jobs_df.duplicated(subset=["menu_id", "job_id"]).any()


def test_candidate_constraints_satisfied(scheduling_config):
    menus_df, jobs_df, _, _ = _generate_candidate(scheduling_config)
    _check_feasibility_and_ranges(menus_df, jobs_df)


def test_menu_summary_includes_every_accepted_and_rejected_attempt(scheduling_config):
    menus_df, _, summary_df, _ = _generate_candidate(scheduling_config)
    assert set(summary_df.loc[summary_df["accepted"], "menu_id"]) == set(menus_df["menu_id"])
    assert (summary_df.loc[~summary_df["accepted"], "rejection_reason"] != "").all()


def test_candidate_standard_and_stress_differ_only_in_deadline_range(scheduling_config):
    compare_distributions(
        "candidate_standard", scheduling_config.candidate_standard,
        "candidate_stress", scheduling_config.candidate_stress, allowed_diff_keys={"deadline_range"},
    )
    assert scheduling_config.candidate_standard.deadline_range != scheduling_config.candidate_stress.deadline_range
    assert scheduling_config.candidate_stress.shift_variable == "deadline"


# --- Paired matched/shifted deployment ---------------------------------------


def test_deployment_banks_have_requested_template_count(scheduling_config):
    matched_menus, _, shifted_menus, _, _, _, _ = _generate_deployment(scheduling_config, num_templates=7)
    assert len(matched_menus) == 7
    assert len(shifted_menus) == 7


def test_deployment_menus_share_base_menu_id_pairwise(scheduling_config):
    matched_menus, _, shifted_menus, _, _, _, _ = _generate_deployment(scheduling_config)
    m = matched_menus.sort_values("bank_menu_index")
    s = shifted_menus.sort_values("bank_menu_index")
    assert m["base_menu_id"].tolist() == s["base_menu_id"].tolist()
    assert (m["base_menu_id"] != "").all()
    assert m["base_menu_id"].is_unique


def test_deployment_pair_differs_only_in_deadline(scheduling_config):
    matched_menus, matched_jobs, shifted_menus, shifted_jobs, _, _, _ = _generate_deployment(scheduling_config)
    for menu_field in ("num_jobs", "time_capacity", "max_selected_jobs", "num_setup_families"):
        assert matched_menus.sort_values("bank_menu_index")[menu_field].tolist() == \
            shifted_menus.sort_values("bank_menu_index")[menu_field].tolist()

    m_jobs = matched_jobs.merge(matched_menus[["menu_id", "base_menu_id"]], on="menu_id")
    s_jobs = shifted_jobs.merge(shifted_menus[["menu_id", "base_menu_id"]], on="menu_id")
    merged = m_jobs.merge(s_jobs, on=["base_menu_id", "job_id"], suffixes=("_m", "_s"))
    assert len(merged) == len(m_jobs)
    for field_name in ("reward", "processing_time", "setup_family", "lateness_penalty"):
        assert (merged[f"{field_name}_m"] == merged[f"{field_name}_s"]).all()
    assert (merged["deadline_m"] != merged["deadline_s"]).any()


def test_deployment_deadline_within_configured_ranges(scheduling_config):
    matched_menus, matched_jobs, shifted_menus, shifted_jobs, _, _, _ = _generate_deployment(scheduling_config, num_templates=25)
    dt = scheduling_config.deployment_template
    assert matched_jobs["deadline"].min() >= dt.matched_deadline_range[0]
    assert matched_jobs["deadline"].max() <= dt.matched_deadline_range[1]
    assert shifted_jobs["deadline"].min() >= dt.shifted_deadline_range[0]
    assert shifted_jobs["deadline"].max() <= dt.shifted_deadline_range[1]


def test_deployment_menus_have_blank_candidate_condition(scheduling_config):
    matched_menus, _, shifted_menus, _, _, _, _ = _generate_deployment(scheduling_config)
    assert (matched_menus["candidate_condition"] == "").all()
    assert (shifted_menus["candidate_condition"] == "").all()


def test_deployment_summary_covers_both_banks(scheduling_config):
    matched_menus, _, shifted_menus, _, summary_df, _, _ = _generate_deployment(scheduling_config)
    accepted = summary_df[summary_df["accepted"]]
    assert set(accepted.loc[accepted["bank"] == "matched_deployment", "menu_id"]) == set(matched_menus["menu_id"])
    assert set(accepted.loc[accepted["bank"] == "shifted_deployment", "menu_id"]) == set(shifted_menus["menu_id"])
