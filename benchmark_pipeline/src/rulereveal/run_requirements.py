"""Post-generation structured requirements validator for a published run.

Evaluates an already-generated run's six banks against a set of confirmed
acceptance targets ("the validation profile"), producing a structured
pass/warn/fail checklist rather than raising on the first problem (compare
rulereveal.validation, whose validators raise ValidationError and are used
at generation time to accept/reject individual menus as they are drawn).

This module never reads or depends on configs/*.yaml (the generation
configuration) -- it only reads the already-published run directory, so
editing the active validation profile can never be confused with editing
generation settings, and never touches the run's manifest, checksums, or
configuration hash.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from rulereveal import run_catalog
from rulereveal.oracle import EMPTY_SCHEDULE_ACTION_ID, EMPTY_SUBSET_ACTION_ID
from rulereveal.schemas import BANKS, DOMAINS
from rulereveal.validation import (
    ValidationError,
    validate_complementarity_pairing_subset,
    validate_deployment_pairing_scheduling,
    validate_deployment_pairing_subset,
    validate_global_menu_id_uniqueness,
)

# Domain's canonical empty-oracle-action sentinel -- exact-match only, never
# inferred from a blank/malformed oracle_action_id cell (see
# rulereveal.action_canonicalization.RESERVED_EMPTY_ACTION_IDS).
_EMPTY_ORACLE_ACTION_ID = {"subset": EMPTY_SUBSET_ACTION_ID, "scheduling": EMPTY_SCHEDULE_ACTION_ID}

# The confirmed default targets (see docs/MENU_BANK_DESIGN.md). Editing
# these via the dashboard's "Evaluation targets" editor only changes a
# separate, in-memory/profile-file value passed as `profile_overrides`
# below -- it never rewrites this dict, a run's manifest, or its
# configuration hash.
DEFAULT_VALIDATION_PROFILE: dict[str, Any] = {
    "candidate_menus_per_domain": 500,
    "candidate_standard_menus": 250,
    "candidate_stress_menus": 250,
    "matched_deployment_menus_per_domain": 1000,
    "shifted_deployment_menus_per_domain": 1000,
    "min_feasible_subset_actions": 10,
    "min_feasible_schedules": 20,
    "min_utility_variation": 0.0,
    "oracle_tie_count_threshold": 5,
    "oracle_tie_fraction_threshold": 0.20,
    "max_oracle_action_size_share": 0.60,
    # Confirmed post-generation checks (the senior author, subset stress/shifted
    # risk-range revision). Empirical only -- these depend on the realized
    # oracle-action distribution across a generated run and can never be
    # guaranteed by the configuration alone; see docs/MENU_BANK_DESIGN.md
    # section 4b.
    "min_paired_oracle_action_change_rate": 0.35,
    "max_paired_oracle_action_change_rate": 0.75,
    "min_paired_oracle_size_change_rate": 0.20,
    "max_paired_oracle_size_change_rate": 0.65,
    "max_empty_oracle_share": 0.10,
}

PROFILE_FIELD_LABELS: dict[str, str] = {
    "candidate_menus_per_domain": "Candidate menus per domain",
    "candidate_standard_menus": "Candidate standard menus",
    "candidate_stress_menus": "Candidate stress menus",
    "matched_deployment_menus_per_domain": "Matched deployment menus per domain",
    "shifted_deployment_menus_per_domain": "Shifted deployment menus per domain",
    "min_feasible_subset_actions": "Minimum feasible subset actions",
    "min_feasible_schedules": "Minimum feasible schedules",
    "min_utility_variation": "Minimum utility variation (strictly greater than)",
    "oracle_tie_count_threshold": "Oracle tie count threshold",
    "oracle_tie_fraction_threshold": "Oracle tie fraction threshold",
    "max_oracle_action_size_share": "Maximum oracle-action-size share",
    "min_paired_oracle_action_change_rate": "Minimum paired oracle-action change rate",
    "max_paired_oracle_action_change_rate": "Maximum paired oracle-action change rate",
    "min_paired_oracle_size_change_rate": "Minimum paired oracle-size change rate",
    "max_paired_oracle_size_change_rate": "Maximum paired oracle-size change rate",
    "max_empty_oracle_share": "Maximum empty-oracle share",
}


def resolve_validation_profile(overrides: dict[str, Any] | None) -> dict[str, Any]:
    """Merge user overrides onto the confirmed defaults; unknown keys are ignored."""
    profile = dict(DEFAULT_VALIDATION_PROFILE)
    if overrides:
        for key, value in overrides.items():
            if key in DEFAULT_VALIDATION_PROFILE:
                profile[key] = value
    return profile


def profile_differs_from_defaults(profile: dict[str, Any]) -> dict[str, Any]:
    """Return only the fields where `profile` differs from the confirmed defaults."""
    return {k: v for k, v in profile.items() if DEFAULT_VALIDATION_PROFILE.get(k) != v}


def _check(requirement: str, target: str, actual: str, status: str, explanation: str, domain: str | None = None, bank: str | None = None) -> dict:
    return {
        "requirement": requirement, "target": target, "actual": actual, "status": status,
        "explanation": explanation, "domain": domain, "bank": bank,
    }


def _subset_menu_feasibility_issues(menus_df: pd.DataFrame, items_df: pd.DataFrame) -> list[str]:
    """Dist-independent per-menu structural checks (no config/range access):
    >=2 feasible nonempty subsets, >=1 infeasible combination, >=2
    categories with >=1 same-category pair.
    """
    issues: list[str] = []
    merged = items_df.merge(menus_df[["menu_id", "capacity", "max_selected"]], on="menu_id")
    for menu_id, group in merged.groupby("menu_id"):
        capacity = group["capacity"].iloc[0]
        max_selected = group["max_selected"].iloc[0]
        num_items = len(group)
        feasible_singletons = int((group["cost"] <= capacity).sum())
        if feasible_singletons < 2:
            issues.append(f"menu {menu_id} has fewer than two feasible nonempty subsets")
        if num_items <= max_selected and group["cost"].sum() <= capacity:
            issues.append(f"menu {menu_id} has no infeasible combination")
    for menu_id, group in items_df.groupby("menu_id"):
        cat_counts = group["category"].value_counts()
        if cat_counts.shape[0] < 2:
            issues.append(f"menu {menu_id} has fewer than two categories")
        elif not (cat_counts >= 2).any():
            issues.append(f"menu {menu_id} has no pair of items sharing a category")
    return issues


def _scheduling_menu_feasibility_issues(menus_df: pd.DataFrame, jobs_df: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    merged = jobs_df.merge(menus_df[["menu_id", "time_capacity", "max_selected_jobs"]], on="menu_id")
    for menu_id, group in merged.groupby("menu_id"):
        capacity = group["time_capacity"].iloc[0]
        max_selected_jobs = group["max_selected_jobs"].iloc[0]
        num_jobs = len(group)
        feasible_singletons = int((group["processing_time"] <= capacity).sum())
        if feasible_singletons < 2:
            issues.append(f"menu {menu_id} has fewer than two feasible nonempty schedules")
        cardinality_infeasible = num_jobs > max_selected_jobs
        capacity_infeasible = group["processing_time"].sum() > capacity
        if not (cardinality_infeasible or capacity_infeasible):
            issues.append(f"menu {menu_id} has no infeasible schedule")
    for menu_id, group in jobs_df.groupby("menu_id"):
        family_counts = group["setup_family"].value_counts()
        if family_counts.shape[0] < 2:
            issues.append(f"menu {menu_id} has fewer than two setup families")
        elif not (family_counts >= 2).any():
            issues.append(f"menu {menu_id} has no pair of jobs sharing a setup family")
    return issues


def _paired_oracle_change_stats(matched_summary: pd.DataFrame, shifted_summary: pd.DataFrame) -> dict[str, Any]:
    """Join accepted matched/shifted menu_summary rows on base_menu_id and
    compare canonical oracle action and oracle action size (confirmed
    post-generation checks C.1/C.2).

    Returns a dict with valid_pairs, oracle_action_changed_count/rate,
    oracle_size_changed_count/rate, and pairing_problems -- a nonempty
    pairing_problems means base_menu_id pairing was incomplete or
    ambiguous (duplicate base_menu_id on either side), in which case the
    rates are computed only over the unambiguous common pairs but the
    caller must still fail validation (see evaluate_run_requirements).
    """
    matched_accepted = matched_summary[matched_summary["accepted"].astype(str) == "True"]
    shifted_accepted = shifted_summary[shifted_summary["accepted"].astype(str) == "True"]
    matched_ids = matched_accepted["base_menu_id"]
    shifted_ids = shifted_accepted["base_menu_id"]

    problems: list[str] = []
    matched_dupes = sorted(set(matched_ids[matched_ids.duplicated()]))
    shifted_dupes = sorted(set(shifted_ids[shifted_ids.duplicated()]))
    if matched_dupes:
        problems.append(f"matched_deployment has {len(matched_dupes)} duplicate base_menu_id value(s)")
    if shifted_dupes:
        problems.append(f"shifted_deployment has {len(shifted_dupes)} duplicate base_menu_id value(s)")

    matched_unambiguous = set(matched_ids) - set(matched_dupes)
    shifted_unambiguous = set(shifted_ids) - set(shifted_dupes)
    missing_from_shifted = matched_unambiguous - shifted_unambiguous
    missing_from_matched = shifted_unambiguous - matched_unambiguous
    if missing_from_shifted:
        problems.append(f"{len(missing_from_shifted)} base_menu_id present in matched_deployment but missing from shifted_deployment")
    if missing_from_matched:
        problems.append(f"{len(missing_from_matched)} base_menu_id present in shifted_deployment but missing from matched_deployment")

    common_ids = sorted(matched_unambiguous & shifted_unambiguous)
    matched_indexed = matched_accepted.set_index("base_menu_id")
    shifted_indexed = shifted_accepted.set_index("base_menu_id")

    action_changed = 0
    size_changed = 0
    for base_id in common_ids:
        if matched_indexed.loc[base_id, "oracle_action_id"] != shifted_indexed.loc[base_id, "oracle_action_id"]:
            action_changed += 1
        if int(matched_indexed.loc[base_id, "oracle_action_size"]) != int(shifted_indexed.loc[base_id, "oracle_action_size"]):
            size_changed += 1

    valid_pairs = len(common_ids)
    action_rate = float(action_changed / valid_pairs) if valid_pairs else 0.0
    size_rate = float(size_changed / valid_pairs) if valid_pairs else 0.0
    return {
        "valid_pairs": valid_pairs,
        "oracle_action_changed_count": action_changed, "oracle_action_changed_rate": action_rate,
        "oracle_size_changed_count": size_changed, "oracle_size_changed_rate": size_rate,
        "pairing_problems": problems,
    }


def evaluate_run_requirements(run_dir: str | Path, profile_overrides: dict[str, Any] | None = None) -> dict[str, Any]:
    """Evaluate one published run against the (possibly customized) validation profile.

    Returns:
        {
            "valid": bool,
            "profile": {...},                 # the resolved profile actually used
            "checks": [{"requirement", "target", "actual", "status", "explanation",
                        "domain", "bank"}, ...],
        }

    Never writes to run_dir, never reads configs/*.yaml, never touches the
    run's manifest/checksums/configuration hash -- purely a read-and-report
    operation over the already-published CSVs.
    """
    run_dir = Path(run_dir)
    profile = resolve_validation_profile(profile_overrides)
    checks: list[dict] = []

    def add(*args, **kwargs) -> None:
        checks.append(_check(*args, **kwargs))

    try:
        record = run_catalog.load_and_validate_run_manifest(run_dir)
    except ValidationError as exc:
        add(
            "Manifest, checksums, generator version, schema version, and configuration hash are valid",
            "valid", "invalid", "fail", str(exc),
        )
        return {"valid": False, "profile": profile, "checks": checks}

    add(
        "Manifest, checksums, generator version, schema version, and configuration hash are valid",
        "valid", "valid", "pass",
        "manifest.json parses, its run_id/root_seed/short_config_hash agree with the run's identity, "
        "and every recorded CSV's SHA-256 checksum matches the file on disk.",
    )

    per_bank: dict[tuple[str, str], dict[str, Any]] = {}
    all_menu_ids: list[str] = []
    empty_oracle_rows: list[dict[str, Any]] = []

    for domain in DOMAINS:
        for bank in BANKS:
            bank_dir = run_dir / bank / domain
            menus_df = pd.read_csv(bank_dir / "menus.csv", keep_default_na=False)
            summary_path = bank_dir / "menu_summary.csv"
            summary_df = pd.read_csv(summary_path, keep_default_na=False) if summary_path.exists() else None
            if domain == "subset":
                items_df = pd.read_csv(bank_dir / "items.csv", keep_default_na=False)
                comps_df = pd.read_csv(bank_dir / "complementarities.csv", keep_default_na=False)
                per_bank[(domain, bank)] = {"menus": menus_df, "items": items_df, "comps": comps_df, "summary": summary_df}
            else:
                jobs_df = pd.read_csv(bank_dir / "jobs.csv", keep_default_na=False)
                per_bank[(domain, bank)] = {"menus": menus_df, "jobs": jobs_df, "summary": summary_df}
            all_menu_ids.extend(menus_df["menu_id"].tolist())

            # --- Bank size / composition -------------------------------------------------
            n = len(menus_df)
            if bank == "candidate":
                target = profile["candidate_menus_per_domain"]
                add(
                    "Candidate menu count", str(target), str(n), "pass" if n == target else "fail",
                    f"{domain}/candidate has {n} menus.", domain, bank,
                )
                n_std = int((menus_df["candidate_condition"] == "standard").sum())
                n_stress = int((menus_df["candidate_condition"] == "stress").sum())
                composition_ok = n_std == profile["candidate_standard_menus"] and n_stress == profile["candidate_stress_menus"]
                add(
                    "Candidate composition (standard + stress)",
                    f"{profile['candidate_standard_menus']} standard + {profile['candidate_stress_menus']} stress",
                    f"{n_std} standard + {n_stress} stress", "pass" if composition_ok else "fail",
                    f"{domain}/candidate has {n_std} standard and {n_stress} stress menus.", domain, bank,
                )
            elif bank == "matched_deployment":
                target = profile["matched_deployment_menus_per_domain"]
                add("Matched deployment menu count", str(target), str(n), "pass" if n == target else "fail", f"{domain}/matched_deployment has {n} menus.", domain, bank)
            else:
                target = profile["shifted_deployment_menus_per_domain"]
                add("Shifted deployment menu count", str(target), str(n), "pass" if n == target else "fail", f"{domain}/shifted_deployment has {n} menus.", domain, bank)

            # --- Menu-summary-derived checks (feasibility, utility, ties, size share) ----
            if summary_df is not None and len(summary_df):
                accepted_mask = summary_df["accepted"].astype(str) == "True"
                accepted = summary_df[accepted_mask]
                if len(accepted):
                    feasible_counts = pd.to_numeric(accepted["feasible_action_count"], errors="coerce")
                    min_feasible = feasible_counts.min()
                    if domain == "subset":
                        feas_target = profile["min_feasible_subset_actions"]
                        feas_label = "Minimum feasible subset actions"
                    else:
                        feas_target = profile["min_feasible_schedules"]
                        feas_label = "Minimum feasible schedules"
                    add(
                        feas_label, f">= {feas_target}", str(int(min_feasible)), "pass" if min_feasible >= feas_target else "fail",
                        f"Smallest feasible-action count across accepted menus in {domain}/{bank} is {int(min_feasible)}.", domain, bank,
                    )

                    utility_ranges = pd.to_numeric(accepted["utility_range"], errors="coerce")
                    min_range = utility_ranges.min()
                    add(
                        "Utility variation", f"> {profile['min_utility_variation']}", f"{float(min_range):.4f} minimum",
                        "pass" if min_range > profile["min_utility_variation"] else "fail",
                        f"Smallest utility_range across accepted menus in {domain}/{bank}; a zero-range menu would mean every feasible action ties on utility.", domain, bank,
                    )

                    tie_counts = pd.to_numeric(accepted["oracle_tie_count"], errors="coerce")
                    tie_fractions = pd.to_numeric(accepted["oracle_tie_fraction"], errors="coerce")
                    excessive_mask = (tie_counts > profile["oracle_tie_count_threshold"]) & (tie_fractions > profile["oracle_tie_fraction_threshold"])
                    excessive = int(excessive_mask.sum())
                    add(
                        "Excessive oracle ties",
                        f"count > {profile['oracle_tie_count_threshold']} and fraction > {profile['oracle_tie_fraction_threshold']} is unacceptable",
                        f"{excessive} accepted menu(s) exceed both thresholds", "pass" if excessive == 0 else "fail",
                        "An accepted menu exceeding both the tie-count and tie-fraction threshold should have been rejected at generation time.", domain, bank,
                    )

                    size_counts = accepted["oracle_action_size"].value_counts()
                    largest_share = float(size_counts.max() / len(accepted)) if len(accepted) else 0.0
                    add(
                        "Largest oracle-action-size share", f"<= {profile['max_oracle_action_size_share'] * 100:.0f}%",
                        f"{largest_share * 100:.1f}%", "pass" if largest_share <= profile["max_oracle_action_size_share"] else "fail",
                        f"Largest single oracle_action_size accounts for {largest_share * 100:.1f}% of accepted menus in {domain}/{bank} -- "
                        "a strict confirmed target, not merely advisory: a bank exceeding this share is over-concentrated on one "
                        "action size and does not qualify for freezing.", domain, bank,
                    )

                    # --- Empty-oracle share (confirmed post-generation check C.3) ---------
                    empty_id = _EMPTY_ORACLE_ACTION_ID[domain]
                    empty_count = int((accepted["oracle_action_id"] == empty_id).sum())
                    total_menus = len(menus_df)
                    empty_share = float(empty_count / total_menus) if total_menus else 0.0
                    empty_oracle_rows.append({
                        "domain": domain, "bank": bank,
                        "empty_oracle_count": empty_count, "total_menus": total_menus,
                        "share": empty_share, "required_max_share": profile["max_empty_oracle_share"],
                        "status": "pass" if empty_share <= profile["max_empty_oracle_share"] else "fail",
                    })
                    add(
                        "Empty-oracle share", f"<= {profile['max_empty_oracle_share'] * 100:.0f}%",
                        f"{empty_share * 100:.1f}% ({empty_count}/{total_menus})",
                        "pass" if empty_share <= profile["max_empty_oracle_share"] else "fail",
                        f"{empty_count} of {total_menus} menus in {domain}/{bank} have canonical oracle action "
                        f"exactly {empty_id!r} (empirical, post-generation only -- exact-match sentinel, never "
                        "inferred from a blank or malformed cell).", domain, bank,
                    )

            # --- Per-menu structural requirements -----------------------------------------
            if domain == "subset":
                issues = _subset_menu_feasibility_issues(menus_df, per_bank[(domain, bank)]["items"])
            else:
                issues = _scheduling_menu_feasibility_issues(menus_df, per_bank[(domain, bank)]["jobs"])
            add(
                "Every accepted menu passes its per-menu requirements", "no violations", f"{len(issues)} violation(s)",
                "pass" if not issues else "fail",
                "Feasible-singleton, infeasible-combination, and category/setup-family diversity checks." if not issues
                else "; ".join(issues[:5]) + (f" (+{len(issues) - 5} more)" if len(issues) > 5 else ""),
                domain, bank,
            )

            # --- ID uniqueness within this bank --------------------------------------------
            dup = menus_df["menu_id"].duplicated()
            add(
                "IDs are unique within this bank", "no duplicates", f"{int(dup.sum())} duplicate(s)",
                "pass" if not dup.any() else "fail", f"{domain}/{bank} menu_id column has {int(dup.sum())} duplicate value(s).", domain, bank,
            )

            # --- Deterministic ordering/index ----------------------------------------------
            expected_index = list(range(1, n + 1))
            actual_index = menus_df.sort_values("bank_menu_index", kind="mergesort")["bank_menu_index"].tolist()
            ordering_ok = actual_index == expected_index
            add(
                "Deterministic bank_menu_index ordering", "consecutive integers starting at 1", "consecutive" if ordering_ok else "gaps or duplicates found",
                "pass" if ordering_ok else "fail", f"{domain}/{bank}'s bank_menu_index column is {'consecutive' if ordering_ok else 'NOT consecutive'} from 1.", domain, bank,
            )

    # --- Cross-bank checks: global uniqueness, pairing bijection, shift-only, complementarity identity ---
    try:
        validate_global_menu_id_uniqueness(pd.Series(all_menu_ids))
        add("IDs are unique across all six banks", "no duplicates", "no duplicates", "pass", "Every menu_id is globally unique across all six banks.")
    except ValidationError as exc:
        add("IDs are unique across all six banks", "no duplicates", "duplicates found", "fail", str(exc))

    subset_matched = per_bank[("subset", "matched_deployment")]
    subset_shifted = per_bank[("subset", "shifted_deployment")]
    try:
        validate_deployment_pairing_subset(
            subset_matched["menus"], subset_matched["items"], subset_shifted["menus"], subset_shifted["items"], "subset deployment pairing",
        )
        add(
            "Subset matched/shifted pairing is a 1:1 bijection and differs only in risk", "1:1 bijection, only risk differs",
            "consistent", "pass", "Every matched menu pairs with exactly one shifted menu via base_menu_id, and only item risk differs.", "subset", None,
        )
    except ValidationError as exc:
        add("Subset matched/shifted pairing is a 1:1 bijection and differs only in risk", "1:1 bijection, only risk differs", "inconsistent", "fail", str(exc), "subset", None)

    try:
        validate_complementarity_pairing_subset(
            subset_matched["menus"], subset_matched["comps"], subset_shifted["menus"], subset_shifted["comps"], "subset complementarity pairing",
        )
        add(
            "Complementarity pair identities and bonuses are identical across paired subset menus", "identical pairs and bonuses",
            "identical", "pass", "Every complementarity pair and its bonus is the same between a template's matched and shifted subset menu.", "subset", None,
        )
    except ValidationError as exc:
        add(
            "Complementarity pair identities and bonuses are identical across paired subset menus", "identical pairs and bonuses",
            "differs", "fail", str(exc), "subset", None,
        )

    scheduling_matched = per_bank[("scheduling", "matched_deployment")]
    scheduling_shifted = per_bank[("scheduling", "shifted_deployment")]
    try:
        validate_deployment_pairing_scheduling(
            scheduling_matched["menus"], scheduling_matched["jobs"], scheduling_shifted["menus"], scheduling_shifted["jobs"], "scheduling deployment pairing",
        )
        add(
            "Scheduling matched/shifted pairing is a 1:1 bijection and differs only in deadline", "1:1 bijection, only deadline differs",
            "consistent", "pass", "Every matched menu pairs with exactly one shifted menu via base_menu_id, and only job deadline differs.", "scheduling", None,
        )
    except ValidationError as exc:
        add("Scheduling matched/shifted pairing is a 1:1 bijection and differs only in deadline", "1:1 bijection, only deadline differs", "inconsistent", "fail", str(exc), "scheduling", None)

    # --- Paired oracle-action / oracle-size change rate (confirmed post-generation checks C.1/C.2) ---
    paired_deployment_shift: list[dict[str, Any]] = []
    domain_summaries = {
        "subset": (subset_matched["summary"], subset_shifted["summary"]),
        "scheduling": (scheduling_matched["summary"], scheduling_shifted["summary"]),
    }
    for domain, (matched_summary, shifted_summary) in domain_summaries.items():
        if matched_summary is None or shifted_summary is None or not len(matched_summary) or not len(shifted_summary):
            paired_deployment_shift.append({
                "domain": domain, "valid_pairs": 0,
                "oracle_action_changed_count": 0, "oracle_action_changed_rate": 0.0,
                "oracle_size_changed_count": 0, "oracle_size_changed_rate": 0.0,
                "pairing_problems": ["menu_summary.csv is missing or empty for matched_deployment or shifted_deployment"],
                "status": "fail",
            })
            add(
                "Paired oracle-action change rate", "35%-75%", "N/A (menu_summary.csv missing/empty)", "fail",
                f"{domain}: menu_summary.csv missing or empty for matched_deployment or shifted_deployment.", domain, None,
            )
            add(
                "Paired oracle-size change rate", "20%-65%", "N/A (menu_summary.csv missing/empty)", "fail",
                f"{domain}: menu_summary.csv missing or empty for matched_deployment or shifted_deployment.", domain, None,
            )
            continue
        stats = _paired_oracle_change_stats(matched_summary, shifted_summary)
        pairing_ok = not stats["pairing_problems"]
        action_rate = stats["oracle_action_changed_rate"]
        size_rate = stats["oracle_size_changed_rate"]
        action_ok = pairing_ok and profile["min_paired_oracle_action_change_rate"] <= action_rate <= profile["max_paired_oracle_action_change_rate"]
        size_ok = pairing_ok and profile["min_paired_oracle_size_change_rate"] <= size_rate <= profile["max_paired_oracle_size_change_rate"]
        row_status = "pass" if (pairing_ok and action_ok and size_ok) else "fail"
        paired_deployment_shift.append({
            "domain": domain,
            "valid_pairs": stats["valid_pairs"],
            "oracle_action_changed_count": stats["oracle_action_changed_count"],
            "oracle_action_changed_rate": action_rate,
            "oracle_size_changed_count": stats["oracle_size_changed_count"],
            "oracle_size_changed_rate": size_rate,
            "pairing_problems": stats["pairing_problems"],
            "status": row_status,
        })

        pairing_explanation = "; ".join(stats["pairing_problems"]) if stats["pairing_problems"] else (
            f"{stats['valid_pairs']} valid matched/shifted pairs compared by base_menu_id."
        )
        add(
            "Paired oracle-action change rate",
            f"{profile['min_paired_oracle_action_change_rate'] * 100:.0f}%-{profile['max_paired_oracle_action_change_rate'] * 100:.0f}%",
            f"{action_rate * 100:.1f}% ({stats['oracle_action_changed_count']}/{stats['valid_pairs']})" if pairing_ok else "N/A (pairing invalid)",
            "pass" if action_ok else "fail",
            f"Empirical, post-generation only. {pairing_explanation}", domain, None,
        )
        add(
            "Paired oracle-size change rate",
            f"{profile['min_paired_oracle_size_change_rate'] * 100:.0f}%-{profile['max_paired_oracle_size_change_rate'] * 100:.0f}%",
            f"{size_rate * 100:.1f}% ({stats['oracle_size_changed_count']}/{stats['valid_pairs']})" if pairing_ok else "N/A (pairing invalid)",
            "pass" if size_ok else "fail",
            f"Empirical, post-generation only. {pairing_explanation}", domain, None,
        )

    overall_valid = all(c["status"] != "fail" for c in checks)
    return {
        "valid": overall_valid, "profile": profile, "checks": checks,
        "paired_deployment_shift": paired_deployment_shift,
        "empty_oracle_share": empty_oracle_rows,
    }
