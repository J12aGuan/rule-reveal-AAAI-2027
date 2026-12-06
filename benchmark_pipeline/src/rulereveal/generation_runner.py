"""Menu-bank generation: reusable, in-process entry point.

Extracted from scripts/generate_menu_banks.py so the exact same generation
path can be called from a background job (the dashboard's Generate tab; see
rulereveal.server) as well as from the CLI script, the way
rulereveal.j6.run_experiment is called both from scripts/run_experiment.py
and from the dashboard's "Run RuleReveal Analysis" job. The CLI script
remains a thin wrapper around generate_run() (see scripts/generate_menu_banks.py).

generate_run() reports coarse progress via an optional `on_stage` callback
and supports cooperative cancellation via an optional `cancel_check`,
checked only before the atomic generate-and-publish step begins (nothing is
written to disk before that point, so a cancellation here never leaves a
partial run -- mirroring rulereveal.j6.run_experiment's between-methods
cancellation discipline, at the coarser granularity this single atomic
publish allows).
"""

from __future__ import annotations

import dataclasses
import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Callable

import pandas as pd
import yaml

from rulereveal import run_catalog
from rulereveal.generation_validation import validate_generation_config
from rulereveal.generators.common import GENERATOR_VERSION, sha256_of_config, sha256_of_file, write_csv_deterministic
from rulereveal.generators.scheduling import (
    generate_candidate_scheduling_bank,
    generate_paired_deployment_scheduling_banks,
)
from rulereveal.generators.subset import generate_candidate_subset_bank, generate_paired_deployment_subset_banks
from rulereveal.menu_embeddings import compute_scheduling_menu_embeddings, compute_subset_menu_embeddings
from rulereveal.path_sanitizer import PathSanitizer
from rulereveal.pdf_report import render_saved_pregeneration_validation_pdf
from rulereveal.run_identity import RUN_SCHEMA_VERSION, build_run_id, compute_config_hash
from rulereveal.run_pregeneration_identity import (
    DETAILED_VALIDATION_FILENAME,
    DETAILED_VALIDATION_PDF_FILENAME,
    PREGENERATION_ARTIFACT_SCHEMA_VERSION,
    RESOLVED_CONFIG_FILENAME,
    build_pregeneration_artifacts_manifest_entry,
)
from rulereveal.schemas import BANKS, SCHEDULING_EMBEDDING_COLUMNS, SUBSET_EMBEDDING_COLUMNS, SchedulingConfig, SubsetConfig
from rulereveal.validation import (
    ValidationError,
    compare_distributions,
    validate_deployment_pairing_scheduling,
    validate_deployment_pairing_subset,
    validate_global_menu_id_uniqueness,
    validate_menu_embeddings,
    validate_menu_summary,
    validate_scheduling_bank,
    validate_subset_bank,
)
from rulereveal.visualization import RunContext, generate_experiment_setup_page, generate_preview_index, generate_run_previews

import shutil
from datetime import datetime, timezone


class GenerationCancelled(Exception):
    """Raised when cancel_check() reports cancellation before generation
    begins writing anything. Never raised once _generate_and_publish_run's
    atomic write phase has started.
    """


def load_subset_config(path: Path) -> SubsetConfig:
    with open(path, "r", encoding="utf-8") as handle:
        return SubsetConfig.from_dict(yaml.safe_load(handle))


def load_scheduling_config(path: Path) -> SchedulingConfig:
    with open(path, "r", encoding="utf-8") as handle:
        return SchedulingConfig.from_dict(yaml.safe_load(handle))


def check_config_parity(subset_cfg: SubsetConfig, scheduling_cfg: SchedulingConfig) -> None:
    """Verify the shift-only-variable invariant across candidate_standard vs
    candidate_stress, and candidate_standard vs deployment_template (whose
    shared fields must match candidate_standard field-for-field, and whose
    matched/shifted risk or deadline ranges must match candidate_standard's
    / candidate_stress's own range respectively).
    """
    compare_distributions(
        "subset/candidate_standard", subset_cfg.candidate_standard,
        "subset/candidate_stress", subset_cfg.candidate_stress, allowed_diff_keys={"risk_range"},
    )
    compare_distributions(
        "scheduling/candidate_standard", scheduling_cfg.candidate_standard,
        "scheduling/candidate_stress", scheduling_cfg.candidate_stress, allowed_diff_keys={"deadline_range"},
    )

    st, dt = subset_cfg.candidate_standard, subset_cfg.deployment_template
    ss = subset_cfg.candidate_stress
    subset_shared_fields = [
        "items_per_menu", "reward_range", "cost_range", "capacity_range", "max_selected",
        "number_of_categories", "complementarity_pairs_per_menu", "complementarity_bonus_range",
        "risk_coefficient", "category_overlap_penalty",
    ]
    mismatches = [f for f in subset_shared_fields if getattr(st, f) != getattr(dt, f)]
    if mismatches:
        raise ValidationError(f"subset/candidate_standard vs subset/deployment_template: unexpected differences: {mismatches}")
    if dt.matched_risk_range != st.risk_range:
        raise ValidationError("subset/deployment_template matched_risk_range must equal candidate_standard risk_range")
    if dt.shifted_risk_range != ss.risk_range:
        raise ValidationError("subset/deployment_template shifted_risk_range must equal candidate_stress risk_range")

    sct, sdt = scheduling_cfg.candidate_standard, scheduling_cfg.deployment_template
    scs = scheduling_cfg.candidate_stress
    scheduling_shared_fields = [
        "jobs_per_menu", "reward_range", "processing_time_range", "lateness_penalty_range",
        "time_capacity_range", "max_selected_jobs", "number_of_setup_families", "setup_switch_time",
        "setup_switch_penalty", "completion_time_coefficient",
    ]
    mismatches = [f for f in scheduling_shared_fields if getattr(sct, f) != getattr(sdt, f)]
    if mismatches:
        raise ValidationError(f"scheduling/candidate_standard vs scheduling/deployment_template: unexpected differences: {mismatches}")
    if sdt.matched_deadline_range != sct.deadline_range:
        raise ValidationError("scheduling/deployment_template matched_deadline_range must equal candidate_standard deadline_range")
    if sdt.shifted_deadline_range != scs.deadline_range:
        raise ValidationError("scheduling/deployment_template shifted_deadline_range must equal candidate_stress deadline_range")


def _manifest_summary_lines(manifest: dict) -> list[str]:
    lines = []
    for bank in BANKS:
        b = manifest["banks"]["subset"][bank]
        lines.append(f"subset/{bank}: {b['num_menus']} menus, {b['num_item_rows']} items, {b['num_complementarity_rows']} complementarity pairs")
    for bank in BANKS:
        b = manifest["banks"]["scheduling"][bank]
        lines.append(f"scheduling/{bank}: {b['num_menus']} menus, {b['num_job_rows']} jobs")
    return lines


def _deployment_as_subset_distribution(subset_cfg: SubsetConfig, bank: str):
    dt = subset_cfg.deployment_template
    risk_range = dt.matched_risk_range if bank == "matched_deployment" else dt.shifted_risk_range
    return replace(
        subset_cfg.candidate_standard, risk_range=risk_range,
        shift_variable="none" if bank == "matched_deployment" else "risk",
    )


def _deployment_as_scheduling_distribution(scheduling_cfg: SchedulingConfig, bank: str):
    dt = scheduling_cfg.deployment_template
    deadline_range = dt.matched_deadline_range if bank == "matched_deployment" else dt.shifted_deadline_range
    return replace(
        scheduling_cfg.candidate_standard, deadline_range=deadline_range,
        shift_variable="none" if bank == "matched_deployment" else "deadline",
    )


def _bank_distribution_dict(domain: str, bank: str, subset_cfg: SubsetConfig, scheduling_cfg: SchedulingConfig) -> dict:
    if domain == "subset":
        if bank == "candidate":
            return {"standard": subset_cfg.candidate_standard.to_comparable_dict(), "stress": subset_cfg.candidate_stress.to_comparable_dict()}
        return _deployment_as_subset_distribution(subset_cfg, bank).to_comparable_dict()
    if bank == "candidate":
        return {"standard": scheduling_cfg.candidate_standard.to_comparable_dict(), "stress": scheduling_cfg.candidate_stress.to_comparable_dict()}
    return _deployment_as_scheduling_distribution(scheduling_cfg, bank).to_comparable_dict()


def _bank_shift_variable(domain: str, bank: str) -> str:
    if bank == "candidate":
        return "mixed (standard=none, stress=" + ("risk" if domain == "subset" else "deadline") + ")"
    if bank == "matched_deployment":
        return "none"
    return "risk" if domain == "subset" else "deadline"


def _validate_candidate_subset_ranges(menus_df, items_df, comps_df, subset_cfg: SubsetConfig, bank: str, expected_num_menus: int) -> None:
    for condition, dist in (("standard", subset_cfg.candidate_standard), ("stress", subset_cfg.candidate_stress)):
        sub_menus = menus_df[menus_df["candidate_condition"] == condition]
        sub_items = items_df[items_df["menu_id"].isin(sub_menus["menu_id"])]
        sub_comps = comps_df[comps_df["menu_id"].isin(sub_menus["menu_id"])]
        validate_subset_bank(sub_menus, sub_items, sub_comps, dist, f"{bank}/{condition}", len(sub_menus))
    if len(menus_df) != expected_num_menus:
        raise ValidationError(f"subset/{bank}: expected {expected_num_menus} menus, found {len(menus_df)}")


def _validate_candidate_scheduling_ranges(menus_df, jobs_df, scheduling_cfg: SchedulingConfig, bank: str, expected_num_menus: int) -> None:
    for condition, dist in (("standard", scheduling_cfg.candidate_standard), ("stress", scheduling_cfg.candidate_stress)):
        sub_menus = menus_df[menus_df["candidate_condition"] == condition]
        sub_jobs = jobs_df[jobs_df["menu_id"].isin(sub_menus["menu_id"])]
        validate_scheduling_bank(sub_menus, sub_jobs, dist, f"{bank}/{condition}", len(sub_menus))
    if len(menus_df) != expected_num_menus:
        raise ValidationError(f"scheduling/{bank}: expected {expected_num_menus} menus, found {len(menus_df)}")


def validate_existing_run(run_dir: Path, subset_cfg: SubsetConfig, scheduling_cfg: SchedulingConfig) -> run_catalog.RunRecord:
    """Deep-validate an already-published run before reusing it."""
    record = run_catalog.load_and_validate_run_manifest(run_dir)

    subset_menus: dict[str, pd.DataFrame] = {}
    subset_items: dict[str, pd.DataFrame] = {}
    for bank in BANKS:
        bank_dir = run_dir / bank / "subset"
        menus_df = pd.read_csv(bank_dir / "menus.csv", keep_default_na=False)
        items_df = pd.read_csv(bank_dir / "items.csv")
        comps_df = pd.read_csv(bank_dir / "complementarities.csv")
        summary_df = pd.read_csv(bank_dir / "menu_summary.csv", keep_default_na=False)
        expected_num_menus = record.manifest["banks"]["subset"][bank]["num_menus"]
        if bank == "candidate":
            _validate_candidate_subset_ranges(menus_df, items_df, comps_df, subset_cfg, bank, expected_num_menus)
        else:
            validate_subset_bank(menus_df, items_df, comps_df, _deployment_as_subset_distribution(subset_cfg, bank), bank, expected_num_menus)
        validate_menu_summary(summary_df, menus_df, bank, f"subset/{bank} menu_summary.csv")
        subset_menus[bank] = menus_df
        subset_items[bank] = items_df
        if bank == "candidate":
            embeddings_path = bank_dir / "menu_embeddings.csv"
            if not embeddings_path.exists():
                raise ValidationError(f"subset/candidate is missing menu_embeddings.csv at {embeddings_path}")
            embeddings_df = pd.read_csv(embeddings_path)
            validate_menu_embeddings(menus_df, embeddings_df, SUBSET_EMBEDDING_COLUMNS, "subset/candidate embeddings")

    validate_deployment_pairing_subset(
        subset_menus["matched_deployment"], subset_items["matched_deployment"],
        subset_menus["shifted_deployment"], subset_items["shifted_deployment"], "subset deployment pairing",
    )

    scheduling_menus: dict[str, pd.DataFrame] = {}
    scheduling_jobs: dict[str, pd.DataFrame] = {}
    for bank in BANKS:
        bank_dir = run_dir / bank / "scheduling"
        menus_df = pd.read_csv(bank_dir / "menus.csv", keep_default_na=False)
        jobs_df = pd.read_csv(bank_dir / "jobs.csv")
        summary_df = pd.read_csv(bank_dir / "menu_summary.csv", keep_default_na=False)
        expected_num_menus = record.manifest["banks"]["scheduling"][bank]["num_menus"]
        if bank == "candidate":
            _validate_candidate_scheduling_ranges(menus_df, jobs_df, scheduling_cfg, bank, expected_num_menus)
        else:
            validate_scheduling_bank(menus_df, jobs_df, _deployment_as_scheduling_distribution(scheduling_cfg, bank), bank, expected_num_menus)
        validate_menu_summary(summary_df, menus_df, bank, f"scheduling/{bank} menu_summary.csv")
        scheduling_menus[bank] = menus_df
        scheduling_jobs[bank] = jobs_df
        if bank == "candidate":
            embeddings_path = bank_dir / "menu_embeddings.csv"
            if not embeddings_path.exists():
                raise ValidationError(f"scheduling/candidate is missing menu_embeddings.csv at {embeddings_path}")
            embeddings_df = pd.read_csv(embeddings_path)
            validate_menu_embeddings(menus_df, embeddings_df, SCHEDULING_EMBEDDING_COLUMNS, "scheduling/candidate embeddings")

    validate_deployment_pairing_scheduling(
        scheduling_menus["matched_deployment"], scheduling_jobs["matched_deployment"],
        scheduling_menus["shifted_deployment"], scheduling_jobs["shifted_deployment"], "scheduling deployment pairing",
    )

    return record


def _write_pregeneration_artifacts(
    tmp_dir: Path, run_id: str, root_seed: int, full_config_hash: str,
    subset_cfg: SubsetConfig, scheduling_cfg: SchedulingConfig,
    subset_config_path: Path, scheduling_config_path: Path,
) -> dict:
    """Save this run's own immutable pre-generation validation artifacts
    (see rulereveal.run_pregeneration_identity's module docstring) into
    tmp_dir, and return the manifest["pregeneration_artifacts"] entry
    recording their SHA-256 checksums. Called only from
    _generate_and_publish_run's atomic write phase -- these files are
    published (or not) exactly like every bank CSV and manifest.json
    itself, via the same tmp_dir -> run_dir rename, so they can never
    exist without the run they describe (or vice versa).

    Calls validate_generation_config() one more time here purely to
    capture its *exact* detailed-checklist output as a permanent,
    immutable record for this run -- never a second, independently
    re-derived computation (generate_run() already called the same
    function once, before generation started, to gate whether generation
    proceeds at all; this is that same check, persisted).
    """
    validation = validate_generation_config(subset_config_path, scheduling_config_path, root_seed, runs_root=None)

    # Repo-root-relative sanitization only -- these files are permanent,
    # so any local absolute path a check's explanation happens to embed
    # (see rulereveal.generation_validation._load_yaml) must never be
    # baked into disk. Uses the same rulereveal.path_sanitizer.PathSanitizer
    # the dashboard server applies at its own API/PDF boundary; applying it
    # once here, at write time, means every future read of these files is
    # already clean, with no further transform needed to trust them.
    repo_root = Path(subset_config_path).resolve().parent.parent
    sanitizer = PathSanitizer(repo_root=repo_root)
    sanitized_validation = sanitizer.sanitize_value(validation)

    resolved_config = sanitizer.sanitize_value({
        "schema_version": PREGENERATION_ARTIFACT_SCHEMA_VERSION,
        "generator_version": GENERATOR_VERSION,
        "root_seed": root_seed,
        "full_config_hash": full_config_hash,
        "subset": dataclasses.asdict(subset_cfg),
        "scheduling": dataclasses.asdict(scheduling_cfg),
    })

    (tmp_dir / RESOLVED_CONFIG_FILENAME).write_text(
        json.dumps(resolved_config, indent=2, sort_keys=True), encoding="utf-8",
    )
    (tmp_dir / DETAILED_VALIDATION_FILENAME).write_text(
        json.dumps(sanitized_validation, indent=2, sort_keys=True), encoding="utf-8",
    )
    pdf_bytes = render_saved_pregeneration_validation_pdf(sanitized_validation, root_seed, run_id)
    (tmp_dir / DETAILED_VALIDATION_PDF_FILENAME).write_bytes(pdf_bytes)

    return build_pregeneration_artifacts_manifest_entry(tmp_dir)


def _generate_and_publish_run(
    runs_root: Path, run_id: str, full_config_hash: str, short_config_hash: str,
    subset_cfg: SubsetConfig, scheduling_cfg: SchedulingConfig, root_seed: int,
    num_menus_override: int | None, subset_config_path: Path, scheduling_config_path: Path,
) -> tuple[dict, list[str], bool]:
    run_dir = runs_root / run_id
    tmp_dir = runs_root / f".tmp-{run_id}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)

    if num_menus_override is not None:
        n_standard = n_stress = n_templates = num_menus_override
    else:
        n_standard, n_stress = subset_cfg.candidate_standard_menus, subset_cfg.candidate_stress_menus
        n_templates = subset_cfg.deployment_templates
        sched_n_standard, sched_n_stress = scheduling_cfg.candidate_standard_menus, scheduling_cfg.candidate_stress_menus
        sched_n_templates = scheduling_cfg.deployment_templates
    if num_menus_override is not None:
        sched_n_standard = sched_n_stress = sched_n_templates = num_menus_override

    is_sample = (
        n_standard != subset_cfg.candidate_standard_menus
        or n_stress != subset_cfg.candidate_stress_menus
        or n_templates != subset_cfg.deployment_templates
    )

    try:
        (
            subset_cand_menus, subset_cand_items, subset_cand_comps, subset_cand_summary, subset_cand_seed,
        ) = generate_candidate_subset_bank(
            subset_cfg.candidate_standard, subset_cfg.candidate_stress, n_standard, n_stress, root_seed,
            GENERATOR_VERSION, subset_cfg.oracle_tie_count_threshold, subset_cfg.oracle_tie_fraction_threshold,
            subset_cfg.min_feasible_actions, subset_cfg.max_generation_attempts_per_menu,
        )
        (
            subset_matched_menus, subset_matched_items, subset_matched_comps,
            subset_shifted_menus, subset_shifted_items, subset_shifted_comps,
            subset_deploy_summary, subset_matched_seed, subset_shifted_seed,
        ) = generate_paired_deployment_subset_banks(
            subset_cfg.deployment_template, n_templates, root_seed, GENERATOR_VERSION,
            subset_cfg.oracle_tie_count_threshold, subset_cfg.oracle_tie_fraction_threshold,
            subset_cfg.min_feasible_actions, subset_cfg.max_generation_attempts_per_menu,
        )
        (
            sched_cand_menus, sched_cand_jobs, sched_cand_summary, sched_cand_seed,
        ) = generate_candidate_scheduling_bank(
            scheduling_cfg.candidate_standard, scheduling_cfg.candidate_stress, sched_n_standard, sched_n_stress,
            root_seed, GENERATOR_VERSION, scheduling_cfg.oracle_tie_count_threshold,
            scheduling_cfg.oracle_tie_fraction_threshold, scheduling_cfg.min_feasible_actions,
            scheduling_cfg.max_generation_attempts_per_menu,
        )
        (
            sched_matched_menus, sched_matched_jobs, sched_shifted_menus, sched_shifted_jobs,
            sched_deploy_summary, sched_matched_seed, sched_shifted_seed,
        ) = generate_paired_deployment_scheduling_banks(
            scheduling_cfg.deployment_template, sched_n_templates, root_seed, GENERATOR_VERSION,
            scheduling_cfg.oracle_tie_count_threshold, scheduling_cfg.oracle_tie_fraction_threshold,
            scheduling_cfg.min_feasible_actions, scheduling_cfg.max_generation_attempts_per_menu,
        )

        for df in (subset_cand_summary, subset_deploy_summary, sched_cand_summary, sched_deploy_summary):
            df["configuration_hash"] = full_config_hash

        subset_menus = {"candidate": subset_cand_menus, "matched_deployment": subset_matched_menus, "shifted_deployment": subset_shifted_menus}
        subset_items = {"candidate": subset_cand_items, "matched_deployment": subset_matched_items, "shifted_deployment": subset_shifted_items}
        subset_comps = {"candidate": subset_cand_comps, "matched_deployment": subset_matched_comps, "shifted_deployment": subset_shifted_comps}
        subset_seeds = {"candidate": subset_cand_seed, "matched_deployment": subset_matched_seed, "shifted_deployment": subset_shifted_seed}
        subset_summaries = {
            "candidate": subset_cand_summary,
            "matched_deployment": subset_deploy_summary[subset_deploy_summary["bank"] == "matched_deployment"],
            "shifted_deployment": subset_deploy_summary[subset_deploy_summary["bank"] == "shifted_deployment"],
        }

        sched_menus = {"candidate": sched_cand_menus, "matched_deployment": sched_matched_menus, "shifted_deployment": sched_shifted_menus}
        sched_jobs = {"candidate": sched_cand_jobs, "matched_deployment": sched_matched_jobs, "shifted_deployment": sched_shifted_jobs}
        sched_seeds = {"candidate": sched_cand_seed, "matched_deployment": sched_matched_seed, "shifted_deployment": sched_shifted_seed}
        sched_summaries = {
            "candidate": sched_cand_summary,
            "matched_deployment": sched_deploy_summary[sched_deploy_summary["bank"] == "matched_deployment"],
            "shifted_deployment": sched_deploy_summary[sched_deploy_summary["bank"] == "shifted_deployment"],
        }

        for bank in BANKS:
            if bank == "candidate":
                _validate_candidate_subset_ranges(subset_menus[bank], subset_items[bank], subset_comps[bank], subset_cfg, bank, len(subset_menus[bank]))
                _validate_candidate_scheduling_ranges(sched_menus[bank], sched_jobs[bank], scheduling_cfg, bank, len(sched_menus[bank]))
            else:
                validate_subset_bank(subset_menus[bank], subset_items[bank], subset_comps[bank], _deployment_as_subset_distribution(subset_cfg, bank), bank, len(subset_menus[bank]))
                validate_scheduling_bank(sched_menus[bank], sched_jobs[bank], _deployment_as_scheduling_distribution(scheduling_cfg, bank), bank, len(sched_menus[bank]))
            validate_menu_summary(subset_summaries[bank], subset_menus[bank], bank, f"subset/{bank} menu_summary.csv")
            validate_menu_summary(sched_summaries[bank], sched_menus[bank], bank, f"scheduling/{bank} menu_summary.csv")

        validate_deployment_pairing_subset(subset_matched_menus, subset_matched_items, subset_shifted_menus, subset_shifted_items, "subset deployment pairing")
        validate_deployment_pairing_scheduling(sched_matched_menus, sched_matched_jobs, sched_shifted_menus, sched_shifted_jobs, "scheduling deployment pairing")

        candidate_subset_embeddings_df = compute_subset_menu_embeddings(subset_cand_menus, subset_cand_items, subset_cand_comps)
        validate_menu_embeddings(subset_cand_menus, candidate_subset_embeddings_df, SUBSET_EMBEDDING_COLUMNS, "subset/candidate embeddings")

        candidate_scheduling_embeddings_df = compute_scheduling_menu_embeddings(sched_cand_menus, sched_cand_jobs)
        validate_menu_embeddings(sched_cand_menus, candidate_scheduling_embeddings_df, SCHEDULING_EMBEDDING_COLUMNS, "scheduling/candidate embeddings")

        all_menu_ids = pd.concat(
            [subset_menus[b]["menu_id"] for b in BANKS] + [sched_menus[b]["menu_id"] for b in BANKS], ignore_index=True,
        )
        validate_global_menu_id_uniqueness(all_menu_ids)

        # Freezing is always a separate, explicit, manual action (see
        # rulereveal.server's /api/runs/{run_id}/freeze) -- generation never
        # marks a run "frozen" on its own, even when it hits every
        # confirmed target count. A freshly generated run is "sample" if
        # --num-menus overrode the configured counts, else "generated"
        # (awaiting manual review and an explicit freeze).
        run_status = "sample" if is_sample else "generated"
        manifest: dict = {
            "run_id": run_id,
            "root_seed": root_seed,
            "full_config_hash": full_config_hash,
            "short_config_hash": short_config_hash,
            "generator_version": GENERATOR_VERSION,
            "run_schema_version": RUN_SCHEMA_VERSION,
            "run_status": run_status,
            "generation_timestamp": datetime.now(timezone.utc).isoformat(),
            "config_checksums": {
                str(subset_config_path): sha256_of_config(subset_config_path),
                str(scheduling_config_path): sha256_of_config(scheduling_config_path),
            },
            "banks": {"subset": {}, "scheduling": {}},
        }

        for bank in BANKS:
            bank_dir = tmp_dir / bank / "subset"
            menus_path, items_path, comps_path, summary_path = (
                bank_dir / "menus.csv", bank_dir / "items.csv", bank_dir / "complementarities.csv", bank_dir / "menu_summary.csv",
            )
            write_csv_deterministic(subset_menus[bank], menus_path, ["bank_menu_index"])
            write_csv_deterministic(subset_items[bank], items_path, ["menu_id", "item_index"])
            write_csv_deterministic(subset_comps[bank], comps_path, ["menu_id", "item_id_1", "item_id_2"])
            write_csv_deterministic(subset_summaries[bank], summary_path, ["menu_id"])

            manifest["banks"]["subset"][bank] = {
                "generation_seed": int(subset_seeds[bank]),
                "num_menus": len(subset_menus[bank]),
                "num_item_rows": len(subset_items[bank]),
                "num_complementarity_rows": len(subset_comps[bank]),
                "files": {
                    "menus_csv": f"{bank}/subset/menus.csv", "items_csv": f"{bank}/subset/items.csv",
                    "complementarities_csv": f"{bank}/subset/complementarities.csv", "menu_summary_csv": f"{bank}/subset/menu_summary.csv",
                },
                "checksums": {
                    "menus_csv": sha256_of_file(menus_path), "items_csv": sha256_of_file(items_path),
                    "complementarities_csv": sha256_of_file(comps_path), "menu_summary_csv": sha256_of_file(summary_path),
                },
                "distribution": _bank_distribution_dict("subset", bank, subset_cfg, scheduling_cfg),
                "shift_variable": _bank_shift_variable("subset", bank),
            }
            if bank == "candidate":
                embeddings_path = bank_dir / "menu_embeddings.csv"
                write_csv_deterministic(candidate_subset_embeddings_df, embeddings_path, ["menu_index"])
                manifest["banks"]["subset"][bank]["files"]["menu_embeddings_csv"] = f"{bank}/subset/menu_embeddings.csv"
                manifest["banks"]["subset"][bank]["checksums"]["menu_embeddings_csv"] = sha256_of_file(embeddings_path)
                manifest["banks"]["subset"][bank]["num_standard"] = int((subset_menus[bank]["candidate_condition"] == "standard").sum())
                manifest["banks"]["subset"][bank]["num_stress"] = int((subset_menus[bank]["candidate_condition"] == "stress").sum())

        for bank in BANKS:
            bank_dir = tmp_dir / bank / "scheduling"
            menus_path, jobs_path, summary_path = bank_dir / "menus.csv", bank_dir / "jobs.csv", bank_dir / "menu_summary.csv"
            write_csv_deterministic(sched_menus[bank], menus_path, ["bank_menu_index"])
            write_csv_deterministic(sched_jobs[bank], jobs_path, ["menu_id", "job_index"])
            write_csv_deterministic(sched_summaries[bank], summary_path, ["menu_id"])

            manifest["banks"]["scheduling"][bank] = {
                "generation_seed": int(sched_seeds[bank]),
                "num_menus": len(sched_menus[bank]),
                "num_job_rows": len(sched_jobs[bank]),
                "files": {
                    "menus_csv": f"{bank}/scheduling/menus.csv", "jobs_csv": f"{bank}/scheduling/jobs.csv",
                    "menu_summary_csv": f"{bank}/scheduling/menu_summary.csv",
                },
                "checksums": {
                    "menus_csv": sha256_of_file(menus_path), "jobs_csv": sha256_of_file(jobs_path),
                    "menu_summary_csv": sha256_of_file(summary_path),
                },
                "distribution": _bank_distribution_dict("scheduling", bank, subset_cfg, scheduling_cfg),
                "shift_variable": _bank_shift_variable("scheduling", bank),
            }
            if bank == "candidate":
                embeddings_path = bank_dir / "menu_embeddings.csv"
                write_csv_deterministic(candidate_scheduling_embeddings_df, embeddings_path, ["menu_index"])
                manifest["banks"]["scheduling"][bank]["files"]["menu_embeddings_csv"] = f"{bank}/scheduling/menu_embeddings.csv"
                manifest["banks"]["scheduling"][bank]["checksums"]["menu_embeddings_csv"] = sha256_of_file(embeddings_path)
                manifest["banks"]["scheduling"][bank]["num_standard"] = int((sched_menus[bank]["candidate_condition"] == "standard").sum())
                manifest["banks"]["scheduling"][bank]["num_stress"] = int((sched_menus[bank]["candidate_condition"] == "stress").sum())

        manifest["pregeneration_artifacts"] = _write_pregeneration_artifacts(
            tmp_dir, run_id, root_seed, full_config_hash, subset_cfg, scheduling_cfg,
            subset_config_path, scheduling_config_path,
        )

        manifest_path = tmp_dir / "manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        run_catalog.verify_run_files(tmp_dir, manifest)

        if run_dir.exists():
            shutil.rmtree(run_dir)
        tmp_dir.rename(run_dir)
    except Exception:
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        raise

    return manifest, _manifest_summary_lines(manifest), is_sample


def generate_run(
    subset_config_path: Path,
    scheduling_config_path: Path,
    seed: int,
    output_dir: Path,
    preview_output_dir: Path | None = None,
    num_menus: int | None = None,
    menus_per_preview: int = 5,
    skip_previews: bool = False,
    force: bool = False,
    on_stage: Callable[[str], None] | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> dict[str, Any]:
    """Generate (or reuse) one run and rebuild catalogs/previews.

    force=True is a CLI-only affordance (scripts/generate_menu_banks.py);
    dashboard-triggered generation must never pass force=True -- a
    collision with an existing active run is always reported as an error
    instead (see rulereveal.server's /api/generate-run).

    Returns a result dict: run_id, full_config_hash, short_config_hash,
    run_status, run_dir, manifest, summary_lines, reused (bool),
    catalog_path, and (unless skip_previews) preview_run_dir,
    preview_catalog_path, preview_index_path, experiment_setup_path.
    """

    def stage(name: str) -> None:
        if on_stage is not None:
            on_stage(name)

    stage("loading_config")
    subset_cfg = load_subset_config(subset_config_path)
    scheduling_cfg = load_scheduling_config(scheduling_config_path)

    stage("checking_parity")
    check_config_parity(subset_cfg, scheduling_cfg)

    stage("computing_identity")
    full_config_hash = compute_config_hash(subset_cfg, scheduling_cfg, GENERATOR_VERSION)
    short_config_hash = full_config_hash[:12]
    run_id = build_run_id(seed, full_config_hash)

    runs_root = output_dir / "runs"
    run_dir = runs_root / run_id

    reused = False
    if run_dir.exists():
        if force:
            stage("replacing_existing_run")
        else:
            stage("reusing_existing_run")
            record = validate_existing_run(run_dir, subset_cfg, scheduling_cfg)
            reused = True
            manifest = record.manifest
            summary_lines = [f"(reused) {line}" for line in _manifest_summary_lines(manifest)]
            run_status = manifest.get("run_status", "unknown")

    if not reused:
        if cancel_check is not None and cancel_check():
            raise GenerationCancelled("cancelled before generation began -- nothing was written")
        stage("generating_banks")
        manifest, summary_lines, _is_sample = _generate_and_publish_run(
            runs_root, run_id, full_config_hash, short_config_hash, subset_cfg, scheduling_cfg, seed,
            num_menus, subset_config_path, scheduling_config_path,
        )
        run_status = manifest["run_status"]

    stage("rebuilding_catalog")
    records = run_catalog.discover_runs(runs_root)
    data_catalog = run_catalog.build_data_catalog(records)
    catalog_path = output_dir / "catalog.json"
    run_catalog.write_catalog(data_catalog, catalog_path)

    result: dict[str, Any] = {
        "run_id": run_id, "full_config_hash": full_config_hash, "short_config_hash": short_config_hash,
        "run_status": run_status, "run_dir": run_dir, "manifest": manifest, "summary_lines": summary_lines,
        "reused": reused, "catalog_path": catalog_path,
    }

    if skip_previews or preview_output_dir is None:
        stage("done")
        return result

    stage("rendering_previews")
    preview_run_dir = preview_output_dir / "runs" / run_id
    run_context = RunContext(run_id=run_id, root_seed=seed, short_config_hash=short_config_hash)
    preview_results = generate_run_previews(run_dir, preview_run_dir, menus_per_preview, run_context)
    result["preview_run_dir"] = preview_run_dir
    result["preview_results"] = preview_results

    stage("rebuilding_preview_catalog")
    preview_runs_root = preview_output_dir / "runs"
    preview_catalog = run_catalog.build_preview_catalog(records, preview_runs_root)
    preview_catalog_path = preview_output_dir / "catalog.json"
    run_catalog.write_catalog(preview_catalog, preview_catalog_path)
    index_path = generate_preview_index(preview_output_dir, preview_catalog)
    experiment_setup_path = generate_experiment_setup_page(preview_output_dir, records)

    result["preview_catalog_path"] = preview_catalog_path
    result["preview_index_path"] = index_path
    result["experiment_setup_path"] = experiment_setup_path

    stage("done")
    return result
