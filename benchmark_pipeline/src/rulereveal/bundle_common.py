"""Shared manifest/checksum/ZIP-writing infrastructure for the three
paper-deliverable bundles (02_main_results, 03_robustness,
04_llm_case_study).

This is the ONE place that knows how to turn a list of already-computed,
already-saved artifact files into a self-describing ZIP: a bundle-specific
manifest.json (schema below), a plain-language README.md, and a
contents.json listing every included file with its checksum -- following
the same io.BytesIO + zipfile.ZIP_DEFLATED pattern already used by
rulereveal.server's download_result_package / download_study_package, so
paper bundles behave identically to those existing, already-tested
downloads.

Nothing here ever recomputes a scientific result. Every function takes
already-materialized file paths (or bytes) and already-computed identity/
provenance values as input -- if a required upstream artifact does not
exist on disk, the caller (rulereveal.bundle_readiness) must have already
reported the bundle as not-ready, and no ZIP is built at all.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rulereveal.generators.common import sha256_of_file

BUNDLE_MANIFEST_SCHEMA_VERSION = "1"

# The paper bundle types, and their exact filenames -- the single place
# these names are spelled, so a bundle type string and its ZIP filename can
# never drift apart.
#
# Numbering follows containment, not chronology. 01-04 are the subject
# bundles; 05 is the cross-cutting content-freeze verification bundle,
# which AUDITS 01-04 and so must come after them; 06 (see
# rulereveal.reproducibility_package) is the outermost container, which
# embeds every bundle below it and must therefore be last. A container that
# did not carry the highest number would tell a reader that 05 contains 06,
# which is backwards.
BUNDLE_FILENAMES = {
    "core_matrices": "01_core_matrices_seed2099.zip",
    "main_results": "02_main_results_seed2099.zip",
    "robustness": "03_robustness_seed2099.zip",
    "llm_case_study": "04_llm_case_study_seed2099.zip",
    "content_freeze_verification": "05_content_freeze_verification_seed2099.zip",
}

# Which reported-number fields each bundle type's manifest.source_fields
# points a reader at, and how that bundle type's uncertainty bars/intervals
# (if any) are actually computed -- both required by the reproducibility
# package spec (Work Packet J9) so a reader never has to reverse-engineer
# either from the raw files alone. Keyed by bundle_type so every
# build_bundle_manifest caller gets the right text for free, without having
# to restate it at each of the ~15 call sites in server.py.
SOURCE_FIELDS_BY_BUNDLE_TYPE: dict[str, list[str]] = {
    "core_matrices": [
        "core_matrices/agent_registry.csv", "core_matrices/reference_agents.csv",
        "core_matrices/<domain>/candidate/actions.csv", "core_matrices/<domain>/candidate/regret.csv",
        "core_matrices/<domain>/{matched,shifted}_deployment/actions.csv",
        "core_matrices/<domain>/{matched,shifted}_deployment/evaluation_deployment_regret.csv",
    ],
    "main_results": [
        "data/figure2_source_data.json:figure2_novelty_rows[*].novelty_score",
        "data/figure2_source_data.json:figure2_risk_coverage_rows[*].{coverage,accepted_mae}",
        "data/table1_source_data.json:per_instance_records",
        "data/threshold_sensitivity.json", "study_manifest.json",
        "<domain>__<deployment_condition>__<distance_type>__graded/{selected_menus,budget_curve,random_repetitions}.csv",
    ],
    "robustness": [
        "bootstrap_summary.json:by_domain_regime[*].repetitions[*]",
        "remaining_baselines.json:baselines[*].objective_normalized_weighted_coverage",
        "runtime_memory.json:component_runtime_seconds", "exact_solver_sweep.json:per_instance_records",
        "cross_regime.json", "theorem_checks.json", "claim_audit.json",
        "score_based_comparisons.json:score_profile_coreset", "scaling_grid.json:compact_main_paper_table,full_grid",
    ],
    "llm_case_study": [
        "llm_repetitions.csv", "llm_repetition_stability.csv",
        "consistency_screening_and_final_evaluation.json", "model_prompt_registry.csv",
    ],
    "content_freeze_verification": [
        "score_baseline.csv:mae,median_absolute_error,rmse",
        "distance_specification.csv",
        "bootstrap_stability.csv:objective_ratio_f_boot_over_f_full,jaccard_overlap_with_full_bank_suite",
        "llm_attrition.csv:passed_15pct_stability_rule,final_analysis_included,repeat_pass_available",
        "result_manifest.csv:value,verified_yes_no",
        "figure2_agent_level.csv:novelty,absolute_error,decision_under_calibrated_threshold",
        "diagnostic_radius.csv:epsilon_s,num_signature_classes,num_same_signature_pairs",
        "duplicate_policy_audit.csv:num_agents_matching_a_reference_policy,num_distinct_action_vectors_within_population",
        "llm_sensitivity.md", "content_freeze_summary.md",
    ],
}

UNCERTAINTY_DEFINITION_BY_BUNDLE_TYPE: dict[str, str] = {
    "core_matrices": "No uncertainty quantities are reported in this bundle; it packages raw matrices/registries only.",
    "main_results": (
        "Figure 1's random-baseline band is mean +/- 1 standard error computed across this coordinate's "
        "repetition-level outcome records (see the sibling random_repetitions.csv per graded coordinate). "
        "Figure 2 panel (a) is mean +/- 1 standard error across agents within each origin category (see "
        "figure2_novelty_rows in data/figure2_source_data.json). Figure 2 panel (b) is mean +/- 1 standard error "
        "across accepted agents at each threshold, computed from the same per-agent prediction_error/decision "
        "observation-level records (figure2_novelty_rows), never inferred from an undocumented confidence interval."
    ),
    "robustness": (
        "bootstrap_summary.json reports both the standard error (objective_stability / sqrt(num_repetitions)) and "
        "the empirical 2.5th-97.5th percentile interval of achieved_population_objective across >=500 independent "
        "deployment-menu bootstrap resampling repetitions (see by_domain_regime[*].repetitions for the underlying "
        "per-repetition records). Baseline/runtime/exact-solver figures are single deterministic measurements with "
        "no repetition-level uncertainty."
    ),
    "llm_case_study": (
        "Stability screening reports the repeated-call agreement rate per agent (llm_repetition_stability.csv); "
        "no additional aggregate uncertainty band is computed beyond that per-agent record."
    ),
    "content_freeze_verification": (
        "bootstrap_stability.csv carries one row per bootstrap replicate (500 per coordinate), from which "
        "the summary's median / 95th-percentile distance deviation and median / 5th-percentile objective ratio are "
        "empirical percentiles over those rows -- never a fitted interval. score_baseline.csv reports "
        "point error summaries (MAE, median absolute error, RMSE) over a fixed, enumerated test population with "
        "no resampling, and the accompanying paired per-agent differences in content_freeze_summary.md are "
        "explicitly descriptive: the test population is not treated as an i.i.d. sample and no significance "
        "statement is attached to any comparison in this bundle. diagnostic_radius.csv reports epsilon_s as an "
        "exact maximum over the enumerated same-signature reference pairs of one frozen suite, so it carries no "
        "sampling uncertainty at all; its residual_ambiguity_* columns are an internal consistency check against "
        "budget_curve.csv, not an interval."
    ),
}


@dataclass(frozen=True)
class BundleFile:
    """One file to include in a bundle ZIP.

    arcname: path inside the ZIP (and the "path" recorded in the manifest's
    file list). source_path: where to read the bytes from on disk right
    now (see read_bundle_files -- checksums are always computed from these
    bytes at build time, never trusted from a stale prior record).
    """

    arcname: str
    source_path: Path
    label: str = ""


def read_bundle_files(
    files: list[BundleFile], *, sanitizer=None,
) -> tuple[list[tuple[str, bytes]], list[dict[str, Any]]]:
    """Read every file's bytes NOW (the "verify all recorded checksums
    immediately before serving" step) and build the manifest's file list.

    Returns (contents, file_list): contents is [(arcname, bytes), ...] for
    writing into the ZIP; file_list is [{"path", "sha256", "size_bytes"},
    ...] for the manifest. Raises FileNotFoundError (with the missing
    arcname/source_path named) if any listed file does not exist -- a
    bundle builder must only ever pass files that rulereveal.bundle_readiness
    has already confirmed are present; this is a last-line defensive check,
    not the primary readiness gate.

    sanitizer (rulereveal.path_sanitizer.PathSanitizer), if given, is applied
    to every ``.json`` file's PARSED CONTENT (not just the manifest/README --
    see build_bundle_zip): several packaged Stage-A artifacts (config.json,
    study_manifest.json) legitimately record this machine's absolute
    matrix_run_dir/menu_run_dir at compute time, and those must never leak
    into a downloaded bundle. Re-serialized only when sanitizing actually
    changed something, so a file with no path-shaped content stays
    byte-identical to what is on disk. sha256/size are always computed from
    the (possibly re-serialized) bytes actually written into the ZIP, never
    re-read from disk, so the manifest's checksums always match the archive.
    """
    contents: list[tuple[str, bytes]] = []
    file_list: list[dict[str, Any]] = []
    for f in files:
        if not f.source_path.is_file():
            raise FileNotFoundError(
                f"bundle file {f.arcname!r} is missing on disk (expected at {f.source_path}) -- "
                "this must be caught by bundle readiness before attempting to build a ZIP"
            )
        data = f.source_path.read_bytes()
        if sanitizer is not None and f.arcname.endswith(".json"):
            try:
                parsed = json.loads(data)
            except ValueError:
                parsed = None
            if parsed is not None:
                sanitized = sanitizer.sanitize_value(parsed)
                if sanitized != parsed:
                    data = (json.dumps(sanitized, indent=2, sort_keys=True, default=str) + "\n").encode("utf-8")
        contents.append((f.arcname, data))
        file_list.append({
            "path": f.arcname,
            "sha256": hashlib.sha256(data).hexdigest(),
            "size_bytes": len(data),
        })
    return contents, file_list


def detect_stale_checksums(recorded_file_list: list[dict[str, Any]], files: list[BundleFile]) -> list[str]:
    """Compare a previously-built bundle manifest's recorded per-file sha256
    against freshly-read bytes for the same arcnames.

    Returns a list of human-readable mismatch descriptions (empty if every
    recorded checksum still matches). Used to mark an already-built bundle
    "stale" when an upstream artifact changed after the bundle's manifest
    was written, per the "never silently use the currently active, newest,
    or latest artifact" requirement -- a stale bundle must be regenerated,
    never served as-is.
    """
    recorded_by_path = {row["path"]: row["sha256"] for row in recorded_file_list}
    mismatches = []
    for f in files:
        if not f.source_path.is_file():
            mismatches.append(f"{f.arcname}: file no longer exists on disk")
            continue
        recorded = recorded_by_path.get(f.arcname)
        if recorded is None:
            continue
        actual = sha256_of_file(f.source_path)
        if actual != recorded:
            mismatches.append(f"{f.arcname}: recorded sha256 {recorded[:12]}... no longer matches current file {actual[:12]}...")
    return mismatches


def build_bundle_manifest(
    *,
    bundle_type: str,
    bundle_filename: str,
    run_id: str,
    full_config_hash: str,
    matrix_bundle_id: str | None,
    matrix_bundle_checksums: dict[str, str] | None,
    source_snapshot: str | None,
    analysis_implementation_version: str,
    upstream_ids: dict[str, Any],
    file_list: list[dict[str, Any]],
    data_source: str,
    final_paper_eligible: bool,
    readiness: str,
    blocking_reasons: list[str],
    artifact_class: str,
    official_result: bool,
    analysis_complete: bool,
    demo_ready: bool,
    official_ready: bool,
    paper_eligible: bool,
    execution_id: str | None = None,
    menu_bank_hash: str | None = None,
    agent_registry_hash: str | None = None,
    source_fields: list[str] | None = None,
    uncertainty_definition: str | None = None,
) -> dict[str, Any]:
    """Build the exact manifest schema required by the paper-bundle spec:
    bundle type/schema version, run identity, matrix bundle id/checksums,
    the anonymous source-tree snapshot (never a repository commit id),
    analysis implementation version, every upstream result/
    study/calibration/threshold/test id relevant to this bundle, the full
    file list (each with sha256+size, already computed by
    read_bundle_files), a generation timestamp, data source, final-paper
    eligibility, the readiness decision + reasons that were true at build
    time, and the explicit Official/Demo track this bundle belongs to.

    artifact_class/official_result are ALWAYS explicitly supplied by the
    caller (server.py's official vs demo download endpoints) -- never
    inferred from data_source here, so an official endpoint can never
    accidentally mislabel (or a demo endpoint accidentally omit labeling)
    a bundle. A demo manifest must always read artifact_class="demo",
    official_result=False, final_paper_eligible=False regardless of what
    the underlying core matrix bundle's own data_source happens to be.

    execution_id: the Generate All (or single-bundle regenerate) execution
    that produced this exact ZIP -- distinct from any study_id nested in
    upstream_ids, and distinct across every call, even for an identical
    result. track is always derived from artifact_class ("official" ->
    "official", "demo" -> "demo") -- the two are the identical concept in
    this codebase's Official/Demo split, so track is never a second,
    independently-settable field a caller could accidentally leave stale
    relative to artifact_class. Bundle-specific input provenance
    (deployed-algorithm/LLM input bundle id+sha256, agent-registry
    checksum, result ids) belongs in upstream_ids, which every bundle-
    specific caller already populates with whatever is relevant to that
    bundle type.
    """
    now = datetime.now(timezone.utc).isoformat()
    # menu_bank_hash/agent_registry_hash default to the already-computed,
    # already-verified identity hashes this manifest already carries under
    # other names (full_config_hash IS the content hash of the frozen
    # seed_2099 menu-bank configuration; agent_registry_sha256, when a
    # caller included it in upstream_ids, IS the reference-agent registry's
    # content hash) -- surfaced under the field names the reproducibility-
    # package spec (Work Packet J9/J10) requires, rather than inventing a
    # second, redundant hash computation. A caller may still override either
    # explicitly.
    resolved_menu_bank_hash = menu_bank_hash if menu_bank_hash is not None else full_config_hash
    resolved_agent_registry_hash = (
        agent_registry_hash if agent_registry_hash is not None else upstream_ids.get("agent_registry_sha256")
    )
    resolved_source_fields = source_fields if source_fields is not None else SOURCE_FIELDS_BY_BUNDLE_TYPE.get(bundle_type, [])
    resolved_uncertainty_definition = (
        uncertainty_definition if uncertainty_definition is not None else UNCERTAINTY_DEFINITION_BY_BUNDLE_TYPE.get(bundle_type, "")
    )
    return {
        "bundle_schema_version": BUNDLE_MANIFEST_SCHEMA_VERSION,
        "bundle_type": bundle_type,
        "bundle_filename": bundle_filename,
        "artifact_class": artifact_class,
        "official_result": official_result,
        "track": artifact_class,
        "execution_id": execution_id,
        "run_id": run_id,
        "full_config_hash": full_config_hash,
        "matrix_bundle_id": matrix_bundle_id,
        "matrix_bundle_checksums": matrix_bundle_checksums,
        "source_snapshot": source_snapshot,
        "menu_bank_hash": resolved_menu_bank_hash,
        "agent_registry_hash": resolved_agent_registry_hash,
        "source_fields": resolved_source_fields,
        "uncertainty_definition": resolved_uncertainty_definition,
        "analysis_implementation_version": analysis_implementation_version,
        "upstream_ids": upstream_ids,
        "file_list": file_list,
        "created_at": now,
        "generation_timestamp": now,
        "data_source": data_source,
        "final_paper_eligible": final_paper_eligible,
        # Explicit readiness/eligibility booleans -- the SAME fields the
        # live readiness API already computes (rulereveal.bundle_readiness.
        # evaluate_bundle_readiness / evaluate_demo_bundle_readiness) --
        # mirrored into the packaged manifest itself so a downstream
        # consumer of the ZIP never has to re-derive them from the
        # `readiness` status string alone. For a complete Demo bundle:
        # analysis_complete=True, demo_ready=True, official_ready=False,
        # paper_eligible=False, final_paper_eligible=False, regardless of
        # what the underlying data happens to look like.
        "analysis_complete": analysis_complete,
        "demo_ready": demo_ready,
        "official_ready": official_ready,
        "paper_eligible": paper_eligible,
        "readiness": readiness,
        "blocking_reasons": blocking_reasons,
    }


def build_bundle_zip(
    *,
    manifest: dict[str, Any],
    contents: list[tuple[str, bytes]],
    readme_lines: list[str],
    sanitizer=None,
) -> bytes:
    """Write manifest.json, README.md, contents.json, and every content
    file into an in-memory ZIP (io.BytesIO + zipfile.ZIP_DEFLATED), the
    same pattern used by rulereveal.server's existing download_result_
    package / download_study_package.

    sanitizer (rulereveal.path_sanitizer.PathSanitizer), if given, is
    applied to the manifest dict and README text before writing -- every
    bundle-facing string must be scrubbed of local filesystem paths,
    secrets, and stack traces, per the paper-bundle spec.

    ARCHIVE MEMBER PATHS ARE NEVER SANITIZED. file_list[*]["path"] and
    contents.json's "included" are names of members inside THIS ZIP -- they
    are relative archive paths, not local filesystem paths, and there is
    nothing in them to redact. Passing them through a filesystem redactor
    can only corrupt them, and a corrupted member path no longer resolves
    to the member it names, breaking every path/size/sha256 integrity check
    a consumer runs. They are therefore restored verbatim after the
    manifest is scrubbed, so a manifest path always resolves to exactly one
    included member no matter how the redactor evolves.
    """
    safe_manifest = sanitizer.sanitize_value(manifest) if sanitizer is not None else manifest
    if sanitizer is not None:
        safe_manifest["file_list"] = [
            {**safe_row, "path": row["path"]}
            for safe_row, row in zip(safe_manifest.get("file_list", []), manifest["file_list"])
        ]
    readme_text = "\n".join(readme_lines)
    safe_readme = sanitizer.sanitize_text(readme_text) if sanitizer is not None else readme_text

    # Built from the UNSANITIZED manifest and never itself sanitized, for
    # the same reason.
    safe_contents_json = {
        "bundle_type": manifest["bundle_type"],
        "bundle_filename": manifest["bundle_filename"],
        "included": [row["path"] for row in manifest["file_list"]],
        "file_count": len(manifest["file_list"]),
    }

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for arcname, data in contents:
            zf.writestr(arcname, data)
        zf.writestr("manifest.json", json.dumps(safe_manifest, indent=2, sort_keys=True, default=str))
        zf.writestr("README.md", safe_readme)
        zf.writestr("contents.json", json.dumps(safe_contents_json, indent=2, sort_keys=True))
    return buffer.getvalue()
