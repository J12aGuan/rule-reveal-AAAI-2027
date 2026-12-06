"""Canonical exporter for 03_robustness_seed2099.zip.

Depends on valid, externally-sourced core matrices and completed
reference analyses -- NEVER on LLM call outputs (see rulereveal.
bundle_readiness.BUNDLE_DEPENDENCIES["robustness"]). This module supplies
Robustness-specific required components; actual file assembly from real
saved artifacts is wired in alongside the other two bundles' server
integration (rulereveal.bundle_readiness / server.py), since building the
ZIP itself never recomputes anything -- it only packages already-computed
outputs from rulereveal.bootstrap_deployment, .cross_regime_analysis,
.exact_selection, .theorem_checks, and .claim_audit.
"""

from __future__ import annotations

import json
from pathlib import Path

from rulereveal.bundle_readiness import RequiredComponent
from rulereveal.cross_regime_analysis import (
    CANONICAL_CROSS_REGIME_FILENAME,
    CROSS_REGIME_REQUIRED_FIELDS,
    cross_regime_filename,
)
from rulereveal.demo_bundle_export import ROBUSTNESS_PRIMARY_COORDINATES

# Which artifact's "regimes_covered" list a coordinate-completeness check
# applies to -- an artifact is complete only once every domain/deployment_
# condition/distance_type coordinate in ROBUSTNESS_PRIMARY_COORDINATES
# appears in that field (never merely once the 4 action-distance
# coordinates are present). See build_robustness_files's bootstrap_by_
# domain_regime / baselines_by_domain_regime, whose keys populate this
# same field.
_COORDINATE_COMPLETE_ARTIFACTS = ("bootstrap_demo_summary.json", "remaining_baselines_demo.json")


# Source of Truth Section 10 enumerates what 03_robustness_seed2099.zip must
# contain. Each entry maps a required component to the persisted artifact
# that carries it and, where the artifact bundles several components, the
# exact field that must be present. A component is NEVER satisfied merely
# because the file exists -- an empty or truncated artifact fails the same
# way a missing one does.
#
# Keyed by the Demo track's historical "_demo"-suffixed filenames (kept
# exactly as before -- every existing Demo-path caller/test keeps working
# unmodified). See ROBUSTNESS_ARTIFACT_REQUIREMENTS_FOR_TRACK for the
# Official track's clean-named equivalent, derived from this same spec so
# the two can never drift apart.
ROBUSTNESS_ARTIFACT_REQUIREMENTS: dict[str, dict[str, object]] = {
    "bootstrap_demo_summary.json": {
        "components": ("deployment-bank bootstrap outputs", "objective stability",
                       "selected-set overlap and menu-selection frequencies", "pair-distance variation"),
        "required_fields": ("num_repetitions", "objective_stability", "mean_jaccard_overlap_with_full_sample",
                            "menu_selection_frequency", "max_pairwise_distance_error"),
    },
    # The canonical cross-regime artifact -- the SAME file 02_main_results
    # reads (see rulereveal.cross_regime_analysis.load_canonical_cross_regime).
    CANONICAL_CROSS_REGIME_FILENAME: {
        "components": ("cross-regime (wrong-weight) analysis",),
        "required_fields": CROSS_REGIME_REQUIRED_FIELDS,
    },
    "exact_solver_demo_sweep.json": {
        "components": ("exact-selection solver checks (Table 1 sweep)",),
        "required_fields": ("num_instances", "min_greedy_to_exact_ratio", "mismatches"),
    },
    "remaining_baselines_demo.json": {
        "components": ("remaining baselines (K-center, facility location, max-regret)",),
        "required_fields": ("baselines", "rulereveal_reference"),
    },
    "runtime_memory_demo.json": {
        "components": ("runtime and memory results",),
        "required_fields": ("total_runtime_seconds", "peak_memory_bytes", "measurement"),
    },
    "theorem_checks_demo.json": {
        "components": ("theorem/construction computational checks",),
        "required_fields": ("score_equivalence", "pairwise_characterization", "concentration_bound",
                            "empirical_robustness_guarantee", "conditional_out_of_library_bound"),
    },
    "claim_audit_demo.json": {
        "components": ("robustness claim audit",),
        "required_fields": (),
    },
}

# Every file the Demo robustness bundle packages (claim_audit_demo.html and
# robustness_summary_demo.html are both pure renderings of already-required
# JSON artifacts, so neither carries its own separate readiness component).
# score_based_comparisons_demo.json/scaling_grid_demo.json (Work Packet
# J4/J6) are always packaged too, but are NOT added to
# ROBUSTNESS_ARTIFACT_REQUIREMENTS -- they never gate bundle readiness,
# since the other five components above were the pre-existing readiness
# contract and this is additive.
ROBUSTNESS_DEMO_FILES: tuple[str, ...] = tuple(ROBUSTNESS_ARTIFACT_REQUIREMENTS) + (
    "claim_audit_demo.html", "robustness_summary_demo.html",
    "score_based_comparisons_demo.json", "scaling_grid_demo.json",
    "scaling_grid_table_demo.png", "scaling_grid_table_demo.pdf", "scaling_grid_table_demo.svg", "scaling_grid_table_demo.html",
    "bootstrap_table_demo.png", "bootstrap_table_demo.pdf", "bootstrap_table_demo.svg", "bootstrap_table_demo.html",
    "baselines_table_demo.png", "baselines_table_demo.pdf", "baselines_table_demo.svg", "baselines_table_demo.html",
)

# Demo-suffixed filename -> Official (clean) filename. The Official track is
# real, paper-eligible evidence and must never carry the Demo track's
# "_demo" naming; the cross-regime entry deliberately goes through
# cross_regime_filename so this map can never drift from the ONE canonical
# cross-regime filename resolver.
_DEMO_TO_OFFICIAL_FILENAME: dict[str, str] = {
    "bootstrap_demo_summary.json": "bootstrap_summary.json",
    CANONICAL_CROSS_REGIME_FILENAME: cross_regime_filename(official=True),
    "exact_solver_demo_sweep.json": "exact_solver_sweep.json",
    "remaining_baselines_demo.json": "remaining_baselines.json",
    "runtime_memory_demo.json": "runtime_memory.json",
    "theorem_checks_demo.json": "theorem_checks.json",
    "claim_audit_demo.json": "claim_audit.json",
    "claim_audit_demo.html": "claim_audit.html",
    "robustness_summary_demo.html": "robustness_summary.html",
    # Work Packet J4/J6 additions -- same Demo/Official naming convention.
    "score_based_comparisons_demo.json": "score_based_comparisons.json",
    "scaling_grid_demo.json": "scaling_grid.json",
    "scaling_grid_table_demo.png": "scaling_grid_table.png",
    "scaling_grid_table_demo.pdf": "scaling_grid_table.pdf",
    "scaling_grid_table_demo.svg": "scaling_grid_table.svg",
    "scaling_grid_table_demo.html": "scaling_grid_table.html",
    "bootstrap_table_demo.png": "bootstrap_table.png",
    "bootstrap_table_demo.pdf": "bootstrap_table.pdf",
    "bootstrap_table_demo.svg": "bootstrap_table.svg",
    "bootstrap_table_demo.html": "bootstrap_table.html",
    "baselines_table_demo.png": "baselines_table.png",
    "baselines_table_demo.pdf": "baselines_table.pdf",
    "baselines_table_demo.svg": "baselines_table.svg",
    "baselines_table_demo.html": "baselines_table.html",
}


def robustness_filename_for_track(demo_filename: str, *, official: bool) -> str:
    """Translate one of the Demo track's historical filenames into the
    filename the requested track actually uses. official=False returns
    demo_filename unchanged; official=True returns its clean-named
    counterpart. The single source of truth for the Demo<->Official
    filename mapping (_DEMO_TO_OFFICIAL_FILENAME above) -- never
    reconstructed ad hoc (e.g. by stripping "_demo" with a regex, which
    would silently mishandle robustness_summary_demo.html's positioned
    suffix or a future filename that doesn't follow the pattern).
    """
    if not official:
        return demo_filename
    return _DEMO_TO_OFFICIAL_FILENAME[demo_filename]


# Official-track requirements: identical components/required_fields as
# ROBUSTNESS_ARTIFACT_REQUIREMENTS, keyed by the clean Official filename --
# built FROM that dict (via robustness_filename_for_track) so the two can
# never independently drift on components or required fields, only on the
# filename itself.
ROBUSTNESS_ARTIFACT_REQUIREMENTS_OFFICIAL: dict[str, dict[str, object]] = {
    robustness_filename_for_track(demo_name, official=True): spec
    for demo_name, spec in ROBUSTNESS_ARTIFACT_REQUIREMENTS.items()
}

# Every file the Official robustness bundle packages -- the clean-named
# counterpart of ROBUSTNESS_DEMO_FILES.
ROBUSTNESS_OFFICIAL_FILES: tuple[str, ...] = tuple(
    robustness_filename_for_track(f, official=True) for f in ROBUSTNESS_DEMO_FILES
)


def robustness_artifact_requirements(*, official: bool = False) -> dict[str, dict[str, object]]:
    """The artifact-requirement spec for one track, keyed by that track's
    own actual filenames. official=False (default) returns
    ROBUSTNESS_ARTIFACT_REQUIREMENTS unchanged."""
    return ROBUSTNESS_ARTIFACT_REQUIREMENTS_OFFICIAL if official else ROBUSTNESS_ARTIFACT_REQUIREMENTS


def robustness_files_for_track(*, official: bool = False) -> tuple[str, ...]:
    """Every file that track's robustness bundle packages. official=False
    (default) returns ROBUSTNESS_DEMO_FILES unchanged."""
    return ROBUSTNESS_OFFICIAL_FILES if official else ROBUSTNESS_DEMO_FILES


def required_robustness_components(
    *,
    bootstrap_available: bool,
    bootstrap_detail: str = "",
    bootstrap_is_paper_run: bool = False,
    cross_regime_available: bool,
    cross_regime_detail: str = "",
    exact_solver_available: bool,
    exact_solver_detail: str = "",
    theorem_checks_available: bool,
    theorem_checks_detail: str = "",
    claim_audit_available: bool,
    claim_audit_detail: str = "",
    remaining_baselines_available: bool = False,
    remaining_baselines_detail: str = "",
    runtime_memory_available: bool = False,
    runtime_memory_detail: str = "",
) -> list[RequiredComponent]:
    """Evaluate every Robustness-specific required component. Each flag
    is supplied by the caller, which owns the underlying computation
    (rulereveal.bootstrap_deployment / .cross_regime_analysis /
    .exact_selection / .theorem_checks / .claim_audit) -- this function
    only aggregates already-known presence/absence into the shared
    RequiredComponent shape rulereveal.bundle_readiness consumes.

    A bootstrap run that exists but is only a smoke-test (bootstrap_
    is_paper_run=False) is still reported as present here (readiness is
    about "has this analysis been run", not "is it the confirmed
    paper-scale run") -- the bundle manifest/README must separately and
    explicitly label a non-paper-run bootstrap as such, per the
    requirement that a paper-run repetition count is never silently
    assumed.
    """
    bootstrap_detail_full = bootstrap_detail
    if bootstrap_available and not bootstrap_is_paper_run:
        bootstrap_detail_full = (bootstrap_detail + "; " if bootstrap_detail else "") + "smoke-test scale only -- not yet a confirmed paper-scale run"

    return [
        RequiredComponent("deployment-bank bootstrap outputs", present=bootstrap_available, detail=bootstrap_detail_full),
        RequiredComponent("cross-regime (wrong-weight) analysis", present=cross_regime_available, detail=cross_regime_detail),
        RequiredComponent("exact-selection solver checks (Table 1 sweep)", present=exact_solver_available, detail=exact_solver_detail),
        RequiredComponent("remaining baselines (K-center, facility location, max-regret)",
                          present=remaining_baselines_available, detail=remaining_baselines_detail),
        RequiredComponent("runtime and memory results", present=runtime_memory_available, detail=runtime_memory_detail),
        RequiredComponent("theorem/construction computational checks", present=theorem_checks_available, detail=theorem_checks_detail),
        RequiredComponent("robustness claim audit", present=claim_audit_available, detail=claim_audit_detail),
    ]


def inspect_robustness_artifacts(analysis_dir, *, official: bool = False) -> dict[str, tuple[bool, str]]:
    """Per-artifact presence AND field-level validity for a built robustness
    analysis directory.

    official=False (default, unchanged from every pre-existing caller)
    inspects the Demo track's "_demo"-suffixed filenames; official=True
    inspects the Official track's clean filenames (see
    robustness_artifact_requirements / robustness_filename_for_track) --
    same components, same required fields, only the filenames differ.

    Returns {filename: (ok, reason)}. An artifact is ok only when the file
    exists, parses as JSON, and carries every field its components depend
    on. This is what stops "the five build categories completed" from
    unlocking a download whose required subcomponents are absent: a build
    that produced a bootstrap file without, say, menu_selection_frequency
    leaves the bundle incomplete rather than ready.
    """
    import json

    coordinate_complete_filenames = {
        robustness_filename_for_track(f, official=official) for f in _COORDINATE_COMPLETE_ARTIFACTS
    }
    out: dict[str, tuple[bool, str]] = {}
    for filename, spec in robustness_artifact_requirements(official=official).items():
        path = analysis_dir / filename
        if not path.is_file():
            out[filename] = (False, f"{filename} has not been built yet")
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            out[filename] = (False, f"{filename} could not be read as JSON ({exc.__class__.__name__})")
            continue
        if isinstance(payload, list):
            out[filename] = ((len(payload) > 0), f"{filename} is empty" if not payload else "")
            continue
        missing = [f for f in spec["required_fields"] if payload.get(f) is None]
        if not missing and filename in coordinate_complete_filenames:
            covered = set(payload.get("regimes_covered") or ())
            missing_coordinates = sorted(set(ROBUSTNESS_PRIMARY_COORDINATES) - covered)
            if missing_coordinates:
                out[filename] = (
                    False,
                    f"{filename} is missing required coordinate(s) (domain/deployment_condition/distance_type): "
                    f"{', '.join(missing_coordinates)}",
                )
                continue
        out[filename] = (not missing, f"{filename} is missing required field(s): {', '.join(missing)}" if missing else "")
    return out


# Work Packet J3: the bootstrap's replicate count is a SETTING, so a bundle
# README must report the count it actually has rather than assert one. The
# Official README previously hard-coded "a SMOKE-TEST repetition count (not
# the paper's own claimed replicate count)"; once the official bootstrap was
# re-run at paper scale that line shipped inside a submission bundle saying
# the opposite of the bootstrap_summary.json packaged beside it.
PAPER_SCALE_BOOTSTRAP_REPLICATES = 500


def bootstrap_scale_readme_lines(analysis_dir: Path, *, official: bool) -> list[str]:
    """README lines describing this run's bootstrap replicate count.

    Derived from the run's own summary file, never asserted. An unreadable or
    empty summary yields a line that names the file to look in rather than a
    guessed scale -- saying nothing is correct here, saying the wrong thing is
    what this function exists to prevent.
    """
    summary_path = analysis_dir / robustness_filename_for_track(
        "bootstrap_demo_summary.json", official=official,
    )
    try:
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return [f"See {summary_path.name} for the deployment-bank bootstrap's replicate count."]
    counts = {
        int(entry.get("num_repetitions") or 0)
        for entry in (payload.get("by_domain_regime") or {}).values()
    }
    if not counts:
        return [f"See {summary_path.name} for the deployment-bank bootstrap's replicate count."]
    described = str(min(counts)) if len(counts) == 1 else f"{min(counts)}-{max(counts)}"
    if min(counts) >= PAPER_SCALE_BOOTSTRAP_REPLICATES and bool(payload.get("final_paper_eligible")):
        return [
            f"The deployment-bank bootstrap ran {described} replicates per coordinate, at or above the",
            f"paper-scale minimum of {PAPER_SCALE_BOOTSTRAP_REPLICATES} -- see {summary_path.name}'s 'note' field.",
        ]
    return [
        f"The deployment-bank bootstrap ran {described} replicates per coordinate, BELOW the paper-scale",
        f"minimum of {PAPER_SCALE_BOOTSTRAP_REPLICATES}, so it is a smoke-test count and not the paper's own",
        f"claimed replicate count -- see {summary_path.name}'s 'note' field.",
    ]


_OFFICIAL_TO_DEMO_FILENAME: dict[str, str] = {
    official: demo for demo, official in _DEMO_TO_OFFICIAL_FILENAME.items()
}


def robustness_filename_from_official(official_filename: str, *, official: bool) -> str:
    """Inverse of robustness_filename_for_track.

    Callers that know an artifact by its clean Official name (the name the
    manuscript and the audit refer to) use this to find it on whichever track
    they are reading. A filename with no Demo counterpart is returned
    unchanged, so shared artifacts need no entry.
    """
    if official:
        return official_filename
    return _OFFICIAL_TO_DEMO_FILENAME.get(official_filename, official_filename)
