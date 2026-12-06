"""Study (batch) orchestration for the primary RuleReveal experiment grid.

A "study" is a server-side batch wrapper around one or more independent,
already-immutable Stage-A results (see rulereveal.j6.run_experiment) plus
their downstream calibration/threshold/test artifacts. This module never
implements a second copy of any scientific computation -- it only builds
the coordinate grid, orchestrates calling the existing content-addressed
j6 functions (run_experiment, compute_expected_result_dir,
ensure_current_format_result, compute_or_get_calibration_analysis,
freeze_threshold, run_test_evaluation) per coordinate, and persists a
manifest describing what happened.

Module boundary: this module imports from rulereveal.j6/.j2_data/
.matrix_upload/.schemas/.path_sanitizer/.validation/.exact_selection, but
NEVER from rulereveal.server -- server.py imports from here, one direction
only, so there is no import cycle. The shared freeze/test-evaluation
orchestration helpers used by both the single-result HTTP endpoints and
the batch freeze-all/run-all-tests actions live here for exactly that
reason (see freeze_threshold_for_result / run_test_evaluation_for_result).
compute_or_get_exact_solver_sweep follows the same pattern for the
Table-1/Bundle-03 shared canonical exact-solver evidence (see its own
docstring): rulereveal.main_results_bundle already imports FROM this
module, so this module reads exact_selection directly (a leaf module with
no rulereveal imports of its own) rather than main_results_bundle, to
avoid a cycle.

Concurrency model (see the module docstring sections below for detail):
  - Manifest writes are single-writer: only the study driver's own
    coordinator loop (and, under the same per-study lock, the
    retry/resume/cancel/freeze-all/run-all-tests entry points) ever call
    save_study_manifest. Coordinate worker threads compute and RETURN a
    CoordinateOutcome; they never touch the manifest file themselves.
  - Two layers prevent two drivers running the same study concurrently:
    an in-process registry (_ACTIVE_STUDY_DRIVERS) and a cross-process
    OS advisory lock (fcntl.flock, POSIX only) tied to an open file
    descriptor -- never a plain create/delete lock file -- so a crashed
    process can never leave a permanently-stuck lock (the kernel releases
    it when the process's file descriptors close, for any reason,
    including a crash).
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import platform
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from rulereveal import exact_selection, j6
from rulereveal.generators.common import sha256_of_file
from rulereveal.j2_data import load_reference_agents_csv, load_rule_reveal_data
from rulereveal.j6 import (
    ANALYSIS_IMPLEMENTATION_VERSION,
    ExperimentCancelled,
    _agent_prior_checksum,
    compute_expected_result_dir,
    compute_or_get_calibration_analysis,
    content_differs_between_result_dirs,
    ensure_current_format_result,
    resolve_agent_priors,
    run_experiment,
)
from rulereveal.matrix_upload import _final_paper_eligibility, derive_bundle_id
from rulereveal.novelty import compute_threshold_sensitivity
from rulereveal.path_sanitizer import PathSanitizer
from rulereveal.schemas import (
    CALIBRATION_SENSITIVITY_TOLERANCES,
    CONFIRMED_CALIBRATION_MAE_TOLERANCE,
    DOMAINS,
    MIN_ACCEPTED_CALIBRATION_COUNT,
)
from rulereveal.validation import ValidationError

try:
    import fcntl
except ImportError:  # Windows: no cross-process advisory-lock layer -- see _acquire_driver_lock
    fcntl = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

DEPLOYMENT_CONDITIONS = ("matched_deployment", "shifted_deployment")
DISTANCE_TYPES = ("action", "regret")
PRIMARY_BUDGET = 8
DOWNSTREAM_PRIMARY_METHOD = "rulereveal_direct"
# Single source of truth for the primary paper-facing selective-prediction /
# novelty-calibration / external-agent-abstention regime -- Figure 2, Table 2,
# and the threshold-sensitivity report. It is matched_deployment (the senior author
# decision, 2026-07), deliberately different from Figure 1's shifted regime.
# main_results_bundle.FIGURE2_TABLE1_DEPLOYMENT_CONDITION re-exports this.
PRIMARY_SELECTIVE_PREDICTION_DEPLOYMENT_CONDITION = "matched_deployment"
STUDY_MAX_CONCURRENT_COORDINATES = 2

_QUEUED_LIKE = ("queued", "running")
_SUCCESS_STATUSES = ("complete", "cached")


# =============================================================================
# Paths
# =============================================================================


@dataclass(frozen=True)
class StudyPaths:
    """The two roots study.py needs -- deliberately not rulereveal.server's
    full ServerPaths dataclass, so this module never depends on server.py.
    """

    studies_root: Path
    results_root: Path


def study_dir(paths: StudyPaths, study_id: str) -> Path:
    return paths.studies_root / study_id


def manifest_path(paths: StudyPaths, study_id: str) -> Path:
    return study_dir(paths, study_id) / "study_manifest.json"


# =============================================================================
# ID validation (path-safety)
# =============================================================================


def is_valid_study_id(value: str) -> bool:
    """True only for a canonical (lowercase, hyphenated) UUID string --
    never a hex-only regex, since a UUID4 contains hyphens and a hex-only
    check would reject every real study_id this module ever generates.
    """
    if not isinstance(value, str):
        return False
    try:
        parsed = uuid.UUID(value)
    except (ValueError, AttributeError, TypeError):
        return False
    return str(parsed) == value


def resolve_study_dir(paths: StudyPaths, study_id: str) -> Path:
    """Validate study_id and resolve it strictly inside paths.studies_root.

    Raises ValueError (never touches the filesystem with an unvalidated
    id) on a malformed id or an attempted escape.
    """
    if not is_valid_study_id(study_id):
        raise ValueError(f"invalid study_id: {study_id!r}")
    root = paths.studies_root.resolve()
    candidate = (paths.studies_root / study_id).resolve()
    try:
        candidate.relative_to(root)
    except ValueError:
        raise ValueError(f"invalid study_id: {study_id!r}") from None
    return candidate


_COORDINATE_FOLDER_RE = re.compile(r"^[A-Za-z0-9_.]+$")


def coordinate_zip_folder(coordinate_id: str) -> str:
    """Map a coordinate_id (always server-constructed from a fixed small
    vocabulary -- domain|deployment|distance|mode[|eps_x.xxxx]) to a
    zip-arcname-safe folder slug. Defense in depth: asserts the result
    contains nothing but the allowed character set rather than assuming
    it, even though coordinate_ids are never client-supplied.
    """
    slug = coordinate_id.replace("|", "__")
    if not _COORDINATE_FOLDER_RE.match(slug):
        raise AssertionError(f"coordinate_id produced an unsafe zip folder name: {coordinate_id!r}")
    return slug


# =============================================================================
# Grid generation
# =============================================================================


def primary_grid_coordinates() -> list[dict]:
    """The 8 primary configurations: 2 domains x 2 deployment conditions x
    2 disagreement measures x graded (continuous) pair weighting, always
    at the confirmed primary budget B=8.
    """
    coords = []
    for domain in DOMAINS:
        for deployment_condition in DEPLOYMENT_CONDITIONS:
            for distance_type in DISTANCE_TYPES:
                coords.append({
                    "domain": domain, "deployment_condition": deployment_condition,
                    "distance_type": distance_type, "mode": "graded", "epsilon": None,
                })
    return coords


def full_grid_coordinates(include_threshold_sensitivity: bool, epsilon: float | None) -> list[dict]:
    """8 primary configurations, or 16 when threshold-weighting sensitivity
    is enabled (the same 8 coordinates re-run with mode="threshold" at one
    shared epsilon). Threshold weighting is optional sensitivity analysis,
    never part of the primary specification -- disabled by default at
    every caller.
    """
    coords = primary_grid_coordinates()
    if not include_threshold_sensitivity:
        return coords
    if epsilon is None:
        raise ValidationError("epsilon is required when threshold-weighting sensitivity is enabled")
    for domain in DOMAINS:
        for deployment_condition in DEPLOYMENT_CONDITIONS:
            for distance_type in DISTANCE_TYPES:
                coords.append({
                    "domain": domain, "deployment_condition": deployment_condition,
                    "distance_type": distance_type, "mode": "threshold", "epsilon": float(epsilon),
                })
    return coords


def coordinate_id_for(coord: dict) -> str:
    cid = f"{coord['domain']}|{coord['deployment_condition']}|{coord['distance_type']}|{coord['mode']}"
    if coord["mode"] == "threshold":
        cid += f"|eps_{float(coord['epsilon']):.4f}"
    return cid


# =============================================================================
# Manifest I/O (atomic)
# =============================================================================


def _atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".tmp-{path.name}"
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, default=str), encoding="utf-8")
    tmp.replace(path)


def save_study_manifest(paths: StudyPaths, manifest: dict) -> None:
    _atomic_write_json(manifest_path(paths, manifest["study_id"]), manifest)


def load_study_manifest(paths: StudyPaths, study_id: str) -> dict:
    p = manifest_path(paths, study_id)
    if not p.is_file():
        raise FileNotFoundError(f"study {study_id!r} not found")
    return json.loads(p.read_text(encoding="utf-8"))


def _read_json_or_empty(path: Path) -> dict:
    if not path.is_file():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}


def list_studies(paths: StudyPaths) -> list[dict]:
    root = paths.studies_root
    if not root.is_dir():
        return []
    out = []
    for child in sorted(root.iterdir()):
        manifest = _read_json_or_empty(child / "study_manifest.json")
        if not manifest:
            continue
        coords = manifest.get("coordinates", {})
        complete_count = sum(1 for c in coords.values() if c.get("status") in _SUCCESS_STATUSES)
        out.append({
            "study_id": manifest.get("study_id", child.name), "execution_id": manifest.get("execution_id"),
            "menu_run_id": manifest.get("menu_run_id"),
            "created_at": manifest.get("created_at"), "completed_at": manifest.get("completed_at"),
            "status": manifest.get("status"), "coordinate_count": len(coords), "complete_count": complete_count,
            "downstream_primary_method": manifest.get("downstream_primary_method"),
            "eligible_for_automatic_selection": manifest.get("eligible_for_automatic_selection", True),
            "ineligibility_reason": manifest.get("ineligibility_reason"),
        })
    return out


def list_studies_for_run(paths: StudyPaths, run_id: str, *, eligible_only: bool = False) -> list[dict]:
    """list_studies filtered to one run_id (menu_run_id), most-recently-
    created first -- the "which studies exist for the run currently
    selected in the dashboard" lookup the Paper Deliverables Official/Demo
    readiness split needs (server.py never guesses a study_id itself; this
    is a pure, explicit filter over already-persisted manifests).

    eligible_only=True additionally drops any study marked ineligible for
    automatic selection (see mark_study_ineligible/expire_studies_for_run)
    -- for any future code path that would otherwise need to guess "the"
    study for a run, so a superseded/expired study can never be picked.
    """
    rows = [row for row in list_studies(paths) if row.get("menu_run_id") == run_id]
    if eligible_only:
        rows = [row for row in rows if row.get("eligible_for_automatic_selection", True)]
    return sorted(rows, key=lambda row: row.get("created_at") or "", reverse=True)


def mark_study_ineligible(paths: StudyPaths, study_id: str, reason: str) -> dict:
    """Mark one study manifest as permanently ineligible for automatic
    selection -- never deletes it (historical results/thresholds/tests it
    produced remain readable by their own content-addressed ids), but
    guarantees list_studies_for_run(..., eligible_only=True) and any future
    "pick a study for this run" helper can never select it implicitly.
    """
    with _study_lock(study_id):
        manifest = load_study_manifest(paths, study_id)
        manifest["eligible_for_automatic_selection"] = False
        manifest["ineligibility_reason"] = reason
        save_study_manifest(paths, manifest)
    return manifest


def expire_superseded_studies_for_run(
    paths: StudyPaths, run_id: str, *, keep_study_id: str, reason: str = "superseded by a fresher Generate All execution",
) -> list[str]:
    """Called once a fresh study for run_id completes: marks every OTHER
    still-eligible study for the same run_id ineligible for automatic
    selection, so a stale prior execution's study can never be an implicit
    fallback for "the" study behind this run again. Returns the study_ids
    it expired. Idempotent -- already-ineligible studies are skipped.
    """
    expired: list[str] = []
    for row in list_studies_for_run(paths, run_id, eligible_only=True):
        study_id = row["study_id"]
        if study_id == keep_study_id:
            continue
        mark_study_ineligible(paths, study_id, reason)
        expired.append(study_id)
    return expired


def matrix_checksums_changed_since_study(study_manifest: dict, matrix_run_dir: Path) -> list[str]:
    """Compare a study's OWN recorded matrix_checksums_by_domain snapshot
    (captured once, at create_study time -- see _compute_matrix_checksums)
    against the currently published matrix bundle at matrix_run_dir.

    This is the bundle-readiness-facing counterpart to the per-coordinate
    staleness check _execute_coordinate already performs lazily at re-run
    time -- exposed here so a GET readiness/manifest/download endpoint can
    report "stale" up front, without ever writing anything or waiting for
    someone to click re-run. Returns human-readable mismatch descriptions,
    one per changed/missing domain+deployment_condition (empty if nothing
    changed since the study was created).
    """
    reasons: list[str] = []
    checksums_by_domain = study_manifest.get("matrix_checksums_by_domain") or {}
    for key, recorded in checksums_by_domain.items():
        if recorded is None:
            continue
        domain, deployment_condition = key.split("|", 1)
        try:
            live = _compute_matrix_checksums(matrix_run_dir, domain, deployment_condition)
        except OSError:
            reasons.append(f"matrix files for {domain}/{deployment_condition} are missing (present when this study was created)")
            continue
        if live != recorded:
            reasons.append(f"matrix bundle for {domain}/{deployment_condition} changed since this study was created")
    return reasons


# =============================================================================
# Study-level status
# =============================================================================


def compute_study_status(coordinates: dict) -> str:
    """Never falsely reports "complete" -- a study with any queued/running
    coordinate is "running"/"queued"; a study whose terminal coordinates
    are a mix of success and failure/blocked/cancelled is
    "partially_complete", never "complete".
    """
    statuses = [c["status"] for c in coordinates.values()]
    if not statuses:
        return "queued"
    if any(s == "running" for s in statuses):
        return "running"
    if any(s == "queued" for s in statuses):
        return "queued"
    unique = set(statuses)
    if unique <= set(_SUCCESS_STATUSES):
        return "complete"
    if unique == {"failed"}:
        return "failed"
    if unique == {"blocked"}:
        return "blocked"
    if unique == {"cancelled"}:
        return "cancelled"
    return "partially_complete"


# =============================================================================
# Study creation
# =============================================================================


def _matrix_checksum_key(domain: str, deployment_condition: str) -> str:
    return f"{domain}|{deployment_condition}"


def _compute_matrix_checksums(matrix_run_dir: Path, domain: str, deployment_condition: str) -> dict[str, str]:
    """The exact four checksums rulereveal.j6.compute_expected_result_dir/
    run_experiment already compute for result identity -- reused, not
    reimplemented, and reused again by _execute_coordinate below to detect
    a matrix bundle that changed after the study snapshot was taken.
    """
    candidate_matrix_dir = matrix_run_dir / domain / "candidate"
    deployment_matrix_dir = matrix_run_dir / domain / deployment_condition
    return {
        "candidate_actions_csv": sha256_of_file(candidate_matrix_dir / "actions.csv"),
        "candidate_regret_csv": sha256_of_file(candidate_matrix_dir / "regret.csv"),
        "deployment_actions_csv": sha256_of_file(deployment_matrix_dir / "actions.csv"),
        "deployment_regret_csv": sha256_of_file(deployment_matrix_dir / "regret.csv"),
    }


def create_study(
    paths: StudyPaths, *, run_id: str, menu_run_dir: Path, matrix_run_dir: Path, full_config_hash: str,
    budget_max: int, methods: list[dict], reference_priors: dict[str, float] | None,
    include_threshold_sensitivity: bool, epsilon: float | None, reuse_cached_results: bool, seed: int = 0,
    execution_id: str | None = None,
) -> dict:
    """Build the grid, snapshot every result-defining input ONCE (spec:
    resuming/retrying must use this saved snapshot, never current live
    state), and persist the initial (all-queued) manifest. Raises
    ValidationError on a bad reference_priors override (same check
    rulereveal.j6.resolve_agent_priors already performs) or missing
    matrix files -- never writes a manifest in that case.
    """
    coords = full_grid_coordinates(include_threshold_sensitivity, epsilon)
    study_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()

    matrix_manifest = _read_json_or_empty(matrix_run_dir / "manifest.json")
    bundle_id = matrix_manifest.get("bundle_id") or derive_bundle_id(matrix_run_dir, run_id, full_config_hash)

    # Missing matrix files for ONE domain/deployment combination must never
    # fail study creation as a whole (spec: mark affected coordinates
    # blocked with a specific reason, don't fail the entire study) -- a
    # None snapshot here simply means _execute_coordinate's own live
    # checksum attempt will also fail and block that coordinate with a
    # clear "matrix files are missing" reason at execution time.
    matrix_checksums_by_key: dict[str, dict[str, str] | None] = {}
    for domain in DOMAINS:
        for deployment_condition in DEPLOYMENT_CONDITIONS:
            key = _matrix_checksum_key(domain, deployment_condition)
            try:
                matrix_checksums_by_key[key] = _compute_matrix_checksums(matrix_run_dir, domain, deployment_condition)
            except OSError:
                matrix_checksums_by_key[key] = None

    reference_agents_path = matrix_run_dir / "reference_agents.csv"
    if not reference_agents_path.is_file():
        raise ValidationError(f"reference_agents.csv is missing for run {run_id!r} -- cannot create a study")
    reference_agents_df = (
        load_reference_agents_csv(reference_agents_path).sort_values("agent_index", kind="mergesort").reset_index(drop=True)
    )
    agent_priors = resolve_agent_priors(reference_agents_df, reference_priors)  # raises ValidationError on mismatch
    prior_checksum = _agent_prior_checksum(reference_agents_df, agent_priors)

    coordinates: dict[str, dict] = {}
    for coord in coords:
        cid = coordinate_id_for(coord)
        coordinates[cid] = {
            **coord, "status": "queued", "result_id": None, "cached": False, "cache_note": None,
            "recomputed_this_execution": False, "execution_id": None, "error": None,
            "started_at": None, "finished_at": None, "coordinate_runtime_seconds": None,
            "rulereveal_direct_runtime_seconds": None, "retries": 0, "retry_history": [],
            "calibration_analysis_id": None, "calibration_status": None, "calibration_reason": None,
            "frozen_threshold_id": None, "threshold_status": None,
            "test_evaluation_id": None, "test_status": None, "test_reason": None,
            "sensitivity_thresholds": None,
        }

    manifest = {
        "study_id": study_id, "execution_id": execution_id, "created_at": now, "completed_at": None, "status": "queued",
        "cancel_requested": False, "eligible_for_automatic_selection": True, "ineligibility_reason": None,
        "menu_run_id": run_id, "menu_run_dir": str(menu_run_dir), "matrix_run_dir": str(matrix_run_dir),
        "full_config_hash": full_config_hash,
        "matrix_bundle_id": bundle_id, "matrix_checksums_by_domain": matrix_checksums_by_key,
        "data_source_by_split": matrix_manifest.get("data_source_by_split"),
        "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
        "budget_max": budget_max, "seed": seed,
        "pair_weighting_schemes": ["graded", "threshold"] if include_threshold_sensitivity else ["graded"],
        "epsilon": float(epsilon) if include_threshold_sensitivity else None,
        "methods": methods, "reference_priors": reference_priors, "prior_checksum": prior_checksum,
        "downstream_primary_method": DOWNSTREAM_PRIMARY_METHOD, "reuse_cached_results": reuse_cached_results,
        "coordinates": coordinates,
    }
    save_study_manifest(paths, manifest)
    return manifest


# =============================================================================
# Coordinate execution (worker-safe: no manifest I/O)
# =============================================================================


@dataclass
class CoordinateOutcome:
    status: str  # cached | complete | failed | blocked | cancelled
    result_id: str | None = None
    cached: bool = False
    cache_note: str | None = None
    recomputed_this_execution: bool = False
    execution_id: str | None = None
    error: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    coordinate_runtime_seconds: float | None = None
    rulereveal_direct_runtime_seconds: float | None = None
    calibration_analysis_id: str | None = None
    calibration_status: str | None = None
    calibration_reason: str | None = None


def _resolve_full_config(
    coordinate: dict, *, menu_run_dir: Path, matrix_run_dir: Path, results_root: Path, budget_max: int,
    methods: list[dict], reference_priors: dict | None, seed: int,
) -> dict:
    """Identical shape to rulereveal.server._resolve_full_config's output
    -- so compute_expected_result_dir/run_experiment need no changes at
    all to serve a batch coordinate.
    """
    return {
        "menu_run_dir": str(menu_run_dir), "matrix_run_dir": str(matrix_run_dir), "output_dir": str(results_root),
        "domain": coordinate["domain"], "deployment_condition": coordinate["deployment_condition"],
        "distance_type": coordinate["distance_type"], "mode": coordinate["mode"], "epsilon": coordinate["epsilon"],
        "budget_max": budget_max, "seed": seed, "methods": methods, "reference_priors": reference_priors,
    }


_CONFIG_JSON_LIVE_SNAPSHOT_KEYS = frozenset({
    "created_at",
    # config.json's own docstring (see j6.run_experiment) explains these are
    # read LIVE from the menu/matrix manifests at compute time, precisely so
    # a historical result keeps showing what it was actually computed
    # against -- they are NOT inputs to the Stage-A content hash
    # (_input_content_hash only checksums actions.csv/regret.csv bytes),
    # so a real, unrelated change to the matrix bundle's own manifest
    # (e.g. a republish that changes agent_registry.csv/bundle_id but
    # leaves actions.csv/regret.csv byte-identical) legitimately changes
    # this field across two genuine computations of the IDENTICAL
    # scientific content -- must never be treated as a scientific mismatch.
    "matrix_provenance_snapshot", "run_status", "generator_version", "full_config_hash",
})


def _diff_stage_a_scientific_content(fresh_dir: Path, existing_dir: Path) -> list[str]:
    """Compare a freshly recomputed Stage-A result directory against the
    existing content-addressed one for the identical identity -- every file
    that reflects real scientific/selection content, excluding files that
    legitimately vary between two separate computations purely due to
    wall-clock/process timing (runtime.json, memory.json, and method_
    summary.csv's own runtime_seconds column), live-read manifest snapshot
    metadata that isn't part of the Stage-A content hash (see
    _CONFIG_JSON_LIVE_SNAPSHOT_KEYS), or the code version at compute time
    (source_snapshot.txt -- the anonymous source-tree checksum, so it
    legitimately differs any time this exact deterministic identity is
    recomputed after an unrelated later change elsewhere in the source
    tree -- never a scientific mismatch. seed.txt, by contrast, is the
    config-derived root_seed and MUST match exactly).
    """
    mismatches = content_differs_between_result_dirs(
        fresh_dir, existing_dir,
        csv_files=("selected_menus.csv", "budget_curve.csv", "selection_trace.csv", "random_repetitions.csv"),
        json_files=("config.json", "validation.json", "provenance.json"),
        ignore_keys=_CONFIG_JSON_LIVE_SNAPSHOT_KEYS,
    )
    fresh_summary, existing_summary = fresh_dir / "method_summary.csv", existing_dir / "method_summary.csv"
    if fresh_summary.is_file() and existing_summary.is_file():
        fresh_df = pd.read_csv(fresh_summary).drop(columns=["runtime_seconds"], errors="ignore")
        existing_df = pd.read_csv(existing_summary).drop(columns=["runtime_seconds"], errors="ignore")
        if not fresh_df.equals(existing_df):
            mismatches.append("method_summary.csv (excluding runtime_seconds) differs between the fresh recompute and the existing result")
    elif fresh_summary.is_file() != existing_summary.is_file():
        mismatches.append("method_summary.csv presence differs between the fresh recompute and the existing result")
    fresh_seed = (fresh_dir / "seed.txt").read_bytes() if (fresh_dir / "seed.txt").is_file() else None
    existing_seed = (existing_dir / "seed.txt").read_bytes() if (existing_dir / "seed.txt").is_file() else None
    if fresh_seed != existing_seed:
        mismatches.append("seed.txt differs between the fresh recompute and the existing result")
    return mismatches


def _promote_live_coordinate_artifacts(scratch_dir: Path, existing_dir: Path) -> None:
    """After a fresh recompute is verified byte-for-byte identical in
    scientific content (see _diff_stage_a_scientific_content) to the
    existing content-addressed result, still refresh the fields/files
    that are legitimately execution-scoped -- wall-clock timing
    (runtime.json/memory.json/method_summary.csv's runtime_seconds), the
    code version at compute time (source_snapshot.txt), and the live-read
    provenance snapshot keys in config.json (_CONFIG_JSON_LIVE_SNAPSHOT_
    KEYS) -- so a genuinely fresh Generate All execution is reflected in
    what gets packaged, instead of silently leaving hours-old timestamps/
    an older code snapshot from a previous execution in place. Never
    touches the scientific-content files themselves (those were just
    proven identical).
    """
    for name in ("runtime.json", "memory.json", "source_snapshot.txt"):
        scratch_file = scratch_dir / name
        if scratch_file.is_file():
            shutil.copy2(scratch_file, existing_dir / name)
    scratch_config_path = scratch_dir / "config.json"
    existing_config_path = existing_dir / "config.json"
    if scratch_config_path.is_file() and existing_config_path.is_file():
        scratch_config = json.loads(scratch_config_path.read_text(encoding="utf-8"))
        existing_config = json.loads(existing_config_path.read_text(encoding="utf-8"))
        for key in _CONFIG_JSON_LIVE_SNAPSHOT_KEYS:
            if key in scratch_config:
                existing_config[key] = scratch_config[key]
        existing_config_path.write_text(
            json.dumps(existing_config, indent=2, sort_keys=True, default=str), encoding="utf-8"
        )
    scratch_summary = scratch_dir / "method_summary.csv"
    existing_summary = existing_dir / "method_summary.csv"
    if scratch_summary.is_file() and existing_summary.is_file():
        scratch_df = pd.read_csv(scratch_summary)
        existing_df = pd.read_csv(existing_summary)
        if "runtime_seconds" in scratch_df.columns and len(scratch_df) == len(existing_df):
            existing_df["runtime_seconds"] = scratch_df["runtime_seconds"]
            existing_df.to_csv(existing_summary, index=False)


def _execute_coordinate(
    coordinate: dict, *, menu_run_dir: Path, matrix_run_dir: Path, results_root: Path, budget_max: int,
    methods: list[dict], reference_priors: dict | None, seed: int, reuse_cached_results: bool,
    matrix_checksums_by_domain: dict[str, dict[str, str]], downstream_primary_method: str,
    cancel_check: Callable[[], bool], execution_id: str | None = None,
) -> CoordinateOutcome:
    """Pure worker function: computes one coordinate and RETURNS the
    outcome. Never opens or writes study_manifest.json (see the module
    docstring's single-writer design) -- safe to run concurrently with
    other coordinates in a thread pool.
    """
    domain = coordinate["domain"]
    deployment_condition = coordinate["deployment_condition"]
    started_at = datetime.now(timezone.utc).isoformat()
    t0 = time.monotonic()

    def _finish(status: str, **kwargs: Any) -> CoordinateOutcome:
        return CoordinateOutcome(
            status=status, started_at=started_at, finished_at=datetime.now(timezone.utc).isoformat(),
            coordinate_runtime_seconds=time.monotonic() - t0, **kwargs,
        )

    try:
        # Snapshot integrity: never silently compute against a matrix
        # bundle that changed (or vanished) after the study was created --
        # block with a precise reason instead (spec: resume/retry must use
        # the saved snapshot, not a subsequently changed live bundle).
        key = _matrix_checksum_key(domain, deployment_condition)
        expected_checksums = matrix_checksums_by_domain.get(key)
        try:
            live_checksums = _compute_matrix_checksums(matrix_run_dir, domain, deployment_condition)
        except OSError:
            return _finish("blocked", error=f"matrix files for {domain}/{deployment_condition} are missing")
        if expected_checksums is not None and live_checksums != expected_checksums:
            return _finish(
                "blocked",
                error=f"matrix bundle for {domain}/{deployment_condition} changed since the study was created",
            )

        full_config = _resolve_full_config(
            coordinate, menu_run_dir=menu_run_dir, matrix_run_dir=matrix_run_dir, results_root=results_root,
            budget_max=budget_max, methods=methods, reference_priors=reference_priors, seed=seed,
        )
        expected_result_dir = compute_expected_result_dir(full_config)
        cached = False
        cache_note = None
        recomputed_this_execution = False
        exists_and_current = expected_result_dir.is_dir() and ensure_current_format_result(expected_result_dir)
        if exists_and_current and reuse_cached_results:
            # An explicit, ad hoc "reuse cached results" request (never
            # used by Generate All / fresh Main Results executions, which
            # always pass reuse_cached_results=False) -- the legitimate
            # fast path for exploratory/manual runs.
            result_dir = expected_result_dir
            cached = True
        elif exists_and_current:
            # A fresh execution (reuse_cached_results=False): the
            # computation must ACTUALLY run again, not merely be assumed
            # identical because the content-addressed identity matches.
            # Recompute into an execution-scoped SCRATCH directory (never
            # the shared, possibly cross-study-referenced expected_result_
            # dir itself -- run_experiment replaces its result directory
            # wholesale, which would destroy any nested calibration/
            # threshold/test artifacts other studies/bundles may already
            # reference by this exact result_id) and verify the freshly
            # computed scientific content is byte-for-byte identical to
            # what is already published. Deterministically identical
            # output is expected and accepted; a genuine mismatch is a
            # real anomaly (non-determinism or an unhashed implementation
            # change) and is surfaced as a failure rather than silently
            # papered over.
            scratch_slug = coordinate_zip_folder(coordinate_id_for(coordinate))
            scratch_root = results_root / ".recompute_scratch" / (execution_id or "adhoc") / scratch_slug
            if scratch_root.exists():
                shutil.rmtree(scratch_root)
            scratch_config = {**full_config, "output_dir": str(scratch_root)}
            try:
                scratch_result_dir = run_experiment(scratch_config, cancel_check=cancel_check)
                mismatches = _diff_stage_a_scientific_content(scratch_result_dir, expected_result_dir)
                if not mismatches:
                    _promote_live_coordinate_artifacts(scratch_result_dir, expected_result_dir)
            finally:
                shutil.rmtree(scratch_root, ignore_errors=True)
            if mismatches:
                return _finish(
                    "failed",
                    error=(
                        "recompute produced different Stage-A output for the identical content-addressed "
                        f"identity {expected_result_dir.name!r} -- {mismatches[0]}"
                    ),
                )
            result_dir = expected_result_dir
            cached = False
            recomputed_this_execution = True
            cache_note = (
                "recomputed this execution -- verified byte-for-byte identical to the existing "
                "content-addressed result for this identity"
            )
        else:
            result_dir = run_experiment(full_config, cancel_check=cancel_check)
            recomputed_this_execution = True
        result_id = str(result_dir.relative_to(results_root))
    except ExperimentCancelled:
        return _finish("cancelled")
    except ValidationError as exc:
        return _finish("blocked", error=str(exc))
    except Exception:
        logger.exception("unexpected error executing study coordinate %s", coordinate_id_for(coordinate))
        return _finish("failed", error="internal error while computing this coordinate -- see server logs")

    rulereveal_direct_runtime_seconds = None
    runtime_payload = _read_json_or_empty(result_dir / "runtime.json")
    if runtime_payload:
        rulereveal_direct_runtime_seconds = runtime_payload.get("per_method_runtime_seconds", {}).get(
            downstream_primary_method
        )

    calibration_analysis_id = None
    calibration_status = "not_available"
    calibration_reason = None
    try:
        config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
        data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
        provenance = stage_a_provenance(result_dir, result_id, config)
        analysis = compute_or_get_calibration_analysis(
            result_dir, downstream_primary_method, data, domain, deployment_condition,
            provenance, CONFIRMED_CALIBRATION_MAE_TOLERANCE, force_recompute=not reuse_cached_results,
        )
        if analysis["status"] == "computed":
            calibration_analysis_id = analysis["calibration_analysis_id"]
            calibration_status = "available"
        else:
            calibration_reason = analysis.get("reason")
    except ValidationError as exc:
        calibration_reason = str(exc)
    except (OSError, json.JSONDecodeError):
        calibration_reason = "calibration data unavailable for this coordinate"

    return _finish(
        "cached" if cached else "complete", result_id=result_id, cached=cached, cache_note=cache_note,
        recomputed_this_execution=recomputed_this_execution, execution_id=execution_id,
        rulereveal_direct_runtime_seconds=rulereveal_direct_runtime_seconds,
        calibration_analysis_id=calibration_analysis_id, calibration_status=calibration_status,
        calibration_reason=calibration_reason,
    )


def _merge_coordinate_outcome(
    manifest: dict, coordinate_id: str, outcome: CoordinateOutcome, sanitizer: PathSanitizer | None,
) -> None:
    c = manifest["coordinates"][coordinate_id]
    error = outcome.error
    if error and sanitizer is not None:
        error = sanitizer.sanitize_text(error)
    c.update({
        "status": outcome.status, "result_id": outcome.result_id, "cached": outcome.cached,
        "cache_note": outcome.cache_note, "recomputed_this_execution": outcome.recomputed_this_execution,
        "execution_id": outcome.execution_id, "error": error, "started_at": outcome.started_at,
        "finished_at": outcome.finished_at, "coordinate_runtime_seconds": outcome.coordinate_runtime_seconds,
        "rulereveal_direct_runtime_seconds": outcome.rulereveal_direct_runtime_seconds,
        "calibration_analysis_id": outcome.calibration_analysis_id,
        "calibration_status": outcome.calibration_status, "calibration_reason": outcome.calibration_reason,
    })


# =============================================================================
# Concurrency / process safety
# =============================================================================

_MASTER_LOCK = threading.Lock()
_ACTIVE_STUDY_DRIVERS: set[str] = set()
_STUDY_MANIFEST_LOCKS: dict[str, threading.Lock] = {}


def _study_lock(study_id: str) -> threading.Lock:
    with _MASTER_LOCK:
        return _STUDY_MANIFEST_LOCKS.setdefault(study_id, threading.Lock())


def _try_register_driver(study_id: str) -> bool:
    with _MASTER_LOCK:
        if study_id in _ACTIVE_STUDY_DRIVERS:
            return False
        _ACTIVE_STUDY_DRIVERS.add(study_id)
        return True


def _unregister_driver(study_id: str) -> None:
    with _MASTER_LOCK:
        _ACTIVE_STUDY_DRIVERS.discard(study_id)


_UNSUPPORTED_LOCK = object()  # sentinel: fcntl unavailable on this platform (e.g. Windows)


def _acquire_driver_lock(directory: Path) -> Any:
    """Cross-process exclusive lock via fcntl.flock, tied to an open file
    descriptor -- NEVER a plain create/delete lock file. The kernel
    releases this lock automatically when the holding process's file
    descriptors close, for ANY reason including a crash or SIGKILL, so a
    lock file's mere existence is never treated as proof a driver is
    alive; only a successful LOCK_EX|LOCK_NB acquisition is. Returns an
    open file handle to keep alive for the run's duration (release via
    _release_driver_lock), None if another live process/descriptor holds
    it, or _UNSUPPORTED_LOCK if fcntl is unavailable (non-POSIX platform;
    the in-process registry above remains the only protection there).
    """
    if fcntl is None:
        return _UNSUPPORTED_LOCK
    directory.mkdir(parents=True, exist_ok=True)
    lock_path = directory / ".driver.lock"
    fh = open(lock_path, "a+")
    try:
        fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        fh.close()
        return None
    try:
        fh.seek(0)
        fh.truncate()
        fh.write(str(os.getpid()))  # diagnostics only -- never read back to decide staleness
        fh.flush()
    except OSError:
        pass
    return fh


def _release_driver_lock(handle: Any) -> None:
    if handle is None or handle is _UNSUPPORTED_LOCK:
        return
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
    finally:
        handle.close()


# =============================================================================
# Driver
# =============================================================================


def run_study(
    paths: StudyPaths, study_id: str, sanitizer: PathSanitizer | None = None,
    max_workers: int = STUDY_MAX_CONCURRENT_COORDINATES,
) -> dict:
    """The study driver: safe to call directly (synchronous, blocks until
    the study reaches a terminal state) or from a background thread (see
    start_study_driver_async). Idempotent/safe to call again on an
    already-active study -- returns {"driver_status": "already_running"}
    without touching anything.
    """
    if not _try_register_driver(study_id):
        return {"driver_status": "already_running"}
    lock_handle = None
    try:
        lock_handle = _acquire_driver_lock(study_dir(paths, study_id))
        if lock_handle is None:
            return {"driver_status": "already_running"}
        return _drive(paths, study_id, sanitizer, max_workers)
    finally:
        _release_driver_lock(lock_handle)
        _unregister_driver(study_id)


def _drive(paths: StudyPaths, study_id: str, sanitizer: PathSanitizer | None, max_workers: int) -> dict:
    # Orphan recovery: any coordinate left "running" by a driver that died
    # (crashed process, killed thread) is not trustworthy -- reset to
    # queued before this driver claims work. This is what makes resume
    # safe after an interruption.
    with _study_lock(study_id):
        manifest = load_study_manifest(paths, study_id)
        changed = False
        for c in manifest["coordinates"].values():
            if c["status"] == "running":
                c["status"] = "queued"
                changed = True
        if changed:
            save_study_manifest(paths, manifest)

    cancel_event = threading.Event()

    def cancel_check() -> bool:
        if cancel_event.is_set():
            return True
        try:
            current = load_study_manifest(paths, study_id)
        except FileNotFoundError:
            return True
        return bool(current.get("cancel_requested"))

    with _study_lock(study_id):
        manifest = load_study_manifest(paths, study_id)
        if cancel_check():
            for c in manifest["coordinates"].values():
                if c["status"] == "queued":
                    c["status"] = "cancelled"
            _finalize_status(manifest)
            save_study_manifest(paths, manifest)
            return {"driver_status": "started", "study_status": manifest["status"]}
        queued_ids = [cid for cid, c in manifest["coordinates"].items() if c["status"] == "queued"]
        for cid in queued_ids:
            manifest["coordinates"][cid]["status"] = "running"
        manifest["status"] = compute_study_status(manifest["coordinates"])
        save_study_manifest(paths, manifest)

    if not queued_ids:
        return {"driver_status": "started", "study_status": manifest["status"]}

    menu_run_dir = Path(manifest["menu_run_dir"])
    matrix_run_dir = Path(manifest["matrix_run_dir"])
    results_root = paths.results_root

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(
                _execute_coordinate, manifest["coordinates"][cid], menu_run_dir=menu_run_dir,
                matrix_run_dir=matrix_run_dir, results_root=results_root, budget_max=manifest["budget_max"],
                methods=manifest["methods"], reference_priors=manifest["reference_priors"],
                seed=manifest.get("seed", 0), reuse_cached_results=manifest["reuse_cached_results"],
                matrix_checksums_by_domain=manifest["matrix_checksums_by_domain"],
                downstream_primary_method=manifest["downstream_primary_method"], cancel_check=cancel_check,
                execution_id=manifest.get("execution_id"),
            ): cid
            for cid in queued_ids
        }
        for future in as_completed(futures):
            cid = futures[future]
            try:
                outcome = future.result()
            except Exception:
                logger.exception("unexpected error awaiting study coordinate %s", cid)
                outcome = CoordinateOutcome(
                    status="failed", error="internal error while computing this coordinate -- see server logs",
                )
            with _study_lock(study_id):
                manifest = load_study_manifest(paths, study_id)
                _merge_coordinate_outcome(manifest, cid, outcome, sanitizer)
                _finalize_status(manifest)
                save_study_manifest(paths, manifest)

    with _study_lock(study_id):
        manifest = load_study_manifest(paths, study_id)
    return {"driver_status": "started", "study_status": manifest["status"]}


def _finalize_status(manifest: dict) -> None:
    manifest["status"] = compute_study_status(manifest["coordinates"])
    if manifest["status"] not in _QUEUED_LIKE:
        if manifest.get("completed_at") is None:
            manifest["completed_at"] = datetime.now(timezone.utc).isoformat()
    else:
        manifest["completed_at"] = None


def start_study_driver_async(paths: StudyPaths, study_id: str, sanitizer: PathSanitizer | None = None) -> None:
    thread = threading.Thread(target=run_study, args=(paths, study_id, sanitizer), daemon=True)
    thread.start()


def resume_study(paths: StudyPaths, study_id: str, sanitizer: PathSanitizer | None = None) -> None:
    """(Re)launch the driver for a study that isn't currently being
    driven -- e.g. after a server restart interrupted it. Orphaned
    "running" rows are reset to "queued" inside the driver itself (see
    _drive), and the driver always operates on the manifest's already-
    saved, frozen snapshot fields, never on anything re-derived live.
    """
    start_study_driver_async(paths, study_id, sanitizer)


def cancel_study(paths: StudyPaths, study_id: str) -> dict:
    with _study_lock(study_id):
        manifest = load_study_manifest(paths, study_id)
        manifest["cancel_requested"] = True
        for c in manifest["coordinates"].values():
            if c["status"] == "queued":
                c["status"] = "cancelled"
        _finalize_status(manifest)
        save_study_manifest(paths, manifest)
    return manifest


def retry_coordinates(paths: StudyPaths, study_id: str, coordinate_ids: list[str] | None = None) -> dict:
    """Reset only failed/blocked coordinates to queued and (re)launch the
    driver. coordinate_ids=None retries every eligible coordinate (bulk
    "Retry all failed/blocked"); a specific list retries only those rows
    (single-row "Retry" action). Never touches complete/cached/queued/
    running rows. Appends to retry_history rather than overwriting it.
    """
    with _study_lock(study_id):
        manifest = load_study_manifest(paths, study_id)
        now = datetime.now(timezone.utc).isoformat()
        target_ids = coordinate_ids if coordinate_ids is not None else list(manifest["coordinates"].keys())
        any_retried = False
        for cid in target_ids:
            c = manifest["coordinates"].get(cid)
            if c is None or c["status"] not in ("failed", "blocked"):
                continue
            c["retry_history"] = [*c.get("retry_history", []), {
                "at": now, "previous_status": c["status"], "previous_error": c.get("error"),
            }]
            c["retries"] = c.get("retries", 0) + 1
            c["status"] = "queued"
            c["error"] = None
            any_retried = True
        if any_retried:
            manifest["cancel_requested"] = False
        _finalize_status(manifest)
        save_study_manifest(paths, manifest)
    if any_retried:
        start_study_driver_async(paths, study_id)
    return manifest


# =============================================================================
# Freeze-all / run-all-tests (shared core also used by single-result endpoints)
# =============================================================================


def stage_a_provenance(result_dir: Path, result_id: str, config: dict) -> dict:
    """Provenance carried into a new calibration analysis/frozen threshold,
    sourced only from this Stage-A result's own already-saved files --
    never recomputed independently. Moved verbatim (same behavior) from
    rulereveal.server's former _stage_a_provenance closure so both the
    single-result endpoints and the batch freeze-all/run-all-tests actions
    share one implementation.
    """
    reference_registry_checksum = None
    matrix_bundle_checksum = None
    try:
        matrix_run_dir = Path(config["matrix_run_dir"])
        reference_registry_checksum = sha256_of_file(matrix_run_dir / "reference_agents.csv")
    except OSError:
        pass
    provenance_path = result_dir / "provenance.json"
    if provenance_path.is_file():
        try:
            saved_provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            matrix_checksums = saved_provenance.get("matrix_checksums")
            if matrix_checksums:
                matrix_bundle_checksum = hashlib.sha256(
                    json.dumps(matrix_checksums, sort_keys=True).encode("utf-8")
                ).hexdigest()
        except (json.JSONDecodeError, OSError):
            pass
    return {
        "result_id": result_id, "budget": config.get("budget_max"), "distance_type": config.get("distance_type"),
        "distance_mode": config.get("mode"), "menu_run_id": config.get("run_id"),
        "reference_registry_checksum": reference_registry_checksum, "matrix_bundle_checksum": matrix_bundle_checksum,
    }


def freeze_threshold_for_result(
    result_dir: Path, result_id: str, method: str, calibration_analysis_id: str, maximum_calibration_mae: float,
    menu_run_dir: Path, matrix_run_dir: Path, force_recompute: bool = False,
) -> dict:
    """Shared core of the single-result freeze endpoint and freeze-all:
    load data, verify the calibration analysis id is still current, and
    freeze. Returns {"outcome": "not_available"|"stale"|"frozen", ...}
    -- callers (HTTP layer or batch layer) translate "outcome" into their
    own error/status shape. Raises ValidationError on a data-contract
    problem (e.g. matrices no longer valid), same as every other
    data-loading call in this codebase.
    """
    config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    provenance = stage_a_provenance(result_dir, result_id, config)
    analysis = compute_or_get_calibration_analysis(
        result_dir, method, data, config["domain"], config["deployment_condition"], provenance, maximum_calibration_mae,
        force_recompute=force_recompute,
    )
    if analysis["status"] != "computed":
        return {"outcome": "not_available", "reason": analysis.get("reason")}
    if analysis["calibration_analysis_id"] != calibration_analysis_id:
        return {"outcome": "stale"}
    frozen = j6.freeze_threshold(analysis["analysis_dir"], analysis["calibration_analysis_id"], maximum_calibration_mae)
    return {"outcome": "frozen", **frozen}


def run_test_evaluation_for_result(
    result_dir: Path, method: str, threshold_dir: Path, frozen_threshold_id: str,
    menu_run_dir: Path, matrix_run_dir: Path, domain: str, deployment_condition: str,
    force_recompute: bool = False,
) -> dict:
    """Shared core of the single-result test-evaluation endpoint and
    run-all-tests: load data and run. The "is this threshold currently
    active" check stays with each caller (single-result endpoint checks
    the result's own active_pointers.json; run_all_eligible_tests performs
    the equivalent check against the study's own recorded threshold_status)
    since that's a caller-scoped safety check, not shared computation.
    """
    data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
    return j6.run_test_evaluation(
        result_dir, method, threshold_dir, frozen_threshold_id, data, domain, deployment_condition,
        force_recompute=force_recompute,
    )


def freeze_all_eligible(paths: StudyPaths, study_id: str, sanitizer: PathSanitizer | None = None) -> dict:
    """Freeze the confirmed 0.05 primary threshold for every coordinate
    whose Stage-A result is complete/cached and whose rulereveal_direct
    calibration analysis is available. Never freezes 0.025/0.10
    sensitivity tolerances (only CONFIRMED_CALIBRATION_MAE_TOLERANCE is
    ever passed to j6.freeze_threshold here). One coordinate's failure
    never hides another's outcome -- each is classified independently:
    newly_frozen | already_frozen | abstain_all | unavailable | stale |
    failed.
    """
    with _study_lock(study_id):
        manifest = load_study_manifest(paths, study_id)
        results_root = paths.results_root
        method = manifest["downstream_primary_method"]
        menu_run_dir = Path(manifest["menu_run_dir"])
        matrix_run_dir = Path(manifest["matrix_run_dir"])
        force_recompute = not manifest.get("reuse_cached_results", True)
        for c in manifest["coordinates"].values():
            if c["status"] not in _SUCCESS_STATUSES or c.get("calibration_status") != "available":
                c["threshold_status"] = "unavailable"
                continue
            try:
                result_dir = results_root / c["result_id"]
                outcome = freeze_threshold_for_result(
                    result_dir, c["result_id"], method, c["calibration_analysis_id"],
                    CONFIRMED_CALIBRATION_MAE_TOLERANCE, menu_run_dir, matrix_run_dir,
                    force_recompute=force_recompute,
                )
                if outcome["outcome"] == "not_available":
                    c["threshold_status"] = "unavailable"
                elif outcome["outcome"] == "stale":
                    c["threshold_status"] = "stale"
                else:
                    c["frozen_threshold_id"] = outcome["frozen_threshold_id"]
                    if outcome["status"] == "abstain_all":
                        c["threshold_status"] = "abstain_all"
                    elif outcome["already_frozen"]:
                        c["threshold_status"] = "already_frozen"
                    else:
                        c["threshold_status"] = "newly_frozen"
            except ValidationError as exc:
                c["threshold_status"] = "failed"
                c["error"] = sanitizer.sanitize_text(str(exc)) if sanitizer else str(exc)
            except Exception:
                logger.exception("freeze-all failed for a study coordinate")
                c["threshold_status"] = "failed"
                msg = "internal error while freezing this coordinate -- see server logs"
                c["error"] = sanitizer.sanitize_text(msg) if sanitizer else msg
        save_study_manifest(paths, manifest)
    return manifest


def run_all_eligible_tests(paths: StudyPaths, study_id: str, sanitizer: PathSanitizer | None = None) -> dict:
    """Run the frozen threshold's test evaluation for every coordinate with
    a compatible active frozen threshold. Blocks unfrozen, stale, or
    mismatched coordinates rather than guessing; never infers an
    ambiguous "latest" threshold -- only the exact frozen_threshold_id
    this study itself froze (and confirms is still the active one on the
    underlying result) is ever used.
    """
    with _study_lock(study_id):
        manifest = load_study_manifest(paths, study_id)
        results_root = paths.results_root
        method = manifest["downstream_primary_method"]
        menu_run_dir = Path(manifest["menu_run_dir"])
        matrix_run_dir = Path(manifest["matrix_run_dir"])
        force_recompute = not manifest.get("reuse_cached_results", True)
        for c in manifest["coordinates"].values():
            if c["status"] not in _SUCCESS_STATUSES:
                c["test_status"] = "unavailable"
                c["test_reason"] = "coordinate is not complete"
                continue
            # abstain_all is a genuinely frozen artifact (see
            # j6.freeze_threshold) -- test evaluation still runs under it,
            # it just means every test agent abstains. Only "unavailable"/
            # "stale"/"failed"/never-frozen coordinates are excluded here.
            if not c.get("frozen_threshold_id") or c.get("threshold_status") not in (
                "newly_frozen", "already_frozen", "abstain_all",
            ):
                c["test_status"] = "unavailable"
                c["test_reason"] = "no compatible frozen primary threshold -- freeze it first"
                continue
            try:
                result_dir = results_root / c["result_id"]
                analysis_dir = result_dir / "calibration" / c["calibration_analysis_id"]
                threshold_dir = analysis_dir / "thresholds" / c["frozen_threshold_id"]
                active_pointers = j6._read_active_pointers(result_dir)
                active_id = active_pointers.get("frozen_threshold_id_by_calibration_analysis", {}).get(
                    c["calibration_analysis_id"]
                )
                if active_id != c["frozen_threshold_id"]:
                    c["test_status"] = "unavailable"
                    c["test_reason"] = "frozen threshold is stale -- no longer the active one for this result"
                    continue
                outcome = run_test_evaluation_for_result(
                    result_dir, method, threshold_dir, c["frozen_threshold_id"], menu_run_dir, matrix_run_dir,
                    c["domain"], c["deployment_condition"], force_recompute=force_recompute,
                )
                if outcome["status"] == "blocked":
                    c["test_status"] = "stale"
                    c["test_reason"] = outcome.get("reason")
                elif outcome["status"] == "not_available":
                    c["test_status"] = "unavailable"
                    c["test_reason"] = outcome.get("reason")
                else:
                    c["test_evaluation_id"] = outcome["test_evaluation_id"]
                    c["test_status"] = "complete"
                    c["test_reason"] = None
            except ValidationError as exc:
                c["test_status"] = "failed"
                c["test_reason"] = sanitizer.sanitize_text(str(exc)) if sanitizer else str(exc)
            except Exception:
                logger.exception("run-all-tests failed for a study coordinate")
                c["test_status"] = "failed"
                msg = "internal error while running test evaluation for this coordinate -- see server logs"
                c["test_reason"] = sanitizer.sanitize_text(msg) if sanitizer else msg
        save_study_manifest(paths, manifest)
    return manifest


# =============================================================================
# Threshold sensitivity packaging (0.025 / 0.05 / 0.10, at B=8)
# =============================================================================

PRIMARY_ACTION_DISTANCE_COORDINATES: tuple[dict, ...] = tuple(
    {"domain": domain, "deployment_condition": deployment_condition, "distance_type": "action", "mode": "graded", "epsilon": None}
    for domain in DOMAINS for deployment_condition in DEPLOYMENT_CONDITIONS
)

_SENSITIVITY_ONLY_TOLERANCES = tuple(t for t in CALIBRATION_SENSITIVITY_TOLERANCES if t != CONFIRMED_CALIBRATION_MAE_TOLERANCE)


def freeze_and_test_sensitivity_tolerances(
    paths: StudyPaths, study_id: str, *, menu_run_dir: Path, matrix_run_dir: Path,
    coordinates: tuple[dict, ...] | None = None, sanitizer: PathSanitizer | None = None,
) -> dict:
    """Explicit STUDY-BUILD step (called once, alongside freeze_all_
    eligible/run_all_eligible_tests -- never lazily at bundle-download
    time, which must stay a pure read of already-computed artifacts):
    freeze and test-evaluate the two SENSITIVITY-only tolerances (0.025,
    0.10 -- schemas.CALIBRATION_SENSITIVITY_TOLERANCES minus the confirmed
    primary 0.05) for each of the given coordinates (default: the 4
    primary action-distance coordinates), reusing the exact production
    j6.freeze_threshold/run_test_evaluation functions unchanged. Records
    each tolerance's frozen_threshold_id/status/test_evaluation_id
    directly on that coordinate's manifest entry under
    "sensitivity_thresholds", clearly separate from the primary
    frozen_threshold_id/threshold_status/test_evaluation_id fields, so a
    sensitivity artifact can never be mistaken for the confirmed primary
    one. Never freezes/tests a coordinate whose primary calibration isn't
    itself available.
    """
    coords = coordinates if coordinates is not None else PRIMARY_ACTION_DISTANCE_COORDINATES
    with _study_lock(study_id):
        manifest = load_study_manifest(paths, study_id)
        method = manifest["downstream_primary_method"]
        results_root = paths.results_root
        data = None  # loaded lazily, at most once, only if a sensitivity test-evaluation is actually needed
        for coord in coords:
            cid = coordinate_id_for(coord)
            c = manifest["coordinates"].get(cid)
            if not c or c.get("status") not in _SUCCESS_STATUSES or not c.get("calibration_analysis_id"):
                continue
            result_dir = results_root / c["result_id"]
            analysis_dir = result_dir / "calibration" / c["calibration_analysis_id"]
            if not (analysis_dir / "calibration_predictions.csv").is_file():
                continue

            sensitivity_thresholds: dict[str, Any] = {}
            for tolerance in _SENSITIVITY_ONLY_TOLERANCES:
                try:
                    frozen = j6.freeze_threshold(analysis_dir, c["calibration_analysis_id"], tolerance)
                except Exception:
                    logger.exception("sensitivity freeze failed for coordinate %s at tolerance %s", cid, tolerance)
                    continue
                entry = {
                    "tolerance": tolerance, "frozen_threshold_id": frozen["frozen_threshold_id"],
                    "rule_status": frozen["rule_status"], "threshold_status": frozen["status"],
                }
                if frozen["status"] != "abstain_all":
                    if data is None:
                        data = load_rule_reveal_data(menu_run_dir, matrix_run_dir)
                    try:
                        test_outcome = j6.run_test_evaluation(
                            result_dir, method, frozen["threshold_dir"], frozen["frozen_threshold_id"], data,
                            coord["domain"], coord["deployment_condition"],
                        )
                        if test_outcome.get("status") == "computed":
                            entry["test_evaluation_id"] = test_outcome["test_evaluation_id"]
                    except Exception:
                        logger.exception("sensitivity test-evaluation failed for coordinate %s at tolerance %s", cid, tolerance)
                sensitivity_thresholds[str(tolerance)] = entry
            c["sensitivity_thresholds"] = sensitivity_thresholds
        save_study_manifest(paths, manifest)
    return manifest


def build_threshold_sensitivity_report(paths: StudyPaths, study_manifest: dict, *, coordinates: tuple[dict, ...] | None = None) -> dict:
    """Full threshold-sensitivity packaging for one or more primary
    coordinates: the actual selected threshold (or None/abstain_all) and
    status at EACH confirmed tolerance (0.025/0.05/0.10 --
    schemas.CALIBRATION_SENSITIVITY_TOLERANCES), the full threshold sweep
    (every candidate threshold's coverage/MAE, not just the 3 confirmed
    tolerances), the study's own already-frozen PRIMARY (0.05) test
    decision, and the two SENSITIVITY-only (0.025/0.10) test decisions
    already computed by freeze_and_test_sensitivity_tolerances -- clearly
    labeled as such and never confused with the frozen primary one.

    PURE READ ONLY: never computes/freezes/tests anything itself (that is
    freeze_and_test_sensitivity_tolerances's job, run once during study
    build) -- safe to call from a bundle-download path that must never
    write a new artifact as a side effect of packaging one.

    coordinates defaults to the 4 primary action-distance coordinates
    (subset/matched, subset/shifted, scheduling/matched, scheduling/
    shifted); pass study.primary_grid_coordinates() to cover all 8 primary
    coordinates if regret-distance results are also generated (and were
    also passed through freeze_and_test_sensitivity_tolerances).
    """
    coords = coordinates if coordinates is not None else PRIMARY_ACTION_DISTANCE_COORDINATES
    results_root = paths.results_root
    rows: list[dict] = []

    for coord in coords:
        cid = coordinate_id_for(coord)
        c = study_manifest.get("coordinates", {}).get(cid)
        row: dict = {"coordinate_id": cid, **coord}
        if not c or c.get("status") not in _SUCCESS_STATUSES or not c.get("result_id"):
            rows.append({**row, "status": "missing_evidence", "reason": "coordinate has not completed"})
            continue
        if not c.get("calibration_analysis_id"):
            rows.append({**row, "status": "missing_evidence", "reason": "no calibration analysis available for this coordinate"})
            continue

        result_dir = results_root / c["result_id"]
        analysis_dir = result_dir / "calibration" / c["calibration_analysis_id"]
        predictions_path = analysis_dir / "calibration_predictions.csv"
        if not predictions_path.is_file():
            rows.append({**row, "status": "missing_evidence", "reason": "calibration_predictions.csv is missing"})
            continue

        predictions_df = pd.read_csv(predictions_path)
        novelty_by_agent = dict(zip(predictions_df["agent_id"], predictions_df["novelty_score"]))
        actual_by_agent = dict(zip(predictions_df["agent_id"], predictions_df["actual_regret"]))
        predicted_by_agent = dict(zip(predictions_df["agent_id"], predictions_df["predicted_regret"]))
        sensitivity_sweep = compute_threshold_sensitivity(novelty_by_agent, actual_by_agent, predicted_by_agent)

        risk_coverage_path = analysis_dir / "calibration_risk_coverage.csv"
        full_threshold_sweep = (
            _records_with_nan_as_none(pd.read_csv(risk_coverage_path)) if risk_coverage_path.is_file() else []
        )

        frozen_primary_test_decision = None
        if c.get("frozen_threshold_id") and c.get("test_evaluation_id"):
            test_json = (
                analysis_dir / "thresholds" / c["frozen_threshold_id"] / "test" / c["test_evaluation_id"]
                / "test_evaluation.json"
            )
            if test_json.is_file():
                frozen_primary_test_decision = json.loads(test_json.read_text(encoding="utf-8"))

        sensitivity_test_decisions: dict[str, Any] = {}
        for tolerance_str, entry in (c.get("sensitivity_thresholds") or {}).items():
            decision = {**entry, "status": "missing_evidence"}
            if entry.get("threshold_status") == "abstain_all":
                decision["status"] = "abstain_all"
            elif entry.get("test_evaluation_id"):
                test_json = (
                    analysis_dir / "thresholds" / entry["frozen_threshold_id"] / "test" / entry["test_evaluation_id"]
                    / "test_evaluation.json"
                )
                if test_json.is_file():
                    decision = {**entry, **json.loads(test_json.read_text(encoding="utf-8")), "status": "computed"}
            sensitivity_test_decisions[tolerance_str] = decision

        rows.append({
            **row, "status": "complete", "calibration_analysis_id": c["calibration_analysis_id"],
            # Paper-facing threshold sensitivity is the MATCHED primary
            # operating regime (Figure 2 / Table 2); shifted rows are kept
            # here as clearly-labeled supplementary evidence and must never
            # be presented as the paper's primary selective-prediction result.
            "is_primary_paper_facing": coord.get("deployment_condition") == PRIMARY_SELECTIVE_PREDICTION_DEPLOYMENT_CONDITION,
            "minimum_accepted_count": MIN_ACCEPTED_CALIBRATION_COUNT,
            "confirmed_primary_tolerance": CONFIRMED_CALIBRATION_MAE_TOLERANCE,
            "sensitivity_tolerances": list(CALIBRATION_SENSITIVITY_TOLERANCES),
            "sensitivity_sweep": sensitivity_sweep,
            "full_threshold_sweep": full_threshold_sweep,
            "frozen_primary_test_decision": frozen_primary_test_decision,
            "sensitivity_test_decisions": sensitivity_test_decisions,
        })

    return {
        "budget": PRIMARY_BUDGET,
        # The primary paper-facing selective-prediction / abstention regime
        # is matched_deployment (the senior author decision, 2026-07); the shifted
        # coordinates below are supplementary in-library sensitivity only.
        "primary_deployment_condition": PRIMARY_SELECTIVE_PREDICTION_DEPLOYMENT_CONDITION,
        "coordinates": rows,
    }


# =============================================================================
# Exact-solver sweep (Table 1 / Bundle 03 shared canonical evidence)
# =============================================================================
#
# Table 1 (rulereveal.server's data/table1_source_data.json) and Bundle 03's
# exact-solver evidence (rulereveal.demo_bundle_export's
# exact_solver_demo_sweep.json) represent the SAME 200 prescribed
# exact-selection instances -- Source of Truth v4 requires them to "share
# canonical instance definitions and scientific results", and forbids
# presenting two independently-timed sweeps as if they were one timing run
# unless that separation is itself documented. Previously each bundle
# called rulereveal.exact_selection.run_table2_sweep independently: same
# deterministic scientific content (instance objectives/selected sets,
# proven equal via table2_sweep_record_hash), but two genuinely separate
# wall-clock timing measurements and two different timing_run_id values --
# an undocumented, inconsistent timing benchmark split.
#
# compute_or_get_exact_solver_sweep is the single read-through cache both
# bundles must call: content-addressed by exact_solver_sweep_id (a pure
# function of the sweep config + implementation version -- this sweep has
# no data dependency on the study's own matrices/agents, only on code +
# config), scoped under this STUDY's own directory so it can never be
# confused with a different study's sweep. The exact-solver is run at most
# ONCE per (study, config): the first caller (whichever bundle's readiness
# check or build step runs first) computes and persists it; every
# subsequent caller -- the other bundle, a later readiness check, a
# separate download -- reads back the identical persisted per_instance_
# records, timing_run_id, and timing metadata. Table 1's own runtime
# summaries (build_table1_aggregated_rows) must always be recomputed
# directly from these same persisted per_instance_records, never from a
# separately cached aggregate, so a schema/aggregation change can never
# silently drift from the canonical rows.


EXACT_SOLVER_SWEEP_IMPLEMENTATION_VERSION = "1"


def exact_solver_sweep_dir(studies_root: Path, study_id: str) -> Path:
    if not is_valid_study_id(study_id):
        raise ValueError(f"invalid study_id: {study_id!r}")
    return studies_root / study_id / "exact_solver_sweep"


def compute_exact_solver_sweep_id(config: exact_selection.Table2SweepConfig) -> str:
    """Content-addressed identity over ONLY the sweep's config + the
    implementation version -- never over any study-specific data, since
    run_table2_sweep is a pure, self-contained function of its config
    alone. A schema/logic change to how per-instance/aggregated rows are
    built always gets a fresh id (via EXACT_SOLVER_SWEEP_IMPLEMENTATION_
    VERSION), never a silent reuse of a sweep computed under older code.
    """
    payload = {
        "shapes": [list(s) for s in config.shapes],
        "trials_per_shape": config.trials_per_shape,
        "base_seed": config.base_seed,
        "implementation_version": EXACT_SOLVER_SWEEP_IMPLEMENTATION_VERSION,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def compute_or_get_exact_solver_sweep(
    studies_root: Path, study_id: str, *,
    config: exact_selection.Table2SweepConfig | None = None,
    compute_if_missing: bool = True,
) -> dict:
    """Read-through cache: compute (or return the already-computed) ONE
    canonical exact-vs-greedy tiny-instance sweep for this study, shared
    by BOTH Table 1 and Bundle 03's exact-solver evidence -- see this
    section's module-level docstring above.

    Returns a dict with "status" == "computed" (containing
    exact_solver_sweep_id, study_id, config, source_snapshot, record_hash,
    timing_run_id, timing_metadata (purpose + environment), num_instances,
    mismatches, min_greedy_to_exact_ratio, tied_instances, and
    per_instance_records -- the actual per-instance runtime rows, the
    single source every consumer's runtime summaries must be recomputed
    from), or "status" == "not_computed" (only when compute_if_missing is
    False and nothing is persisted yet for this study/config).

    compute_if_missing=False mirrors compute_or_get_calibration_analysis's
    same-named parameter: guarantees read-only navigation never has the
    side effect of running a new computation.
    """
    if config is None:
        config = exact_selection.PAPER_TABLE2_SWEEP_CONFIG
    sweep_id = compute_exact_solver_sweep_id(config)
    path = exact_solver_sweep_dir(studies_root, study_id) / f"{sweep_id}.json"

    with _study_lock(study_id):
        if path.is_file():
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                payload = None
            if payload is not None and payload.get("status") == "computed":
                return payload

        if not compute_if_missing:
            return {"status": "not_computed", "exact_solver_sweep_id": sweep_id, "study_id": study_id}

        sweep_results = exact_selection.run_table2_sweep(config)
        per_instance_records = exact_selection.build_table1_per_instance_records(sweep_results)
        payload = {
            "status": "computed",
            "exact_solver_sweep_id": sweep_id,
            "study_id": study_id,
            "config": {
                "shapes": [list(s) for s in config.shapes],
                "trials_per_shape": config.trials_per_shape,
                "base_seed": config.base_seed,
            },
            "source_snapshot": j6._source_snapshot(),
            # Scientific-content-only identity (never runtime) -- see
            # exact_selection.table2_sweep_record_hash. A convenience
            # cross-check only: the actual sharing guarantee comes from
            # both bundles reading THIS persisted file, never from two
            # independent run_table2_sweep calls merely landing on the
            # same hash.
            "record_hash": exact_selection.table2_sweep_record_hash(sweep_results),
            # Minted ONCE, the moment this sweep is actually executed --
            # every consumer that reads this persisted file inherits the
            # SAME id, rather than each minting its own.
            "timing_run_id": uuid.uuid4().hex,
            "timing_metadata": {
                "purpose": (
                    "Single canonical wall-clock measurement of the paper-scale "
                    "200-instance exact-vs-greedy sweep, shared by Bundle 02's "
                    "Table 1 and Bundle 03's exact-solver evidence -- never a "
                    "second, independently-timed re-measurement of the same "
                    "instances."
                ),
                "environment": {
                    "python_version": platform.python_version(),
                    "platform": platform.platform(),
                },
            },
            "num_instances": len(sweep_results),
            "mismatches": sum(1 for r in sweep_results if r.exhaustive_vs_bnb_mismatch),
            "min_greedy_to_exact_ratio": min(r.greedy_to_exact_ratio for r in sweep_results),
            "tied_instances": sum(1 for r in sweep_results if r.tied),
            # The single source of runtime truth -- Table 1's aggregated
            # summaries are always recomputed from this list (via
            # exact_selection.build_table1_aggregated_rows), never from a
            # separately persisted aggregate that could drift from it.
            "per_instance_records": per_instance_records,
            "implementation_version": EXACT_SOLVER_SWEEP_IMPLEMENTATION_VERSION,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        _atomic_write_json(path, payload)
        return payload


def _records_with_nan_as_none(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))


# =============================================================================
# Cross-configuration summary
# =============================================================================


def build_study_summary_rows(paths: StudyPaths, manifest: dict) -> list[dict]:
    """One row per grid coordinate, reading only already-saved per-
    coordinate files -- never triggers new computation. Backs both the
    JSON summary endpoint and study_summary.csv, so the two are always
    byte-for-byte consistent.
    """
    rows = []
    results_root = paths.results_root
    for cid, c in sorted(manifest["coordinates"].items()):
        row = {
            "coordinate_id": cid, "domain": c["domain"], "deployment_condition": c["deployment_condition"],
            "distance_type": c["distance_type"], "pair_weighting": c["mode"], "epsilon": c["epsilon"],
            "result_id": c["result_id"], "status": c["status"],
            "rulereveal_direct_menus_selected": None, "final_normalized_weighted_coverage": None,
            "stopping_reason": None, "rulereveal_direct_runtime_seconds": c.get("rulereveal_direct_runtime_seconds"),
            "calibration_status": c.get("calibration_status"), "rulereveal_direct_primary_threshold": None,
            "calibration_accepted_count": None, "calibration_accepted_percentage": None,
            "calibration_accepted_mae": None, "test_status": c.get("test_status"), "test_accepted_count": None,
            "test_accepted_percentage": None, "test_accepted_agent_mae": None, "matrix_data_source": None,
            "final_paper_eligible": None, "final_paper_ineligible_reason": None,
        }
        if c["status"] in _SUCCESS_STATUSES and c.get("result_id"):
            result_dir = results_root / c["result_id"]
            config = _read_json_or_empty(result_dir / "config.json")
            method_summary_path = result_dir / "method_summary.csv"
            if config and method_summary_path.is_file():
                try:
                    method_summary = pd.read_csv(method_summary_path)
                    primary_rows = method_summary[method_summary["method"] == manifest["downstream_primary_method"]]
                    if not primary_rows.empty:
                        r = primary_rows.iloc[0]
                        row["rulereveal_direct_menus_selected"] = int(r["num_selected"])
                        row["final_normalized_weighted_coverage"] = float(r["final_normalized_weighted_coverage"])
                        row["stopping_reason"] = r["stopping_reason"]
                except (KeyError, ValueError):
                    pass
                snapshot = config.get("matrix_provenance_snapshot") or {}
                data_source_by_split = snapshot.get("data_source_by_split")
                row["matrix_data_source"] = snapshot.get("data_source")
                eligible, reason = _final_paper_eligibility(data_source_by_split, True)
                row["final_paper_eligible"] = eligible
                row["final_paper_ineligible_reason"] = reason
            if c.get("calibration_analysis_id"):
                analysis = _read_json_or_empty(
                    result_dir / "calibration" / c["calibration_analysis_id"] / "calibration_analysis.json"
                )
                if analysis:
                    suggested = analysis.get("suggested_threshold") or {}
                    num_calibration_agents = analysis.get("num_calibration_agents") or 0
                    row["calibration_accepted_count"] = suggested.get("num_accepted")
                    if num_calibration_agents and suggested.get("num_accepted") is not None:
                        row["calibration_accepted_percentage"] = 100.0 * suggested["num_accepted"] / num_calibration_agents
                    row["calibration_accepted_mae"] = suggested.get("calibration_accepted_mae")
                if c.get("frozen_threshold_id"):
                    threshold_payload = _read_json_or_empty(
                        result_dir / "calibration" / c["calibration_analysis_id"] / "thresholds"
                        / c["frozen_threshold_id"] / "abstention_threshold.json"
                    )
                    if threshold_payload:
                        row["rulereveal_direct_primary_threshold"] = threshold_payload.get("threshold")
                    if c.get("test_evaluation_id"):
                        test_payload = _read_json_or_empty(
                            result_dir / "calibration" / c["calibration_analysis_id"] / "thresholds"
                            / c["frozen_threshold_id"] / "test" / c["test_evaluation_id"] / "test_evaluation.json"
                        )
                        if test_payload:
                            row["test_accepted_count"] = test_payload.get("num_accepted")
                            fraction_accepted = test_payload.get("fraction_accepted")
                            row["test_accepted_percentage"] = 100.0 * fraction_accepted if fraction_accepted is not None else None
                            row["test_accepted_agent_mae"] = test_payload.get("accepted_agent_mae")
        rows.append(row)
    return rows


def study_summary_csv_bytes(rows: list[dict]) -> bytes:
    columns = list(rows[0].keys()) if rows else []
    return pd.DataFrame(rows, columns=columns).to_csv(index=False).encode("utf-8")
