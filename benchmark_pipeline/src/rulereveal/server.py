"""RuleReveal Experiment Dashboard: local FastAPI server.

Every path the server ever touches on disk is resolved server-side from an
approved identity (a validated run_id, a result_id confirmed to stay inside
the configured results root) -- the client never supplies a raw filesystem
path. No endpoint shells out (`subprocess`/`shell=True` never appear here);
J6 experiments run via a direct Python call to
rulereveal.j6.run_experiment in a background thread.

Job semantics: an identical configuration (same computed result identity,
see rulereveal.j6.compute_expected_result_dir) is deduplicated -- a second
identical request while the first is still running/queued returns the
same job_id rather than starting a redundant run, and if the result
already exists on disk (a cache hit) no job is started at all. Cancellation
is cooperative between methods (see rulereveal.j6.run_experiment's
cancel_check) -- a running job finishes its current method, then stops
before the next one and before anything is written to disk.

Endpoints never return a raw exception traceback or any server filesystem
path outside the configured roots; ValidationError messages (which never
contain secrets, only data-contract descriptions) are returned as 422/400
detail text, and any other exception is logged server-side and returned as
a generic 500.
"""

from __future__ import annotations

import atexit
import dataclasses
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from rulereveal import __version__ as rulereveal_version
from rulereveal import run_catalog
from rulereveal import study
from rulereveal.artifact_store import (
    COLLECTED_LLM_FILENAME,
    GENERATED_CORE_FILENAME,
    GENERATED_DEPLOYED_FILENAME,
    GENERATED_LLM_FILENAME,
    SEED_PACKAGE_FILENAME,
    ArtifactConflictError,
    ArtifactMissingError,
    ArtifactStore,
    sha256_bytes as artifact_sha256_bytes,
    sha256_file as artifact_sha256_file,
)
from rulereveal.llm_split import (
    LlmSplitError,
    split_combined_llm_bundle,
    validate_collected_llm_package,
    validate_derived_llm_package,
)
from rulereveal.official_artifacts import (
    OfficialInputError,
    OfficialInputWorkspace,
    official_input_report,
)
from rulereveal.seed_bundle import persist_seed_package
from rulereveal.seed_bundle import requirements_with_freeze_eligibility as seed_bundle_requirements
from rulereveal.demo_matrices import (
    DATA_SOURCE_DEMO,
)
from rulereveal.generation_runner import GenerationCancelled, generate_run
from rulereveal.generators.common import GENERATOR_VERSION, sha256_of_file
from rulereveal.generation_validation import validate_generation_config
from rulereveal.matrix_upload import (
    MAX_TOTAL_BUNDLE_SIZE,
    BundleSecurityError,
    cleanup_abandoned_staging_dirs,
    derive_bundle_id,
    no_bundle_checklist,
    optional_bundle_paths,
    required_bundle_paths,
    stage_bundle,
    validate_staged_bundle,
)
from rulereveal.j2_data import detect_legacy_registry_split, load_rule_reveal_data, validate_rule_reveal_data
from rulereveal.j6 import (
    ANALYSIS_IMPLEMENTATION_VERSION,
    ExperimentCancelled,
    _evaluation_matrix_checksum,
    _registry_subset_checksum,
    _selected_menu_checksum,
    _split_agent_ids,
    compute_expected_result_dir,
    compute_or_get_calibration_analysis,
    ensure_current_format_result,
    resolve_agent_priors,
    run_experiment,
    unfreeze_threshold,
    validate_experiment_config,
)
from rulereveal.path_sanitizer import PathSanitizer
from rulereveal.source_snapshot import source_snapshot as _source_snapshot
from rulereveal.pdf_report import render_postgeneration_pdf, render_pregeneration_pdf, render_run_pregeneration_identity_pdf
from rulereveal.run_identity import build_run_id, is_valid_run_id
from rulereveal.run_requirements import (
    DEFAULT_VALIDATION_PROFILE,
    PROFILE_FIELD_LABELS,
    evaluate_run_requirements,
    profile_differs_from_defaults,
    resolve_validation_profile,
)
from rulereveal.run_pregeneration_identity import evaluate_run_pregeneration_identity
from rulereveal.validation_report import (
    build_postgeneration_report,
    build_pregeneration_report,
    build_run_pregeneration_identity_report,
)
from rulereveal.menu_preview_pdf import render_bank_preview_pdf
from rulereveal.seed_search import MAX_AUTO_SEED_ATTEMPTS, SeedSearchCancelled, auto_select_passing_seed
from rulereveal.novelty import compute_threshold_sensitivity, risk_coverage_curve
from rulereveal.schemas import (
    BANKS,
    CALIBRATION_SENSITIVITY_TOLERANCES,
    CONFIRMED_CALIBRATION_MAE_TOLERANCE,
    DATA_SOURCE_EXTERNAL,
    DEFAULT_MAXIMUM_CALIBRATION_MAE,
    DOMAINS,
    MIN_ACCEPTED_CALIBRATION_COUNT,
)
from rulereveal.validation import ValidationError
from rulereveal.validation_profile_store import load_profile_overrides, save_profile_overrides
from rulereveal.visualization import PREVIEW_SPECS, RunContext

# --- Paper-deliverable bundles (02_main_results / 03_robustness /
# 04_llm_case_study): readiness model, the two new external-data upload
# flows (deployed algorithms, LLM case study), and the bundle exporters.
# These never recompute a scientific result -- they only read already-saved
# artifacts.
from rulereveal.bundle_common import BUNDLE_FILENAMES, BundleFile, build_bundle_manifest, build_bundle_zip, read_bundle_files
from rulereveal.core_matrices_bundle import core_matrices_bundle_files
from rulereveal import published_slots
from rulereveal.content_freeze import REPEAT_PASS_FILES, REPEAT_PASS_MANIFEST_NOTE
from rulereveal.bundle_readiness import (
    READINESS_BLOCKED,
    READINESS_INCOMPLETE,
    READINESS_READY,
    RequiredComponent,
    bundle_id_from_manifest,
    core_matrix_bundle_status,
    evaluate_bundle_readiness,
    evaluate_demo_bundle_readiness,
    input_zip_sha256_from_manifest,
    upstream_bundle_blocking_reasons,
)
from rulereveal.reproducibility_package import build_reproducibility_package, reproducibility_package_filename
from rulereveal.deployed_algorithm_ingestion import (
    deployed_algorithm_bundle_paths,
    stage_deployed_algorithm_bundle,
    validate_staged_deployed_algorithm_bundle,
)
from rulereveal.bootstrap_deployment import PAPER_SCALE_MIN_REPETITIONS
from rulereveal.deployed_algorithm_analysis import (
    evaluate_deployed_algorithm_population,
    summarize_deployed_algorithm_population,
)
from rulereveal.demo_bundle_export import (
    build_demo_main_results_study,
    build_robustness_files,
    compute_cross_regime_payload,
    demo_export_filename,
)
from rulereveal.llm_case_study_bundle import (
    RAW_RESPONSE_MANIFEST_FILE,
    RISK_COVERAGE_THRESHOLDS,
    UpstreamMainResultsIdentity,
    build_demo_llm_case_study_analysis,
    build_pre_parsed_llm_case_study_analysis,
    build_raw_response_manifest,
    load_oracle_action_id_by_domain_and_menu,
    required_demo_llm_case_study_components,
    required_llm_case_study_components,
)
from rulereveal.llm_ingestion import (
    LLM_BUNDLE_API_METADATA_FILE,
    LLM_BUNDLE_REGISTRY_FILE,
    LLM_BUNDLE_RESPONSES_FILE,
    llm_bundle_paths,
    stage_llm_bundle,
    validate_staged_llm_bundle,
)
from rulereveal.main_results_bundle import (
    FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
    FIGURE2_TABLE1_DISTANCE_TYPE,
    build_figure1_ambiguity_rows,
    build_figure1_penalty_rows,
    build_figure2_novelty_rows,
    build_figure2_risk_coverage_rows,
    build_selective_prediction_table_rows,
    build_table1_aggregated_rows,
    check_no_shifted_labeling_in_figure2_table1,
    compute_figure2_auroc_auprc_by_population,
    compute_figure2_novelty_prediction_error_association_by_population,
    render_figure1,
    render_figure2,
    render_figure_captions_markdown,
    render_selective_prediction_table,
    render_selective_prediction_table_pdf_svg_bytes,
    render_selective_prediction_table_png_bytes,
    render_table1,
    render_table1_pdf_svg_bytes,
    render_table1_png_bytes,
    required_demo_main_results_components,
    required_main_results_components,
)
from rulereveal.exact_selection import PAPER_TABLE2_SWEEP_CONFIG
from rulereveal.cross_regime_analysis import (
    CANONICAL_CROSS_REGIME_FILENAME,
    cross_regime_filename,
    cross_regime_identity_mismatches,
    load_canonical_cross_regime,
)
from rulereveal.robustness_bundle import (
    ROBUSTNESS_ARTIFACT_REQUIREMENTS,
    ROBUSTNESS_ARTIFACT_REQUIREMENTS_OFFICIAL,
    ROBUSTNESS_DEMO_FILES,
    ROBUSTNESS_OFFICIAL_FILES,
    bootstrap_scale_readme_lines,
    inspect_robustness_artifacts,
    required_robustness_components,
    robustness_filename_for_track,
)

_HEX_ID_RE = re.compile(r"^[0-9a-f]{16,64}$")

JobStatus = Literal["queued", "running", "completed", "failed", "cancelled"]

DASHBOARD_HTML_PATH = Path(__file__).resolve().parent.parent.parent / "static" / "dashboard.html"
REPO_ROOT = DASHBOARD_HTML_PATH.parent.parent

# Maintained static DEMO_ONLY input ZIPs (one per Agent Data population).
# These are explicit, checked-in repository artifacts under
# static/demo_data/<run_id>/, rebuilt only by the offline maintenance
# script scripts/build_static_demo_zips.py. Production download behavior
# ONLY streams these bytes -- it never synthesizes, exports, stages,
# validates, or regenerates anything. A missing file is a clear
# configuration error, never silently rebuilt.
DEMO_DATA_ROOT = REPO_ROOT / "static" / "demo_data"
MAINTAINED_DEMO_INPUT_FILENAMES = {
    "core": "DEMO_ONLY_01_core_matrices_seed2099.zip",
    "deployed_algorithm": "DEMO_ONLY_deployed_algorithm_seed2099.zip",
    "llm_case_study": "DEMO_ONLY_llm_case_study_seed2099.zip",
}


def maintained_demo_input_path(run_id: str, population: str) -> Path:
    return DEMO_DATA_ROOT / run_id / MAINTAINED_DEMO_INPUT_FILENAMES[population]

_CHOICE_FILE_BY_DOMAIN = {"subset": ("items.csv", "item_id"), "scheduling": ("jobs.csv", "job_id")}
_PREVIEW_FILE_KEYS = {f"{bank}_{domain}" for bank, domain, _filename, _title, _subtitle in PREVIEW_SPECS}
_PREVIEW_SPEC_BY_FILE_KEY = {
    f"{bank}_{domain}": (bank, domain, title, subtitle) for bank, domain, _filename, title, subtitle in PREVIEW_SPECS
}

# Every file rulereveal.j6.run_experiment ever writes into a result
# directory, with its download content-type and a plain-language label used
# both by the per-file download endpoint and the "complete result package"
# zip's generated README/contents.json. This is an allowlist -- a client
# can never request an arbitrary filename, only one of these known names,
# and only inside a result_id already validated by _safe_result_dir.
_RESULT_FILE_SPECS: dict[str, tuple[str, str]] = {
    "selected_menus.csv": ("text/csv", "Selected menus: one row per (method, step) with the menu_id chosen at that step."),
    "selection_trace.csv": (
        "text/csv",
        "Selection trace: per-step marginal gain and cumulative coverage for each method's real selection "
        "steps only (plateau steps past a method's stopping point are excluded here -- see budget_curve.csv "
        "for the full plateaued curve). Not present in results computed before this field was added.",
    ),
    "budget_curve.csv": (
        "text/csv",
        "Budget curve: every method's full 0..budget_max weighted/unweighted coverage curve, including "
        "plateaued rows past a method's stopping point -- the data behind the Budget curve chart and the "
        "baseline comparison.",
    ),
    "method_summary.csv": (
        "text/csv",
        "Method summary: one row per method with num_selected, runtime, final coverage, requested budget, "
        "final selection step, and stopping reason.",
    ),
    "random_repetitions.csv": ("text/csv", "Random baseline: every repetition's seed and selected menu IDs (empty if the random method was not run)."),
    "config.json": ("application/json", "Full resolved experiment configuration, including the priors actually used and result-identity fields."),
    "provenance.json": (
        "application/json",
        "Content hashes (matrix files, agent priors, deployment weights, methods) and the input hash behind "
        "this result's identity and caching.",
    ),
    "runtime.json": ("application/json", "Overall run start/finish timestamps, total runtime, and per-method runtime."),
    "memory.json": ("application/json", "Peak resident memory (bytes) observed during this run, if available on this platform."),
    "validation.json": ("application/json", "Data-contract validation summary for the menu run + matrix bundle used."),
    "seed.txt": ("text/plain", "The analysis random seed used (affects only the random baseline)."),
    "source_snapshot.txt": ("text/plain", "Anonymous deterministic checksum of the rulereveal source tree at the time this result was computed (deliberately not a repository commit id)."),
}

# Calibration/threshold/test artifact filenames, downloadable via the
# calibration/threshold/test-scoped download endpoint below -- these live
# under result_dir/calibration/<id>/[thresholds/<id>/[test/<id>/]], never
# flat in result_dir, so they are resolved through their own id-scoped path
# (see _calibration_artifact_path), not this flat allowlist.
_CALIBRATION_FILE_SPECS: dict[str, tuple[str, str]] = {
    "calibration_analysis.json": ("application/json", "All checksums/IDs used to derive this calibration analysis."),
    "calibration_novelty_scores.csv": ("text/csv", "Calibration agents' novelty scores against the reference library."),
    "calibration_predictions.csv": ("text/csv", "Calibration agents' rulereveal-computed predicted/actual regret and prediction error."),
    "calibration_risk_coverage.csv": ("text/csv", "Calibration risk-coverage sweep used to select the confirmed threshold."),
    "calibration_threshold_sensitivity.csv": (
        "text/csv", "Threshold sensitivity at the confirmed MAE tolerances (0.025, 0.05, 0.10) -- 0.05 is primary/freezable.",
    ),
    "family_separation_summary.json": ("application/json", "Represented-family vs. outside-family novelty summary."),
}
_THRESHOLD_FILE_SPECS: dict[str, tuple[str, str]] = {
    "abstention_threshold.json": ("application/json", "The frozen (or abstain-all) threshold artifact."),
}
_TEST_EVALUATION_FILE_SPECS: dict[str, tuple[str, str]] = {
    "test_evaluation.json": ("application/json", "Test-evaluation summary: accept/abstain counts, MAE, family separation."),
    "test_predictions.csv": ("text/csv", "Test agents' rulereveal-computed predicted/actual regret and prediction error."),
    "test_abstention_decisions.csv": ("text/csv", "Per-test-agent accept/abstain decision under the frozen threshold."),
    "family_separation_summary.json": ("application/json", "Represented-family vs. outside-family novelty summary (test split)."),
}


@dataclass
class ServerPaths:
    """Server-side-only roots. Every request-derived identity (run_id,
    result_id) is resolved against these -- a client can never supply an
    arbitrary path that escapes them.
    """

    data_root: Path  # contains data_root/runs/<run_id>/, catalog.json, validation_profile.json
    matrices_root: Path  # contains matrices_root/<run_id>/
    results_root: Path  # J6 output root, e.g. results/j6
    previews_root: Path | None = None  # contains previews_root/runs/<run_id>/*.html + catalog.json; None disables static-preview routing
    subset_config_path: Path | None = None  # fixed, read-only generation config; None disables /api/generate-run
    scheduling_config_path: Path | None = None
    menus_per_preview: int = 5
    demo_data_root: Path | None = None  # root of maintained static DEMO_ONLY input ZIPs; None -> repo default (static/demo_data)
    artifact_root: Path | None = None  # live run-scoped reference-artifact store; None -> RULEREVEAL_ARTIFACT_ROOT env override, else <repo>/reference_artifacts

    @property
    def artifact_store(self) -> ArtifactStore:
        # Construction verifies/initializes the live-store marker, so a
        # mispointed root can never silently become the artifact store.
        return ArtifactStore(self.artifact_root)

    @property
    def resolved_demo_data_root(self) -> Path:
        return self.demo_data_root if self.demo_data_root is not None else DEMO_DATA_ROOT

    @property
    def validation_profile_path(self) -> Path:
        return self.data_root / "validation_profile.json"

    @property
    def studies_root(self) -> Path:
        # A property (not a constructor field) so every existing
        # ServerPaths(...) call site/test keeps working unchanged --
        # see rulereveal.study.StudyPaths, which this feeds.
        return self.results_root.parent / "studies"

    @property
    def deployed_algorithms_root(self) -> Path:
        # Same pattern as studies_root: a property, never a constructor
        # field, so no existing ServerPaths(...) call site needs updating.
        # Published deployed-algorithm bundles live at
        # deployed_algorithms_root/<run_id>/ -- structurally parallel to
        # matrices_root/<run_id>/, but a wholly separate tree (never
        # merged into the core agent_registry.csv split field).
        return self.matrices_root.parent / "deployed_algorithms"

    @property
    def llm_case_study_root(self) -> Path:
        # Same pattern -- published LLM case-study bundles live at
        # llm_case_study_root/<run_id>/.
        return self.matrices_root.parent / "llm_case_study"

    @property
    def demo_analysis_root(self) -> Path:
        # Same pattern again. Persisted output of an EXPLICIT "build demo
        # analysis" action (never triggered implicitly by a download) for
        # bundle types with no other production pipeline that saves
        # results to disk (currently: robustness only -- Main Results
        # reuses the existing study/results pipeline, and LLM Case Study's
        # demo stability/oracle-match check is cheap enough to compute
        # fresh on every read, like validate_staged_llm_bundle already
        # does). Layout: demo_analysis_root/<run_id>/<bundle_type>/<matrix_bundle_id>/.
        return self.results_root.parent / "demo_paper_bundle_analysis"


@dataclass
class Job:
    job_id: str
    kind: Literal["experiment", "generation", "seed_search", "generate_all", "produce_inputs"] = "experiment"
    full_config: dict | None = None  # experiment jobs
    seed: int | None = None  # generation jobs
    payload: dict | None = None  # kind-specific extra data (e.g. demo_matrices' run_id/num_agents)
    dedup_key: str = ""
    status: JobStatus = "queued"
    stage: str | None = None
    result_dir: str | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)


class JobStore:
    """Thread-safe job registry with dedup-by-config-content."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self._active_by_dedup_key: dict[str, str] = {}  # only queued/running jobs

    def find_active(self, dedup_key: str) -> Job | None:
        with self._lock:
            job_id = self._active_by_dedup_key.get(dedup_key)
            return self._jobs.get(job_id) if job_id else None

    def create(self, full_config: dict, dedup_key: str) -> Job:
        with self._lock:
            job = Job(job_id=str(uuid.uuid4()), kind="experiment", full_config=full_config, dedup_key=dedup_key)
            self._jobs[job.job_id] = job
            self._active_by_dedup_key[dedup_key] = job.job_id
            return job

    def create_generation(self, seed: int, dedup_key: str) -> Job:
        with self._lock:
            job = Job(job_id=str(uuid.uuid4()), kind="generation", seed=seed, dedup_key=dedup_key)
            self._jobs[job.job_id] = job
            self._active_by_dedup_key[dedup_key] = job.job_id
            return job

    def create_seed_search(self, start_seed: int, dedup_key: str) -> Job:
        with self._lock:
            job = Job(job_id=str(uuid.uuid4()), kind="seed_search", payload={"start_seed": start_seed}, dedup_key=dedup_key)
            self._jobs[job.job_id] = job
            self._active_by_dedup_key[dedup_key] = job.job_id
            return job

    def create_generate_all(self, run_id: str, track: str, dedup_key: str) -> Job:
        with self._lock:
            job = Job(job_id=str(uuid.uuid4()), kind="generate_all", payload={"run_id": run_id, "track": track}, dedup_key=dedup_key)
            self._jobs[job.job_id] = job
            self._active_by_dedup_key[dedup_key] = job.job_id
            return job

    def create_produce_inputs(self, run_id: str, component: str, dedup_key: str) -> Job:
        with self._lock:
            job = Job(job_id=str(uuid.uuid4()), kind="produce_inputs",
                      payload={"run_id": run_id, "component": component, "log_tail": []}, dedup_key=dedup_key)
            self._jobs[job.job_id] = job
            self._active_by_dedup_key[dedup_key] = job.job_id
            return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def finish(self, job: Job) -> None:
        with self._lock:
            if self._active_by_dedup_key.get(job.dedup_key) == job.job_id:
                del self._active_by_dedup_key[job.dedup_key]


@dataclass
class StagedUpload:
    staging_id: str
    run_id: str
    staged_dir: Path
    result: dict


class MatrixStagingStore:
    """In-memory registry of staged (validated-but-not-yet-published)
    matrix uploads. Staging is synchronous (a bundle is a handful of small
    CSVs, not worth a background job), but publishing is deliberately a
    separate, explicit step -- see /api/runs/{run_id}/matrix-upload/*.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._staged: dict[str, StagedUpload] = {}

    def create(self, run_id: str, staged_dir: Path, result: dict) -> str:
        staging_id = str(uuid.uuid4())
        with self._lock:
            self._staged[staging_id] = StagedUpload(staging_id, run_id, staged_dir, result)
        return staging_id

    def get(self, staging_id: str) -> StagedUpload | None:
        with self._lock:
            return self._staged.get(staging_id)

    def discard(self, staging_id: str) -> None:
        with self._lock:
            entry = self._staged.pop(staging_id, None)
        if entry is not None and entry.staged_dir.exists():
            shutil.rmtree(entry.staged_dir, ignore_errors=True)

    def active_ids(self) -> set[str]:
        """Every staging_id this process currently knows about (staged,
        not yet published or discarded) -- passed to
        rulereveal.matrix_upload.cleanup_abandoned_staging_dirs so it never
        removes an entry this in-process store still tracks.
        """
        with self._lock:
            return set(self._staged.keys())


class ExperimentConfigIn(BaseModel):
    run_id: str
    domain: Literal["subset", "scheduling"]
    deployment_condition: Literal["matched_deployment", "shifted_deployment"]
    distance_type: Literal["action", "regret"]
    mode: Literal["graded", "threshold"]
    epsilon: float | None = None
    budget_max: int = 8  # confirmed primary operating point B=8 (see docs) -- distinct from historical results, never rewritten
    seed: int = 0
    methods: list[dict]
    reference_priors: dict[str, float] | None = None


class GenerateRunIn(BaseModel):
    seed: int


class AutoSelectSeedIn(BaseModel):
    start_seed: int


class ConfirmIn(BaseModel):
    confirm: bool = False


class ArchiveRunIn(BaseModel):
    confirm: bool = False
    # If given, a frozen run MAY be archived (e.g. "superseded by a
    # confirmed scientific change") -- without one, a frozen run is still
    # refused, preserving the accidental-archive safety default. Recorded
    # verbatim in archive_metadata.json alongside the archived run.
    reason: str | None = None


class ValidationProfileIn(BaseModel):
    overrides: dict[str, float] = {}


class DeleteDemoMatricesIn(BaseModel):
    confirm: bool = False


class DeleteAgentDataIn(BaseModel):
    """Independent, track-scoped permanent deletion of a published Agent
    Data dataset. track is derived server-side for storage, but the client
    must name which track it intends to delete and pin the exact dataset it
    saw (expected_dataset_id) so a stale page can never delete a newer
    replacement."""
    track: str
    expected_dataset_id: str
    confirm: bool = False


class BuildDemoAnalysisIn(BaseModel):
    confirm: bool = False
    study_id: str | None = None  # upstream Main Results study this robustness build is generated from, if known
    execution_id: str | None = None  # the Generate All (or direct build) execution that produced this analysis


class FreezeThresholdIn(BaseModel):
    method: str
    calibration_analysis_id: str
    maximum_calibration_mae: float = DEFAULT_MAXIMUM_CALIBRATION_MAE
    confirm: bool = False


class RunTestEvaluationIn(BaseModel):
    method: str
    confirm: bool = False


class PublishMatrixUploadIn(BaseModel):
    staging_id: str
    confirm: bool = False


class DiscardMatrixUploadIn(BaseModel):
    staging_id: str


class CreateStudyIn(BaseModel):
    run_id: str
    budget_max: int = study.PRIMARY_BUDGET
    methods: list[dict]
    reference_priors: dict[str, float] | None = None
    include_threshold_sensitivity: bool = False
    epsilon: float | None = None
    reuse_cached_results: bool = True
    seed: int = 0


class RetryCoordinatesIn(BaseModel):
    coordinate_ids: list[str] | None = None


class GenerateAllIn(BaseModel):
    track: Literal["demo", "official"]
    confirm: bool = False


class ProduceInputsIn(BaseModel):
    component: Literal["core", "deployed", "llm", "all"]


class BundleRegenerateIn(BaseModel):
    track: Literal["demo", "official"]
    confirm: bool = False
    # Only meaningful for llm_case_study (Demo track): which upstream Main
    # Results study to chain to. Never guessed/defaulted to "latest".
    study_id: str | None = None


def _config_dedup_key(full_config: dict) -> str:
    return json.dumps(full_config, sort_keys=True, default=str)


def _records_with_nan_as_none(df: pd.DataFrame) -> list[dict]:
    """DataFrame.to_dict("records"), but every NaN becomes None.

    A float64 column containing NaN cannot hold Python None (pandas
    silently converts it back to NaN on assignment), so the replacement
    has to happen after to_dict, not on the DataFrame itself -- NaN is not
    valid JSON and would otherwise crash the response encoder.
    """
    records = df.to_dict("records")
    return [{k: (None if isinstance(v, float) and v != v else v) for k, v in record.items()} for record in records]


def create_app(paths: ServerPaths) -> FastAPI:
    """Build the FastAPI app bound to one set of server-side data roots.

    A factory (not a module-level app instance) so tests -- and multiple
    local invocations -- can point the server at isolated tmp_path roots
    instead of ever touching the real repository data by accident.
    """
    app = FastAPI(title="RuleReveal Experiment Dashboard API")
    jobs = JobStore()

    # Short-lived materialization of live official input archives
    # (reference_artifacts/{Generated_Input,Collected_Input}/<run_id>/) for
    # scientific code that expects extracted directories. Process-private
    # temp space, keyed by archive sha; removed on shutdown and at
    # interpreter exit. This replaces every persistent official ingestion
    # cache -- the stored ZIPs are the sole authoritative inputs.
    official_inputs = OfficialInputWorkspace(lambda: paths.artifact_store)
    app.on_event("shutdown")(official_inputs.close)
    atexit.register(official_inputs.close)
    matrix_staging = MatrixStagingStore()
    # MatrixStagingStore is a generic {staging_id: (owner_key, staged_dir,
    # result)} registry -- reused as-is for the two other bundle-upload
    # flows (never a duplicated staging-store implementation per type).
    deployed_algorithm_staging = MatrixStagingStore()
    llm_bundle_staging = MatrixStagingStore()
    process_started_at = datetime.now(timezone.utc).isoformat()

    # Scrubs local absolute filesystem paths (repo root, home directory,
    # this server's configured data/matrices/results/preview roots, and
    # any other OS-absolute-path shape) out of every user-facing PDF/API
    # payload built below -- see rulereveal.path_sanitizer. Never used to
    # decide what to read or write; only applied to already-computed
    # dicts/text right before they are returned or rendered.
    sanitizer = PathSanitizer(
        repo_root=REPO_ROOT,
        named_roots={
            "<data-root>": paths.data_root,
            "<matrices-root>": paths.matrices_root,
            "<results-root>": paths.results_root,
            "<preview-root>": paths.previews_root,
        },
    )

    def _serve_stored_artifact(path: Path, download_filename: str, *, disposition: str) -> Response:
        data = path.read_bytes()
        return Response(
            content=data, media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{download_filename}"',
                "X-Artifact-SHA256": artifact_sha256_bytes(data),
                "X-Artifact-Stored": disposition,
            },
        )

    def _stored_official_bundle(run_id: str, bundle_filename: str) -> Path | None:
        """The already-persisted official deliverable, if any. Official
        downloads are reads: when this returns a path, no generator runs."""
        return paths.artifact_store.try_resolve("Output", run_id, bundle_filename)

    def _publish_and_serve_official_bundle(run_id: str, bundle_filename: str, zip_bytes: bytes) -> Response:
        """Publish freshly built official bundle bytes atomically to
        reference_artifacts/Output/<run_id>/ (idempotent on identical bytes,
        409 on conflicting bytes -- the stored artifact is never replaced),
        then serve the stored bytes."""
        try:
            published = paths.artifact_store.publish_bytes("Output", run_id, bundle_filename, zip_bytes)
        except ArtifactConflictError as exc:
            raise HTTPException(status_code=409, detail=sanitizer.sanitize_value(str(exc))) from None
        return _serve_stored_artifact(published.path, bundle_filename, disposition="reused" if published.reused else "published")

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard_page():
        if not DASHBOARD_HTML_PATH.exists():
            raise HTTPException(status_code=404, detail="dashboard page not found")
        return DASHBOARD_HTML_PATH.read_text(encoding="utf-8")

    @app.get("/api/version")
    def get_version():
        """Read-only server/build identity, so an operator can tell
        whether the currently-running process has picked up a code change
        (e.g. after a fix, without a version bump here the only way to
        confirm was to exercise a specific known-fixed behavior). Reports
        only versions/timestamps -- never a local filesystem path or any
        secret.
        """
        return {
            "application_version": rulereveal_version,
            "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
            "generator_version": GENERATOR_VERSION,
            "source_snapshot": _source_snapshot(),
            "process_started_at": process_started_at,
        }

    def _resolve_run(run_id: str) -> run_catalog.RunRecord:
        if not is_valid_run_id(run_id):
            raise HTTPException(status_code=400, detail="invalid run_id")
        records = {r.run_id: r for r in run_catalog.discover_runs(paths.data_root / "runs")}
        record = records.get(run_id)
        if record is None:
            raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")
        return record

    def _resolve_run_strict(run_id: str) -> run_catalog.RunRecord:
        """Like _resolve_run, but for the official validation-report
        endpoints: distinguishes "run not found" (404) from "a run
        directory exists here, but its manifest is not internally
        consistent" (409) -- required so an official report can never be
        silently built from a run whose recorded run_id/seed/config-hash
        don't agree with each other (see
        rulereveal.run_catalog.load_and_validate_run_manifest for the
        exact mutual-consistency assertions). discover_runs (used by
        _resolve_run) silently excludes an inconsistent run from the
        catalog instead -- appropriate for run listing/browsing, but not
        precise enough for an endpoint whose whole job is asserting
        identity before rendering a PDF.
        """
        if not is_valid_run_id(run_id):
            raise HTTPException(status_code=400, detail="invalid run_id")
        run_dir = paths.data_root / "runs" / run_id
        if not run_dir.is_dir():
            raise HTTPException(status_code=404, detail=f"run {run_id!r} not found")
        try:
            return run_catalog.load_and_validate_run_manifest(run_dir)
        except ValidationError as exc:
            raise HTTPException(
                status_code=409,
                detail=f"run {run_id!r} failed identity/integrity verification -- refusing to build an official report: {exc}",
            ) from None

    def _matrix_dir_for(run_id: str) -> Path:
        # Official (external) matrices live only in the live artifact store
        # and are opened through the temporary workspace; the primary slot
        # remains the demo/manual publish location and is used only when no
        # official core Input exists for the run.
        official_dir = _core_dir_for_track(run_id, published_slots.EXTERNAL_TRACK)
        if official_dir is not None:
            return official_dir
        matrix_dir = paths.matrices_root / run_id
        if not matrix_dir.is_dir():
            raise HTTPException(status_code=404, detail="awaiting compatible agent matrices for this run")
        return matrix_dir

    def _resolve_full_config(cfg: ExperimentConfigIn) -> dict:
        record = _resolve_run(cfg.run_id)
        matrix_dir = _matrix_dir_for(cfg.run_id)
        return {
            "menu_run_dir": str(record.run_dir),
            "matrix_run_dir": str(matrix_dir),
            "output_dir": str(paths.results_root),
            "domain": cfg.domain,
            "deployment_condition": cfg.deployment_condition,
            "distance_type": cfg.distance_type,
            "mode": cfg.mode,
            "epsilon": cfg.epsilon,
            "budget_max": cfg.budget_max,
            "seed": cfg.seed,
            "methods": cfg.methods,
            "reference_priors": cfg.reference_priors,
        }

    def _safe_result_dir(result_id: str) -> Path:
        if ".." in Path(result_id).parts:
            raise HTTPException(status_code=400, detail="invalid result_id")
        root = paths.results_root.resolve()
        candidate = (paths.results_root / result_id).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid result_id") from None
        if not candidate.is_dir():
            raise HTTPException(status_code=404, detail="result not found")
        # Best-effort, idempotent upgrade of an older result to the current
        # schema (see rulereveal.j6.ensure_current_format_result) on every
        # read -- so a result loaded directly by ID (not just through a
        # fresh /api/run-required-stages call) also gets its stopping
        # reasons/selection trace filled in when that's possible. A result
        # that cannot be migrated is still served (read endpoints already
        # degrade gracefully field-by-field, e.g. selection-trace's
        # "not_recorded") -- only the cache-hit decision in
        # run_required_stages treats an unmigratable result as not reusable.
        ensure_current_format_result(candidate)
        return candidate

    def _job_thread(job: Job) -> None:
        job.status = "running"
        job.started_at = time.time()
        try:
            result_dir = run_experiment(job.full_config, cancel_check=job.cancel_event.is_set)
            job.result_dir = str(result_dir.relative_to(paths.results_root))
            job.status = "completed"
        except ExperimentCancelled:
            job.status = "cancelled"
        except ValidationError as exc:
            job.status = "failed"
            job.error = str(exc)
        except Exception:  # noqa: BLE001 -- never leak an internal traceback to the client
            job.status = "failed"
            job.error = "internal error"
            traceback.print_exc()
        finally:
            job.finished_at = time.time()
            jobs.finish(job)

    def _generation_job_thread(job: Job) -> None:
        job.status = "running"
        job.started_at = time.time()

        def on_stage(stage: str) -> None:
            job.stage = stage

        try:
            result = generate_run(
                subset_config_path=paths.subset_config_path,
                scheduling_config_path=paths.scheduling_config_path,
                seed=job.seed,
                output_dir=paths.data_root,
                preview_output_dir=paths.previews_root,
                skip_previews=paths.previews_root is None,
                menus_per_preview=paths.menus_per_preview,
                force=False,
                on_stage=on_stage,
                cancel_check=job.cancel_event.is_set,
            )
            job.result_dir = result["run_id"]
            # The backend persists the exact Seed bundle automatically for
            # FROZEN runs only: the persisted package embeds the manifest,
            # and the canonical reproduction flow freezes the run before
            # persistence (freeze -> persist). A freshly generated, not-yet-
            # frozen run is deliberately NOT persisted here — persisting it
            # would publish a package whose manifest differs from the
            # documented flow's and permanently occupy the run's Seed slot.
            # Persistence problems never un-complete a finished generation,
            # but a conflict is surfaced on the job so it cannot pass silently.
            try:
                records = {r.run_id: r for r in run_catalog.discover_runs(paths.data_root / "runs")}
                new_record = records.get(result["run_id"])
                if new_record is not None and new_record.manifest.get("run_status") == "frozen":
                    persist_seed_package(paths.artifact_store, new_record, paths.validation_profile_path, sanitizer)
                elif new_record is not None:
                    job.payload = {
                        **(job.payload or {}),
                        "seed_persistence": "not_persisted_run_not_frozen — freeze the run, then persist the Seed package",
                    }
            except ArtifactConflictError as exc:
                job.error = sanitizer.sanitize_value(f"seed package artifact conflict (stored artifact left intact): {exc}")
            except Exception as exc:  # noqa: BLE001 -- persistence must not fail the finished generation
                job.error = sanitizer.sanitize_value(f"seed package persistence failed: {type(exc).__name__}: {exc}")
            job.status = "completed"
        except GenerationCancelled:
            job.status = "cancelled"
        except ValidationError as exc:
            job.status = "failed"
            job.error = str(exc)
        except Exception:  # noqa: BLE001 -- never leak an internal traceback to the client
            job.status = "failed"
            job.error = "internal error"
            traceback.print_exc()
        finally:
            job.finished_at = time.time()
            jobs.finish(job)

    def _require_generation_configured() -> None:
        if paths.subset_config_path is None or paths.scheduling_config_path is None:
            raise HTTPException(status_code=503, detail="menu-bank generation is not configured on this server")

    def _seed_search_job_thread(job: Job) -> None:
        job.status = "running"
        job.started_at = time.time()
        start_seed = job.payload["start_seed"]

        def on_attempt(seed: int, attempt: int) -> None:
            job.payload = {"start_seed": start_seed, "current_seed": seed, "attempt": attempt, "max_attempts": MAX_AUTO_SEED_ATTEMPTS}
            job.stage = f"trying_seed_{seed}"

        try:
            result = auto_select_passing_seed(
                paths.subset_config_path, paths.scheduling_config_path, start_seed, paths.data_root,
                previews_root=paths.previews_root, menus_per_preview=paths.menus_per_preview,
                on_attempt=on_attempt, cancel_check=job.cancel_event.is_set,
            )
            job.payload = {**job.payload, **result} if job.payload else result
            if result["status"] == "found":
                job.result_dir = result["run_id"]
            job.status = "completed"
        except (GenerationCancelled, SeedSearchCancelled):
            job.status = "cancelled"
        except ValidationError as exc:
            job.status = "failed"
            job.error = str(exc)
        except Exception:  # noqa: BLE001 -- never leak an internal traceback to the client
            job.status = "failed"
            job.error = "internal error"
            traceback.print_exc()
        finally:
            job.finished_at = time.time()
            jobs.finish(job)

    def _generate_all_job_thread(job: Job) -> None:
        """End-to-end, fresh-execution generation of all four paper
        deliverables for one run+track, in dependency order (Core Matrices
        -> Main Results -> Robustness -> LLM Case Study). Every stage either
        reads an already-published input, recomputes deterministically
        (rulereveal.study/rulereveal.demo_bundle_export/the readiness
        closures already used by the individual per-bundle endpoints -- no
        second implementation of any of them), or reports a genuine
        blocker. Never calls an external API, never invents data, never
        falls back from a missing Official input to Demo data.

        study.create_study always mints a brand-new study_id (see
        study.create_study), so every run of this job is a genuinely fresh
        execution -- it never selects an existing study from a directory of
        prior runs. reuse_cached_results=False is passed for every study
        created here, and rulereveal.study._execute_coordinate treats that
        as a real instruction: every coordinate, calibration analysis, and
        test evaluation genuinely (re)executes this execution (verified
        byte-for-byte against any existing content-addressed result, never
        assumed identical from the identity match alone -- see that
        function's recompute-and-verify path), so cached is False and a
        recomputed status is recorded for every coordinate. Once this
        execution's study completes, every other study for this run_id is
        marked ineligible for automatic selection (study.
        expire_superseded_studies_for_run), so a stale prior execution can
        never be an implicit fallback again.
        """
        job.status = "running"
        job.started_at = time.time()
        run_id = job.payload["run_id"]
        track = job.payload["track"]
        bundles: dict[str, Any] = {}
        # job_id is already a fresh uuid4 minted once per Generate-All call
        # (JobStore.create_generate_all) -- surfaced explicitly as
        # execution_id so every artifact this run produces can record which
        # Generate-All execution it came from, distinct from study_id (the
        # Main Results study this execution mints).
        execution_id = job.job_id
        job.payload = {**job.payload, "bundles": bundles, "execution_id": execution_id}

        def _set_stage(stage: str) -> None:
            job.stage = stage

        try:
            record = _resolve_run(run_id)

            _set_stage("validating_inputs")
            track_label = "Official" if track == published_slots.EXTERNAL_TRACK else "Demo"
            core_status = _core_status_for_track(run_id, record, track)
            if not core_status.get("matrices_dir_exists") or not core_status.get("valid"):
                raise ValidationError(f"no valid {track_label} Matrix Bundle is published for this run -- publish it in Agent Data first")
            if track == published_slots.EXTERNAL_TRACK and not core_status.get("final_paper_eligible"):
                raise ValidationError("the published Official Matrix Bundle is not externally sourced/paper-eligible")

            deployed_dir = _population_dir_for_track(paths.deployed_algorithms_root, run_id, track)
            llm_dir = _population_dir_for_track(paths.llm_case_study_root, run_id, track)
            if track == published_slots.EXTERNAL_TRACK:
                reference_ids, calibration_ids, test_ids = _agent_ids_by_split(run_id)
                if deployed_dir is None or not deployed_dir.is_dir():
                    raise ValidationError("no Official Deployed Algorithms Bundle is published for this run")
                deployed_checklist = validate_staged_deployed_algorithm_bundle(
                    deployed_dir, reference_agent_ids=reference_ids, calibration_agent_ids=calibration_ids, test_agent_ids=test_ids,
                    llm_agent_ids=_llm_agent_ids(run_id), valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(record),
                )
                if not (deployed_checklist["valid"] and deployed_checklist["final_paper_eligible"]):
                    raise ValidationError(f"Official Deployed Algorithms Bundle is invalid: {deployed_checklist['bundle_errors']}")
                if llm_dir is None or not llm_dir.is_dir():
                    raise ValidationError("no Official LLM Case Study Bundle is published for this run")
                llm_checklist = validate_staged_llm_bundle(llm_dir, valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(record))
                if not llm_checklist["valid"]:
                    raise ValidationError(f"Official LLM Case Study Bundle is invalid: {llm_checklist['bundle_errors']}")
            bundles["core_matrices"] = get_core_matrices_demo_readiness(run_id) if track == published_slots.DEMO_TRACK else get_core_matrices_readiness(run_id)

            _set_stage("generating_core_matrices")
            # Core Matrices is the published upload itself -- nothing to
            # recompute, just re-confirm it right before use.
            bundles["core_matrices"] = get_core_matrices_demo_readiness(run_id) if track == published_slots.DEMO_TRACK else get_core_matrices_readiness(run_id)

            _set_stage("running_main_results")
            matrix_run_dir = _core_dir_for_track(run_id, track)
            study_manifest = build_demo_main_results_study(
                menu_run_dir=record.run_dir, matrix_run_dir=matrix_run_dir, full_config_hash=record.full_config_hash,
                studies_root=_study_paths().studies_root, results_root=paths.results_root, budget_max=study.PRIMARY_BUDGET,
                execution_id=execution_id,
            )
            study_id = study_manifest["study_id"]
            job.payload = {**job.payload, "study_id": study_id}

            _set_stage("running_robustness")
            # Shared upstream artifact: this build produces the SAME
            # canonical cross-regime data Main Results' own readiness
            # requires -- computed once here, then reused by both bundles'
            # readiness checks below (never recomputed twice, never a stale
            # prior-run copy). Both tracks share the same builder; only the
            # source Matrix Bundle and data_source/final_paper_eligible
            # labels differ.
            if track == published_slots.DEMO_TRACK:
                build_robustness_demo_analysis(run_id, BuildDemoAnalysisIn(confirm=True, study_id=study_id, execution_id=execution_id))
                bundles["robustness"] = get_robustness_demo_readiness(run_id)
            else:
                build_robustness_official_analysis(run_id, BuildDemoAnalysisIn(confirm=True, study_id=study_id, execution_id=execution_id))
                bundles["robustness"] = get_robustness_readiness(run_id)

            # Main Results' own readiness is only meaningful once robustness's
            # shared cross-regime artifact (just built above) exists, so it
            # is evaluated here, after "running_robustness", even though it
            # is reported to the user as bundle #2 in the final summary.
            bundles["main_results"] = (
                get_main_results_demo_readiness(run_id, study_id) if track == published_slots.DEMO_TRACK
                else get_main_results_readiness(run_id, study_id)
            )

            _set_stage("analyzing_llm_case_study")
            # Both tracks' LLM readiness is computed fresh on every read
            # already (repeated-decision stability screening + oracle-match
            # + quantitative evaluation are cheap, deterministic lookups
            # over already-published data -- see llm_case_study_bundle.py) --
            # there is no separate "build" step to trigger here.
            bundles["llm_case_study"] = (
                get_llm_case_study_demo_readiness(run_id, study_id) if track == published_slots.DEMO_TRACK
                else get_llm_case_study_readiness(run_id, main_results_study_id=study_id)
            )

            _set_stage("validating_bundles")
            # Final, authoritative re-check of every bundle's readiness --
            # deliberately re-queried rather than trusting the intermediate
            # values above, since Main Results/Robustness/LLM Case Study
            # readiness all depend on each other's just-built artifacts.
            bundles["core_matrices"] = get_core_matrices_demo_readiness(run_id) if track == published_slots.DEMO_TRACK else get_core_matrices_readiness(run_id)
            bundles["main_results"] = (
                get_main_results_demo_readiness(run_id, study_id) if track == published_slots.DEMO_TRACK
                else get_main_results_readiness(run_id, study_id)
            )
            bundles["robustness"] = get_robustness_demo_readiness(run_id) if track == published_slots.DEMO_TRACK else get_robustness_readiness(run_id)
            bundles["llm_case_study"] = (
                get_llm_case_study_demo_readiness(run_id, study_id) if track == published_slots.DEMO_TRACK
                else get_llm_case_study_readiness(run_id, main_results_study_id=study_id)
            )
            job.payload = {**job.payload, "bundles": bundles, "study_id": study_id}
            job.status = "completed"
            _set_stage("done")
        except ValidationError as exc:
            job.status = "failed"
            job.error = str(exc)
            job.payload = {**job.payload, "bundles": bundles}
        except Exception:  # noqa: BLE001 -- never leak an internal traceback to the client
            job.status = "failed"
            job.error = "internal error"
            job.payload = {**job.payload, "bundles": bundles}
            traceback.print_exc()
        finally:
            job.finished_at = time.time()
            jobs.finish(job)

    @app.post("/api/runs/{run_id}/generate-all")
    def generate_all_endpoint(run_id: str, body: GenerateAllIn):
        """Kick off a fresh, end-to-end generation of all four paper
        deliverables for one run+track, in dependency order. Returns a
        job_id immediately; poll GET /api/jobs/{job_id} for stage/status/
        the resulting per-bundle readiness (job.payload["bundles"]).
        """
        _resolve_run(run_id)
        if not body.confirm:
            raise HTTPException(status_code=400, detail="generating all deliverables requires explicit confirmation (confirm=true)")
        internal_track = published_slots.DEMO_TRACK if body.track == "demo" else published_slots.EXTERNAL_TRACK
        dedup_key = f"generate_all:{run_id}:{internal_track}"
        existing_job = jobs.find_active(dedup_key)
        if existing_job is not None:
            return {"status": "job", "job_id": existing_job.job_id, "job_status": existing_job.status}
        job = jobs.create_generate_all(run_id, internal_track, dedup_key)
        thread = threading.Thread(target=_generate_all_job_thread, args=(job,), daemon=True)
        thread.start()
        return {"status": "job", "job_id": job.job_id, "job_status": job.status}

    # --- Reproduction workflow (clean-extraction interface) ------------------
    #
    # The dashboard's complete reproduction surface: persist the frozen Seed,
    # produce every Generated_Input component through the project's normal
    # producer (agent_runner/produce_inputs.py, run as a subprocess job with
    # live progress), and report one aggregate status the Reproduce tab can
    # poll. Nothing here copies hidden results or reads outside the package:
    # the producer only reads the live store and the agent_runner sources.

    def _agent_runner_root() -> Path:
        override = os.environ.get("RULEREVEAL_AGENT_RUNNER_ROOT")
        if override:
            return Path(override).expanduser().resolve()
        return Path(__file__).resolve().parents[3] / "agent_runner"

    # sha256 memoized by (path, size, mtime_ns): the reproduction-status
    # poll would otherwise re-hash ~50 MB of stored artifacts every few
    # seconds. Stored artifacts are immutable (no-overwrite store), so a
    # stat match is a safe identity; any replacement changes mtime/size.
    _sha_cache: dict[str, tuple[tuple[int, int], str]] = {}

    def _cached_sha256(path: Path) -> str:
        stat = path.stat()
        key = str(path)
        ident = (stat.st_size, stat.st_mtime_ns)
        hit = _sha_cache.get(key)
        if hit is not None and hit[0] == ident:
            return hit[1]
        digest = artifact_sha256_file(path)
        _sha_cache[key] = (ident, digest)
        return digest

    _binding_status_cache: dict[str, tuple[tuple, dict]] = {}

    PRODUCE_COMPONENTS = ("core", "deployed", "llm", "all")

    @app.post("/api/runs/{run_id}/seed-package/persist")
    def persist_seed_package_endpoint(run_id: str):
        """Explicitly persist the run's Seed package to the live store.
        Requires the run to be FROZEN first: the package embeds the run
        manifest, and the store never overwrites — persisting an unfrozen
        manifest would permanently occupy the Seed slot with bytes the
        documented freeze-then-persist flow can no longer reproduce.
        Idempotent: an already-stored identical package reports reused."""
        record = _resolve_run_strict(run_id)
        if record.manifest.get("run_status") != "frozen":
            raise HTTPException(status_code=409, detail=(
                "run is not frozen — freeze the run first "
                "(POST /api/runs/{run_id}/freeze with confirm=true), then persist the Seed package"
            ))
        try:
            published = persist_seed_package(paths.artifact_store, record, paths.validation_profile_path, sanitizer)
        except ArtifactConflictError as exc:
            raise HTTPException(status_code=409, detail=sanitizer.sanitize_value(str(exc))) from None
        return {
            "run_id": run_id,
            "sha256": published.sha256,
            "stored": "reused" if published.reused else "published",
        }

    def _produce_inputs_job_thread(job: Job) -> None:
        job.status = "running"
        job.started_at = time.time()
        run_id = job.payload["run_id"]
        component = job.payload["component"]
        log_tail: list[str] = []
        try:
            runner_root = _agent_runner_root()
            script = runner_root / "produce_inputs.py"
            if not script.is_file():
                raise ValidationError("agent_runner/produce_inputs.py not found — the package is incomplete")
            cmd = [
                sys.executable, str(script),
                "--run-id", run_id,
                "--components", component,
                "--artifact-root", str(paths.artifact_store.root),
            ]
            proc = subprocess.Popen(
                cmd, cwd=str(runner_root),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            )
            job.stage = f"producing_{component}"
            assert proc.stdout is not None
            for line in proc.stdout:
                line = line.rstrip("\n")
                if not line:
                    continue
                clean = sanitizer.sanitize_value(line)
                log_tail.append(clean)
                del log_tail[:-40]
                prefix = line.split(":", 1)[0].strip().lower()
                if prefix in ("core", "tie", "deployed", "llm"):
                    job.stage = f"producing_{prefix}"
                job.payload = {**job.payload, "log_tail": list(log_tail)}
                if job.cancel_event.is_set():
                    proc.terminate()
            returncode = proc.wait()
            if job.cancel_event.is_set():
                job.status = "cancelled"
            elif returncode == 0:
                job.status = "completed"
                job.stage = "done"
            else:
                job.status = "failed"
                job.error = sanitizer.sanitize_value(
                    "input production failed (exit code "
                    f"{returncode}): {log_tail[-1] if log_tail else 'no output'}"
                )
        except ValidationError as exc:
            job.status = "failed"
            job.error = str(exc)
        except Exception:  # noqa: BLE001 -- never leak an internal traceback to the client
            job.status = "failed"
            job.error = "internal error"
            traceback.print_exc()
        finally:
            job.payload = {**job.payload, "log_tail": list(log_tail)}
            job.finished_at = time.time()
            jobs.finish(job)

    @app.post("/api/runs/{run_id}/generated-input/produce")
    def produce_generated_input_endpoint(run_id: str, body: ProduceInputsIn):
        """Produce Generated_Input components with the project's normal
        producer (agent_runner/produce_inputs.py) as a background job.
        component: core (publishes the Core matrices, then automatically the
        compact tie structure), deployed, llm, or all. Dependency-gated:
        every component needs the persisted Seed; llm additionally needs the
        preserved Collected_Input. Identical reruns report 'reused existing'
        from the store's no-overwrite contract."""
        _resolve_run(run_id)
        if body.component not in PRODUCE_COMPONENTS:
            raise HTTPException(status_code=400, detail=f"component must be one of {PRODUCE_COMPONENTS}")
        store = paths.artifact_store
        if store.try_resolve("Seed", run_id, SEED_PACKAGE_FILENAME) is None:
            raise HTTPException(status_code=409, detail=(
                "Seed package is not persisted yet — generate the run, freeze it, "
                "and persist the Seed package first"
            ))
        if body.component in ("llm", "all") and store.try_resolve(
            "Collected_Input", run_id, COLLECTED_LLM_FILENAME
        ) is None:
            raise HTTPException(status_code=409, detail=(
                "the preserved LLM Collected_Input is missing from the store — "
                "it ships with the package and is never regenerated"
            ))
        dedup_key = f"produce_inputs:{run_id}:{body.component}"
        existing = jobs.find_active(dedup_key)
        if existing is not None:
            return {"status": "job", "job_id": existing.job_id, "job_status": existing.status}
        job = jobs.create_produce_inputs(run_id, body.component, dedup_key)
        thread = threading.Thread(target=_produce_inputs_job_thread, args=(job,), daemon=True)
        thread.start()
        return {"status": "job", "job_id": job.job_id, "job_status": job.status}

    @app.get("/api/runs/{run_id}/reproduction/status")
    def get_reproduction_status(run_id: str):
        """Aggregate reproduction state for the Reproduce tab: workspace run
        status, per-artifact store inventory (sha256 of everything present),
        witness-binding status, the latest eligible completed study (for
        bundle downloads after a restart), and any active jobs."""
        from rulereveal import tie_validation as _tv

        if not is_valid_run_id(run_id):
            raise HTTPException(status_code=400, detail="invalid run_id")
        records = {r.run_id: r for r in run_catalog.discover_runs(paths.data_root / "runs")}
        record = records.get(run_id)
        store = paths.artifact_store

        def _stored(category: str, filename: str) -> dict:
            path = store.try_resolve(category, run_id, filename)
            return {
                "present": path is not None,
                "sha256": _cached_sha256(path) if path is not None else None,
            }

        from rulereveal.reproducibility_package import REPRODUCIBILITY_PACKAGE_FILENAME

        # BUNDLE_FILENAMES covers 01-05; bundle 06 (reproducibility package)
        # and bundle 07 (tie validation) name themselves in their own modules.
        output_files = {**BUNDLE_FILENAMES, "reproducibility_package": REPRODUCIBILITY_PACKAGE_FILENAME}
        inventory = {
            "seed": {"seed_package.zip": _stored("Seed", SEED_PACKAGE_FILENAME)},
            "collected_input": {
                COLLECTED_LLM_FILENAME: _stored("Collected_Input", COLLECTED_LLM_FILENAME),
                "04_llm_raw_cache.zip": _stored("Collected_Input", "04_llm_raw_cache.zip"),
            },
            "generated_input": {
                GENERATED_CORE_FILENAME: _stored("Generated_Input", GENERATED_CORE_FILENAME),
                _tv.GENERATED_TIE_FILENAME: _stored("Generated_Input", _tv.GENERATED_TIE_FILENAME),
                GENERATED_DEPLOYED_FILENAME: _stored("Generated_Input", GENERATED_DEPLOYED_FILENAME),
                GENERATED_LLM_FILENAME: _stored("Generated_Input", GENERATED_LLM_FILENAME),
            },
            "output": {
                **{fn: _stored("Output", fn) for fn in output_files.values()},
                _tv.TIE_VALIDATION_BUNDLE_FILENAME: _stored("Output", _tv.TIE_VALIDATION_BUNDLE_FILENAME),
            },
        }
        studies = [
            row for row in study.list_studies_for_run(_study_paths(), run_id, eligible_only=True)
            if row.get("status") == "complete"
            and row.get("coordinate_count")
            and row.get("complete_count") == row.get("coordinate_count")
        ]
        studies.sort(key=lambda r: r.get("created_at") or "", reverse=True)
        active_jobs = {}
        for component in PRODUCE_COMPONENTS:
            j = jobs.find_active(f"produce_inputs:{run_id}:{component}")
            if j is not None:
                active_jobs[f"produce_{component}"] = {"job_id": j.job_id, "status": j.status, "stage": j.stage}
        for track in (published_slots.EXTERNAL_TRACK, published_slots.DEMO_TRACK):
            j = jobs.find_active(f"generate_all:{run_id}:{track}")
            if j is not None:
                active_jobs[f"generate_all_{track}"] = {"job_id": j.job_id, "status": j.status, "stage": j.stage}
        return sanitizer.sanitize_value({
            "run_id": run_id,
            "workspace_run": {
                "present": record is not None,
                "run_status": record.manifest.get("run_status") if record is not None else None,
            },
            "store": inventory,
            "witness_binding": _tie_validation_binding_status(run_id),
            "latest_completed_study": studies[0] if studies else None,
            "active_jobs": active_jobs,
        })

    @app.post("/api/runs/{run_id}/paper-bundles/{bundle_type}/regenerate")
    def regenerate_bundle_endpoint(run_id: str, bundle_type: str, body: BundleRegenerateIn):
        """Regenerate ONE bundle from current inputs, refreshing its own
        stale upstream dependency where one exists (Main Results mints a
        fresh study; Robustness rebuilds its shared analysis artifact) --
        never touches the other three bundles, and never asks the caller
        to separately validate/preview a manifest first (that already
        happens automatically inside the readiness computation below).
        """
        if bundle_type not in ("core_matrices", "main_results", "robustness", "llm_case_study"):
            raise HTTPException(status_code=404, detail=f"unknown bundle_type {bundle_type!r}")
        if not body.confirm:
            raise HTTPException(status_code=400, detail="regenerating a bundle requires explicit confirmation (confirm=true)")
        record = _resolve_run(run_id)
        internal_track = published_slots.DEMO_TRACK if body.track == "demo" else published_slots.EXTERNAL_TRACK
        is_demo = internal_track == published_slots.DEMO_TRACK
        # A fresh identifier for THIS regenerate call, distinct from any
        # study_id it may also mint -- mirrors _generate_all_job_thread's
        # execution_id (there, the job_id already fills this role).
        execution_id = uuid.uuid4().hex

        if bundle_type == "core_matrices":
            readiness = get_core_matrices_demo_readiness(run_id) if is_demo else get_core_matrices_readiness(run_id)
            return {"bundle_type": bundle_type, "track": body.track, "execution_id": execution_id, "readiness": readiness}

        if bundle_type == "main_results":
            matrix_run_dir = _core_dir_for_track(run_id, internal_track)
            if matrix_run_dir is None or not matrix_run_dir.is_dir():
                raise HTTPException(status_code=409, detail=f"no valid {body.track} Matrix Bundle is published for this run")
            study_manifest = build_demo_main_results_study(
                menu_run_dir=record.run_dir, matrix_run_dir=matrix_run_dir, full_config_hash=record.full_config_hash,
                studies_root=_study_paths().studies_root, results_root=paths.results_root, budget_max=study.PRIMARY_BUDGET,
                execution_id=execution_id,
            )
            study_id = study_manifest["study_id"]
            readiness = get_main_results_demo_readiness(run_id, study_id) if is_demo else get_main_results_readiness(run_id, study_id)
            return {"bundle_type": bundle_type, "track": body.track, "execution_id": execution_id, "study_id": study_id, "readiness": readiness}

        if bundle_type == "robustness":
            if is_demo:
                build_robustness_demo_analysis(run_id, BuildDemoAnalysisIn(confirm=True, execution_id=execution_id))
                readiness = get_robustness_demo_readiness(run_id)
            else:
                official_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
                if not official_status.get("matrices_dir_exists") or not official_status.get("valid") or not official_status.get("final_paper_eligible"):
                    raise HTTPException(status_code=409, detail="a valid, paper-eligible Official Matrix Bundle must be published for this run before official robustness can be regenerated")
                build_robustness_official_analysis(run_id, BuildDemoAnalysisIn(confirm=True, execution_id=execution_id))
                readiness = get_robustness_readiness(run_id)
            return {"bundle_type": bundle_type, "track": body.track, "execution_id": execution_id, "readiness": readiness}

        # llm_case_study: both tracks compute stability screening/oracle-
        # match/quantitative evaluation fresh on every read already (see
        # llm_case_study_bundle.py) -- "regenerate" is the same computation
        # the readiness endpoint already performs, just re-invoked explicitly.
        readiness = (
            get_llm_case_study_demo_readiness(run_id, body.study_id) if is_demo
            else get_llm_case_study_readiness(run_id, main_results_study_id=body.study_id)
        )
        return {"bundle_type": bundle_type, "track": body.track, "readiness": readiness}

    def _safe_matrix_dir_for_deletion(run_id: str) -> Path:
        """Path-containment + cross-root identity safeguard for the one
        net-new destructive capability in this feature (demo delete/
        regenerate). Mirrors _safe_result_dir's defense-in-depth exactly:
        strictly inside matrices_root, never equal to/parent of any other
        server root, and a structurally valid run_id.
        """
        if not is_valid_run_id(run_id):
            raise HTTPException(status_code=400, detail="invalid run_id")
        matrices_root_resolved = paths.matrices_root.resolve()
        candidate = (paths.matrices_root / run_id).resolve()
        if candidate == matrices_root_resolved:
            raise HTTPException(status_code=400, detail="refusing to operate on matrices_root itself")
        try:
            candidate.relative_to(matrices_root_resolved)
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid matrix directory") from None
        for other_root in (paths.data_root, paths.results_root, paths.previews_root):
            if other_root is None:
                continue
            other_resolved = other_root.resolve()
            if candidate == other_resolved or other_resolved in candidate.parents or candidate in other_resolved.parents:
                raise HTTPException(status_code=400, detail="refusing to operate on a path that aliases another server root")
        return candidate

    def _demo_owned_splits(matrix_dir: Path) -> set[str]:
        manifest_path = matrix_dir / "manifest.json"
        if not manifest_path.exists():
            return set()
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return set()
        by_split = manifest.get("data_source_by_split")
        if by_split:
            return {s for s, src in by_split.items() if src == DATA_SOURCE_DEMO}
        return {"reference", "calibration", "test"} if manifest.get("data_source") == DATA_SOURCE_DEMO else set()

    # --- Runs -----------------------------------------------------------------

    @app.get("/api/runs")
    def list_runs():
        records = run_catalog.discover_runs(paths.data_root / "runs")
        return [
            {
                "run_id": r.run_id, "root_seed": r.root_seed, "short_config_hash": r.short_config_hash,
                "full_config_hash": r.full_config_hash, "generator_version": r.generator_version,
                "run_schema_version": r.manifest.get("run_schema_version"),
                "generation_timestamp": r.generation_timestamp,
                "run_status": r.manifest.get("run_status", "unknown"),
                "matrices_available": (paths.matrices_root / r.run_id).is_dir(),
                "results_available": (paths.results_root / r.run_id).is_dir() if paths.results_root.exists() else False,
            }
            for r in records
        ]

    @app.get("/api/runs/{run_id}")
    def get_run(run_id: str):
        record = _resolve_run(run_id)
        matrices_available = (paths.matrices_root / run_id).is_dir()
        return {"manifest": sanitizer.sanitize_value(record.manifest), "matrices_available": matrices_available}

    # --- Generation (browser supplies only a seed; every path is server-resolved) --

    @app.post("/api/validate-generation-config")
    def validate_generation_config_endpoint(body: GenerateRunIn):
        _require_generation_configured()
        validation = validate_generation_config(
            paths.subset_config_path, paths.scheduling_config_path, body.seed, runs_root=paths.data_root / "runs",
        )
        # "report" is purely a grouped/labeled/summarized presentation of the
        # exact checks above (see rulereveal.validation_report) -- never a
        # second, independent computation. Additive field: every key this
        # endpoint has always returned (valid/checks/predicted_run_id/
        # configuration_hash/existing_run) stays exactly as before. This is
        # a *draft* check for a proposed seed against the repository's
        # current configuration -- never the selected existing run's own
        # official report (see /api/runs/{run_id}/pre-generation-validation
        # for that). Sanitized as a whole (raw checks and report alike) so
        # neither the JSON payload nor the dashboard's "Technical details"
        # raw-field disclosure can ever surface a local filesystem path.
        return sanitizer.sanitize_value({**validation, "report": build_pregeneration_report(validation)})

    @app.get("/api/validate-generation-config/pdf")
    def validate_generation_config_pdf(seed: int):
        _require_generation_configured()
        validation = sanitizer.sanitize_value(validate_generation_config(
            paths.subset_config_path, paths.scheduling_config_path, seed, runs_root=paths.data_root / "runs",
        ))
        pdf_bytes = render_pregeneration_pdf(validation, seed)
        # "draft-" prefix and filename shape are deliberate (see the Generate
        # tab's draft-vs-official separation): this PDF is a proposed-seed
        # check against the repository's current configuration, never the
        # selected existing run's official report, and must never be
        # mistaken for one -- even by its downloaded filename.
        filename = f"draft-pre-generation-seed-{seed}-validation.pdf"
        return Response(
            content=pdf_bytes, media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.post("/api/generate-run")
    def generate_run_endpoint(body: GenerateRunIn):
        _require_generation_configured()
        validation = validate_generation_config(
            paths.subset_config_path, paths.scheduling_config_path, body.seed, runs_root=paths.data_root / "runs",
        )
        if not validation["valid"]:
            failing = [c["requirement"] for c in validation["checks"] if c["status"] == "fail"]
            raise HTTPException(status_code=422, detail=f"invalid generation configuration: {failing}")

        run_id = validation["predicted_run_id"]
        existing_run = validation["existing_run"] or {"status": "none"}

        # A directory already exists at this run ID but doesn't validate, or
        # validates against a *different* configuration (short-hash
        # collision) -- never safe to write into automatically. The
        # dashboard never exposes force/overwrite; this must be resolved by
        # hand (or, for a corrupted-but-cataloged run, via the existing
        # archive workflow once it can be resolved).
        if existing_run["status"] in ("corrupted", "hash_mismatch"):
            raise HTTPException(status_code=409, detail=existing_run["explanation"])

        # Same seed + configuration reproducing an already-published run is
        # the expected, correct result of determinism -- reuse it instantly
        # rather than starting a redundant background job or treating it as
        # an error. Frozen runs are reused identically (reuse never writes
        # anything, so freeze protection is not implicated).
        if existing_run["status"] in ("valid_identical", "frozen_identical"):
            return {
                "status": "existing_run", "run_id": run_id, "run_status": existing_run.get("run_status"),
                "message": existing_run["explanation"],
            }

        dedup_key = f"generate:{run_id}"
        existing_job = jobs.find_active(dedup_key)
        if existing_job is not None:
            return {"status": "job", "job_id": existing_job.job_id, "job_status": existing_job.status, "predicted_run_id": run_id}

        job = jobs.create_generation(body.seed, dedup_key)
        thread = threading.Thread(target=_generation_job_thread, args=(job,), daemon=True)
        thread.start()
        return {"status": "job", "job_id": job.job_id, "job_status": job.status, "predicted_run_id": run_id}

    @app.post("/api/auto-select-seed")
    def auto_select_seed_endpoint(body: AutoSelectSeedIn):
        _require_generation_configured()
        dedup_key = f"seed_search:{body.start_seed}"
        existing_job = jobs.find_active(dedup_key)
        if existing_job is not None:
            return {"status": "job", "job_id": existing_job.job_id, "job_status": existing_job.status}

        job = jobs.create_seed_search(body.start_seed, dedup_key)
        thread = threading.Thread(target=_seed_search_job_thread, args=(job,), daemon=True)
        thread.start()
        return {"status": "job", "job_id": job.job_id, "job_status": job.status}

    # --- Post-generation requirements / editable validation profile ----------------

    @app.get("/api/validation-profile")
    def get_validation_profile():
        overrides = load_profile_overrides(paths.validation_profile_path)
        return {
            "overrides": overrides, "profile": resolve_validation_profile(overrides),
            "defaults": DEFAULT_VALIDATION_PROFILE, "labels": PROFILE_FIELD_LABELS,
        }

    @app.put("/api/validation-profile")
    def put_validation_profile(body: ValidationProfileIn):
        save_profile_overrides(paths.validation_profile_path, body.overrides)
        return {
            "overrides": body.overrides, "profile": resolve_validation_profile(body.overrides),
            "defaults": DEFAULT_VALIDATION_PROFILE, "labels": PROFILE_FIELD_LABELS,
        }

    @app.post("/api/validation-profile/reset")
    def reset_validation_profile():
        save_profile_overrides(paths.validation_profile_path, {})
        return {
            "overrides": {}, "profile": resolve_validation_profile(None),
            "defaults": DEFAULT_VALIDATION_PROFILE, "labels": PROFILE_FIELD_LABELS,
        }

    def _requirements_with_freeze_eligibility(record: run_catalog.RunRecord) -> tuple[dict, bool, dict]:
        """(active-profile result, freeze_eligible, custom_targets).

        Freeze eligibility always reflects the confirmed default targets,
        completely independent of whatever profile produced the displayed
        checks -- mirrors the freeze endpoint's own evaluation call
        (profile_overrides=None) exactly, just for read-only display here.
        """
        return seed_bundle_requirements(record, paths.validation_profile_path)

    @app.get("/api/runs/{run_id}/requirements")
    def get_run_requirements(run_id: str):
        # Official, selected-run-scoped report: resolved strictly (409, not
        # a silent 404, if the run's own manifest is internally
        # inconsistent) and derived only from this run's saved manifest --
        # never from the Generate tab's draft seed input or any other
        # mutable/global UI state.
        record = _resolve_run_strict(run_id)
        result, freeze_eligible, _custom_targets = _requirements_with_freeze_eligibility(record)
        # "report" groups/labels/summarizes the exact checks in `result`
        # (see rulereveal.validation_report) -- additive field, every key
        # this endpoint has always returned (valid/profile/checks) stays
        # exactly as before.
        report = build_postgeneration_report(result, freeze_eligible=freeze_eligible)
        return sanitizer.sanitize_value({**result, "freeze_eligible": freeze_eligible, "report": report})

    @app.get("/api/runs/{run_id}/requirements/pdf")
    def get_run_requirements_pdf(run_id: str):
        record = _resolve_run_strict(run_id)
        result, freeze_eligible, custom_targets = _requirements_with_freeze_eligibility(record)
        run_meta = {
            "run_id": record.run_id, "root_seed": record.root_seed, "full_config_hash": record.full_config_hash,
            "generator_version": record.generator_version, "run_schema_version": record.manifest.get("run_schema_version"),
            "run_status": record.manifest.get("run_status", "unknown"),
        }
        result = sanitizer.sanitize_value(result)
        run_meta = sanitizer.sanitize_value(run_meta)
        pdf_bytes = render_postgeneration_pdf(result, run_meta, freeze_eligible=freeze_eligible, custom_targets=custom_targets)
        filename = f"{run_id}-post-generation-validation.pdf"
        return Response(
            content=pdf_bytes, media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/runs/{run_id}/seed-package")
    def download_run_seed_package(run_id: str):
        """The raw generated menu-bank ("Seed") directory for this run,
        zipped verbatim: manifest.json plus every candidate/matched_
        deployment/shifted_deployment subset+scheduling CSV the manifest
        itself records (the exact file list rulereveal.run_catalog.
        verify_run_files already checksums -- never a raw directory walk
        that could pick up stray files), plus the post-generation
        validation PDF. Persisted once to reference_artifacts/Seed/
        <run_id>/ and thereafter served from the stored bytes -- see
        rulereveal.seed_bundle for the single shared core operation.
        """
        record = _resolve_run_strict(run_id)
        # Persist-then-serve: one core operation (rulereveal.seed_bundle,
        # shared with generation jobs and the CLI) publishes the package to
        # reference_artifacts/Seed/<run_id>/ exactly once; every download
        # serves the stored bytes, so downloaded sha256 == stored sha256.
        try:
            published = persist_seed_package(paths.artifact_store, record, paths.validation_profile_path, sanitizer)
        except ArtifactConflictError as exc:
            raise HTTPException(status_code=409, detail=sanitizer.sanitize_value(str(exc))) from None
        data = published.path.read_bytes()
        filename = f"{run_id}_seed_package.zip"
        return Response(
            content=data, media_type="application/zip",
            headers={
                "Content-Disposition": f'attachment; filename="{filename}"',
                "X-Artifact-SHA256": published.sha256,
                "X-Artifact-Stored": "reused" if published.reused else "published",
            },
        )

    @app.get("/api/runs/{run_id}/pre-generation-validation")
    def get_run_pregeneration_validation(run_id: str):
        """The official, selected-run-scoped pre-generation identity
        report -- derived exclusively from this run's own saved
        manifest.json (root_seed, full/short configuration hash,
        generator/schema version, recorded config-file checksums). Takes
        no seed/config query parameter at all, by construction: there is
        no way for a client to make this endpoint reflect any seed or
        configuration other than the one this specific, already-published
        run actually recorded (see rulereveal.run_pregeneration_identity).
        """
        record = _resolve_run_strict(run_id)
        identity_result = evaluate_run_pregeneration_identity(record.manifest, run_dir=record.run_dir)
        report = build_run_pregeneration_identity_report(identity_result)
        return sanitizer.sanitize_value({**identity_result, "report": report})

    @app.get("/api/runs/{run_id}/pre-generation-validation/pdf")
    def get_run_pregeneration_validation_pdf(run_id: str):
        record = _resolve_run_strict(run_id)
        identity_result = sanitizer.sanitize_value(evaluate_run_pregeneration_identity(record.manifest, run_dir=record.run_dir))
        pdf_bytes = render_run_pregeneration_identity_pdf(identity_result)
        filename = f"{run_id}-pre-generation-validation.pdf"
        return Response(
            content=pdf_bytes, media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # --- Manual freeze / unfreeze ---------------------------------------------------

    def _write_manifest_fields(run_dir: Path, updates: dict) -> None:
        """Atomically add/update top-level manifest.json fields.

        Never touches any of the manifest's recorded CSV checksums (those
        cover the six banks' data files, none of which this ever writes),
        so freeze/unfreeze can never invalidate a run's provenance -- only
        the manifest's own run_status/freeze bookkeeping fields change.
        """
        manifest_path = run_dir / "manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key, value in updates.items():
            if value is None:
                manifest.pop(key, None)
            else:
                manifest[key] = value
        tmp_path = manifest_path.with_suffix(".json.tmp")
        tmp_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        tmp_path.replace(manifest_path)

    @app.post("/api/runs/{run_id}/freeze")
    def freeze_run(run_id: str, body: ConfirmIn):
        record = _resolve_run(run_id)
        if not body.confirm:
            raise HTTPException(status_code=400, detail="freezing requires explicit confirmation (confirm=true)")
        if record.manifest.get("run_status") == "frozen":
            return {"run_id": run_id, "run_status": "frozen", "already_frozen": True}

        # Freezing always uses the confirmed default targets -- a custom,
        # possibly relaxed active validation profile can never qualify a
        # run for freezing.
        result = evaluate_run_requirements(record.run_dir, profile_overrides=None)
        if not result["valid"]:
            failing = [c["requirement"] for c in result["checks"] if c["status"] == "fail"]
            raise HTTPException(
                status_code=422,
                detail=f"cannot freeze: {len(failing)} requirement(s) fail under the confirmed default targets: {failing}",
            )
        _write_manifest_fields(
            record.run_dir, {"run_status": "frozen", "frozen_at": datetime.now(timezone.utc).isoformat()},
        )
        return {"run_id": run_id, "run_status": "frozen", "validation": result}

    @app.post("/api/runs/{run_id}/unfreeze")
    def unfreeze_run(run_id: str, body: ConfirmIn):
        record = _resolve_run(run_id)
        if not body.confirm:
            raise HTTPException(status_code=400, detail="unfreezing requires explicit confirmation (confirm=true)")
        if record.manifest.get("run_status") != "frozen":
            return {"run_id": run_id, "run_status": record.manifest.get("run_status", "unknown"), "already_unfrozen": True}
        _write_manifest_fields(
            record.run_dir,
            {"run_status": "generated", "frozen_at": None, "unfrozen_at": datetime.now(timezone.utc).isoformat()},
        )
        return {"run_id": run_id, "run_status": "generated"}

    # --- Safe archive (archive-first; never a permanent delete) --------------------

    @app.get("/api/runs/{run_id}/archive-preview")
    def archive_preview(run_id: str):
        record = _resolve_run(run_id)
        preview_dir = (paths.previews_root / "runs" / run_id) if paths.previews_root is not None else None
        return {
            "run_id": run_id, "root_seed": record.root_seed, "full_config_hash": record.full_config_hash,
            "run_status": record.manifest.get("run_status", "unknown"),
            "menu_dir": str(record.run_dir),
            "preview_dir": str(preview_dir) if preview_dir is not None else None,
            "matrices_exist": (paths.matrices_root / run_id).is_dir(),
            "results_exist": (paths.results_root / run_id).is_dir() if paths.results_root.exists() else False,
            "frozen": record.manifest.get("run_status") == "frozen",
        }

    @app.post("/api/runs/{run_id}/archive")
    def archive_run(run_id: str, body: ArchiveRunIn):
        record = _resolve_run(run_id)
        if not body.confirm:
            raise HTTPException(status_code=400, detail="archiving requires explicit confirmation (confirm=true)")
        was_frozen = record.manifest.get("run_status") == "frozen"
        if was_frozen and not (body.reason or "").strip():
            raise HTTPException(
                status_code=409,
                detail="frozen runs cannot be archived without an explicit reason -- unfreeze this run first, "
                "or provide `reason` (e.g. \"superseded by <confirmed change>\") to archive it as superseded",
            )

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        # A recoverable, browsable archive -- never a trash/deletion queue:
        # see GET /api/archived-runs for continued inspection/download.
        archive_root = paths.data_root / "_archived" / "runs"
        archive_root.mkdir(parents=True, exist_ok=True)
        archived_id = f"{run_id}-{timestamp}"
        dest = archive_root / archived_id

        preview_src = (paths.previews_root / "runs" / run_id) if paths.previews_root is not None else None
        preview_archived = False
        try:
            shutil.move(str(record.run_dir), str(dest))
            (dest / "archive_metadata.json").write_text(
                json.dumps(
                    {
                        "archived_id": archived_id, "original_run_id": run_id, "archived_at": timestamp,
                        "reason": body.reason, "was_frozen": was_frozen,
                        "status": "archived_superseded" if was_frozen else "archived",
                        "final_paper_compatible": False,
                    },
                    indent=2, sort_keys=True,
                ),
                encoding="utf-8",
            )
            if preview_src is not None and preview_src.is_dir():
                preview_archive_root = paths.previews_root / "_archived" / "runs"
                preview_archive_root.mkdir(parents=True, exist_ok=True)
                shutil.move(str(preview_src), str(preview_archive_root / archived_id))
                preview_archived = True
        except Exception:
            # Roll back to a single consistent state: either fully active
            # or fully archived, never split across two locations.
            if dest.exists() and not record.run_dir.exists():
                (dest / "archive_metadata.json").unlink(missing_ok=True)
                shutil.move(str(dest), str(record.run_dir))
            raise HTTPException(status_code=500, detail="archive failed and was rolled back; nothing was left partially archived") from None

        records = run_catalog.discover_runs(paths.data_root / "runs")
        run_catalog.write_catalog(run_catalog.build_data_catalog(records), paths.data_root / "catalog.json")
        if paths.previews_root is not None:
            preview_catalog = run_catalog.build_preview_catalog(records, paths.previews_root / "runs")
            run_catalog.write_catalog(preview_catalog, paths.previews_root / "catalog.json")

        return {
            "run_id": run_id, "archived_id": archived_id, "archived_to": str(dest), "preview_archived": preview_archived,
            "reason": body.reason, "was_frozen": was_frozen,
            "matrices_preserved": (paths.matrices_root / run_id).is_dir(),
            "results_preserved": (paths.results_root / run_id).is_dir() if paths.results_root.exists() else False,
        }

    _ARCHIVED_ID_RE = re.compile(r"^seed_(-?\d+)_cfg_[0-9a-f]{12}-\d{8}T\d{6}Z$")

    def _resolve_archived_run(archived_id: str) -> Path:
        """Resolve (and validate) one archived run's directory, entirely
        independent of the active run catalog -- an archived run is never
        discoverable through /api/runs, but remains directly inspectable/
        downloadable by its own archived_id (never a silently-chosen
        "latest"), matching the confirmed "recoverable archive, not
        deletion" mechanism (see rulereveal.server.archive_run).
        """
        if not _ARCHIVED_ID_RE.match(archived_id):
            raise HTTPException(status_code=400, detail="invalid archived_id")
        archive_root = (paths.data_root / "_archived" / "runs").resolve()
        candidate = (archive_root / archived_id).resolve()
        if candidate != archive_root and archive_root not in candidate.parents:
            raise HTTPException(status_code=400, detail="invalid archived_id")
        if not candidate.is_dir() or not (candidate / "manifest.json").is_file():
            raise HTTPException(status_code=404, detail="archived run not found")
        return candidate

    def _assert_manifest_self_consistent(manifest: dict, label: str) -> None:
        """Identity-consistency gate for an official report built from a
        manifest that isn't resolved through _resolve_run_strict (e.g. an
        archived run, whose directory name is "<run_id>-<timestamp>", not
        the run_id itself, so load_and_validate_run_manifest's
        directory-name check does not apply). Asserts the manifest's own
        run_id, root_seed, and full/short configuration hash are mutually
        consistent -- the same identity dimensions _resolve_run_strict
        checks, adapted to a manifest read directly off disk. Raises a
        409, never lets a mixed/inconsistent report render.
        """
        run_id = manifest.get("run_id")
        root_seed = manifest.get("root_seed")
        full_hash = manifest.get("full_config_hash")
        short_hash = manifest.get("short_config_hash")
        generator_version = manifest.get("generator_version")
        problems: list[str] = []
        if not (run_id and isinstance(root_seed, int) and full_hash and short_hash and generator_version):
            problems.append("manifest is missing one or more required identity fields (run_id/root_seed/full_config_hash/short_config_hash/generator_version)")
        else:
            if build_run_id(root_seed, full_hash) != run_id:
                problems.append("recorded run_id does not match seed_<root_seed>_cfg_<hash> recomputed from the manifest's own root_seed/full_config_hash")
            if not full_hash.startswith(short_hash):
                problems.append("recorded short_config_hash is not a prefix of recorded full_config_hash")
        if problems:
            raise HTTPException(status_code=409, detail=f"{label} failed identity/integrity verification: {'; '.join(problems)}")

    def _archived_run_record(archived_id: str) -> tuple[Path, dict, dict]:
        archived_dir = _resolve_archived_run(archived_id)
        manifest = json.loads((archived_dir / "manifest.json").read_text(encoding="utf-8"))
        metadata_path = archived_dir / "archive_metadata.json"
        metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {
            "archived_id": archived_id, "status": "archived", "final_paper_compatible": False,
        }
        return archived_dir, manifest, metadata

    @app.get("/api/archived-runs")
    def list_archived_runs():
        """Every archived (never-deleted) run, newest first -- clearly
        never part of /api/runs's active listing, so an archived/superseded
        run can never be mistaken for the current final run.
        """
        archive_root = paths.data_root / "_archived" / "runs"
        if not archive_root.is_dir():
            return {"runs": []}
        entries = []
        for child in sorted(archive_root.iterdir(), reverse=True):
            manifest_path = child / "manifest.json"
            if not child.is_dir() or not manifest_path.is_file():
                continue
            try:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                continue
            metadata_path = child / "archive_metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
            entries.append({
                "archived_id": child.name,
                "original_run_id": metadata.get("original_run_id", manifest.get("run_id")),
                "root_seed": manifest.get("root_seed"), "full_config_hash": manifest.get("full_config_hash"),
                "generator_version": manifest.get("generator_version"),
                "archived_at": metadata.get("archived_at"), "reason": metadata.get("reason"),
                "was_frozen": metadata.get("was_frozen"), "status": metadata.get("status", "archived"),
                "final_paper_compatible": metadata.get("final_paper_compatible", False),
            })
        return {"runs": entries}

    @app.get("/api/archived-runs/{archived_id}")
    def get_archived_run(archived_id: str):
        archived_dir, manifest, metadata = _archived_run_record(archived_id)
        return sanitizer.sanitize_value({
            "archived_id": archived_id, "manifest": manifest, "archive_metadata": metadata,
            "matrices_exist": (paths.matrices_root / metadata.get("original_run_id", manifest.get("run_id"))).is_dir(),
        })

    @app.get("/api/archived-runs/{archived_id}/menus/{domain}/{bank}")
    def list_archived_bank_menus(archived_id: str, domain: str, bank: str):
        archived_dir, _manifest, _metadata = _archived_run_record(archived_id)
        fake_record = run_catalog.RunRecord(
            run_id=archived_id, root_seed=_manifest.get("root_seed", 0),
            full_config_hash=_manifest.get("full_config_hash", ""), short_config_hash=_manifest.get("short_config_hash", ""),
            generator_version=_manifest.get("generator_version", ""), generation_timestamp=_manifest.get("generation_timestamp", ""),
            run_dir=archived_dir, manifest=_manifest,
        )
        return _list_bank_menus_for_record(fake_record, domain, bank)

    @app.get("/api/archived-runs/{archived_id}/menus/{domain}/{bank}/{menu_id}")
    def get_archived_menu_detail(archived_id: str, domain: str, bank: str, menu_id: str):
        archived_dir, _manifest, _metadata = _archived_run_record(archived_id)
        fake_record = run_catalog.RunRecord(
            run_id=archived_id, root_seed=_manifest.get("root_seed", 0),
            full_config_hash=_manifest.get("full_config_hash", ""), short_config_hash=_manifest.get("short_config_hash", ""),
            generator_version=_manifest.get("generator_version", ""), generation_timestamp=_manifest.get("generation_timestamp", ""),
            run_dir=archived_dir, manifest=_manifest,
        )
        detail = _load_menu_detail(fake_record, domain, bank, menu_id, include_paired=True)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"menu {menu_id!r} not found in {domain}/{bank}")
        return detail

    @app.get("/api/archived-runs/{archived_id}/postgeneration-report")
    def get_archived_postgeneration_report(archived_id: str):
        archived_dir, manifest, metadata = _archived_run_record(archived_id)
        _assert_manifest_self_consistent(manifest, f"archived run {archived_id!r}")
        result = evaluate_run_requirements(archived_dir)
        report = build_postgeneration_report(result, freeze_eligible=result["valid"])
        return sanitizer.sanitize_value({"archived_id": archived_id, "archive_metadata": metadata, "report": report})

    @app.get("/api/archived-runs/{archived_id}/postgeneration-report.pdf")
    def get_archived_postgeneration_pdf(archived_id: str):
        archived_dir, manifest, metadata = _archived_run_record(archived_id)
        _assert_manifest_self_consistent(manifest, f"archived run {archived_id!r}")
        result = evaluate_run_requirements(archived_dir)
        run_meta = {
            "run_id": f"{archived_id} (ARCHIVED/SUPERSEDED -- not final-paper-compatible)",
            "root_seed": manifest.get("root_seed"), "full_config_hash": manifest.get("full_config_hash"),
            "generator_version": manifest.get("generator_version"), "run_schema_version": manifest.get("run_schema_version"),
            "run_status": f"archived ({metadata.get('reason') or 'no reason recorded'})",
        }
        result = sanitizer.sanitize_value(result)
        run_meta = sanitizer.sanitize_value(run_meta)
        pdf_bytes = render_postgeneration_pdf(result, run_meta, freeze_eligible=False)
        return Response(
            content=pdf_bytes, media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{archived_id}-ARCHIVED-postgeneration.pdf"'},
        )

    # --- Menu inspection (read-only; menu_id/domain/bank/base_menu_id are ---
    # --- always resolved server-side by filtering an in-memory DataFrame,  ---
    # --- never interpolated into a filesystem path) -------------------------

    def _bank_dir(record: run_catalog.RunRecord, domain: str, bank: str) -> Path:
        if domain not in DOMAINS:
            raise HTTPException(status_code=400, detail=f"invalid domain {domain!r}, expected one of {DOMAINS}")
        if bank not in BANKS:
            raise HTTPException(status_code=400, detail=f"invalid bank {bank!r}, expected one of {BANKS}")
        bank_dir = record.run_dir / bank / domain
        if not (bank_dir / "menus.csv").exists():
            raise HTTPException(status_code=404, detail="bank not found for this run")
        return bank_dir

    def _paired_bank(bank: str) -> str | None:
        if bank == "matched_deployment":
            return "shifted_deployment"
        if bank == "shifted_deployment":
            return "matched_deployment"
        return None

    def _menu_summary_row(bank_dir: Path, menu_id: str) -> dict | None:
        summary_path = bank_dir / "menu_summary.csv"
        if not summary_path.exists():
            return None
        summary_df = pd.read_csv(summary_path, keep_default_na=False)
        matches = summary_df[summary_df["menu_id"] == menu_id]
        if matches.empty:
            return None
        return _records_with_nan_as_none(matches)[0]

    def _load_menu_detail(record: run_catalog.RunRecord, domain: str, bank: str, menu_id: str, include_paired: bool) -> dict | None:
        bank_dir = _bank_dir(record, domain, bank)
        menus_df = pd.read_csv(bank_dir / "menus.csv", keep_default_na=False)
        matches = menus_df[menus_df["menu_id"] == menu_id]
        if matches.empty:
            return None
        menu_row = _records_with_nan_as_none(matches)[0]

        detail: dict = {"domain": domain, "bank": bank, "menu": menu_row, "oracle": _menu_summary_row(bank_dir, menu_id)}

        if domain == "subset":
            items_df = pd.read_csv(bank_dir / "items.csv", keep_default_na=False)
            comps_df = pd.read_csv(bank_dir / "complementarities.csv", keep_default_na=False)
            detail["items"] = _records_with_nan_as_none(
                items_df[items_df["menu_id"] == menu_id].sort_values("item_index", kind="mergesort")
            )
            detail["complementarities"] = _records_with_nan_as_none(comps_df[comps_df["menu_id"] == menu_id])
        else:
            jobs_df = pd.read_csv(bank_dir / "jobs.csv", keep_default_na=False)
            detail["jobs"] = _records_with_nan_as_none(
                jobs_df[jobs_df["menu_id"] == menu_id].sort_values("job_index", kind="mergesort")
            )

        base_menu_id = menu_row.get("base_menu_id") or None
        detail["paired"] = None
        if include_paired and base_menu_id:
            paired_bank = _paired_bank(bank)
            if paired_bank is not None:
                try:
                    paired_bank_dir = _bank_dir(record, domain, paired_bank)
                except HTTPException:
                    paired_bank_dir = None
                if paired_bank_dir is not None:
                    paired_menus_df = pd.read_csv(paired_bank_dir / "menus.csv", keep_default_na=False)
                    paired_match = paired_menus_df[paired_menus_df["base_menu_id"] == base_menu_id]
                    if not paired_match.empty:
                        paired_menu_id = paired_match.iloc[0]["menu_id"]
                        detail["paired"] = _load_menu_detail(record, domain, paired_bank, paired_menu_id, include_paired=False)

        return detail

    def _list_bank_menus_for_record(record: run_catalog.RunRecord, domain: str, bank: str) -> dict:
        bank_dir = _bank_dir(record, domain, bank)
        menus_df = pd.read_csv(bank_dir / "menus.csv", keep_default_na=False).sort_values("bank_menu_index", kind="mergesort")
        available_cols = [c for c in ("menu_id", "base_menu_id", "candidate_condition", "bank_menu_index") if c in menus_df.columns]

        quality = None
        summary_path = bank_dir / "menu_summary.csv"
        if summary_path.exists():
            summary_df = pd.read_csv(summary_path, keep_default_na=False)
            # pandas infers an all-"True"/"False" column as bool dtype even
            # with keep_default_na=False, so compare via string form rather
            # than assuming either dtype.
            accepted_mask = summary_df["accepted"].astype(str) == "True"
            accepted = summary_df[accepted_mask]
            rejected = summary_df[~accepted_mask]
            mean_tie_fraction = pd.to_numeric(accepted["oracle_tie_fraction"], errors="coerce").mean() if len(accepted) else None
            quality = {
                "accepted_count": len(accepted),
                "rejected_count": len(rejected),
                "mean_oracle_tie_fraction": None if mean_tie_fraction is None or mean_tie_fraction != mean_tie_fraction else float(mean_tie_fraction),
            }

        return {
            "domain": domain, "bank": bank, "num_menus": len(menus_df),
            "menus": _records_with_nan_as_none(menus_df[available_cols]),
            "quality": quality,
        }

    @app.get("/api/runs/{run_id}/menus/{domain}/{bank}")
    def list_bank_menus(run_id: str, domain: str, bank: str):
        record = _resolve_run(run_id)
        return _list_bank_menus_for_record(record, domain, bank)

    def _matrix_status(run_id: str, menu_run_dir: Path, matrix_dir: Path) -> str:
        """One of: no_matrix_folder, incomplete, invalid, provenance_mismatch,
        valid_demo, valid_external, valid_hybrid.

        A directory existing is not enough to call matrices "available" --
        this runs the full load/validate pass (structural completeness,
        labels, canonical actions, and now-mandatory provenance manifest)
        so the dashboard never shows a falsely positive badge. A bundle
        that validates is further split into "valid_demo" vs.
        "valid_external" using the manifest's data_source field, so demo/
        synthetic data (see rulereveal.demo_matrices) can never be shown
        with the same badge as the matrix producer's real data.
        """
        if not matrix_dir.is_dir():
            return "no_matrix_folder"
        required = [matrix_dir / "reference_agents.csv"]
        for domain in DOMAINS:
            for bank in BANKS:
                required += [matrix_dir / domain / bank / "actions.csv", matrix_dir / domain / bank / "regret.csv"]
        manifest_path = matrix_dir / "manifest.json"
        if any(not p.exists() for p in required) or not manifest_path.exists():
            return "incomplete"
        try:
            data = load_rule_reveal_data(menu_run_dir, matrix_dir)
            validate_rule_reveal_data(data)
        except ValidationError as exc:
            return "provenance_mismatch" if "provenance mismatch" in str(exc).lower() or "manifest" in str(exc).lower() else "invalid"
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            manifest = {}
        data_source = manifest.get("data_source")
        if data_source == DATA_SOURCE_DEMO:
            return "valid_demo"
        if data_source == "hybrid":
            return "valid_hybrid"
        return "valid_external"

    @app.get("/api/runs/{run_id}/agents")
    def get_run_agents(run_id: str):
        record = _resolve_run(run_id)
        matrix_dir = paths.matrices_root / run_id
        matrix_status = _matrix_status(run_id, record.run_dir, matrix_dir)
        if not matrix_dir.is_dir():
            return {"matrices_available": False, "matrix_status": matrix_status}

        data_source = None
        manifest_path = matrix_dir / "manifest.json"
        if manifest_path.exists():
            try:
                data_source = json.loads(manifest_path.read_text(encoding="utf-8")).get("data_source")
            except json.JSONDecodeError:
                data_source = None

        result: dict = {"matrices_available": True, "matrix_status": matrix_status, "data_source": data_source}

        ref_path = matrix_dir / "reference_agents.csv"
        if ref_path.exists():
            ref_df = pd.read_csv(ref_path).sort_values("agent_index", kind="mergesort")
            result["reference_agents"] = _records_with_nan_as_none(ref_df)
            result["num_reference_agents"] = len(ref_df)
        else:
            result["reference_agents"] = []
            result["num_reference_agents"] = 0

        registry_path = matrix_dir / "agent_registry.csv"
        if registry_path.exists():
            registry_df = pd.read_csv(registry_path)
            legacy_info = detect_legacy_registry_split(registry_df)
            calibration = registry_df[registry_df["split"] == "calibration"].drop_duplicates(subset=["agent_id"])
            test = registry_df[registry_df["split"] == "test"].drop_duplicates(subset=["agent_id"])
            calibration_represented = calibration["represented_family"].astype(str).str.lower().eq("true")
            test_represented = test["represented_family"].astype(str).str.lower().eq("true")
            result["has_agent_registry"] = True
            result["num_calibration_agents"] = len(calibration)
            result["num_test_agents"] = len(test)
            result["num_represented_family_by_split"] = {
                "calibration": int(calibration_represented.sum()), "test": int(test_represented.sum()),
            }
            result["num_outside_family_by_split"] = {
                "calibration": int((~calibration_represented).sum()), "test": int((~test_represented).sum()),
            }
            result["legacy_held_out_agent_ids"] = legacy_info["held_out_agent_ids"]
            result["requires_split_assignment"] = legacy_info["requires_explicit_assignment"]
        else:
            result["has_agent_registry"] = False
            result["num_calibration_agents"] = None
            result["num_test_agents"] = None
            result["num_represented_family_by_split"] = None
            result["num_outside_family_by_split"] = None
            result["legacy_held_out_agent_ids"] = []
            result["requires_split_assignment"] = False

        result["has_heldout_predictions"] = (matrix_dir / "heldout_predictions.csv").exists()

        manifest_data = {}
        if manifest_path.exists():
            try:
                manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                manifest_data = {}
        result["data_source_by_split"] = manifest_data.get("data_source_by_split")
        result["hybrid_provenance"] = manifest_data.get("hybrid_provenance")

        availability = []
        for domain in DOMAINS:
            for bank in BANKS:
                bank_dir = matrix_dir / domain / bank
                availability.append({
                    "domain": domain, "bank": bank,
                    "actions": (bank_dir / "actions.csv").exists(),
                    "regret": (bank_dir / "regret.csv").exists(),
                    "raw_regret": (bank_dir / "raw_regret.csv").exists(),
                    "evaluation_actions": (bank_dir / "evaluation_actions.csv").exists(),
                    "evaluation_deployment_regret": (bank_dir / "evaluation_deployment_regret.csv").exists(),
                })
        result["matrix_availability"] = availability
        return result

    def _write_source_data_status(target_dir: Path, status: str, location: str | None, reason: str) -> None:
        payload = {
            "source_data_status": status,  # "archived" (recoverable, moved to trash) -- never "deleted" under this trash-only policy
            "source_location": location,
            "reason": reason,
            "detected_at": datetime.now(timezone.utc).isoformat(),
        }
        tmp = target_dir / ".tmp-source_data_status.json"
        try:
            tmp.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
            tmp.replace(target_dir / "source_data_status.json")
        except OSError:
            if tmp.exists():
                tmp.unlink()

    def _mark_all_results_source_archived(run_id: str, location: str) -> list[str]:
        """Full bundle deletion: every Stage A result and every nested
        calibration/threshold/test artifact under this run_id depended on
        data that no longer exists at the active location. Never deletes
        any of them -- only records that their source is now archived
        (recoverable from trash), not reproducible from currently active
        inputs.
        """
        run_results_root = paths.results_root / run_id
        if not run_results_root.is_dir():
            return []
        affected: list[str] = []
        marked: set[Path] = set()
        for marker_name in ("config.json", "calibration_analysis.json", "abstention_threshold.json", "test_evaluation.json"):
            for marker_path in run_results_root.rglob(marker_name):
                d = marker_path.parent
                if d in marked:
                    continue
                marked.add(d)
                _write_source_data_status(
                    d, "archived", location, "the entire demo/synthetic matrix bundle for this run was deleted",
                )
                affected.append(str(d.relative_to(paths.results_root)))
        return affected

    def _mark_calibration_results_for_removed_splits(
        run_id: str, removed_registry_checksums: set[str], removed_matrix_checksums: set[str], location: str,
    ) -> list[str]:
        """Partial hybrid deletion: reference (and therefore every Stage A
        result) is untouched, so only calibration analyses (and anything
        derived from them -- frozen thresholds, test evaluations) whose
        OWN recorded checksums match what was just removed are marked --
        matched by content checksum, never by run_id alone, so an
        unaffected calibration analysis under the same run_id is never
        mislabeled.
        """
        run_results_root = paths.results_root / run_id
        if not run_results_root.is_dir():
            return []
        affected: list[str] = []
        for analysis_json in run_results_root.rglob("calibration_analysis.json"):
            try:
                payload = json.loads(analysis_json.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            reg_checksum = payload.get("calibration_registry_checksum")
            mat_checksum = payload.get("calibration_matrix_checksum")
            if reg_checksum not in removed_registry_checksums and mat_checksum not in removed_matrix_checksums:
                continue
            analysis_dir = analysis_json.parent
            reason = "calibration agent data used for this analysis was deleted"
            _write_source_data_status(analysis_dir, "archived", location, reason)
            affected.append(str(analysis_dir.relative_to(paths.results_root)))
            for descendant_marker in ("abstention_threshold.json", "test_evaluation.json"):
                for marker_path in analysis_dir.rglob(descendant_marker):
                    d = marker_path.parent
                    _write_source_data_status(
                        d, "archived", location, "derived from a calibration analysis whose source data was deleted",
                    )
                    affected.append(str(d.relative_to(paths.results_root)))
        return affected

    @app.post("/api/runs/{run_id}/delete-demo-matrices")
    def delete_demo_matrices_endpoint(run_id: str, body: DeleteDemoMatricesIn):
        record = _resolve_run(run_id)
        if not body.confirm:
            raise HTTPException(status_code=400, detail="deleting demo matrices requires explicit confirmation (confirm=true)")
        matrix_dir = _safe_matrix_dir_for_deletion(run_id)
        if not matrix_dir.is_dir():
            raise HTTPException(status_code=404, detail="no matrix bundle exists for this run")

        demo_splits = _demo_owned_splits(matrix_dir)
        if not demo_splits:
            raise HTTPException(
                status_code=409,
                detail="this bundle is not demo/synthetic data -- never deleting externally supplied agent data",
            )

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        trash_root = paths.matrices_root / "_trash"
        trash_root.mkdir(parents=True, exist_ok=True)
        dest = trash_root / f"{run_id}-{timestamp}"

        all_splits = {"reference", "calibration", "test"}
        historical_results_marked: list[str] = []
        if demo_splits == all_splits:
            shutil.move(str(matrix_dir), str(dest))
            matrices_available = False
            historical_results_marked = _mark_all_results_source_archived(run_id, str(dest))
        elif "reference" in demo_splits:
            raise HTTPException(
                status_code=409,
                detail="the reference split cannot be deleted independently in this iteration -- only a fully "
                "demo/synthetic bundle, or a purely calibration/test demo-owned portion of a hybrid bundle, "
                "can be deleted here",
            )
        else:
            # Partial hybrid delete: remove only the demo-owned calibration/
            # test splits, never touching the externally-sourced reference
            # split (or any other split not in demo_splits). Built as a
            # brand-new, fully-validated composed tree in a temp staging
            # location and swapped in atomically -- the ACTIVE tree is
            # never mutated in place, and the new tree gets its own
            # bundle_id (never silently reusing the old one, since its
            # content has genuinely changed).
            registry_path = matrix_dir / "agent_registry.csv"
            registry_df = pd.read_csv(registry_path)

            # Snapshot the exact identity checksums of what's about to be
            # removed BEFORE any mutation, using the same functions
            # rulereveal.j6 uses to compute them in the first place, so
            # historical matching is always against authoritative,
            # identically-derived values -- never a fresh guess.
            removed_registry_checksums: set[str] = set()
            removed_matrix_checksums: set[str] = set()
            for split in demo_splits:
                for domain in DOMAINS:
                    removed_registry_checksums.add(_registry_subset_checksum(registry_df, domain, split))
                    agent_ids = _split_agent_ids(registry_df, domain, split)
                    eval_actions_path = matrix_dir / domain / "candidate" / "evaluation_actions.csv"
                    eval_actions_df = pd.read_csv(eval_actions_path) if eval_actions_path.exists() else None
                    eval_regret_by_bank = {}
                    for bank in ("matched_deployment", "shifted_deployment"):
                        p = matrix_dir / domain / bank / "evaluation_deployment_regret.csv"
                        eval_regret_by_bank[bank] = pd.read_csv(p) if p.exists() else None
                    removed_matrix_checksums.add(_evaluation_matrix_checksum(eval_actions_df, eval_regret_by_bank, agent_ids))

            staging_root = paths.matrices_root / f".tmp-delete-{run_id}"
            new_tree_dir = staging_root / run_id
            if staging_root.exists():
                shutil.rmtree(staging_root)
            try:
                shutil.copytree(matrix_dir, new_tree_dir)

                new_registry_df = registry_df.copy()
                for split in demo_splits:
                    new_registry_df = new_registry_df[new_registry_df["split"] != split]
                new_registry_df.to_csv(new_tree_dir / "agent_registry.csv", index=False)
                remaining_ids_by_domain = {
                    domain: set(new_registry_df.loc[new_registry_df["domain"] == domain, "agent_id"]) for domain in DOMAINS
                }
                for domain in DOMAINS:
                    eval_actions_path = new_tree_dir / domain / "candidate" / "evaluation_actions.csv"
                    if eval_actions_path.exists():
                        df = pd.read_csv(eval_actions_path)
                        df[df["agent_id"].isin(remaining_ids_by_domain[domain])].to_csv(eval_actions_path, index=False)
                    for bank in ("matched_deployment", "shifted_deployment"):
                        regret_path = new_tree_dir / domain / bank / "evaluation_deployment_regret.csv"
                        if regret_path.exists():
                            df = pd.read_csv(regret_path)
                            df[df["agent_id"].isin(remaining_ids_by_domain[domain])].to_csv(regret_path, index=False)

                manifest_path = new_tree_dir / "manifest.json"
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                by_split = dict(manifest.get("data_source_by_split") or {})
                for split in demo_splits:
                    by_split.pop(split, None)
                manifest["data_source_by_split"] = by_split
                remaining_sources = set(by_split.values())
                manifest["data_source"] = next(iter(remaining_sources)) if len(remaining_sources) == 1 else "hybrid"
                manifest["bundle_id"] = hashlib.sha256(
                    json.dumps({"run_id": run_id, "data_source_by_split": by_split, "deleted_at": timestamp}, sort_keys=True).encode("utf-8")
                ).hexdigest()
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

                check = validate_staged_bundle(new_tree_dir, record.run_dir)
                if not check["valid"]:
                    raise ValidationError(f"post-deletion bundle failed validation: {check['bundle_errors']}")

                shutil.move(str(matrix_dir), str(dest))
                new_tree_dir.rename(matrix_dir)
            except ValidationError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from None
            except Exception:
                if dest.exists() and not matrix_dir.exists():
                    shutil.move(str(dest), str(matrix_dir))
                raise HTTPException(
                    status_code=500,
                    detail="deletion failed and was rolled back; the previous bundle was restored",
                ) from None
            finally:
                if staging_root.exists():
                    shutil.rmtree(staging_root)

            matrices_available = True
            historical_results_marked = _mark_calibration_results_for_removed_splits(
                run_id, removed_registry_checksums, removed_matrix_checksums, str(dest),
            )

        return {
            "run_id": run_id, "deleted_splits": sorted(demo_splits), "moved_to_trash": str(dest),
            "matrices_available": matrices_available, "historical_results_marked": historical_results_marked,
        }

    # --- Matrix bundle upload (the matrix producer's real data, or a manually-prepared --
    # --- demo bundle): stage -> review checklist -> publish, never a direct --
    # --- write into matrices_root. --------------------------------------------

    @app.get("/api/matrix-bundle-contract")
    def get_matrix_bundle_contract():
        """The exact expected bundle structure, derived from the same
        contract rulereveal.j2_data enforces -- never hardcoded separately
        in the frontend.
        """
        return {"required": required_bundle_paths(), "optional": optional_bundle_paths()}

    @app.post("/api/runs/{run_id}/matrix-upload/stage")
    async def stage_matrix_upload(run_id: str, file: UploadFile = File(...)):
        record = _resolve_run(run_id)
        staging_id = str(uuid.uuid4())
        staging_root = paths.matrices_root / "_staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        # Conservative, best-effort hygiene: never lets a crashed/killed
        # process's abandoned staging entries accumulate forever. Passing
        # this process's own currently-tracked staging ids means an
        # in-flight upload (including this very request, not yet
        # registered) can never be touched -- see
        # cleanup_abandoned_staging_dirs's own safety contract. A failure
        # here must never block a new upload.
        try:
            cleanup_abandoned_staging_dirs(staging_root, matrix_staging.active_ids())
        except OSError:
            pass
        staged_dir = staging_root / staging_id / run_id
        tmp_zip_path = staging_root / f"{staging_id}.zip"

        try:
            size = 0
            with open(tmp_zip_path, "wb") as dst:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_TOTAL_BUNDLE_SIZE:
                        raise HTTPException(status_code=413, detail=f"uploaded bundle exceeds the maximum allowed size ({MAX_TOTAL_BUNDLE_SIZE} bytes)")
                    dst.write(chunk)
            stage_bundle(tmp_zip_path, staged_dir)
            # Captured HERE, at ingestion, from the exact uploaded archive
            # bytes -- never recomputed later by re-zipping the extracted
            # staged_dir (which would depend on compression/member order and
            # could never reproduce the bytes actually ingested).
            input_zip_sha256 = hashlib.sha256(tmp_zip_path.read_bytes()).hexdigest()
            # Retain the exact archive bytes alongside the staging entry so a
            # later external-track publish can persist them verbatim into the
            # run-scoped official Input store (never a re-zip).
            shutil.copy2(tmp_zip_path, staged_dir.parent / "original_upload.zip")
        except BundleSecurityError as exc:
            shutil.rmtree(staged_dir.parent, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except HTTPException:
            shutil.rmtree(staged_dir.parent, ignore_errors=True)
            raise
        finally:
            if tmp_zip_path.exists():
                tmp_zip_path.unlink()

        result = validate_staged_bundle(staged_dir, record.run_dir)
        result["input_zip_sha256"] = input_zip_sha256
        staging_id = matrix_staging.create(run_id, staged_dir, result)
        return {"staging_id": staging_id, **result}

    @app.get("/api/matrix-uploads/{staging_id}")
    def get_staged_matrix_upload(staging_id: str):
        entry = matrix_staging.get(staging_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="staged upload not found (it may have expired, been published, or been discarded)")
        return {"staging_id": staging_id, "run_id": entry.run_id, **entry.result}

    @app.post("/api/runs/{run_id}/matrix-upload/publish")
    def publish_matrix_upload(run_id: str, body: PublishMatrixUploadIn):
        record = _resolve_run(run_id)
        entry = matrix_staging.get(body.staging_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="staged upload not found (it may have expired, been published, or been discarded)")
        if entry.run_id != run_id:
            raise HTTPException(status_code=400, detail="staged upload does not belong to this run")
        if not entry.result["valid"]:
            raise HTTPException(status_code=422, detail="staged bundle failed validation and cannot be published; fix the reported problems and re-upload")
        if not body.confirm:
            raise HTTPException(status_code=400, detail="publishing requires explicit confirmation (confirm=true)")

        # If the externally-uploaded bundle's own manifest.json carries no
        # bundle_id (or an explicit null), derive a canonical content-based
        # one now, on this validated staged copy -- never on the original
        # uploaded ZIP, which stage_matrix_upload never modifies. Identical
        # validated contents for this run/config always derive the same ID;
        # changed contents derive a different one (see
        # rulereveal.matrix_upload.derive_bundle_id).
        staged_manifest_path = entry.staged_dir / "manifest.json"
        if staged_manifest_path.is_file():
            staged_manifest = json.loads(staged_manifest_path.read_text(encoding="utf-8"))
            manifest_changed = False
            if not staged_manifest.get("bundle_id"):
                staged_manifest["bundle_id"] = derive_bundle_id(entry.staged_dir, run_id, record.full_config_hash)
                staged_manifest["bundle_id_derived"] = True
                manifest_changed = True
            # input_zip_sha256 (captured at stage time from the raw uploaded
            # archive bytes, see stage_matrix_upload) is persisted alongside
            # the published bundle so every downstream bundle can propagate
            # the true ingested-ZIP checksum -- distinct from bundle_id
            # above, which is a content-derived identity, never the ZIP's
            # own byte hash.
            if staged_manifest.get("input_zip_sha256") != entry.result.get("input_zip_sha256"):
                staged_manifest["input_zip_sha256"] = entry.result.get("input_zip_sha256")
                manifest_changed = True
            if manifest_changed:
                staged_manifest_path.write_text(json.dumps(staged_manifest, indent=2, sort_keys=True), encoding="utf-8")

        # Route to the Demo or External slot purely from the VALIDATED
        # manifest's data source -- never a client toggle. Publishing one
        # track (into the primary slot, or the sibling _alt slot if the
        # primary already holds the other track) never overwrites the other.
        track = published_slots.track_of_data_source(entry.result["data_source"])
        _persist_official_input_artifact(run_id, track, entry, "Generated_Input", GENERATED_CORE_FILENAME)
        if track == published_slots.EXTERNAL_TRACK:
            # The live artifact store IS the official publication target;
            # official consumers open it through a temporary workspace, so
            # no persistent legacy slot copy is made.
            matrix_staging.discard(body.staging_id)
            shutil.rmtree(entry.staged_dir.parent, ignore_errors=True)
            official_inputs.invalidate(run_id)
            return {
                "run_id": run_id, "published": True, "data_source": entry.result["data_source"],
                "track": track, "published_to": "artifact_store", "backed_up_to": None,
            }
        matrix_dir = published_slots.target_slot_for_publish(paths.matrices_root, run_id, track)
        backed_up_to: Path | None = None
        try:
            if matrix_dir.is_dir():
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup_root = paths.matrices_root / "_archived"
                backup_root.mkdir(parents=True, exist_ok=True)
                backed_up_to = backup_root / f"{matrix_dir.name}-{track}-{timestamp}"
                shutil.move(str(matrix_dir), str(backed_up_to))

            matrix_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(entry.staged_dir), str(matrix_dir))
        except Exception:
            # Roll back to a single consistent state: restore the previous
            # bundle if one was backed up, so a failed publish never
            # leaves the slot empty or partially written.
            if backed_up_to is not None and backed_up_to.exists() and not matrix_dir.exists():
                shutil.move(str(backed_up_to), str(matrix_dir))
            raise HTTPException(status_code=500, detail="publish failed and was rolled back; the previous bundle (if any) was restored") from None

        matrix_staging.discard(body.staging_id)
        return {
            "run_id": run_id, "published": True, "data_source": entry.result["data_source"],
            "track": track, "published_to": "alt" if matrix_dir == published_slots.alt_slot(paths.matrices_root, run_id) else "primary",
            "backed_up_to": str(backed_up_to) if backed_up_to is not None else None,
        }

    @app.post("/api/runs/{run_id}/matrix-upload/discard")
    def discard_matrix_upload(run_id: str, body: DiscardMatrixUploadIn):
        entry = matrix_staging.get(body.staging_id)
        if entry is None or entry.run_id != run_id:
            raise HTTPException(status_code=404, detail="staged upload not found for this run")
        matrix_staging.discard(body.staging_id)
        return {"discarded": True}

    @app.get("/api/runs/{run_id}/matrix-checklist")
    def get_matrix_checklist(run_id: str):
        """The same per-file checklist an upload produces, computed against
        whatever is CURRENTLY published at matrices_root/<run_id> -- lets
        the Agent Data tab show the checklist for the active bundle even
        with no upload in progress.
        """
        record = _resolve_run(run_id)
        matrix_dir = paths.matrices_root / run_id
        if not matrix_dir.is_dir():
            return no_bundle_checklist()
        return validate_staged_bundle(matrix_dir, record.run_dir)

    # --- Deployed-algorithm / LLM case-study external-data upload (shared -----
    # --- stage -> validate -> publish infrastructure; see rulereveal.zip_staging,
    # --- rulereveal.deployed_algorithm_ingestion, rulereveal.llm_ingestion) ----

    def _agent_ids_by_split(run_id: str) -> tuple[set[str], set[str], set[str]]:
        """reference/calibration/test agent ID sets from the currently
        published matrices_root/<run_id>/agent_registry.csv, if present --
        used only for the deployed-algorithm/LLM leakage-guard checks
        (never for scientific computation). The core split field is never
        widened beyond reference/calibration/test (see rulereveal.
        external_population). Prefers the official (live-store) core input's
        registry; falls back to the primary demo slot."""
        registry_path = paths.matrices_root / run_id / "agent_registry.csv"
        official_dir = _core_dir_for_track(run_id, published_slots.EXTERNAL_TRACK)
        if official_dir is not None and (official_dir / "agent_registry.csv").is_file():
            registry_path = official_dir / "agent_registry.csv"
        if not registry_path.is_file():
            return set(), set(), set()
        df = pd.read_csv(registry_path)
        return (
            set(df.loc[df["split"] == "reference", "agent_id"]),
            set(df.loc[df["split"] == "calibration", "agent_id"]),
            set(df.loc[df["split"] == "test", "agent_id"]),
        )

    def _llm_agent_ids(run_id: str) -> set[str]:
        registry_path = paths.llm_case_study_root / run_id / "model_prompt_registry.csv"
        official_dir = _population_dir_for_track(paths.llm_case_study_root, run_id, published_slots.EXTERNAL_TRACK)
        if official_dir is not None and (official_dir / "model_prompt_registry.csv").is_file():
            registry_path = official_dir / "model_prompt_registry.csv"
        if not registry_path.is_file():
            return set()
        return set(pd.read_csv(registry_path)["agent_id"])

    def _deployed_algorithm_agent_ids(run_id: str) -> set[str]:
        registry_path = paths.deployed_algorithms_root / run_id / "deployed_algorithm_registry.csv"
        official_dir = _population_dir_for_track(paths.deployed_algorithms_root, run_id, published_slots.EXTERNAL_TRACK)
        if official_dir is not None and (official_dir / "deployed_algorithm_registry.csv").is_file():
            registry_path = official_dir / "deployed_algorithm_registry.csv"
        if not registry_path.is_file():
            return set()
        return set(pd.read_csv(registry_path)["algorithm_agent_id"])

    def _valid_choice_ids_by_domain_and_menu(record: run_catalog.RunRecord) -> dict[str, dict[str, set[str]]]:
        """{domain: {menu_id: {real item_id/job_id set}}} across candidate
        + both deployment banks -- for validating externally-supplied
        deployed-algorithm/LLM actions actually reference real menu
        content, never a guess."""
        result: dict[str, dict[str, set[str]]] = {}
        for domain in DOMAINS:
            choice_file, choice_col = _CHOICE_FILE_BY_DOMAIN[domain]
            by_menu: dict[str, set[str]] = {}
            for bank in ("candidate", "matched_deployment", "shifted_deployment"):
                choice_path = record.run_dir / bank / domain / choice_file
                if not choice_path.is_file():
                    continue
                choice_df = pd.read_csv(choice_path)
                for menu_id, group in choice_df.groupby("menu_id"):
                    by_menu.setdefault(menu_id, set()).update(group[choice_col])
            result[domain] = by_menu
        return result

    @app.post("/api/runs/{run_id}/deployed-algorithm-upload/stage")
    async def stage_deployed_algorithm_upload(run_id: str, file: UploadFile = File(...)):
        record = _resolve_run(run_id)
        staging_id = str(uuid.uuid4())
        staging_root = paths.deployed_algorithms_root / "_staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        try:
            cleanup_abandoned_staging_dirs(staging_root, deployed_algorithm_staging.active_ids())
        except OSError:
            pass
        staged_dir = staging_root / staging_id / run_id
        tmp_zip_path = staging_root / f"{staging_id}.zip"
        try:
            size = 0
            with open(tmp_zip_path, "wb") as dst:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_TOTAL_BUNDLE_SIZE:
                        raise HTTPException(status_code=413, detail=f"uploaded bundle exceeds the maximum allowed size ({MAX_TOTAL_BUNDLE_SIZE} bytes)")
                    dst.write(chunk)
            stage_deployed_algorithm_bundle(tmp_zip_path, staged_dir)
            input_zip_sha256 = hashlib.sha256(tmp_zip_path.read_bytes()).hexdigest()
            shutil.copy2(tmp_zip_path, staged_dir.parent / "original_upload.zip")
        except BundleSecurityError as exc:
            shutil.rmtree(staged_dir.parent, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except HTTPException:
            shutil.rmtree(staged_dir.parent, ignore_errors=True)
            raise
        finally:
            if tmp_zip_path.exists():
                tmp_zip_path.unlink()

        reference_ids, calibration_ids, test_ids = _agent_ids_by_split(run_id)
        result = validate_staged_deployed_algorithm_bundle(
            staged_dir, reference_agent_ids=reference_ids, calibration_agent_ids=calibration_ids, test_agent_ids=test_ids,
            llm_agent_ids=_llm_agent_ids(run_id), valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(record),
        )
        result["input_zip_sha256"] = input_zip_sha256
        staging_id = deployed_algorithm_staging.create(run_id, staged_dir, result)
        return sanitizer.sanitize_value({"staging_id": staging_id, **result})

    @app.get("/api/deployed-algorithm-uploads/{staging_id}")
    def get_staged_deployed_algorithm_upload(staging_id: str):
        entry = deployed_algorithm_staging.get(staging_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="staged upload not found (it may have expired, been published, or been discarded)")
        return sanitizer.sanitize_value({"staging_id": staging_id, "run_id": entry.run_id, **entry.result})

    @app.post("/api/runs/{run_id}/deployed-algorithm-upload/publish")
    def publish_deployed_algorithm_upload(run_id: str, body: PublishMatrixUploadIn):
        _resolve_run(run_id)
        entry = deployed_algorithm_staging.get(body.staging_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="staged upload not found (it may have expired, been published, or been discarded)")
        if entry.run_id != run_id:
            raise HTTPException(status_code=400, detail="staged upload does not belong to this run")
        if not entry.result["valid"]:
            raise HTTPException(status_code=422, detail="staged bundle failed validation and cannot be published; fix the reported problems and re-upload")
        if not body.confirm:
            raise HTTPException(status_code=400, detail="publishing requires explicit confirmation (confirm=true)")

        _persist_input_zip_sha256(entry.staged_dir, entry.result.get("input_zip_sha256"))
        track = published_slots.track_of_data_source(entry.result["data_source"])
        _persist_official_input_artifact(run_id, track, entry, "Generated_Input", GENERATED_DEPLOYED_FILENAME)
        if track == published_slots.EXTERNAL_TRACK:
            deployed_algorithm_staging.discard(body.staging_id)
            shutil.rmtree(entry.staged_dir.parent, ignore_errors=True)
            official_inputs.invalidate(run_id)
            return {
                "run_id": run_id, "published": True, "data_source": entry.result["data_source"],
                "track": track, "published_to": "artifact_store", "backed_up_to": None,
            }
        bundle_dir = published_slots.target_slot_for_publish(paths.deployed_algorithms_root, run_id, track)
        backed_up_to: Path | None = None
        try:
            if bundle_dir.is_dir():
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup_root = paths.deployed_algorithms_root / "_archived"
                backup_root.mkdir(parents=True, exist_ok=True)
                backed_up_to = backup_root / f"{bundle_dir.name}-{track}-{timestamp}"
                shutil.move(str(bundle_dir), str(backed_up_to))
            bundle_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(entry.staged_dir), str(bundle_dir))
        except Exception:
            if backed_up_to is not None and backed_up_to.exists() and not bundle_dir.exists():
                shutil.move(str(backed_up_to), str(bundle_dir))
            raise HTTPException(status_code=500, detail="publish failed and was rolled back; the previous bundle (if any) was restored") from None

        deployed_algorithm_staging.discard(body.staging_id)
        return {
            "run_id": run_id, "published": True, "data_source": entry.result["data_source"], "track": track,
            "backed_up_to": str(backed_up_to) if backed_up_to is not None else None,
        }

    @app.post("/api/runs/{run_id}/deployed-algorithm-upload/discard")
    def discard_deployed_algorithm_upload(run_id: str, body: DiscardMatrixUploadIn):
        entry = deployed_algorithm_staging.get(body.staging_id)
        if entry is None or entry.run_id != run_id:
            raise HTTPException(status_code=404, detail="staged upload not found for this run")
        deployed_algorithm_staging.discard(body.staging_id)
        return {"discarded": True}

    @app.get("/api/runs/{run_id}/deployed-algorithm-checklist")
    def get_deployed_algorithm_checklist(run_id: str):
        record = _resolve_run(run_id)
        # Official (external) data lives only in the live artifact store and
        # is opened via the temporary workspace; the primary slot remains for
        # demo-track publishes.
        bundle_dir = _population_dir_for_track(
            paths.deployed_algorithms_root, run_id, published_slots.EXTERNAL_TRACK,
        ) or (paths.deployed_algorithms_root / run_id)
        if not bundle_dir.is_dir():
            return {
                "valid": False, "data_source": None, "final_paper_eligible": False,
                "bundle_errors": ["no deployed-algorithm bundle has been published for this run"], "population_count_report": None,
            }
        reference_ids, calibration_ids, test_ids = _agent_ids_by_split(run_id)
        return sanitizer.sanitize_value(validate_staged_deployed_algorithm_bundle(
            bundle_dir, reference_agent_ids=reference_ids, calibration_agent_ids=calibration_ids, test_agent_ids=test_ids,
            llm_agent_ids=_llm_agent_ids(run_id), valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(record),
        ))

    @app.post("/api/runs/{run_id}/llm-case-study-upload/stage")
    async def stage_llm_upload(run_id: str, file: UploadFile = File(...)):
        record = _resolve_run(run_id)
        staging_id = str(uuid.uuid4())
        staging_root = paths.llm_case_study_root / "_staging"
        staging_root.mkdir(parents=True, exist_ok=True)
        try:
            cleanup_abandoned_staging_dirs(staging_root, llm_bundle_staging.active_ids())
        except OSError:
            pass
        staged_dir = staging_root / staging_id / run_id
        tmp_zip_path = staging_root / f"{staging_id}.zip"
        try:
            size = 0
            with open(tmp_zip_path, "wb") as dst:
                while True:
                    chunk = await file.read(1024 * 1024)
                    if not chunk:
                        break
                    size += len(chunk)
                    if size > MAX_TOTAL_BUNDLE_SIZE:
                        raise HTTPException(status_code=413, detail=f"uploaded bundle exceeds the maximum allowed size ({MAX_TOTAL_BUNDLE_SIZE} bytes)")
                    dst.write(chunk)
            stage_llm_bundle(tmp_zip_path, staged_dir)
            input_zip_sha256 = hashlib.sha256(tmp_zip_path.read_bytes()).hexdigest()
            shutil.copy2(tmp_zip_path, staged_dir.parent / "original_upload.zip")
        except BundleSecurityError as exc:
            shutil.rmtree(staged_dir.parent, ignore_errors=True)
            raise HTTPException(status_code=400, detail=str(exc)) from None
        except HTTPException:
            shutil.rmtree(staged_dir.parent, ignore_errors=True)
            raise
        finally:
            if tmp_zip_path.exists():
                tmp_zip_path.unlink()

        result = validate_staged_llm_bundle(staged_dir, valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(record))
        result["input_zip_sha256"] = input_zip_sha256
        staging_id = llm_bundle_staging.create(run_id, staged_dir, result)
        return sanitizer.sanitize_value({"staging_id": staging_id, **result})

    @app.get("/api/llm-case-study-uploads/{staging_id}")
    def get_staged_llm_upload(staging_id: str):
        entry = llm_bundle_staging.get(staging_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="staged upload not found (it may have expired, been published, or been discarded)")
        return sanitizer.sanitize_value({"staging_id": staging_id, "run_id": entry.run_id, **entry.result})

    @app.post("/api/runs/{run_id}/llm-case-study-upload/publish")
    def publish_llm_upload(run_id: str, body: PublishMatrixUploadIn):
        _resolve_run(run_id)
        entry = llm_bundle_staging.get(body.staging_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="staged upload not found (it may have expired, been published, or been discarded)")
        if entry.run_id != run_id:
            raise HTTPException(status_code=400, detail="staged upload does not belong to this run")
        if not entry.result["valid"]:
            raise HTTPException(status_code=422, detail="staged bundle failed validation and cannot be published; fix the reported problems and re-upload")
        if not body.confirm:
            raise HTTPException(status_code=400, detail="publishing requires explicit confirmation (confirm=true)")

        _persist_input_zip_sha256(entry.staged_dir, entry.result.get("input_zip_sha256"))
        track = published_slots.track_of_data_source(entry.result["data_source"])
        if track == published_slots.EXTERNAL_TRACK:
            # Legacy-import path: an official combined LLM bundle is split at
            # publication into its two live-store categories -- externally
            # observed evidence (Collected_Input/04_llm_collection.zip) and
            # deterministically derived data (Generated_Input/
            # 04_llm_derived.zip) -- with per-member lineage and a declared
            # dependency checksum binding the pair. Member bytes are
            # preserved verbatim. Both publishes fail closed on conflict;
            # nothing is force-overwritten.
            record = _resolve_run(run_id)
            original = entry.staged_dir.parent / "original_upload.zip"
            try:
                split = split_combined_llm_bundle(
                    entry.staged_dir,
                    run_id=run_id,
                    full_config_hash=record.full_config_hash,
                    legacy_source_sha256=(
                        artifact_sha256_file(original) if original.is_file() else None
                    ),
                )
            except LlmSplitError as exc:
                raise HTTPException(status_code=422, detail=sanitizer.sanitize_value(str(exc))) from None
            try:
                collection_result = paths.artifact_store.publish_bytes(
                    "Collected_Input", run_id, split["collection_filename"], split["collection_zip"],
                )
                derived_result = (
                    paths.artifact_store.publish_bytes(
                        "Generated_Input", run_id, split["derived_filename"], split["derived_zip"],
                    )
                    if split["derived_zip"] is not None
                    else None
                )
            except ArtifactConflictError as exc:
                raise HTTPException(status_code=409, detail=sanitizer.sanitize_value(str(exc))) from None
            llm_bundle_staging.discard(body.staging_id)
            shutil.rmtree(entry.staged_dir.parent, ignore_errors=True)
            official_inputs.invalidate(run_id)
            return {
                "run_id": run_id, "published": True, "data_source": entry.result["data_source"],
                "track": track, "published_to": "artifact_store_split", "backed_up_to": None,
                "collected_input": {"filename": split["collection_filename"], "sha256": collection_result.sha256, "reused": collection_result.reused},
                "generated_input": (
                    {"filename": split["derived_filename"], "sha256": derived_result.sha256, "reused": derived_result.reused}
                    if derived_result is not None
                    else None
                ),
            }
        bundle_dir = published_slots.target_slot_for_publish(paths.llm_case_study_root, run_id, track)
        backed_up_to: Path | None = None
        try:
            if bundle_dir.is_dir():
                timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
                backup_root = paths.llm_case_study_root / "_archived"
                backup_root.mkdir(parents=True, exist_ok=True)
                backed_up_to = backup_root / f"{bundle_dir.name}-{track}-{timestamp}"
                shutil.move(str(bundle_dir), str(backed_up_to))
            bundle_dir.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(entry.staged_dir), str(bundle_dir))
        except Exception:
            if backed_up_to is not None and backed_up_to.exists() and not bundle_dir.exists():
                shutil.move(str(backed_up_to), str(bundle_dir))
            raise HTTPException(status_code=500, detail="publish failed and was rolled back; the previous bundle (if any) was restored") from None

        llm_bundle_staging.discard(body.staging_id)
        return {
            "run_id": run_id, "published": True, "data_source": entry.result["data_source"], "track": track,
            "backed_up_to": str(backed_up_to) if backed_up_to is not None else None,
        }

    @app.post("/api/runs/{run_id}/llm-case-study-upload/discard")
    def discard_llm_upload(run_id: str, body: DiscardMatrixUploadIn):
        entry = llm_bundle_staging.get(body.staging_id)
        if entry is None or entry.run_id != run_id:
            raise HTTPException(status_code=404, detail="staged upload not found for this run")
        llm_bundle_staging.discard(body.staging_id)
        return {"discarded": True}

    @app.get("/api/runs/{run_id}/llm-case-study-checklist")
    def get_llm_case_study_checklist(run_id: str):
        record = _resolve_run(run_id)
        bundle_dir = _population_dir_for_track(
            paths.llm_case_study_root, run_id, published_slots.EXTERNAL_TRACK,
        )
        if bundle_dir is None:
            # No merged view yet (the derived package may still be pending
            # offline processing): the stored collection evidence alone can
            # still be checklisted.
            try:
                bundle_dir = official_inputs.materialized_dir("llm_collection", run_id)
            except OfficialInputError as exc:
                raise HTTPException(status_code=409, detail=sanitizer.sanitize_value(str(exc))) from None
        bundle_dir = bundle_dir or (paths.llm_case_study_root / run_id)
        if not bundle_dir.is_dir():
            return {
                "valid": False, "data_source": None, "final_paper_eligible": False,
                "bundle_errors": ["no LLM case-study bundle has been published for this run"], "validity_protocol_counts": None,
            }
        return sanitizer.sanitize_value(validate_staged_llm_bundle(
            bundle_dir, valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(record),
        ))

    # --- Demo/example ZIP downloads for the two external-data upload cards --
    # Reuses rulereveal.demo_bundle_export unchanged (never a second,
    # competing generator): a clearly DEMO_ONLY/demo_synthetic/not-paper-
    # eligible bundle in the exact filenames/folder structure/manifest
    # fields the real validators expect, so the matrix producer can see the target
    # shape before -- or instead of -- his real data. Never executes a real
    # algorithm or calls a live LLM API.

    def _stream_maintained_demo_input(run_id: str, population: str) -> Response:
        """Stream a maintained static DEMO_ONLY input ZIP verbatim. This
        performs NO synthesis, export, staging, validation, publication, or
        analysis, and creates no files -- the response bytes are exactly the
        maintained file on disk. A missing file is a clear configuration
        error, never silently regenerated.
        """
        _resolve_run(run_id)  # 404 for an unknown run; reads catalog only
        zip_path = paths.resolved_demo_data_root / run_id / MAINTAINED_DEMO_INPUT_FILENAMES[population]
        if not zip_path.is_file():
            raise HTTPException(
                status_code=500,
                detail=(
                    f"maintained demo input ZIP is missing: {zip_path}. It is an explicit "
                    "repository artifact (rebuilt only by scripts/build_static_demo_zips.py); "
                    "the server never regenerates it at runtime."
                ),
            )
        return Response(
            content=zip_path.read_bytes(), media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{zip_path.name}"'},
        )

    @app.get("/api/runs/{run_id}/matrix-upload/demo-download")
    def download_core_matrix_demo_input(run_id: str):
        return _stream_maintained_demo_input(run_id, "core")

    @app.get("/api/runs/{run_id}/deployed-algorithm-upload/demo-download")
    def download_deployed_algorithm_upload_example_bundle(run_id: str):
        return _stream_maintained_demo_input(run_id, "deployed_algorithm")

    @app.get("/api/runs/{run_id}/llm-case-study-upload/demo-download")
    def download_llm_upload_example_bundle(run_id: str):
        return _stream_maintained_demo_input(run_id, "llm_case_study")

    # --- Official input readiness: Generated_Input + Collected_Input ---------
    # The run-scoped live artifact store is the SOLE authoritative source of
    # an official run's external inputs. Official consumers open the stored
    # archives through a temporary workspace (see OfficialInputWorkspace);
    # there is no ingestion step and no persistent extraction. A missing
    # component is a readiness gap -- never a silent fallback.

    @app.get("/api/runs/{run_id}/official-inputs/readiness")
    def get_official_inputs_readiness(run_id: str):
        record = _resolve_run(run_id)
        report = official_input_report(paths.artifact_store, run_id, full_config_hash=record.full_config_hash)
        return sanitizer.sanitize_value(report)

    # --- Collected_Input upload + Generated_Input recovery upload -----------
    # Collected_Input holds externally observed evidence (here: the LLM API
    # collection) that cannot be recreated by rerunning offline code; it has
    # its own upload/status surface, separate from the reproducible
    # Generated_Input bundles that agent_runner publishes automatically. Both
    # endpoints validate first and publish the EXACT uploaded bytes verbatim
    # (fail-closed on conflict, no force-overwrite) only when the package is
    # valid AND the caller confirmed.

    async def _read_capped_upload(file: UploadFile) -> bytes:
        chunks: list[bytes] = []
        size = 0
        while True:
            chunk = await file.read(1024 * 1024)
            if not chunk:
                break
            size += len(chunk)
            if size > MAX_TOTAL_BUNDLE_SIZE:
                raise HTTPException(status_code=413, detail=f"uploaded package exceeds the maximum allowed size ({MAX_TOTAL_BUNDLE_SIZE} bytes)")
            chunks.append(chunk)
        return b"".join(chunks)

    def _members_from_zip_bytes(data: bytes) -> dict[str, bytes]:
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                members: dict[str, bytes] = {}
                for zi in zf.infolist():
                    if zi.is_dir():
                        continue
                    name = zi.filename
                    if name.startswith("/") or "\\" in name or ".." in name.split("/"):
                        raise HTTPException(status_code=400, detail=f"unsafe archive member path {name!r}")
                    name = "/".join(p for p in name.split("/") if p not in ("", "."))
                    if name.startswith("__MACOSX") or name.rsplit("/", 1)[-1] == ".DS_Store":
                        continue
                    members[name] = zf.read(zi)
                return members
        except zipfile.BadZipFile:
            raise HTTPException(status_code=400, detail="uploaded package is not a valid ZIP archive") from None

    @app.post("/api/runs/{run_id}/collected-input/llm-collection/upload")
    async def upload_llm_collection(run_id: str, file: UploadFile = File(...), confirm: bool = False):
        """Validate (and with confirm=true, publish) an externally collected
        LLM evidence package into Collected_Input/<run_id>/. The stored bytes
        are exactly the uploaded bytes; publication is append-only."""
        record = _resolve_run(run_id)
        data = await _read_capped_upload(file)
        report = validate_collected_llm_package(
            _members_from_zip_bytes(data), run_id=run_id, full_config_hash=record.full_config_hash,
        )
        report.pop("manifest", None)
        response = {"run_id": run_id, "category": "Collected_Input", "filename": COLLECTED_LLM_FILENAME, **report}
        if not report["valid"]:
            response["published"] = False
            return sanitizer.sanitize_value(response)
        if not confirm:
            response["published"] = False
            response["note"] = "validation passed; re-submit with confirm=true to publish"
            return sanitizer.sanitize_value(response)
        try:
            result = paths.artifact_store.publish_bytes("Collected_Input", run_id, COLLECTED_LLM_FILENAME, data)
        except ArtifactConflictError as exc:
            raise HTTPException(status_code=409, detail=sanitizer.sanitize_value(str(exc))) from None
        official_inputs.invalidate(run_id)
        response.update(published=True, sha256=result.sha256, reused=result.reused)
        return sanitizer.sanitize_value(response)

    @app.post("/api/runs/{run_id}/generated-input/llm-derived/upload")
    async def upload_llm_derived(run_id: str, file: UploadFile = File(...), confirm: bool = False):
        """Validated recovery upload of an LLM-derived Generated_Input
        package. The stored collection archive must already be present and
        the package's declared dependency checksum must match it exactly --
        derived data is never accepted without the evidence it claims to
        come from."""
        record = _resolve_run(run_id)
        stored_collection = paths.artifact_store.try_resolve("Collected_Input", run_id, COLLECTED_LLM_FILENAME)
        if stored_collection is None:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"no {COLLECTED_LLM_FILENAME} is stored under Collected_Input/{run_id}/; publish the "
                    "collected evidence first -- a derived LLM bundle is only accepted against its stored dependency"
                ),
            )
        data = await _read_capped_upload(file)
        report = validate_derived_llm_package(
            _members_from_zip_bytes(data), run_id=run_id, full_config_hash=record.full_config_hash,
            stored_collection_sha256=artifact_sha256_file(stored_collection),
        )
        report.pop("manifest", None)
        response = {"run_id": run_id, "category": "Generated_Input", "filename": GENERATED_LLM_FILENAME, **report}
        if not report["valid"]:
            response["published"] = False
            return sanitizer.sanitize_value(response)
        if not confirm:
            response["published"] = False
            response["note"] = "validation passed; re-submit with confirm=true to publish"
            return sanitizer.sanitize_value(response)
        try:
            result = paths.artifact_store.publish_bytes("Generated_Input", run_id, GENERATED_LLM_FILENAME, data)
        except ArtifactConflictError as exc:
            raise HTTPException(status_code=409, detail=sanitizer.sanitize_value(str(exc))) from None
        official_inputs.invalidate(run_id)
        response.update(published=True, sha256=result.sha256, reused=result.reused)
        return sanitizer.sanitize_value(response)

    # --- Paper Deliverables: readiness / validate / manifest / download for --
    # --- 02_main_results / 03_robustness / 04_llm_case_study ------------------
    # Every endpoint here only reads already-saved artifacts -- never
    # recomputes a scientific result. Download is gated strictly on
    # readiness == "ready"; a blocked/incomplete bundle never produces an
    # authoritative-looking ZIP (see rulereveal.bundle_readiness).

    def _study_manifest_or_none(study_id: str | None) -> dict | None:
        if not study_id:
            return None
        try:
            return study.load_study_manifest(_study_paths(), study_id)
        except Exception:
            return None

    def _bundle_identity_header(run_id: str, record: run_catalog.RunRecord, core_status: dict) -> dict:
        return {
            "run_id": run_id,
            "full_config_hash": record.full_config_hash,
            "matrix_bundle_id": core_status.get("matrix_bundle_id"),
            "matrix_bundle_checksums": core_status.get("matrix_bundle_checksums"),
            # The exact SHA-256 of the ingested core-matrices ZIP -- a
            # genuinely distinct concept from matrix_bundle_id above (a
            # content-derived identity, stable across re-zipping); see
            # rulereveal.bundle_readiness.input_zip_sha256_from_manifest.
            "core_matrices_input_zip_sha256": core_status.get("input_zip_sha256"),
            "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
            "source_snapshot": _source_snapshot(),
        }

    def _primary_grid_complete(study_manifest: dict | None) -> bool:
        if study_manifest is None:
            return False
        coordinate_ids = [study.coordinate_id_for(c) for c in study.primary_grid_coordinates()]
        coords = study_manifest.get("coordinates", {})
        return all(coords.get(cid, {}).get("status") in ("complete", "cached") for cid in coordinate_ids)

    # --- Demo/External published-slot status + independent deletion ----------
    # A population can hold BOTH a Demo and an External dataset at once (see
    # rulereveal.published_slots). These endpoints expose each track's
    # presence/identity and permanently delete one track independently of the
    # other, guarded by the exact dataset id the client last saw.

    _AGENT_DATA_ROOTS = {
        "core": paths.matrices_root,
        "deployed_algorithm": paths.deployed_algorithms_root,
        "llm_case_study": paths.llm_case_study_root,
    }

    _AGENT_DATA_COMPONENTS = {
        "core": "core_matrices",
        "deployed_algorithm": "deployed_algorithm",
        "llm_case_study": "llm_case_study",
    }

    @app.get("/api/runs/{run_id}/agent-data/{population}/slots")
    def get_agent_data_slots(run_id: str, population: str):
        _resolve_run(run_id)
        if population not in _AGENT_DATA_ROOTS:
            raise HTTPException(status_code=404, detail=f"unknown Agent Data population {population!r}")
        root = _AGENT_DATA_ROOTS[population]
        tracks = published_slots.both_tracks_present(root, run_id)
        # The External (official) track lives ONLY in the live artifact
        # store; report its presence/identity from there, never from a
        # filesystem slot.
        official_dir = _population_dir_for_track(root, run_id, published_slots.EXTERNAL_TRACK) if population != "core" \
            else _core_dir_for_track(run_id, published_slots.EXTERNAL_TRACK)
        if official_dir is not None:
            tracks[published_slots.EXTERNAL_TRACK] = {
                "present": True, "dataset_id": published_slots.dataset_id_of(official_dir),
                "location": "artifact_store",
            }
        else:
            tracks[published_slots.EXTERNAL_TRACK] = {"present": False, "dataset_id": None, "location": None}
        return sanitizer.sanitize_value({
            "run_id": run_id, "population": population,
            "tracks": tracks,
        })

    @app.post("/api/runs/{run_id}/agent-data/{population}/delete")
    def delete_agent_data(run_id: str, population: str, body: DeleteAgentDataIn):
        _resolve_run(run_id)
        if not is_valid_run_id(run_id):
            raise HTTPException(status_code=400, detail="invalid run_id")
        if population not in _AGENT_DATA_ROOTS:
            raise HTTPException(status_code=404, detail=f"unknown Agent Data population {population!r}")
        if body.track not in published_slots.TRACKS:
            raise HTTPException(status_code=422, detail=f"track must be one of {published_slots.TRACKS}")
        if not body.confirm:
            raise HTTPException(status_code=400, detail="permanent deletion requires explicit confirmation (confirm=true)")
        if body.track == published_slots.EXTERNAL_TRACK:
            # Official inputs live in the run-scoped live artifact store,
            # which is append-only through this application: nothing here
            # deletes or overwrites a stored official artifact.
            raise HTTPException(
                status_code=409,
                detail=(
                    "official (external) inputs live in the artifact store under Generated_Input/<run_id>/ "
                    "and Collected_Input/<run_id>/ and are "
                    "never deleted through the dashboard; removing or replacing one is a manual, "
                    "deliberate store operation"
                ),
            )

        root = _AGENT_DATA_ROOTS[population]
        slot = published_slots.resolve_slot_for_track(root, run_id, body.track)
        if slot is None:
            # Clear no-data response -- never a success that deleted nothing.
            raise HTTPException(
                status_code=404,
                detail=f"no {body.track} data is currently published for the {population} population -- nothing to delete",
            )
        current_id = published_slots.dataset_id_of(slot)
        if body.expected_dataset_id != current_id:
            raise HTTPException(
                status_code=409,
                detail=(
                    "the active dataset changed since this page was loaded (expected "
                    f"{body.expected_dataset_id!r}, current {current_id!r}); reload and retry so a stale "
                    "page can never delete a newer upload"
                ),
            )
        # Defense-in-depth: the resolved slot must sit strictly inside the
        # population root before any rmtree.
        resolved = slot.resolve()
        root_resolved = root.resolve()
        if resolved == root_resolved or root_resolved not in resolved.parents:
            raise HTTPException(status_code=400, detail="refusing to delete a path outside the population root")
        # Permanent, independent deletion of ONLY this track's slot -- no
        # _trash/_archived/backup copy, and the other track's slot (if any)
        # is never touched. Dependent Demo/Official bundle readiness is
        # derived live from the published slots, so this track's dependent
        # bundles become blocked immediately while the other track's remain
        # usable.
        shutil.rmtree(resolved)
        return {
            "deleted": True, "run_id": run_id, "population": population,
            "track": body.track, "dataset_id": current_id,
        }

    # --- 01 Core Matrices bundle (Official + Demo) ---------------------------
    # Bundle 01 requires NO analysis: it becomes ready the moment a Core
    # matrix bundle is published and valid (Official additionally requires
    # externally-sourced/paper-eligible), and packages the already-persisted
    # published Core files verbatim (rulereveal.core_matrices_bundle) --
    # never regenerating matrices or running any scientific computation. The
    # maintained Demo INPUT ZIP does not unlock this: readiness begins only
    # after that ZIP has been uploaded, validated, and published.

    def _official_component_for_root(root: Path) -> str:
        if root == paths.deployed_algorithms_root:
            return "deployed_algorithm"
        if root == paths.llm_case_study_root:
            return "llm_case_study"
        return "core_matrices"

    def _core_dir_for_track(run_id: str, track: str) -> Path | None:
        """The directory holding this track's Core matrices, or None.

        External (official) data lives ONLY in the live artifact store's
        Input archives and is opened through a temporary workspace; the
        legacy published slots now serve the Demo track only."""
        if track == published_slots.EXTERNAL_TRACK:
            try:
                return official_inputs.materialized_dir("core_matrices", run_id)
            except OfficialInputError as exc:
                raise HTTPException(status_code=409, detail=sanitizer.sanitize_value(str(exc))) from None
        return published_slots.resolve_slot_for_track(paths.matrices_root, run_id, track)

    def _population_dir_for_track(root: Path, run_id: str, track: str) -> Path | None:
        if track == published_slots.EXTERNAL_TRACK:
            try:
                return official_inputs.materialized_dir(_official_component_for_root(root), run_id)
            except OfficialInputError as exc:
                raise HTTPException(status_code=409, detail=sanitizer.sanitize_value(str(exc))) from None
        return published_slots.resolve_slot_for_track(root, run_id, track)

    def _input_bundle_identity(
        bundle_dir: Path | None, run_id: str, full_config_hash: str, id_key: str, checksum_key: str,
        zip_sha256_key: str | None = None,
    ) -> dict:
        """Content-based bundle id + checksum for an already-published input
        population directory (deployed-algorithm or LLM case-study) --
        reuses rulereveal.matrix_upload.derive_bundle_id unchanged (the
        same content-hash convention every published input bundle already
        uses), never a second identity scheme. Empty dict when no bundle
        is published for this track (never a fabricated id).

        id_key/checksum_key both carry this same content-derived value
        (kept for backward compatibility with existing consumers of
        checksum_key). When zip_sha256_key is given, the returned dict ALSO
        carries the true SHA-256 of the exact ZIP that was staged and
        published for this bundle (read back from its manifest.json --
        see stage_deployed_algorithm_upload/stage_llm_upload, which capture
        it at ingestion -- never recomputed by re-zipping bundle_dir here),
        a genuinely distinct value from the content-derived id/checksum
        above.
        """
        if bundle_dir is None or not bundle_dir.is_dir():
            return {}
        checksum = derive_bundle_id(bundle_dir, run_id, full_config_hash)
        result = {id_key: checksum, checksum_key: checksum}
        if zip_sha256_key is not None:
            result[zip_sha256_key] = input_zip_sha256_from_manifest(bundle_dir)
        return result

    def _persist_input_zip_sha256(staged_dir: Path, input_zip_sha256: str | None) -> None:
        """Write the SHA-256 of the exact uploaded ZIP (captured at stage
        time, see stage_deployed_algorithm_upload/stage_llm_upload) into
        the staged bundle's own manifest.json, so it survives the move to
        the published slot and can be read back by input_zip_sha256_from_
        manifest -- e.g. by _input_bundle_identity for propagation into
        every dependent output bundle's provenance. A no-op if the staged
        bundle has no manifest.json (never fabricates one here)."""
        manifest_path = staged_dir / "manifest.json"
        if not manifest_path.is_file():
            return
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("input_zip_sha256") != input_zip_sha256:
            manifest["input_zip_sha256"] = input_zip_sha256
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    def _persist_official_input_artifact(run_id: str, track: str, entry, category: str, artifact_filename: str) -> None:
        """External-track (official) publishes also persist the exact
        uploaded archive bytes into the run-scoped live store category
        (Generated_Input for reproducible bundles; Collected_Input for
        externally observed evidence). Demo-track bundles never enter it.
        Runs BEFORE the slot move and fails closed: a store conflict aborts
        the publish without touching either the stored artifact or the
        currently-published slot."""
        if track != published_slots.EXTERNAL_TRACK:
            return
        original = entry.staged_dir.parent / "original_upload.zip"
        if not original.is_file():
            raise HTTPException(
                status_code=500,
                detail="original uploaded archive bytes are missing from staging; discard and re-upload the bundle",
            )
        try:
            paths.artifact_store.publish_file(category, run_id, original, artifact_filename)
        except ArtifactConflictError as exc:
            raise HTTPException(status_code=409, detail=sanitizer.sanitize_value(str(exc))) from None

    def _absent_dir(run_id: str) -> Path:
        # A path that can never exist, so bundle-status helpers honestly
        # report "no bundle present" for a track with no published data.
        return paths.matrices_root / "__absent__" / run_id

    def _core_status_for_track(run_id: str, record, track: str) -> dict:
        slot = _core_dir_for_track(run_id, track)
        # A None slot -> a non-existent path so core_matrix_bundle_status
        # honestly reports "no bundle present" for this track.
        matrices_dir = slot if slot is not None else _absent_dir(run_id)
        return core_matrix_bundle_status(paths.matrices_root, run_id, record.run_dir, matrices_dir=matrices_dir)

    def _agent_registry_sha256_from_core_status(core_status: dict) -> str | None:
        """The published core matrix bundle's own agent_registry.csv
        checksum -- reused from matrix_bundle_checksums (already computed
        by core_matrix_bundle_status, never a second hash of the file) so
        Bundle 01's manifest can carry a dedicated, unambiguous
        agent-registry hash field, distinct from bundle_id (a
        content-derived identity over the whole bundle) and from
        core_matrices_input_zip_sha256 (the uploaded ZIP's own bytes).
        """
        return (core_status.get("matrix_bundle_checksums") or {}).get("agent_registry.csv")

    def _core_matrices_official_readiness(run_id: str, record) -> dict:
        core_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        readiness = evaluate_bundle_readiness(
            bundle_type="core_matrices", core_matrix_status=core_status, required_components=[],
        )
        return {"core_status": core_status, "readiness": readiness}

    def _core_matrices_demo_readiness(run_id: str, record) -> dict:
        demo_status = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        readiness = evaluate_demo_bundle_readiness(
            bundle_type="core_matrices", demo_matrix_status=demo_status, required_components=[],
        )
        return {"core_status": demo_status, "readiness": readiness}

    @app.get("/api/runs/{run_id}/paper-bundles/core-matrices/readiness")
    def get_core_matrices_readiness(run_id: str):
        record = _resolve_run(run_id)
        r = _core_matrices_official_readiness(run_id, record)
        return sanitizer.sanitize_value({
            "bundle_filename": BUNDLE_FILENAMES["core_matrices"],
            **_bundle_identity_header(run_id, record, r["core_status"]), **r["readiness"],
        })

    @app.post("/api/runs/{run_id}/paper-bundles/core-matrices/validate")
    def validate_core_matrices_bundle(run_id: str):
        return get_core_matrices_readiness(run_id)

    @app.get("/api/runs/{run_id}/paper-bundles/core-matrices/manifest")
    def get_core_matrices_manifest_preview(run_id: str):
        record = _resolve_run(run_id)
        r = _core_matrices_official_readiness(run_id, record)
        core_status, readiness = r["core_status"], r["readiness"]
        manifest = build_bundle_manifest(
            bundle_type="core_matrices", bundle_filename=BUNDLE_FILENAMES["core_matrices"], run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=core_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=core_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"agent_registry_sha256": _agent_registry_sha256_from_core_status(core_status)}, file_list=[],
            data_source=core_status.get("data_source"), final_paper_eligible=readiness["paper_eligible"],
            readiness=readiness["readiness"], blocking_reasons=readiness["blocking_reasons"],
            analysis_complete=readiness["analysis_complete"], demo_ready=readiness["demo_ready"],
            official_ready=readiness["official_ready"], paper_eligible=readiness["paper_eligible"],
            artifact_class="official", official_result=True,
        )
        return sanitizer.sanitize_value(manifest)

    def _build_core_matrices_zip(run_id: str, record, *, official: bool) -> bytes:
        track = published_slots.EXTERNAL_TRACK if official else published_slots.DEMO_TRACK
        matrices_dir = _core_dir_for_track(run_id, track) or (paths.matrices_root / run_id)
        core_status = core_matrix_bundle_status(paths.matrices_root, run_id, record.run_dir, matrices_dir=matrices_dir)
        files = core_matrices_bundle_files(matrices_dir)
        contents, file_list = _read_bundle_files_or_409(files)
        bundle_filename = (
            BUNDLE_FILENAMES["core_matrices"] if official
            else demo_export_filename(BUNDLE_FILENAMES["core_matrices"])
        )
        manifest = build_bundle_manifest(
            bundle_type="core_matrices", bundle_filename=bundle_filename, run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=core_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=core_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={
                "core_matrices_input_zip_sha256": core_status.get("input_zip_sha256"),
                "agent_registry_sha256": _agent_registry_sha256_from_core_status(core_status),
            }, file_list=file_list,
            data_source=core_status.get("data_source"),
            final_paper_eligible=official,
            readiness=READINESS_READY, blocking_reasons=[],
            artifact_class="official" if official else "demo",
            official_result=official,
            analysis_complete=True, demo_ready=not official, official_ready=official, paper_eligible=official,
        )
        readme_lines = [
            f"RuleReveal Core Matrices bundle ({'OFFICIAL' if official else 'DEMO_ONLY -- NOT PAPER ELIGIBLE'}): {run_id}",
            f"Full config hash: {record.full_config_hash}",
            "This bundle re-packages the already-published, already-validated core matrix files verbatim.",
            "Nothing was regenerated and no scientific analysis was run to build this ZIP.",
        ]
        return build_bundle_zip(manifest=manifest, contents=contents, readme_lines=readme_lines, sanitizer=sanitizer)

    @app.get("/api/runs/{run_id}/paper-bundles/core-matrices/download")
    def download_core_matrices_bundle(run_id: str):
        record = _resolve_run(run_id)
        stored = _stored_official_bundle(run_id, BUNDLE_FILENAMES["core_matrices"])
        if stored is not None:
            return _serve_stored_artifact(stored, BUNDLE_FILENAMES["core_matrices"], disposition="stored")
        _require_ready_or_409(_core_matrices_official_readiness(run_id, record)["readiness"])
        zip_bytes = _build_core_matrices_zip(run_id, record, official=True)
        return _publish_and_serve_official_bundle(run_id, BUNDLE_FILENAMES["core_matrices"], zip_bytes)

    @app.get("/api/runs/{run_id}/paper-bundles/tie-validation/download")
    def download_tie_validation_bundle(run_id: str):
        """Bundle 07: the tie-validation audit deliverable. Official-only;
        no study id — it audits the stored Seed, the stored Generated_Input
        (core + tie structure), and the preserved historical tie witness,
        recomputing the tie-sensitive claims for the current default, the
        historical witness (explicit audit-mode overlay; the production Core
        is never modified), each predeclared canonical rule, and labeled
        realization-consistent sampled resolutions. Deliberately absent from
        BUNDLE_FILENAMES: it takes no study id and must never enter the
        study-scoped bundle flows or the 06 nesting."""
        from rulereveal import tie_validation as _tv

        _resolve_run(run_id)
        _require_tie_validation_binding_or_409(run_id)
        stored = _stored_official_bundle(run_id, _tv.TIE_VALIDATION_BUNDLE_FILENAME)
        if stored is not None:
            return _serve_stored_artifact(stored, _tv.TIE_VALIDATION_BUNDLE_FILENAME, disposition="stored")
        try:
            inputs = _tv.TieValidationInputs(paths.artifact_store, run_id)
        except (ArtifactMissingError, FileNotFoundError) as exc:
            raise HTTPException(status_code=409, detail=f"tie-validation inputs not ready: {exc}")
        report = _tv.build_tie_validation_report(inputs)
        zip_bytes = _tv.build_tie_validation_bundle_bytes(report, source_snapshot=_source_snapshot())
        return _publish_and_serve_official_bundle(run_id, _tv.TIE_VALIDATION_BUNDLE_FILENAME, zip_bytes)

    def _tie_validation_binding_status(run_id: str) -> dict:
        """Cheap binding verification (hashes only, no matrix loads). The
        result distinguishes a scientific-input mismatch — the witness must
        be rejected and re-validated — from ordinarily missing inputs."""
        from rulereveal import scientific_fingerprint as _sf
        from rulereveal import tie_validation as _tv

        store = paths.artifact_store
        seed_zip = store.try_resolve("Seed", run_id, SEED_PACKAGE_FILENAME)
        tie_zip = store.try_resolve("Generated_Input", run_id, _tv.GENERATED_TIE_FILENAME)
        witness = _tv.default_witness_path()
        missing = [
            what
            for what, present in (
                ("seed_package", seed_zip is not None),
                ("tie_structure", tie_zip is not None),
                ("historical_witness", witness.is_file()),
                ("witness_binding", _sf.default_binding_path().is_file()),
            )
            if not present
        ]
        if missing:
            return {"status": "inputs_missing", "missing": missing}

        def _ident(path: Path) -> tuple:
            stat = Path(path).stat()
            return (str(path), stat.st_size, stat.st_mtime_ns)

        split = _sf.default_split_csv_path()
        ident = tuple(
            _ident(p) for p in (seed_zip, tie_zip, witness, _sf.default_binding_path())
            if p is not None
        ) + ((_ident(split),) if split.is_file() else ())
        cached = _binding_status_cache.get(run_id)
        if cached is not None and cached[0] == ident:
            return cached[1]
        try:
            fp = _sf.verify_binding(
                _sf.load_binding(),
                run_id=run_id,
                seed_zip=seed_zip,
                tie_zip=tie_zip,
                witness_path=witness,
            )
        except _sf.ScientificInputMismatchError as exc:
            result = {
                "status": "scientific_input_mismatch",
                "mismatches": exc.mismatches,
                "message": str(exc),
            }
            _binding_status_cache[run_id] = (ident, result)
            return result
        result = {"status": "verified", "fingerprint": fp.as_dict()}
        _binding_status_cache[run_id] = (ident, result)
        return result

    def _require_tie_validation_binding_or_409(run_id: str) -> None:
        binding = _tie_validation_binding_status(run_id)
        if binding["status"] == "scientific_input_mismatch":
            raise HTTPException(status_code=409, detail={
                "error_class": "scientific_input_mismatch",
                "message": binding["message"],
                "mismatches": binding["mismatches"],
            })
        if binding["status"] == "inputs_missing":
            raise HTTPException(status_code=409, detail=(
                "tie-validation inputs not ready: missing "
                + ", ".join(binding["missing"])
            ))

    @app.get("/api/runs/{run_id}/paper-bundles/tie-validation/readiness")
    def get_tie_validation_readiness(run_id: str):
        """Bundle 07 readiness + result summary for the dashboard: input
        presence, witness-binding status (a scientific-input mismatch is
        reported as its own class, never as a software error), and — once
        the bundle is persisted — the separated current-default /
        historical-witness results."""
        from rulereveal import tie_validation as _tv

        _resolve_run(run_id)
        binding = _tie_validation_binding_status(run_id)
        stored = _stored_official_bundle(run_id, _tv.TIE_VALIDATION_BUNDLE_FILENAME)
        summary = None
        if stored is not None and binding["status"] == "verified":
            import zipfile as _zipfile

            with _zipfile.ZipFile(stored) as zf:
                report = json.loads(zf.read("tie_validation_report.json").decode("utf-8"))
            wc = report["witness_check"]
            scen = report["scenarios"]

            def _support(name):
                entry = scen[name]["support"]
                return {
                    claim: {
                        "computed": row.get("computed_formatted", row["computed_full_precision"]),
                        "paper_value": row["paper_value"],
                        "tolerance": row["tolerance"],
                        "supported": row["supported"],
                    }
                    for claim, row in entry.items()
                }

            summary = {
                "governing_statement": report["governing_statement"],
                "witness_cells": wc["witness_cells"],
                "differing_cells": wc["n_differing"],
                "every_differing_action_co_optimal": wc["every_differing_action_co_optimal"],
                "current_default": _support("current_default"),
                "historical_witness": _support("historical_witness"),
                "scientific_input_binding": report.get("scientific_input_binding"),
            }
        return sanitizer.sanitize_value({
            "bundle_filename": _tv.TIE_VALIDATION_BUNDLE_FILENAME,
            "run_id": run_id,
            "binding": binding,
            "stored": stored is not None,
            "stored_sha256": artifact_sha256_file(stored) if stored is not None else None,
            "summary": summary,
        })

    @app.get("/api/runs/{run_id}/paper-bundles/core-matrices/demo-readiness")
    def get_core_matrices_demo_readiness(run_id: str):
        record = _resolve_run(run_id)
        r = _core_matrices_demo_readiness(run_id, record)
        return sanitizer.sanitize_value({
            "bundle_filename": demo_export_filename(BUNDLE_FILENAMES["core_matrices"]),
            **_bundle_identity_header(run_id, record, r["core_status"]), **r["readiness"],
        })

    @app.post("/api/runs/{run_id}/paper-bundles/core-matrices/demo-validate")
    def validate_core_matrices_demo_bundle(run_id: str):
        return get_core_matrices_demo_readiness(run_id)

    @app.get("/api/runs/{run_id}/paper-bundles/core-matrices/demo-manifest")
    def get_core_matrices_demo_manifest_preview(run_id: str):
        record = _resolve_run(run_id)
        r = _core_matrices_demo_readiness(run_id, record)
        core_status, readiness = r["core_status"], r["readiness"]
        manifest = build_bundle_manifest(
            bundle_type="core_matrices", bundle_filename=demo_export_filename(BUNDLE_FILENAMES["core_matrices"]), run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=core_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=core_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"agent_registry_sha256": _agent_registry_sha256_from_core_status(core_status)}, file_list=[],
            data_source=core_status.get("data_source"), final_paper_eligible=False,
            readiness=readiness["readiness"], blocking_reasons=readiness["blocking_reasons"],
            analysis_complete=readiness["analysis_complete"], demo_ready=readiness["demo_ready"],
            official_ready=readiness["official_ready"], paper_eligible=readiness["paper_eligible"],
            artifact_class="demo", official_result=False,
        )
        return sanitizer.sanitize_value(manifest)

    @app.get("/api/runs/{run_id}/paper-bundles/core-matrices/demo-download")
    def download_core_matrices_demo_bundle(run_id: str):
        record = _resolve_run(run_id)
        _require_ready_or_409(_core_matrices_demo_readiness(run_id, record)["readiness"])
        zip_bytes = _build_core_matrices_zip(run_id, record, official=False)
        return Response(
            content=zip_bytes, media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{demo_export_filename(BUNDLE_FILENAMES["core_matrices"])}"'},
        )

    @app.get("/api/runs/{run_id}/paper-bundles/main-results/readiness")
    def get_main_results_readiness(run_id: str, study_id: str | None = None):
        record = _resolve_run(run_id)
        core_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        study_manifest = _study_manifest_or_none(study_id)

        # Deployed-algorithm population is a SEPARATE out-of-library input;
        # for the Official Main Results component it must be externally
        # sourced, so resolve the External deployed slot explicitly.
        bundle_dir = _population_dir_for_track(paths.deployed_algorithms_root, run_id, published_slots.EXTERNAL_TRACK)
        deployed_algo_validated = False
        deployed_algo_detail = "Deployed-algorithm population unavailable: validated seed-2099 algorithm outputs have not been supplied."
        if bundle_dir is not None and bundle_dir.is_dir():
            reference_ids, calibration_ids, test_ids = _agent_ids_by_split(run_id)
            checklist = validate_staged_deployed_algorithm_bundle(
                bundle_dir, reference_agent_ids=reference_ids, calibration_agent_ids=calibration_ids, test_agent_ids=test_ids,
                llm_agent_ids=_llm_agent_ids(run_id), valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(record),
            )
            deployed_algo_validated = checklist["valid"] and checklist["final_paper_eligible"]
            if not deployed_algo_validated:
                deployed_algo_detail = "; ".join(checklist["bundle_errors"]) or "deployed-algorithm bundle is not yet externally sourced"

        # Derived from the real artifact, never hard-coded. The Official
        # track resolves the EXTERNAL Core bundle, so a Demo-built
        # cross-regime artifact can never satisfy it: with no external Core
        # published there is no Official cross-regime artifact, and the
        # identity check would reject a Demo one even if a path collided.
        external_core_status = core_status
        official_cross_regime_ok, official_cross_regime_why = _canonical_cross_regime(
            run_id, record, external_core_status.get("matrix_bundle_id"), track_label="External",
        )
        figure2_table1 = _figure2_table1_data(run_id, record, published_slots.EXTERNAL_TRACK, study_id)
        table1_sweep, table1_error = _table1_sweep_or_error(study_id)
        components = required_main_results_components(
            study_manifest,
            deployed_algorithm_validated=deployed_algo_validated, deployed_algorithm_detail=deployed_algo_detail,
            cross_regime_computed=official_cross_regime_ok, cross_regime_detail=official_cross_regime_why,
            figure2_table1_complete=figure2_table1["complete"], figure2_table1_detail=figure2_table1["detail"],
            table1_complete=bool(table1_sweep), table1_detail=table1_error,
        )
        # Bind the study to THIS track's Core: an Official bundle must be built
        # from results generated against the current External Core (never a
        # study built against the Demo Core, wherever it physically sits).
        stale_reasons: list[str] = []
        external_core_dir = _core_dir_for_track(run_id, published_slots.EXTERNAL_TRACK)
        if study_manifest is not None and external_core_dir is not None:
            stale_reasons = study.matrix_checksums_changed_since_study(study_manifest, external_core_dir)
        readiness = evaluate_bundle_readiness(bundle_type="main_results", core_matrix_status=core_status, required_components=[
            RequiredComponent(c.name, c.present, c.detail) for c in components
        ], stale_reasons=stale_reasons)
        return sanitizer.sanitize_value({
            "bundle_filename": BUNDLE_FILENAMES["main_results"], "study_id": study_id,
            **_bundle_identity_header(run_id, record, core_status), **readiness,
        })

    @app.post("/api/runs/{run_id}/paper-bundles/main-results/validate")
    def validate_main_results_bundle(run_id: str, study_id: str | None = None):
        # "Validate bundle contents": the exact same readiness computation,
        # exposed as an explicit action (never a second, divergent check).
        return get_main_results_readiness(run_id, study_id)

    # --- Main Results: DEMO track -------------------------------------------
    # Allows a study built against demo/synthetic (or hybrid) core matrices --
    # never gated on "externally sourced". Still requires the exact same
    # primary-grid/calibration/threshold/test completion as Official (the
    # existence of demo data alone is never sufficient), plus demo figures.
    # official_ready = analysis_complete AND paper_eligible AND not stale.
    # demo_ready     = analysis_complete AND demo_eligible AND not stale.

    @app.get("/api/runs/{run_id}/paper-bundles/main-results/demo-readiness")
    def get_main_results_demo_readiness(run_id: str, study_id: str | None = None):
        record = _resolve_run(run_id)
        demo_status = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        study_manifest = _study_manifest_or_none(study_id)
        grid_complete = _primary_grid_complete(study_manifest)

        # Cross-regime is read from the ONE canonical saved artifact that
        # 03_robustness also reads -- never recomputed here, and never a
        # hard-coded flag: readiness follows the artifact's real existence,
        # required fields, and binding to this run/config/Demo Core bundle.
        cross_regime_ok, cross_regime_why = _canonical_cross_regime(
            run_id, record, demo_status.get("matrix_bundle_id"),
        )
        # Figure 1's full three-panel rendering (including the wrong-regime
        # penalty panel) requires cross-regime data, not merely the primary
        # grid -- a "figures generated" claim that only checked grid_complete
        # would let a download ship a bundle missing the panel readiness
        # itself already requires as a separate component. Figure 2/Table 1
        # additionally require the Demo track's OWN published deployed-
        # algorithm population to have been evaluated for every domain.
        figure2_table1 = _figure2_table1_data(run_id, record, published_slots.DEMO_TRACK, study_id) if grid_complete else None
        table1_sweep, table1_error = _table1_sweep_or_error(study_id)
        figures_generated = grid_complete and cross_regime_ok and bool(figure2_table1 and figure2_table1["complete"]) and bool(table1_sweep)
        if not grid_complete:
            figures_detail = "the primary experiment grid must complete before demo figures can be generated"
        elif not cross_regime_ok:
            figures_detail = f"cross-regime analysis must be available before Figure 1's wrong-regime panel can be generated: {cross_regime_why}"
        elif not (figure2_table1 and figure2_table1["complete"]):
            figures_detail = f"Figure 2 not generated: {figure2_table1['detail'] if figure2_table1 else 'unavailable'}"
        elif not table1_sweep:
            figures_detail = f"Table 1 not generated: {table1_error}"
        else:
            figures_detail = ""
        components = required_demo_main_results_components(
            study_manifest,
            figures_generated=figures_generated,
            figures_detail=figures_detail,
            cross_regime_computed=cross_regime_ok, cross_regime_detail=cross_regime_why,
        )
        # Staleness is checked against THIS track's Core slot (the Demo Core),
        # never the bare/primary slot -- so a study built against a different
        # Demo Core (or a deleted/replaced one) is reported stale, and an
        # External Core in the primary slot never masquerades as the Demo Core.
        stale_reasons: list[str] = []
        demo_core_dir = _core_dir_for_track(run_id, published_slots.DEMO_TRACK)
        if study_manifest is not None:
            stale_reasons = study.matrix_checksums_changed_since_study(
                study_manifest, demo_core_dir if demo_core_dir is not None else _absent_dir(run_id)
            )

        readiness = evaluate_demo_bundle_readiness(
            bundle_type="main_results", demo_matrix_status=demo_status, required_components=components,
            stale_reasons=stale_reasons,
        )
        return sanitizer.sanitize_value({
            "bundle_filename": demo_export_filename(BUNDLE_FILENAMES["main_results"]), "study_id": study_id,
            **_bundle_identity_header(run_id, record, demo_status), **readiness,
        })

    @app.post("/api/runs/{run_id}/paper-bundles/main-results/demo-validate")
    def validate_main_results_demo_bundle(run_id: str, study_id: str | None = None):
        return get_main_results_demo_readiness(run_id, study_id)

    @app.get("/api/runs/{run_id}/paper-bundles/robustness/readiness")
    def get_robustness_readiness(run_id: str):
        record = _resolve_run(run_id)
        core_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        matrix_bundle_id = core_status.get("matrix_bundle_id")
        not_built_detail = "click 'Build Official Robustness Analysis' for this run's currently published Official matrix bundle first"
        if not core_status.get("matrices_dir_exists") or not core_status.get("valid"):
            not_built_detail = "no valid Official Matrix Bundle is published for this run"
        elif not core_status.get("final_paper_eligible"):
            not_built_detail = "the published Official Matrix Bundle is not externally sourced/paper-eligible"

        # Every component is judged against its OWN persisted artifact and
        # that artifact's own required fields -- never a single "the build
        # ran" boolean -- exactly mirroring the Demo-track readiness check,
        # so a build that silently skipped (or truncated) one analysis can
        # never still report ready.
        status = _robustness_official_artifact_status(run_id, matrix_bundle_id)

        def _component(filename: str) -> tuple[bool, str]:
            ok, reason = status.get(filename, (False, f"{filename} has not been built yet"))
            return ok, (reason or "") if ok else (reason or not_built_detail) or not_built_detail

        # Official-track filenames are clean (status is keyed by
        # ROBUSTNESS_ARTIFACT_REQUIREMENTS_OFFICIAL's names -- see
        # _robustness_official_artifact_status(..., official=True) above).
        bootstrap_ok, bootstrap_why = _component("bootstrap_summary.json")
        cross_regime_ok, cross_regime_why = _component(cross_regime_filename(official=True))
        exact_ok, exact_why = _component("exact_solver_sweep.json")
        baselines_ok, baselines_why = _component("remaining_baselines.json")
        runtime_ok, runtime_why = _component("runtime_memory.json")
        theorem_ok, theorem_why = _component("theorem_checks.json")
        audit_ok, audit_why = _component("claim_audit.json")

        components = required_robustness_components(
            bootstrap_available=bootstrap_ok, bootstrap_detail=bootstrap_why, bootstrap_is_paper_run=False,
            cross_regime_available=cross_regime_ok, cross_regime_detail=cross_regime_why,
            exact_solver_available=exact_ok, exact_solver_detail=exact_why,
            remaining_baselines_available=baselines_ok, remaining_baselines_detail=baselines_why,
            runtime_memory_available=runtime_ok, runtime_memory_detail=runtime_why,
            theorem_checks_available=theorem_ok, theorem_checks_detail=theorem_why,
            claim_audit_available=audit_ok, claim_audit_detail=audit_why,
        )
        readiness = evaluate_bundle_readiness(bundle_type="robustness", core_matrix_status=core_status, required_components=components)
        return sanitizer.sanitize_value({
            "bundle_filename": BUNDLE_FILENAMES["robustness"], **_bundle_identity_header(run_id, record, core_status), **readiness,
        })

    @app.post("/api/runs/{run_id}/paper-bundles/robustness/validate")
    def validate_robustness_bundle(run_id: str):
        return get_robustness_readiness(run_id)

    # --- Robustness: DEMO track ----------------------------------------------
    # Unlike Main Results, there is no existing production pipeline that
    # computes-and-persists robustness outputs (cross-regime, bootstrap,
    # exact-solver sweep, theorem checks, claim audit) to disk -- these are
    # genuine (if small-scale) computations, never a cheap lookup, so they
    # are built exactly once via an EXPLICIT POST action
    # (build_robustness_demo_analysis below) and persisted keyed by the
    # matrix bundle they were built against; every GET here (readiness,
    # manifest, download) only ever reads what was already persisted --
    # downloading never recomputes.

    _ROBUSTNESS_DEMO_FILES = ROBUSTNESS_DEMO_FILES

    def _robustness_demo_dir(run_id: str, matrix_bundle_id: str) -> Path:
        return paths.demo_analysis_root / run_id / "robustness" / matrix_bundle_id

    def _robustness_demo_built(run_id: str, matrix_bundle_id: str | None) -> bool:
        if not matrix_bundle_id:
            return False
        analysis_dir = _robustness_demo_dir(run_id, matrix_bundle_id)
        return analysis_dir.is_dir() and all((analysis_dir / f).is_file() for f in _ROBUSTNESS_DEMO_FILES)

    def _canonical_cross_regime(
        run_id: str, record, matrix_bundle_id: str | None, *, track_label: str = "Demo",
    ) -> tuple[bool, str]:
        """The single source of cross-regime truth for BOTH 02_main_results
        and 03_robustness: the one saved artifact, checked for existence,
        required fields, and identity binding to this run/config/Core bundle.

        Returns (usable, reason). Never computes anything -- if the artifact
        is absent the caller reports the bundle incomplete and the user runs
        the explicit build action, so a download can never trigger analysis.
        """
        if not matrix_bundle_id:
            return False, f"no {track_label} core matrix bundle is published for this run"
        is_official = track_label == "External"
        analysis_dir = _robustness_official_dir(run_id, matrix_bundle_id) if is_official else _robustness_demo_dir(run_id, matrix_bundle_id)
        payload, reason = load_canonical_cross_regime(analysis_dir, official=is_official)
        if payload is None:
            return False, reason
        mismatches = cross_regime_identity_mismatches(
            payload, run_id=run_id, full_config_hash=record.full_config_hash, matrix_bundle_id=matrix_bundle_id,
        )
        if mismatches:
            return False, "; ".join(mismatches)
        return True, ""

    def _robustness_artifact_status(run_id: str, matrix_bundle_id: str | None) -> dict[str, tuple[bool, str]]:
        """Per-artifact presence + field-level validity, so one component's
        absence can never be masked by another's success."""
        if not matrix_bundle_id:
            return {
                filename: (False, "no Demo core matrix bundle is published for this run")
                for filename in ROBUSTNESS_ARTIFACT_REQUIREMENTS
            }
        return inspect_robustness_artifacts(_robustness_demo_dir(run_id, matrix_bundle_id), official=False)

    @app.post("/api/runs/{run_id}/paper-bundles/robustness/build-demo-analysis")
    def build_robustness_demo_analysis(run_id: str, body: BuildDemoAnalysisIn):
        record = _resolve_run(run_id)
        if not body.confirm:
            raise HTTPException(
                status_code=400,
                detail="building the demo robustness analysis requires explicit confirmation (confirm=true) -- "
                "this runs a small (smoke-test-scale) bootstrap/cross-regime/exact-solver/theorem-check computation, never instantaneous",
            )
        # The demo robustness analysis is built from the DEMO Core slot
        # explicitly (never the bare/primary slot merely because it is
        # primary) and keyed by that Demo Core's bundle id, so its readiness/
        # download resolve the same identity and never bind to an External
        # Core that happens to occupy the primary slot.
        matrix_dir = _core_dir_for_track(run_id, published_slots.DEMO_TRACK)
        if matrix_dir is None or not matrix_dir.is_dir():
            raise HTTPException(
                status_code=409,
                detail="a Demo core matrix bundle must be published for this run before a demo robustness analysis can be built",
            )
        matrix_bundle_id = bundle_id_from_manifest(matrix_dir) or derive_bundle_id(matrix_dir, run_id, record.full_config_hash)
        menus_csv_path = record.run_dir / "candidate" / "subset" / "menus.csv"

        # Every persisted robustness artifact records the run, configuration
        # hash, and Demo Core bundle id it was computed from, so a later
        # reader can never bind a robustness number to the wrong identity.
        files = build_robustness_files(
            matrix_dir, menus_csv_path, run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=matrix_bundle_id,
            execution_id=body.execution_id, upstream_main_results_study_id=body.study_id,
            studies_root=_study_paths().studies_root,
        )
        target_dir = _robustness_demo_dir(run_id, matrix_bundle_id)
        tmp_dir = target_dir.parent / f".tmp-{target_dir.name}-{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            for filename, content in files.items():
                (tmp_dir / filename).write_bytes(content)
            build_meta = {
                "run_id": run_id, "matrix_bundle_id": matrix_bundle_id,
                "built_at": datetime.now(timezone.utc).isoformat(),
            }
            (tmp_dir / "_demo_analysis_manifest.json").write_text(json.dumps(build_meta, indent=2), encoding="utf-8")
            if target_dir.exists():
                shutil.rmtree(target_dir)
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_dir.rename(target_dir)
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            raise
        return {"run_id": run_id, "matrix_bundle_id": matrix_bundle_id, "built": True, "files": sorted(files.keys())}

    # --- Robustness: OFFICIAL track -------------------------------------
    # Shares the exact same builder (build_robustness_files) as the Demo
    # track above -- only the source Matrix Bundle (Official vs Demo Core
    # slot) and the data_source/final_paper_eligible labels differ. Stored
    # in a track-specific subdirectory so an Official build can never be
    # mistaken for (or silently overwritten by) a Demo build against a
    # differently-derived matrix_bundle_id.

    def _robustness_official_dir(run_id: str, matrix_bundle_id: str) -> Path:
        return paths.demo_analysis_root / run_id / "robustness" / "official" / matrix_bundle_id

    def _robustness_official_built(run_id: str, matrix_bundle_id: str | None) -> bool:
        if not matrix_bundle_id:
            return False
        analysis_dir = _robustness_official_dir(run_id, matrix_bundle_id)
        return analysis_dir.is_dir() and all((analysis_dir / f).is_file() for f in ROBUSTNESS_OFFICIAL_FILES)

    def _robustness_official_artifact_status(run_id: str, matrix_bundle_id: str | None) -> dict[str, tuple[bool, str]]:
        if not matrix_bundle_id:
            return {
                filename: (False, "no Official core matrix bundle is published for this run")
                for filename in ROBUSTNESS_ARTIFACT_REQUIREMENTS_OFFICIAL
            }
        return inspect_robustness_artifacts(_robustness_official_dir(run_id, matrix_bundle_id), official=True)

    @app.post("/api/runs/{run_id}/paper-bundles/robustness/build-official-analysis")
    def build_robustness_official_analysis(run_id: str, body: BuildDemoAnalysisIn):
        record = _resolve_run(run_id)
        if not body.confirm:
            raise HTTPException(
                status_code=400,
                detail="building the official robustness analysis requires explicit confirmation (confirm=true) -- "
                "this runs a PAPER-SCALE (>=500-repetition) bootstrap/cross-regime/exact-solver/theorem-check/"
                "scaling-grid computation, which can take several minutes, never instantaneous",
            )
        official_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        if not official_status.get("matrices_dir_exists") or not official_status.get("valid"):
            raise HTTPException(status_code=409, detail="a valid Official Matrix Bundle must be published for this run before an official robustness analysis can be built")
        if not official_status.get("final_paper_eligible"):
            raise HTTPException(status_code=409, detail="the published Official Matrix Bundle is not externally sourced/paper-eligible")
        matrix_dir = _core_dir_for_track(run_id, published_slots.EXTERNAL_TRACK)
        matrix_bundle_id = bundle_id_from_manifest(matrix_dir) or derive_bundle_id(matrix_dir, run_id, record.full_config_hash)
        menus_csv_path = record.run_dir / "candidate" / "subset" / "menus.csv"

        files = build_robustness_files(
            matrix_dir, menus_csv_path, run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=matrix_bundle_id,
            data_source=DATA_SOURCE_EXTERNAL, official_paper_eligible=True,
            # The Official track is real, paper-eligible evidence -- it must
            # always run the bootstrap at the work packet's confirmed
            # paper-scale repetition count (Work Packet J3: >=500), never
            # the Demo track's smoke-test default.
            bootstrap_repetitions=PAPER_SCALE_MIN_REPETITIONS, paper_scale=True,
            execution_id=body.execution_id, upstream_main_results_study_id=body.study_id,
            studies_root=_study_paths().studies_root,
        )
        target_dir = _robustness_official_dir(run_id, matrix_bundle_id)
        tmp_dir = target_dir.parent / f".tmp-{target_dir.name}-{uuid.uuid4().hex[:8]}"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        try:
            for filename, content in files.items():
                (tmp_dir / filename).write_bytes(content)
            build_meta = {
                "run_id": run_id, "matrix_bundle_id": matrix_bundle_id,
                "built_at": datetime.now(timezone.utc).isoformat(),
            }
            (tmp_dir / "_official_analysis_manifest.json").write_text(json.dumps(build_meta, indent=2), encoding="utf-8")
            if target_dir.exists():
                shutil.rmtree(target_dir)
            target_dir.parent.mkdir(parents=True, exist_ok=True)
            tmp_dir.rename(target_dir)
        except Exception:
            if tmp_dir.exists():
                shutil.rmtree(tmp_dir)
            raise
        return {"run_id": run_id, "matrix_bundle_id": matrix_bundle_id, "built": True, "files": sorted(files.keys())}

    @app.get("/api/runs/{run_id}/paper-bundles/robustness/demo-readiness")
    def get_robustness_demo_readiness(run_id: str):
        record = _resolve_run(run_id)
        demo_status = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        matrix_bundle_id = demo_status.get("matrix_bundle_id")
        built = _robustness_demo_built(run_id, matrix_bundle_id)
        detail = "" if built else "click 'Build Demo Robustness Analysis' for this run's currently published matrix bundle first"

        stale_reasons: list[str] = []
        if not built:
            robustness_root = paths.demo_analysis_root / run_id / "robustness"
            if robustness_root.is_dir():
                # "official" is a TRACK-prefix directory (_robustness_official_dir),
                # never a previous Demo matrix bundle id -- exclude it, or an
                # Official build sitting alongside an incomplete/rebuilding
                # Demo one would be misreported as "built against a stale
                # previous bundle" when no such stale Demo build exists at all.
                other_ids = sorted(
                    d.name for d in robustness_root.iterdir()
                    if d.is_dir() and d.name != matrix_bundle_id and d.name != "official"
                )
                if other_ids:
                    stale_reasons = [
                        f"a demo robustness analysis was built against a previous matrix bundle ({other_ids[0]}) but the "
                        f"currently published bundle is different ({matrix_bundle_id}) -- rebuild required",
                    ]

        # Every component is judged against its OWN persisted artifact and
        # that artifact's own required fields -- never against a single
        # "the build ran" boolean, which would let a build that silently
        # skipped (or truncated) one analysis still report ready.
        status = _robustness_artifact_status(run_id, matrix_bundle_id)

        def _component(filename: str) -> tuple[bool, str]:
            ok, reason = status.get(filename, (False, f"{filename} has not been built yet"))
            return ok, (reason or "") if ok else (reason or detail) or detail

        bootstrap_ok, bootstrap_why = _component("bootstrap_demo_summary.json")
        cross_regime_ok, cross_regime_why = _component("cross_regime_demo.json")
        exact_ok, exact_why = _component("exact_solver_demo_sweep.json")
        baselines_ok, baselines_why = _component("remaining_baselines_demo.json")
        runtime_ok, runtime_why = _component("runtime_memory_demo.json")
        theorem_ok, theorem_why = _component("theorem_checks_demo.json")
        audit_ok, audit_why = _component("claim_audit_demo.json")

        components = required_robustness_components(
            bootstrap_available=bootstrap_ok, bootstrap_detail=bootstrap_why, bootstrap_is_paper_run=False,
            cross_regime_available=cross_regime_ok, cross_regime_detail=cross_regime_why,
            exact_solver_available=exact_ok, exact_solver_detail=exact_why,
            remaining_baselines_available=baselines_ok, remaining_baselines_detail=baselines_why,
            runtime_memory_available=runtime_ok, runtime_memory_detail=runtime_why,
            theorem_checks_available=theorem_ok, theorem_checks_detail=theorem_why,
            claim_audit_available=audit_ok, claim_audit_detail=audit_why,
        )
        readiness = evaluate_demo_bundle_readiness(
            bundle_type="robustness", demo_matrix_status=demo_status, required_components=components,
            stale_reasons=stale_reasons,
        )
        return sanitizer.sanitize_value({
            "bundle_filename": demo_export_filename(BUNDLE_FILENAMES["robustness"]),
            **_bundle_identity_header(run_id, record, demo_status), **readiness,
        })

    @app.post("/api/runs/{run_id}/paper-bundles/robustness/demo-validate")
    def validate_robustness_demo_bundle(run_id: str):
        return get_robustness_demo_readiness(run_id)

    @app.get("/api/runs/{run_id}/paper-bundles/llm-case-study/readiness")
    def get_llm_case_study_readiness(
        run_id: str, main_results_result_id: str | None = None, selected_menu_checksum: str | None = None,
        calibration_analysis_id: str | None = None, frozen_threshold_id: str | None = None,
        main_results_study_id: str | None = None,
    ):
        record = _resolve_run(run_id)
        core_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        upstream_readiness = get_main_results_readiness(run_id, main_results_study_id)
        upstream_reasons = upstream_bundle_blocking_reasons("main_results", upstream_readiness)

        # Fill any identity field the caller did not pin from the study it
        # DID name (see _upstream_identity_from_study: reading a named
        # study's own manifest is not the "latest" inference the identity
        # check forbids). Without this, naming a study was not enough to
        # build this bundle even though the study fully determines the
        # chain -- which is why the dashboard, whose cards pass study ids
        # and not result/threshold ids, could never produce Official 04.
        identity_fields = _resolved_llm_identity(
            main_results_result_id, selected_menu_checksum, calibration_analysis_id,
            frozen_threshold_id, main_results_study_id,
        )
        main_results_result_id = identity_fields["main_results_result_id"]
        selected_menu_checksum = identity_fields["selected_menu_checksum"]
        calibration_analysis_id = identity_fields["calibration_analysis_id"]
        frozen_threshold_id = identity_fields["frozen_threshold_id"]

        # Official LLM bundle must use the EXTERNAL LLM slot (never the demo
        # LLM data, wherever it sits) and chains to Official Main Results.
        bundle_dir = _population_dir_for_track(paths.llm_case_study_root, run_id, published_slots.EXTERNAL_TRACK)
        registry_validated = False
        registry_detail = "no external LLM case-study bundle has been published for this run"
        stability_complete = False
        stability_detail = registry_detail
        final_eval_complete = False
        final_eval_detail = registry_detail
        quant_complete = False
        quant_detail = registry_detail
        if bundle_dir is not None and bundle_dir.is_dir():
            checklist = validate_staged_llm_bundle(bundle_dir, valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(record))
            registry_validated = checklist["valid"]
            registry_detail = "" if registry_validated else "; ".join(checklist["bundle_errors"])
            if registry_validated:
                # Real, freshly-computed stability screening/oracle-match/
                # quantitative evaluation -- the SAME builder the Demo track
                # uses, pointed at the Official LLM bundle + Official Main
                # Results study (never fabricated, never a live model call).
                analysis = _llm_case_study_analysis_or_none(run_id, record, published_slots.EXTERNAL_TRACK, main_results_study_id)
                num_screened = len(analysis["stability_screening"]["per_agent_menu"]) if analysis else 0
                stability_complete = num_screened > 0
                stability_detail = "" if stability_complete else "not enough repeated calls per (agent, menu) to assess stability yet (need >=3 repetitions)"
                num_evaluated = analysis["final_evaluation"]["num_evaluated"] if analysis else 0
                final_eval_complete = num_evaluated > 0
                final_eval_detail = "" if final_eval_complete else "no agent has reached a stable consensus action yet, so there is nothing to evaluate against the oracle"
                num_quant = analysis["quantitative_evaluation"]["num_evaluated_agents"] if analysis else 0
                quant_complete = num_quant > 0
                quant_detail = (
                    "" if quant_complete else
                    "no agent's regret/novelty/selective-risk was computed yet -- requires a completed upstream "
                    "Official Main Results study's selected menus and frozen threshold (pass main_results_study_id), "
                    "and real matched+shifted deployment-bank evidence for at least one stable agent"
                )

        identity = UpstreamMainResultsIdentity(
            result_id=main_results_result_id, selected_menu_checksum=selected_menu_checksum,
            calibration_analysis_id=calibration_analysis_id, frozen_threshold_id=frozen_threshold_id,
        )
        components = required_llm_case_study_components(
            upstream_main_results_ready=(upstream_readiness["readiness"] == READINESS_READY),
            upstream_main_results_detail="; ".join(upstream_reasons),
            upstream_identity=identity if any([main_results_result_id, selected_menu_checksum, calibration_analysis_id, frozen_threshold_id]) else None,
            registry_validated=registry_validated, registry_detail=registry_detail,
            stability_screening_complete=stability_complete, stability_detail=stability_detail,
            final_evaluation_complete=final_eval_complete, final_evaluation_detail=final_eval_detail,
            quantitative_evaluation_complete=quant_complete, quantitative_evaluation_detail=quant_detail,
        )
        readiness = evaluate_bundle_readiness(
            bundle_type="llm_case_study", core_matrix_status=core_status, required_components=components,
            upstream_blocking_reasons=upstream_reasons,
        )
        return sanitizer.sanitize_value({
            "bundle_filename": BUNDLE_FILENAMES["llm_case_study"], "main_results_study_id": main_results_study_id,
            "upstream_identity": {"result_id": main_results_result_id, "selected_menu_checksum": selected_menu_checksum,
                                   "calibration_analysis_id": calibration_analysis_id, "frozen_threshold_id": frozen_threshold_id},
            **_bundle_identity_header(run_id, record, core_status), **readiness,
        })

    @app.post("/api/runs/{run_id}/paper-bundles/llm-case-study/validate")
    def validate_llm_case_study_bundle(
        run_id: str, main_results_result_id: str | None = None, selected_menu_checksum: str | None = None,
        calibration_analysis_id: str | None = None, frozen_threshold_id: str | None = None,
        main_results_study_id: str | None = None,
    ):
        return get_llm_case_study_readiness(
            run_id, main_results_result_id, selected_menu_checksum, calibration_analysis_id, frozen_threshold_id,
            main_results_study_id,
        )

    # --- LLM Case Study: DEMO track -------------------------------------------
    # Chains to the DEMO Main Results readiness (never Official) and drops
    # the exact-upstream-identity-chain requirement (an Official-only paper-
    # rigor concept -- see required_demo_llm_case_study_components). Both
    # "consistency screening" and "final evaluation" are computed FRESH on
    # every call, never persisted: both are bounded, deterministic lookups
    # over already-published response records (rulereveal.llm_ingestion.
    # compute_repetition_stability, already called by validate_staged_llm_
    # bundle on every readiness check today) and an oracle_action_id string
    # comparison against menu_summary.csv (already computed at menu-
    # generation time) -- never a live LLM API call, never a RuleReveal
    # selection re-run. This is the same "cheap validation-weight, safe to
    # recompute on every read" category process_llm_call/validate_staged_
    # llm_bundle already occupy; it is NOT the same category as Robustness's
    # bootstrap/cross-regime/exact-solver computations, which genuinely re-
    # run a selection algorithm and are gated behind an explicit build step.

    _LLM_EVALUATION_DOMAIN = "subset"
    _LLM_EVALUATION_COORDINATE = {
        "domain": _LLM_EVALUATION_DOMAIN, "deployment_condition": "matched_deployment",
        "distance_type": "action", "mode": "graded", "epsilon": None,
    }

    def _frozen_threshold_for_coordinate(study_manifest: dict, domain: str, deployment_condition: str):
        """(frozen_threshold, frozen_threshold_status) for ONE specific
        (domain, deployment_condition) primary coordinate -- never
        defaulted from a different deployment_condition's coordinate. This
        is what lets matched and shifted decisions each apply THEIR OWN
        regime's separately-frozen threshold instead of silently reusing
        matched_deployment's threshold for both (the exact bug a prior
        audit found in the LLM case study's quantitative evaluation).
        """
        coordinate_id = study.coordinate_id_for({
            "domain": domain, "deployment_condition": deployment_condition,
            "distance_type": "action", "mode": "graded", "epsilon": None,
        })
        c = study_manifest.get("coordinates", {}).get(coordinate_id)
        if not c or not c.get("calibration_analysis_id") or not c.get("frozen_threshold_id"):
            return None, "unavailable", c
        result_dir = paths.results_root / c["result_id"]
        threshold_path = (
            result_dir / "calibration" / c["calibration_analysis_id"] / "thresholds" / c["frozen_threshold_id"]
            / "abstention_threshold.json"
        )
        if not threshold_path.is_file():
            return None, "unavailable", c
        payload = json.loads(threshold_path.read_text(encoding="utf-8"))
        return payload.get("threshold"), payload.get("rule_status", "unavailable"), c

    def _domain_upstream_context(main_results_study_id: str | None, domain: str):
        """(selected_menu_ids, frozen_threshold, frozen_threshold_status,
        frozen_threshold_shifted, frozen_threshold_status_shifted) -- the
        first three describe the canonical matched_deployment/action/
        graded primary coordinate (selected menus + that regime's own
        frozen threshold); the last two are the SEPARATE shifted_
        deployment/action/graded coordinate's own frozen threshold, never
        conflated with the matched one. None/"unavailable" for any piece
        not yet available (never fabricated or defaulted). Shared by the
        LLM Case Study upstream-identity lookup (domain fixed at
        _LLM_EVALUATION_DOMAIN) and Figure 2/Table 1's per-domain deployed-
        algorithm-population evaluation.
        """
        if not main_results_study_id:
            return None, None, "unavailable", None, "unavailable"
        try:
            study_manifest = study.load_study_manifest(_study_paths(), main_results_study_id)
        except (OSError, ValidationError, KeyError):
            return None, None, "unavailable", None, "unavailable"
        # Figure 2 / Table 2 primary operating regime is matched_deployment
        # (main_results_bundle.FIGURE2_TABLE1_DEPLOYMENT_CONDITION -- the
        # single source of truth for this deliberate design decision); the
        # shifted coordinate's own frozen threshold is looked up separately
        # and never conflated with the matched one.
        frozen_threshold, frozen_threshold_status, c = _frozen_threshold_for_coordinate(study_manifest, domain, FIGURE2_TABLE1_DEPLOYMENT_CONDITION)
        frozen_threshold_shifted, frozen_threshold_status_shifted, _ = _frozen_threshold_for_coordinate(study_manifest, domain, "shifted_deployment")
        selected_menu_ids = None
        if c and c.get("result_id"):
            selected_path = paths.results_root / c["result_id"] / "selected_menus.csv"
            if selected_path.is_file():
                sdf = pd.read_csv(selected_path)
                primary = sdf[sdf["method"] == study.DOWNSTREAM_PRIMARY_METHOD].sort_values("step")
                # PRIMARY_BUDGET, never the full recorded trace -- this
                # method's rows may extend past B=8 for budget-curve
                # reporting (see rulereveal.j6._BUDGET_CURVE_EXTENDED_
                # METHODS); deployed-algorithm/LLM evaluation must use
                # exactly the same primary B=8 selected set S as
                # calibration/test evaluation, never a silently-grown one.
                primary = primary[primary["step"] <= study.PRIMARY_BUDGET]
                selected_menu_ids = primary["menu_id"].tolist() or None
        return selected_menu_ids, frozen_threshold, frozen_threshold_status, frozen_threshold_shifted, frozen_threshold_status_shifted

    def _llm_upstream_evaluation_context(run_id: str, main_results_study_id: str | None):
        return _domain_upstream_context(main_results_study_id, _LLM_EVALUATION_DOMAIN)

    def _upstream_identity_from_study(main_results_study_id: str | None) -> dict[str, str | None]:
        """The four-part upstream identity of an EXPLICITLY NAMED study.

        The identity chain must never be "latest" -- that is the whole point
        of required_llm_case_study_components' identity check. Reading it out
        of a study the caller named is not that: the caller has already
        pinned exactly one study_id, and every field below is read from that
        study's own manifest. Nothing here scans for a newest study, falls
        back to one, or invents a field; a study whose primary coordinate is
        missing a piece yields None for it and the readiness check still
        reports the chain as incomplete.

        Deliberately resolved through the SAME primary-coordinate path
        _domain_upstream_context uses (_frozen_threshold_for_coordinate at
        FIGURE2_TABLE1_DEPLOYMENT_CONDITION, DOWNSTREAM_PRIMARY_METHOD, and
        PRIMARY_BUDGET), so the identity recorded in the bundle is the
        coordinate the LLM analysis actually evaluated against -- never a
        second, independently-resolved guess at "the primary coordinate"
        that could drift from it.
        """
        empty: dict[str, str | None] = {
            "main_results_result_id": None, "selected_menu_checksum": None,
            "calibration_analysis_id": None, "frozen_threshold_id": None,
        }
        if not main_results_study_id:
            return empty
        try:
            study_manifest = study.load_study_manifest(_study_paths(), main_results_study_id)
        except (OSError, ValidationError, KeyError):
            return empty
        _threshold, _status, coordinate = _frozen_threshold_for_coordinate(
            study_manifest, _LLM_EVALUATION_DOMAIN, FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
        )
        if not coordinate:
            return empty
        selected_menu_ids, *_ = _domain_upstream_context(main_results_study_id, _LLM_EVALUATION_DOMAIN)
        return {
            "main_results_result_id": coordinate.get("result_id"),
            "selected_menu_checksum": _selected_menu_checksum(selected_menu_ids) if selected_menu_ids else None,
            "calibration_analysis_id": coordinate.get("calibration_analysis_id"),
            "frozen_threshold_id": coordinate.get("frozen_threshold_id"),
        }

    def _resolved_llm_identity(
        main_results_result_id: str | None, selected_menu_checksum: str | None,
        calibration_analysis_id: str | None, frozen_threshold_id: str | None,
        main_results_study_id: str | None,
    ) -> dict[str, str | None]:
        """Explicit query params win; anything omitted is filled from the
        named study. A caller that pins a field by hand is never overridden
        by the study's own value."""
        derived = _upstream_identity_from_study(main_results_study_id)
        return {
            "main_results_result_id": main_results_result_id or derived["main_results_result_id"],
            "selected_menu_checksum": selected_menu_checksum or derived["selected_menu_checksum"],
            "calibration_analysis_id": calibration_analysis_id or derived["calibration_analysis_id"],
            "frozen_threshold_id": frozen_threshold_id or derived["frozen_threshold_id"],
        }

    def _llm_case_study_analysis_or_none(
        run_id: str, record: run_catalog.RunRecord, track: str, main_results_study_id: str | None = None,
    ) -> dict | None:
        """Shared by both tracks: real repeated-decision stability
        screening + oracle-match + quantitative regret/novelty/selective-
        risk evaluation, computed fresh from that track's OWN published
        subset LLM Case Study bundle and OWN Main Results study -- never
        the other track's data, never fabricated, never a live model call.
        """
        bundle_dir = _population_dir_for_track(paths.llm_case_study_root, run_id, track)
        if bundle_dir is None or not bundle_dir.is_dir():
            return None
        oracle_map = load_oracle_action_id_by_domain_and_menu(record.run_dir)
        selected_menu_ids, frozen_threshold, frozen_threshold_status, frozen_threshold_shifted, frozen_threshold_status_shifted = (
            _domain_upstream_context(main_results_study_id, _LLM_EVALUATION_DOMAIN)
        )
        matrix_run_dir = _core_dir_for_track(run_id, track)

        # Dispatch by the PUBLISHED bundle's own declared ingestion_mode
        # (rulereveal.llm_ingestion.LLM_PRE_PARSED_INGESTION_MODE) -- never
        # guessed from file presence. A pre-parsed bundle (no captured raw
        # response text, a declared schema gap) uses the pre-parsed builder,
        # which reads already-parsed actions directly; everything else uses
        # the legacy raw-response builder unchanged.
        bundle_manifest_path = bundle_dir / "manifest.json"
        ingestion_mode = None
        if bundle_manifest_path.is_file():
            try:
                ingestion_mode = json.loads(bundle_manifest_path.read_text(encoding="utf-8")).get("ingestion_mode")
            except json.JSONDecodeError:
                ingestion_mode = None

        if ingestion_mode == "pre_parsed":
            return build_pre_parsed_llm_case_study_analysis(
                bundle_dir, oracle_action_id_by_domain_and_menu=oracle_map,
                menu_run_dir=record.run_dir if selected_menu_ids else None,
                matrix_run_dir=matrix_run_dir if selected_menu_ids else None,
                domain=_LLM_EVALUATION_DOMAIN, selected_menu_ids=selected_menu_ids,
                frozen_threshold_matched=frozen_threshold, frozen_threshold_status_matched=frozen_threshold_status,
                frozen_threshold_shifted=frozen_threshold_shifted, frozen_threshold_status_shifted=frozen_threshold_status_shifted,
            )
        return build_demo_llm_case_study_analysis(
            bundle_dir, oracle_action_id_by_domain_and_menu=oracle_map,
            valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(record),
            menu_run_dir=record.run_dir if selected_menu_ids else None,
            matrix_run_dir=matrix_run_dir if selected_menu_ids else None,
            domain=_LLM_EVALUATION_DOMAIN, selected_menu_ids=selected_menu_ids,
            frozen_threshold_matched=frozen_threshold, frozen_threshold_status_matched=frozen_threshold_status,
            frozen_threshold_shifted=frozen_threshold_shifted, frozen_threshold_status_shifted=frozen_threshold_status_shifted,
        )

    def _test_abstention_records_by_family(
        main_results_study_id: str | None, domain: str, candidate_actions_by_agent: dict[str, list] | None = None,
    ):
        """(in_library_records, outside_family_records) -- plain dicts
        carrying every field test_abstention_decisions.csv itself already
        records (agent_id, represented_family, novelty_score, decision,
        prediction_error, frozen_threshold, predicted_regret, actual_regret,
        nearest_reference_agent_id, nearest_reference_tie_count), read from
        that domain's canonical primary coordinate's already-saved file
        (rulereveal.j6's test-evaluation stage). Never a second novelty/
        threshold computation. candidate_actions_by_agent (optional,
        {agent_id: [action_id, ...]} for the candidate bank's selected
        menus, in selected-menu order) supplies each row's selected-menu
        signature when available -- never fabricated when absent.
        """
        if not main_results_study_id:
            return [], []
        try:
            study_manifest = study.load_study_manifest(_study_paths(), main_results_study_id)
        except (OSError, ValidationError, KeyError):
            return [], []
        coordinate_id = study.coordinate_id_for({
            "domain": domain, "deployment_condition": "matched_deployment",
            "distance_type": "action", "mode": "graded", "epsilon": None,
        })
        c = study_manifest.get("coordinates", {}).get(coordinate_id)
        if not c or not c.get("result_id") or not c.get("calibration_analysis_id"):
            return [], []
        if not c.get("frozen_threshold_id") or not c.get("test_evaluation_id"):
            return [], []
        test_dir = (
            paths.results_root / c["result_id"] / "calibration" / c["calibration_analysis_id"]
            / "thresholds" / c["frozen_threshold_id"] / "test" / c["test_evaluation_id"]
        )
        decisions_path = test_dir / "test_abstention_decisions.csv"
        if not decisions_path.is_file():
            return [], []
        df = pd.read_csv(decisions_path, keep_default_na=False)
        in_library: list[dict] = []
        outside_family: list[dict] = []
        for _, row in df.iterrows():
            agent_id = row["agent_id"]
            record = {
                "agent_id": agent_id, "domain": domain, "novelty_score": float(row["novelty_score"]),
                "decision": row["decision"], "prediction_error": float(row["prediction_error"]),
                "threshold": (float(row["frozen_threshold"]) if str(row.get("frozen_threshold", "")).strip() not in ("", "nan") else None),
                "predicted_regret": float(row["predicted_regret"]) if "predicted_regret" in row else None,
                "actual_regret": float(row["actual_regret"]) if "actual_regret" in row else None,
                "signature_free_baseline_prediction": (
                    float(row["signature_free_baseline_prediction"]) if "signature_free_baseline_prediction" in row else None
                ),
                "signature_free_baseline_error": (
                    float(row["signature_free_baseline_error"]) if "signature_free_baseline_error" in row else None
                ),
                "nearest_reference_agent_id": row.get("nearest_reference_agent_id"),
                "nearest_reference_tie_count": (int(row["nearest_reference_tie_count"]) if "nearest_reference_tie_count" in row and str(row["nearest_reference_tie_count"]).strip() != "" else None),
                "nearest_reference_tie_ids": (str(row["nearest_reference_tie_ids"]).split("|") if "nearest_reference_tie_ids" in row and str(row["nearest_reference_tie_ids"]).strip() != "" else []),
                "selected_menu_signature": (candidate_actions_by_agent or {}).get(agent_id),
                "main_results_study_id": main_results_study_id,
            }
            represented = str(row.get("represented_family")).strip().lower() in ("true", "1")
            record["represented_family"] = represented
            (in_library if represented else outside_family).append(record)
        return in_library, outside_family

    def _summarize_plain_records(records: list[dict]) -> dict[str, Any] | None:
        """summarize_deployed_algorithm_population operates on any object
        exposing .novelty_score/.decision/.prediction_error -- reuse it
        unchanged over plain dict records (test_abstention_decisions.csv
        rows, LLM per-agent records) via a lightweight attribute adapter,
        rather than re-deriving the same aggregation arithmetic here.
        """
        if not records:
            return None
        pseudo = [
            SimpleNamespace(
                novelty_score=r["novelty_score"], decision=r["decision"], prediction_error=r["prediction_error"],
                signature_free_baseline_error=r.get("signature_free_baseline_error"),
            )
            for r in records
        ]
        return summarize_deployed_algorithm_population(pseudo)

    _FIGURE2_TABLE1_POPULATION_LABELS = {
        "in_library_family": "In-library (test split)",
        "outside_family": "Out-of-library family (test split)",
        "deployed_algorithm": "Deployed algorithms",
        "llm": "LLM agents",
    }

    def _figure2_table1_data(run_id: str, record: run_catalog.RunRecord, track: str, main_results_study_id: str | None):
        """Assemble population_summaries/agents_by_origin/risk_coverage_rows
        for Figure 2 / Table 1 from THIS track's own published deployed-
        algorithm population (both tracks; never the other track's data) and,
        for the subset domain only (both tracks -- the paper's own declared
        LLM case-study scope, never scheduling), THIS track's own freshly-
        computed LLM quantitative evaluation (see
        _llm_case_study_analysis_or_none). Every number here is either read
        from an already-saved artifact (test_abstention_decisions.csv) or
        freshly, deterministically recomputed locally
        (evaluate_deployed_algorithm_population /
        build_demo_llm_case_study_analysis) -- never fabricated, never
        another track's/run's data.

        Returns {"complete": bool, "detail": str, "population_summaries":
        {domain: {population_label: summary}}, "agents_by_origin": {origin:
        [rows]}, "risk_coverage_rows": [rows]}. "complete" requires the
        deployed-algorithm population to have been evaluated for EVERY
        domain (in_library/outside_family alone is never sufficient) --
        the "llm" origin is opportunistic/best-effort and never blocks
        completeness, since (per the confirmed Core->Main Results->
        Robustness->LLM Case Study dependency order) an LLM evaluation for
        this run may not exist yet when Main Results is generated.
        """
        population_summaries: dict[str, dict[str, Any]] = {}
        agents_by_origin: dict[str, list[dict]] = {"in_library_family": [], "outside_family": [], "deployed_algorithm": [], "llm": []}
        risk_coverage_rows: list[dict] = []
        missing_domains: list[str] = []

        deployed_bundle_dir = _population_dir_for_track(paths.deployed_algorithms_root, run_id, track)
        matrix_run_dir = _core_dir_for_track(run_id, track)

        for domain in DOMAINS:
            domain_summaries: dict[str, Any] = {}
            selected_menu_ids, frozen_threshold, frozen_threshold_status, _frozen_threshold_shifted, _frozen_threshold_status_shifted = (
                _domain_upstream_context(main_results_study_id, domain)
            )

            # Selected-menu signatures for the held-out test-split agents
            # (in-library/outside-family), from the core-matrix candidate
            # bank's own action tables -- reference agents live in
            # actions.csv, calibration/test-split agents live in the
            # SEPARATE evaluation_actions.csv (same candidate menu columns,
            # different agent population) -- never fabricated, omitted
            # (None) if unavailable.
            candidate_actions_by_agent: dict[str, list] = {}
            if matrix_run_dir is not None and selected_menu_ids:
                for filename in ("actions.csv", "evaluation_actions.csv"):
                    candidate_actions_path = matrix_run_dir / domain / "candidate" / filename
                    if not candidate_actions_path.is_file():
                        continue
                    cand_df = pd.read_csv(candidate_actions_path).set_index("agent_id")
                    if set(selected_menu_ids).issubset(set(cand_df.columns)):
                        candidate_actions_by_agent.update({
                            agent: cand_df.loc[agent, selected_menu_ids].tolist() for agent in cand_df.index
                        })

            in_library_records, outside_family_records = _test_abstention_records_by_family(
                main_results_study_id, domain, candidate_actions_by_agent,
            )
            agents_by_origin["in_library_family"].extend(in_library_records)
            agents_by_origin["outside_family"].extend(outside_family_records)
            in_library_summary = _summarize_plain_records(in_library_records)
            if in_library_summary is not None:
                domain_summaries[_FIGURE2_TABLE1_POPULATION_LABELS["in_library_family"]] = in_library_summary
            outside_summary = _summarize_plain_records(outside_family_records)
            if outside_summary is not None:
                domain_summaries[_FIGURE2_TABLE1_POPULATION_LABELS["outside_family"]] = outside_summary

            deployed_records = []
            deployed_signature_by_agent: dict[str, list] = {}
            if deployed_bundle_dir is not None and deployed_bundle_dir.is_dir() and matrix_run_dir is not None:
                if selected_menu_ids:
                    deployed_records = evaluate_deployed_algorithm_population(
                        bundle_dir=deployed_bundle_dir, menu_run_dir=record.run_dir, matrix_run_dir=matrix_run_dir,
                        domain=domain, selected_menu_ids=selected_menu_ids,
                        frozen_threshold=frozen_threshold, frozen_threshold_status=frozen_threshold_status,
                    )
                    candidate_actions_bundle_path = deployed_bundle_dir / domain / "candidate_actions.csv"
                    if candidate_actions_bundle_path.is_file():
                        dep_cand_df = pd.read_csv(candidate_actions_bundle_path).set_index("algorithm_agent_id")
                        if set(selected_menu_ids).issubset(set(dep_cand_df.columns)):
                            deployed_signature_by_agent = {
                                agent: dep_cand_df.loc[agent, selected_menu_ids].tolist() for agent in dep_cand_df.index
                            }
            if deployed_records:
                for r in deployed_records:
                    agents_by_origin["deployed_algorithm"].append({
                        "agent_id": r.algorithm_agent_id, "domain": domain, "represented_family": r.represented_family,
                        "selected_menu_signature": deployed_signature_by_agent.get(r.algorithm_agent_id),
                        "novelty_score": r.novelty_score, "nearest_reference_agent_id": r.nearest_reference_agent_id,
                        "nearest_reference_tie_count": r.nearest_reference_tie_count,
                        "nearest_reference_tie_ids": list(r.nearest_reference_tie_ids),
                        "predicted_regret": r.predicted_regret, "actual_regret": r.actual_regret,
                        "prediction_error": r.prediction_error, "threshold": frozen_threshold, "decision": r.decision,
                        "signature_free_baseline_prediction": r.signature_free_baseline_prediction,
                        "signature_free_baseline_error": r.signature_free_baseline_error,
                        "main_results_study_id": main_results_study_id,
                    })
                domain_summaries[_FIGURE2_TABLE1_POPULATION_LABELS["deployed_algorithm"]] = summarize_deployed_algorithm_population(deployed_records)
            else:
                missing_domains.append(domain)

            llm_records: list[dict] = []
            if domain == _LLM_EVALUATION_DOMAIN:
                # Subset-only by the paper's own declared case-study scope
                # (never scheduling, either track). Both Demo and Official
                # use the exact same analysis builder, pointed at that
                # track's own published LLM bundle + Main Results study.
                analysis = _llm_case_study_analysis_or_none(run_id, record, track, main_results_study_id)
                if analysis is not None:
                    llm_records = analysis.get("quantitative_evaluation", {}).get("per_agent", [])
            if llm_records:
                for r in llm_records:
                    agents_by_origin["llm"].append({
                        "agent_id": r["agent_id"], "domain": domain, "represented_family": False,
                        "selected_menu_signature": r.get("selected_menu_signature"),
                        "novelty_score": r["novelty_score"], "nearest_reference_agent_id": r.get("nearest_reference_agent_id"),
                        "nearest_reference_tie_count": r.get("nearest_reference_tie_count"),
                        "predicted_regret": r.get("predicted_regret"), "actual_regret": r.get("actual_regret"),
                        "prediction_error": r["prediction_error"], "threshold": frozen_threshold, "decision": r["decision"],
                        "signature_free_baseline_prediction": r.get("signature_free_baseline_prediction"),
                        "signature_free_baseline_error": r.get("signature_free_baseline_error"),
                        "predicted_regret_matched": r.get("predicted_regret_matched"), "actual_regret_matched": r.get("actual_regret_matched"),
                        "prediction_error_matched": r.get("prediction_error_matched"), "decision_matched": r.get("decision_matched"),
                        "predicted_regret_shifted": r.get("predicted_regret_shifted"), "actual_regret_shifted": r.get("actual_regret_shifted"),
                        "prediction_error_shifted": r.get("prediction_error_shifted"), "decision_shifted": r.get("decision_shifted"),
                        "main_results_study_id": main_results_study_id,
                    })
                domain_summaries[_FIGURE2_TABLE1_POPULATION_LABELS["llm"]] = _summarize_plain_records(llm_records)

            # Deployed-algorithm and LLM are DIFFERENT populations -- each
            # gets its own risk_coverage_curve sweep over only its own
            # agents, never merged into one novelty_by_agent/prediction_
            # error_by_agent dict (that would silently pool two different
            # populations' agents into a single selective-risk curve).
            deployed_novelty_by_agent = {r.algorithm_agent_id: r.novelty_score for r in deployed_records}
            deployed_prediction_error_by_agent = {r.algorithm_agent_id: r.prediction_error for r in deployed_records}
            # Both populations here are evaluated against the canonical
            # matched_deployment/action/graded coordinate's frozen
            # threshold/selected menus (see _domain_upstream_context) --
            # the real deployment-regime/distance-type this risk-coverage
            # sweep was actually computed under, never left unreported.
            if deployed_novelty_by_agent:
                rc_rows = risk_coverage_curve(deployed_novelty_by_agent, deployed_prediction_error_by_agent, RISK_COVERAGE_THRESHOLDS)
                risk_coverage_rows.extend(build_figure2_risk_coverage_rows(
                    rc_rows, domain, "deployed_algorithm", distance_type="action", deployment_condition="matched_deployment",
                ))

            llm_novelty_by_agent = {r["agent_id"]: r["novelty_score"] for r in llm_records}
            llm_prediction_error_by_agent = {r["agent_id"]: r["prediction_error"] for r in llm_records}
            if llm_novelty_by_agent:
                rc_rows = risk_coverage_curve(llm_novelty_by_agent, llm_prediction_error_by_agent, RISK_COVERAGE_THRESHOLDS)
                risk_coverage_rows.extend(build_figure2_risk_coverage_rows(
                    rc_rows, domain, "llm", distance_type="action", deployment_condition="matched_deployment",
                ))

            if domain_summaries:
                population_summaries[domain] = domain_summaries

        if deployed_bundle_dir is None or not deployed_bundle_dir.is_dir():
            detail = f"no {track} deployed-algorithm population is published for this run"
        elif missing_domains:
            detail = f"deployed-algorithm evaluation unavailable for domain(s) {missing_domains} (requires that domain's selected menus/frozen threshold)"
        else:
            detail = ""
        complete = not missing_domains and bool(population_summaries)
        return {
            "complete": complete, "detail": detail,
            "population_summaries": population_summaries,
            "agents_by_origin": {k: v for k, v in agents_by_origin.items() if v},
            "risk_coverage_rows": risk_coverage_rows,
        }

    def _llm_case_study_demo_analysis_or_none(
        run_id: str, record: run_catalog.RunRecord, main_results_study_id: str | None = None,
    ) -> dict | None:
        return _llm_case_study_analysis_or_none(run_id, record, published_slots.DEMO_TRACK, main_results_study_id)

    @app.get("/api/runs/{run_id}/paper-bundles/llm-case-study/demo-readiness")
    def get_llm_case_study_demo_readiness(run_id: str, main_results_study_id: str | None = None):
        record = _resolve_run(run_id)
        demo_status = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        upstream_demo_readiness = get_main_results_demo_readiness(run_id, main_results_study_id)
        upstream_reasons = upstream_bundle_blocking_reasons("main_results", upstream_demo_readiness)

        # Demo LLM bundle must use the DEMO LLM slot (never external LLM
        # data) and chains to Demo Main Results.
        bundle_dir = _population_dir_for_track(paths.llm_case_study_root, run_id, published_slots.DEMO_TRACK)
        registry_validated = False
        registry_detail = "no demo LLM case-study bundle has been published for this run"
        stability_complete = False
        stability_detail = registry_detail
        final_eval_complete = False
        final_eval_detail = registry_detail
        quant_complete = False
        quant_detail = registry_detail
        if bundle_dir is not None and bundle_dir.is_dir():
            checklist = validate_staged_llm_bundle(bundle_dir, valid_choice_ids_by_domain_and_menu=_valid_choice_ids_by_domain_and_menu(record))
            registry_validated = checklist["valid"]
            registry_detail = "" if registry_validated else "; ".join(checklist["bundle_errors"])
            if registry_validated:
                analysis = _llm_case_study_demo_analysis_or_none(run_id, record, main_results_study_id)
                num_screened = len(analysis["stability_screening"]["per_agent_menu"]) if analysis else 0
                stability_complete = num_screened > 0
                stability_detail = "" if stability_complete else "not enough repeated calls per (agent, menu) to assess stability yet (need >=3 repetitions)"
                num_evaluated = analysis["final_evaluation"]["num_evaluated"] if analysis else 0
                final_eval_complete = num_evaluated > 0
                final_eval_detail = "" if final_eval_complete else "no agent has reached a stable consensus action yet, so there is nothing to evaluate against the oracle"
                num_quant = analysis["quantitative_evaluation"]["num_evaluated_agents"] if analysis else 0
                quant_complete = num_quant > 0
                quant_detail = (
                    "" if quant_complete else
                    "no agent's regret/novelty/selective-risk was computed yet -- requires a completed upstream "
                    "Main Results study's selected menus and frozen threshold (pass main_results_study_id)"
                )

        components = required_demo_llm_case_study_components(
            upstream_main_results_demo_ready=(upstream_demo_readiness["readiness"] == READINESS_READY),
            upstream_main_results_demo_detail="; ".join(upstream_reasons),
            registry_validated=registry_validated, registry_detail=registry_detail,
            stability_screening_complete=stability_complete, stability_detail=stability_detail,
            final_evaluation_complete=final_eval_complete, final_evaluation_detail=final_eval_detail,
            quantitative_evaluation_complete=quant_complete, quantitative_evaluation_detail=quant_detail,
        )
        readiness = evaluate_demo_bundle_readiness(
            bundle_type="llm_case_study", demo_matrix_status=demo_status, required_components=components,
            upstream_blocking_reasons=upstream_reasons,
        )
        return sanitizer.sanitize_value({
            "bundle_filename": demo_export_filename(BUNDLE_FILENAMES["llm_case_study"]),
            "main_results_study_id": main_results_study_id,
            **_bundle_identity_header(run_id, record, demo_status), **readiness,
        })

    @app.post("/api/runs/{run_id}/paper-bundles/llm-case-study/demo-validate")
    def validate_llm_case_study_demo_bundle(run_id: str, main_results_study_id: str | None = None):
        return get_llm_case_study_demo_readiness(run_id, main_results_study_id)

    def _require_ready_or_409(readiness: dict) -> None:
        if readiness["readiness"] != READINESS_READY:
            raise HTTPException(status_code=409, detail={
                "readiness": readiness["readiness"], "blocking_reasons": readiness["blocking_reasons"],
                "missing_components": readiness["missing_components"],
                "message": "This bundle is not ready. No ZIP is produced for a blocked/incomplete bundle -- "
                           "use the validation-report/manifest endpoints to see exactly what remains.",
            })

    def _read_bundle_files_or_409(files):
        """read_bundle_files, but a file that vanished between the readiness
        gate and this read becomes an explicit 409 naming it -- never an
        unhandled exception.

        An unhandled error here produces an error response with no ZIP body,
        and a browser that reaches a download URL by NAVIGATION (rather than
        fetch) writes that empty body to disk as a 0-byte file named like a
        real bundle. A 0-byte artifact that looks like a deliverable is far
        worse than a refusal, so every path that cannot produce a complete
        ZIP must fail loudly with a reason instead.
        """
        try:
            return read_bundle_files(files, sanitizer=sanitizer)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=409, detail={
                "readiness": "incomplete",
                "blocking_reasons": [str(exc)],
                "missing_components": [str(exc)],
                "message": "A required bundle file is missing on disk, so no ZIP was produced. "
                           "Re-run the analysis that produces it, then download again.",
            }) from None

    def _budget_curve_rows_for_study(study_manifest: dict) -> list[dict]:
        """Read every primary coordinate's already-saved budget_curve.csv,
        tagging each row with its own coordinate's domain/deployment_
        condition/distance_type/result_id/study_id/execution_id -- pure
        re-formatting of already-computed numbers, never a recompute.
        This full tagging is what lets build_figure1_ambiguity_rows filter
        panels (a)/(b) down to exactly ONE coordinate per domain (the
        shifted-deployment/action one) instead of silently mixing all 4
        per-domain coordinates' same-budget rows into one plotted series.
        """
        rows: list[dict] = []
        for _coordinate_id, c in study_manifest["coordinates"].items():
            result_dir = paths.results_root / c["result_id"] if c.get("result_id") else None
            if result_dir is None:
                continue
            bc_path = result_dir / "budget_curve.csv"
            if not bc_path.is_file():
                continue
            df = pd.read_csv(bc_path)
            df["domain"] = c.get("domain")
            df["deployment_condition"] = c.get("deployment_condition")
            df["distance_type"] = c.get("distance_type")
            df["result_id"] = c.get("result_id")
            df["study_id"] = study_manifest.get("study_id")
            df["execution_id"] = study_manifest.get("execution_id")
            rows.extend(df.to_dict("records"))
        return rows

    @app.get("/api/runs/{run_id}/paper-bundles/main-results/manifest")
    def get_main_results_manifest_preview(run_id: str, study_id: str | None = None):
        record = _resolve_run(run_id)
        core_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        readiness = get_main_results_readiness(run_id, study_id)
        preview_study_manifest = _study_manifest_or_none(study_id)
        manifest = build_bundle_manifest(
            bundle_type="main_results", bundle_filename=BUNDLE_FILENAMES["main_results"], run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=core_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=core_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": core_status.get("input_zip_sha256"), "study_id": study_id}, file_list=[],
            data_source=core_status.get("data_source"), final_paper_eligible=readiness["paper_eligible"],
            readiness=readiness["readiness"], blocking_reasons=readiness["blocking_reasons"],
            analysis_complete=readiness["analysis_complete"], demo_ready=readiness["demo_ready"],
            official_ready=readiness["official_ready"], paper_eligible=readiness["paper_eligible"],
            artifact_class="official", official_result=True,
            execution_id=(preview_study_manifest or {}).get("execution_id"),
        )
        return sanitizer.sanitize_value(manifest)

    _FIGURE1_REPORTED_BUDGETS = (4, 8, 16)

    def _figure1_cross_regime_payloads_for_track(
        run_id: str, record: run_catalog.RunRecord, track: str, canonical_payload: dict | None,
    ) -> list[dict]:
        """The single canonical PERSISTED cross-regime artifact (subset,
        B=8 -- the gated ground truth Bundle 02/03 both bind their
        readiness/identity checks to, never recomputed here) PLUS
        freshly-computed (never persisted, never gating -- purely for
        complete visualization) cross-regime evaluations for every other
        reported budget and BOTH domains, so panel (c) covers subset AND
        scheduling at B=4, 8, 16. Panels (a)/(b) never use this -- they are
        built exclusively from the coordinate's own packaged
        budget_curve.csv rows, which already cover B=1..16 for every
        required method natively (see rulereveal.j6.
        _BUDGET_CURVE_EXTENDED_METHODS). A failure computing any one extra
        (domain, budget) combination is skipped (never lets one
        combination's failure blank the whole panel); the canonical
        combination is never recomputed or duplicated.
        """
        payloads = [canonical_payload] if canonical_payload else []
        canonical_key = (canonical_payload.get("domain"), canonical_payload.get("budget")) if canonical_payload else None
        matrix_run_dir = _core_dir_for_track(run_id, track)
        if matrix_run_dir is None or not matrix_run_dir.is_dir():
            return payloads
        data_source = DATA_SOURCE_EXTERNAL if track == published_slots.EXTERNAL_TRACK else DATA_SOURCE_DEMO
        official_paper_eligible = track == published_slots.EXTERNAL_TRACK
        for domain in DOMAINS:
            menus_csv_path = record.run_dir / "candidate" / domain / "menus.csv"
            for budget in _FIGURE1_REPORTED_BUDGETS:
                if (domain, budget) == canonical_key:
                    continue
                try:
                    payloads.append(compute_cross_regime_payload(
                        matrix_run_dir, menus_csv_path, domain=domain, budget=budget,
                        data_source=data_source, official_paper_eligible=official_paper_eligible,
                    ))
                except Exception:  # noqa: BLE001 -- one extra combination's failure must never blank the whole panel
                    continue
        return payloads

    def _figure1_penalty_rows_for_track(run_id: str, record: run_catalog.RunRecord, track: str, canonical_payload: dict | None) -> list[dict]:
        return build_figure1_penalty_rows(_figure1_cross_regime_payloads_for_track(run_id, record, track, canonical_payload))

    _TABLE1_SWEEP_CONFIG = PAPER_TABLE2_SWEEP_CONFIG  # the paper's own 4-shape x 50-trial design

    def _table1_sweep_or_error(study_id: str | None) -> tuple[dict | None, str]:
        """Resolve the ONE canonical exact-vs-greedy tiny-instance sweep
        (rulereveal.study.compute_or_get_exact_solver_sweep) for this
        study -- computed once, on whichever call (a readiness check,
        this Table 1 build, or Bundle 03's robustness build) happens to
        run first, and persisted so every later call for the SAME
        study_id reads back the identical per-instance records,
        timing_run_id, and timing metadata. NEVER a second, independent
        run_table2_sweep call -- that was the exact defect that let Table
        1 and Bundle 03's exact-solver evidence carry two different,
        undocumented timing benchmarks for what is scientifically the
        same 200-instance sweep.

        study_id is required: with no study selected there is nowhere to
        persist a canonical sweep, and no bundle download is actually
        possible either (both readiness endpoints and every download
        always run against a real study_id in practice). Returns (None,
        reason) in that case, or if the sweep computation itself raised --
        never a crash.
        """
        if study_id is None:
            return None, "no study selected -- an exact-solver sweep can only be computed for a specific study"
        try:
            return study.compute_or_get_exact_solver_sweep(_study_paths().studies_root, study_id, config=_TABLE1_SWEEP_CONFIG), ""
        except Exception as exc:  # noqa: BLE001 -- report as a blocking reason, never crash the endpoint
            return None, f"exact-vs-greedy tiny-instance sweep failed: {exc}"

    def _file_list_entry(arcname: str, data_bytes: bytes) -> dict:
        return {"path": arcname, "sha256": hashlib.sha256(data_bytes).hexdigest(), "size_bytes": len(data_bytes)}

    def _svg_with_companions(arcname_no_ext: str, svg_text: str) -> list[tuple[str, bytes]]:
        """One figure in every rendered form the Source of Truth asks for
        (Figure 1/Figure 2/Table 1's "source data and rendered forms"):
        SVG, high-resolution PNG, and vector PDF.

        All three come from the SAME matplotlib figure, written before it
        was closed (rendering.RenderedFigure), so they cannot disagree
        about what they show. The previous PNG was produced by a second,
        independent renderer that re-parsed this SVG and redrew it with
        Pillow, and the two did disagree: rotated labels were mirrored
        into the plot area in the PNG only.

        PDF is packaged again as of this bundle. It was dropped when the
        only renderer available was a hand-rolled reportlab SVG
        interpreter with a character-spacing defect; that renderer is
        gone. matplotlib now emits real vector PDF with embedded fonts
        (rendering.RenderedFigure.pdf_bytes) from this exact same figure,
        so it carries the same "cannot disagree" guarantee as the PNG,
        and a camera-ready submission gets the vector form it wants.
        """
        svg_bytes = svg_text.encode("utf-8")
        out = [(f"{arcname_no_ext}.svg", svg_bytes)]
        png = getattr(svg_text, "png_bytes", lambda: b"")()
        if png:
            out.append((f"{arcname_no_ext}.png", png))
        pdf = getattr(svg_text, "pdf_bytes", lambda: b"")()
        if pdf:
            out.append((f"{arcname_no_ext}.pdf", pdf))
        return out

    def _figure2_table1_bundle_contents(figure2_table1: dict, *, study_id: str | None) -> list[tuple[str, bytes]]:
        """Render Figure 2 SVGs, the real Table 1 (exact selection against
        greedy on tiny instances), the supplementary selective-prediction
        table, and their underlying source data from an already-assembled
        _figure2_table1_data result plus the ONE canonical per-study
        exact-solver sweep (rulereveal.study.compute_or_get_exact_solver_
        sweep) -- a pure rendering step over already-recomputed records
        (Figure 2) and a read-through-cached computation (Table 1), never
        a second recompute of Figure 2's own data, and never an
        independent, second run of the exact-solver sweep. Returns
        (arcname, bytes) pairs ready to append to a bundle's contents
        list. Figure 2 and the selective-prediction table are omitted if
        no population has any data yet (never rendered as an empty/
        placeholder); Table 1 has no such dependency and is always
        included (its own required-component gate gets a blocking reason
        if the sweep itself ever fails or no study is selected).
        """
        out: list[tuple[str, bytes]] = []

        sweep_payload, sweep_error = _table1_sweep_or_error(study_id)
        if sweep_payload:
            per_instance_records = sweep_payload["per_instance_records"]
            out.append(("tables/table1.html", render_table1(per_instance_records).encode("utf-8")))
            out.append(("tables/table1.png", render_table1_png_bytes(per_instance_records)))
            table1_pdf, table1_svg = render_table1_pdf_svg_bytes(per_instance_records)
            out.append(("tables/table1.pdf", table1_pdf))
            out.append(("tables/table1.svg", table1_svg))
            table1_source = {
                "config": {
                    **sweep_payload["config"],
                    # source_snapshot/record_hash/timing_run_id/exact_solver_
                    # sweep_id are all recorded at the moment this sweep
                    # was ACTUALLY computed (see compute_or_get_exact_
                    # solver_sweep) -- never re-derived at packaging time,
                    # so they stay correct even if code changes between
                    # when the sweep was computed and when it is later
                    # re-downloaded. A sweep persisted before the
                    # source-snapshot change carries only a legacy
                    # code_commit key; that value is a publicly resolvable
                    # repository commit id and is deliberately never
                    # surfaced -- the field reads as absent instead.
                    "source_snapshot": sweep_payload.get("source_snapshot"),
                    # record_hash is a canonical identity over ONLY the
                    # scientific content of the sweep (instance identity +
                    # objectives + selected sets, never runtime) -- see
                    # rulereveal.exact_selection.table2_sweep_record_hash.
                    "record_hash": sweep_payload["record_hash"],
                    # timing_run_id and every per-instance runtime row
                    # below are shared byte-for-byte with Bundle 03's
                    # exact_solver_demo_sweep.json whenever both are built
                    # from the same study_id -- both read this exact
                    # persisted payload, never two independent sweeps.
                    "timing_run_id": sweep_payload["timing_run_id"],
                    "exact_solver_sweep_id": sweep_payload["exact_solver_sweep_id"],
                },
                "timing_metadata": sweep_payload["timing_metadata"],
                # Recomputed directly from the persisted canonical
                # per_instance_records every time -- never a separately
                # cached aggregate that could silently drift from the
                # shared rows Bundle 03 also reads (Source of Truth's
                # "recompute Table 1's runtime summaries directly from
                # those same canonical runtime rows").
                "aggregated_rows": build_table1_aggregated_rows(per_instance_records),
                "per_instance_records": per_instance_records,
            }
            out.append(("data/table1_source_data.json", json.dumps(table1_source, indent=2).encode("utf-8")))

        if figure2_table1["population_summaries"]:
            novelty_rows = build_figure2_novelty_rows(
                figure2_table1["agents_by_origin"],
                deployment_condition=FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
                distance_type=FIGURE2_TABLE1_DISTANCE_TYPE,
            )
            # Explicitly stamp every Table 2 population summary with the
            # matched primary regime (row-level provenance; the novelty and
            # risk-coverage rows already carry it) so no paper-facing
            # consumer can mistake these matched results for shifted ones.
            population_summaries = {
                domain: {
                    label: {
                        **summary,
                        "deployment_condition": FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
                        "distance_type": FIGURE2_TABLE1_DISTANCE_TYPE,
                    }
                    for label, summary in domain_summaries.items()
                }
                for domain, domain_summaries in figure2_table1["population_summaries"].items()
            }
            for name, svg in render_figure2(novelty_rows, figure2_table1["risk_coverage_rows"]).items():
                out.extend(_svg_with_companions(f"figures/{name}", svg))
            # The descriptive text the figures deliberately do not burn
            # into their own pixels, in the form the paper needs it.
            out.append(("figures/captions.md", render_figure_captions_markdown().encode("utf-8")))
            out.append((
                "tables/selective_prediction_summary.html",
                render_selective_prediction_table(population_summaries).encode("utf-8"),
            ))
            out.append((
                "tables/selective_prediction_summary.png",
                render_selective_prediction_table_png_bytes(population_summaries),
            ))
            selective_pdf, selective_svg = render_selective_prediction_table_pdf_svg_bytes(population_summaries)
            out.append(("tables/selective_prediction_summary.pdf", selective_pdf))
            out.append(("tables/selective_prediction_summary.svg", selective_svg))
            source_data = {
                # Primary operating regime for Figure 2, Table 2, and the
                # selective-prediction/abstention analysis is matched_
                # deployment (the senior author decision, 2026-07). Figure 1 uses
                # shifted_deployment for a different purpose; these are never
                # the same regime. A shifted-regime selective-prediction
                # analysis would be supplementary only and requires shifted-
                # specific calibration plus every external population re-
                # evaluated on the shifted suite.
                "primary_deployment_condition": FIGURE2_TABLE1_DEPLOYMENT_CONDITION,
                "distance_type": FIGURE2_TABLE1_DISTANCE_TYPE,
                "budget": study.PRIMARY_BUDGET,
                "population_summaries": population_summaries,
                "figure2_novelty_rows": novelty_rows,
                "figure2_risk_coverage_rows": figure2_table1["risk_coverage_rows"],
                # Population-separated (never pooled) -- one AUROC/AUPRC/
                # association block per final_test_agents/deployed_
                # algorithms/llm_agents, each honestly marked unavailable
                # with its own reason when that population has only one
                # represented-family value or too few agents.
                "auroc_auprc_by_population": compute_figure2_auroc_auprc_by_population(novelty_rows),
                "novelty_prediction_error_association_by_population": (
                    compute_figure2_novelty_prediction_error_association_by_population(novelty_rows)
                ),
            }
            # Work Packet J1 done-when: a repository-wide, automated check
            # that this bundle never labels Figure 2/Table 1 as shifted_
            # deployment -- fails loudly (never silently ships) if it ever
            # does, rather than relying on manual verification alone.
            shifted_violations = check_no_shifted_labeling_in_figure2_table1(source_data)
            if shifted_violations:
                raise RuntimeError(
                    "Figure 2/Table 1 source data resolved to shifted_deployment, which must never happen: "
                    + "; ".join(shifted_violations)
                )
            out.append(("data/figure2_source_data.json", json.dumps(source_data, indent=2, default=str).encode("utf-8")))
        return out

    @app.get("/api/runs/{run_id}/paper-bundles/main-results/download")
    def download_main_results_bundle(run_id: str, study_id: str):
        record = _resolve_run(run_id)
        stored = _stored_official_bundle(run_id, BUNDLE_FILENAMES["main_results"])
        if stored is not None:
            return _serve_stored_artifact(stored, BUNDLE_FILENAMES["main_results"], disposition="stored")
        readiness = get_main_results_readiness(run_id, study_id)
        _require_ready_or_409(readiness)

        study_manifest = study.load_study_manifest(_study_paths(), study_id)
        files: list[BundleFile] = [BundleFile("study_manifest.json", study.manifest_path(_study_paths(), study_id))]
        for coordinate_id, c in study_manifest["coordinates"].items():
            folder = study.coordinate_zip_folder(coordinate_id)
            result_dir = paths.results_root / c["result_id"]
            for filename in _RESULT_FILE_SPECS:
                p = result_dir / filename
                if p.is_file():
                    files.append(BundleFile(f"{folder}/{filename}", p))
            if c.get("calibration_analysis_id"):
                analysis_dir = result_dir / "calibration" / c["calibration_analysis_id"]
                for filename in _CALIBRATION_FILE_SPECS:
                    p = analysis_dir / filename
                    if p.is_file():
                        files.append(BundleFile(f"{folder}/calibration/{filename}", p))
                if c.get("frozen_threshold_id"):
                    threshold_dir = analysis_dir / "thresholds" / c["frozen_threshold_id"]
                    for filename in _THRESHOLD_FILE_SPECS:
                        p = threshold_dir / filename
                        if p.is_file():
                            files.append(BundleFile(f"{folder}/threshold/{filename}", p))
                    if c.get("test_evaluation_id"):
                        test_dir = threshold_dir / "test" / c["test_evaluation_id"]
                        for filename in _TEST_EVALUATION_FILE_SPECS:
                            p = test_dir / filename
                            if p.is_file():
                                files.append(BundleFile(f"{folder}/test/{filename}", p))

        core_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        # Wrong-regime (cross-regime) data: required by readiness already
        # (see required_main_results_components' cross_regime_computed),
        # but previously never added to this bundle's own contents. Official
        # track uses the clean (non "_demo") filename.
        official_cross_regime_filename = cross_regime_filename(official=True)
        cross_regime_path = _robustness_official_dir(run_id, core_status.get("matrix_bundle_id")) / official_cross_regime_filename
        if cross_regime_path.is_file():
            files.append(BundleFile(official_cross_regime_filename, cross_regime_path))

        contents, file_list = _read_bundle_files_or_409(files)

        # Full three-panel Figure 1 (ambiguity a/b + wrong-regime penalty c),
        # built from the same already-saved budget_curve.csv rows and the
        # cross-regime artifact just packaged above.
        cross_regime_payload, _reason = load_canonical_cross_regime(
            _robustness_official_dir(run_id, core_status.get("matrix_bundle_id")), official=True,
        )
        # Panels (a)/(b) come exclusively from this coordinate's own
        # packaged budget_curve.csv rows, which now natively cover B=1..16
        # for all three required methods (see rulereveal.j6.
        # _BUDGET_CURVE_EXTENDED_METHODS) -- no side-channel recompute
        # supplement is needed or used. Panel (c) still needs its own
        # separate cross-regime (wrong-weight) evaluations (a different
        # axis: correct- vs wrong-regime performance, not budget-vs-
        # ambiguity), so cross_regime_payloads is still computed for that.
        ambiguity_rows = build_figure1_ambiguity_rows(_budget_curve_rows_for_study(study_manifest))
        cross_regime_payloads = _figure1_cross_regime_payloads_for_track(run_id, record, published_slots.EXTERNAL_TRACK, cross_regime_payload)
        penalty_rows = build_figure1_penalty_rows(cross_regime_payloads)
        for name, svg in render_figure1(ambiguity_rows, penalty_rows).items():
            for arcname, data_bytes in _svg_with_companions(f"figures/{name}", svg):
                contents.append((arcname, data_bytes))
                file_list.append(_file_list_entry(arcname, data_bytes))

        # Figure 2 and Table 1, from this run's OWN External deployed-
        # algorithm population, freshly re-evaluated -- required present by
        # readiness already (see required_main_results_components's
        # figure2_table1_complete / table1_complete).
        figure2_table1 = _figure2_table1_data(run_id, record, published_slots.EXTERNAL_TRACK, study_id)
        for arcname, data_bytes in _figure2_table1_bundle_contents(figure2_table1, study_id=study_id):
            contents.append((arcname, data_bytes))
            file_list.append({"path": arcname, "sha256": hashlib.sha256(data_bytes).hexdigest(), "size_bytes": len(data_bytes)})

        # Threshold sensitivity (0.025/0.05/0.10, B=8): actual selected
        # thresholds/statuses/full sweep/frozen-primary-and-sensitivity test
        # decisions for the 4 primary action-distance coordinates -- never
        # just the eligibility columns calibration_risk_coverage.csv alone
        # carried.
        threshold_sensitivity = study.build_threshold_sensitivity_report(_study_paths(), study_manifest)
        ts_bytes = json.dumps(sanitizer.sanitize_value(threshold_sensitivity), indent=2, sort_keys=True, default=str).encode("utf-8")
        contents.append(("data/threshold_sensitivity.json", ts_bytes))
        file_list.append({"path": "data/threshold_sensitivity.json", "sha256": hashlib.sha256(ts_bytes).hexdigest(), "size_bytes": len(ts_bytes)})

        deployed_bundle_identity = _input_bundle_identity(
            _population_dir_for_track(paths.deployed_algorithms_root, run_id, published_slots.EXTERNAL_TRACK),
            run_id, record.full_config_hash, "deployed_algorithm_bundle_id", "deployed_algorithm_bundle_checksum",
            zip_sha256_key="deployed_algorithm_input_zip_sha256",
        )
        llm_bundle_identity = _input_bundle_identity(
            _population_dir_for_track(paths.llm_case_study_root, run_id, published_slots.EXTERNAL_TRACK),
            run_id, record.full_config_hash, "llm_input_bundle_id", "llm_input_bundle_checksum",
            zip_sha256_key="llm_input_zip_sha256",
        )
        manifest = build_bundle_manifest(
            bundle_type="main_results", bundle_filename=BUNDLE_FILENAMES["main_results"], run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=core_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=core_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": core_status.get("input_zip_sha256"), 
                "study_id": study_id,
                "result_ids": sorted({c["result_id"] for c in study_manifest["coordinates"].values() if c.get("result_id")}),
                **deployed_bundle_identity, **llm_bundle_identity,
            },
            file_list=file_list,
            data_source=core_status.get("data_source"), final_paper_eligible=True,
            readiness=READINESS_READY, blocking_reasons=[],
            analysis_complete=True, demo_ready=False, official_ready=True, paper_eligible=True,
            artifact_class="official", official_result=True,
            execution_id=study_manifest.get("execution_id"),
        )
        readme_lines = [
            f"RuleReveal Main Results bundle: {run_id}",
            f"Study: {study_id} | Full config hash: {record.full_config_hash}",
            "Every file below is an already-computed, saved artifact, except figures/tables, which are a pure",
            "re-rendering of already-recomputed records -- nothing was recomputed to build this ZIP beyond the",
            "deployed-algorithm out-of-library evaluation Figure 2 requires (see data/figure2_source_data.json for",
            "the exact per-agent records behind it) and the tiny-instance exact-selection sweep Table 1 requires",
            "(see data/table1_source_data.json for its 200 per-instance records).",
            "Table 1 is the paper's 'exact selection against greedy on tiny instances' table -- never confused with",
            "Figure 2's own supplementary signature-novelty/selective-prediction table.",
            "See docs/J2_DATA_CONTRACT.md for the calibration/test terminology this bundle uses in place of the",
            "professor's phrase 'held-out predictions' (the legacy held-out pipeline has been removed).",
        ]
        zip_bytes = build_bundle_zip(manifest=manifest, contents=contents, readme_lines=readme_lines, sanitizer=sanitizer)
        return _publish_and_serve_official_bundle(run_id, BUNDLE_FILENAMES["main_results"], zip_bytes)

    @app.get("/api/runs/{run_id}/paper-bundles/main-results/demo-manifest")
    def get_main_results_demo_manifest_preview(run_id: str, study_id: str | None = None):
        record = _resolve_run(run_id)
        demo_status = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        readiness = get_main_results_demo_readiness(run_id, study_id)
        preview_study_manifest = _study_manifest_or_none(study_id)
        manifest = build_bundle_manifest(
            bundle_type="main_results", bundle_filename=demo_export_filename(BUNDLE_FILENAMES["main_results"]), run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=demo_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=demo_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"study_id": study_id}, file_list=[],
            data_source=demo_status.get("data_source"), final_paper_eligible=False,
            readiness=readiness["readiness"], blocking_reasons=readiness["blocking_reasons"],
            analysis_complete=readiness["analysis_complete"], demo_ready=readiness["demo_ready"],
            official_ready=readiness["official_ready"], paper_eligible=readiness["paper_eligible"],
            artifact_class="demo", official_result=False,
            execution_id=(preview_study_manifest or {}).get("execution_id"),
        )
        return sanitizer.sanitize_value(manifest)

    @app.get("/api/runs/{run_id}/paper-bundles/main-results/demo-download")
    def download_main_results_demo_bundle(run_id: str, study_id: str):
        record = _resolve_run(run_id)
        readiness = get_main_results_demo_readiness(run_id, study_id)
        _require_ready_or_409(readiness)

        study_manifest = study.load_study_manifest(_study_paths(), study_id)
        files: list[BundleFile] = [BundleFile("study_manifest.json", study.manifest_path(_study_paths(), study_id))]
        for coordinate_id, c in study_manifest["coordinates"].items():
            folder = study.coordinate_zip_folder(coordinate_id)
            result_dir = paths.results_root / c["result_id"]
            for filename in _RESULT_FILE_SPECS:
                p = result_dir / filename
                if p.is_file():
                    files.append(BundleFile(f"{folder}/{filename}", p))
            if c.get("calibration_analysis_id"):
                analysis_dir = result_dir / "calibration" / c["calibration_analysis_id"]
                for filename in _CALIBRATION_FILE_SPECS:
                    p = analysis_dir / filename
                    if p.is_file():
                        files.append(BundleFile(f"{folder}/calibration/{filename}", p))
                if c.get("frozen_threshold_id"):
                    threshold_dir = analysis_dir / "thresholds" / c["frozen_threshold_id"]
                    for filename in _THRESHOLD_FILE_SPECS:
                        p = threshold_dir / filename
                        if p.is_file():
                            files.append(BundleFile(f"{folder}/threshold/{filename}", p))
                    if c.get("test_evaluation_id"):
                        test_dir = threshold_dir / "test" / c["test_evaluation_id"]
                        for filename in _TEST_EVALUATION_FILE_SPECS:
                            p = test_dir / filename
                            if p.is_file():
                                files.append(BundleFile(f"{folder}/test/{filename}", p))

        # Wrong-regime (cross-regime) data: computed and gated on by
        # readiness already, but previously never added to this bundle's
        # own contents -- only read as a boolean gate. Include the actual
        # source file so Figure 1's penalty panel below is traceable to a
        # packaged artifact, not merely a gate.
        demo_status_for_files = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        cross_regime_path = _robustness_demo_dir(run_id, demo_status_for_files.get("matrix_bundle_id")) / CANONICAL_CROSS_REGIME_FILENAME
        if cross_regime_path.is_file():
            files.append(BundleFile(CANONICAL_CROSS_REGIME_FILENAME, cross_regime_path))

        contents, file_list = _read_bundle_files_or_409(files)

        # Figures: Figure 1's ambiguity panels (a real re-rendering of
        # already-saved budget_curve.csv rows) plus, now that cross-regime
        # data is available and genuinely differentiated (readiness
        # requires it), the wrong-regime penalty panel (c) -- the full
        # three-panel Figure 1, not the ambiguity-only subset this demo
        # bundle used to ship.
        cross_regime_payload, _reason = load_canonical_cross_regime(
            _robustness_demo_dir(run_id, demo_status_for_files.get("matrix_bundle_id"))
        )
        # Panels (a)/(b) come exclusively from this coordinate's own
        # packaged budget_curve.csv rows, which now natively cover B=1..16
        # for all three required methods (see rulereveal.j6.
        # _BUDGET_CURVE_EXTENDED_METHODS) -- no side-channel recompute
        # supplement is needed or used. Panel (c) still needs its own
        # separate cross-regime (wrong-weight) evaluations.
        ambiguity_rows = build_figure1_ambiguity_rows(_budget_curve_rows_for_study(study_manifest))
        cross_regime_payloads = _figure1_cross_regime_payloads_for_track(run_id, record, published_slots.DEMO_TRACK, cross_regime_payload)
        penalty_rows = build_figure1_penalty_rows(cross_regime_payloads)
        figures = render_figure1(ambiguity_rows, penalty_rows)
        for name, svg in figures.items():
            for arcname, data_bytes in _svg_with_companions(f"figures/{name}", svg):
                contents.append((arcname, data_bytes))
                file_list.append(_file_list_entry(arcname, data_bytes))

        # Figure 2 and Table 1, from this run's OWN Demo deployed-algorithm
        # population (plus the Demo LLM population's subset-domain
        # evaluation when already available) -- required present by
        # readiness already (see required_demo_main_results_components's
        # "required tables and figures generated").
        figure2_table1 = _figure2_table1_data(run_id, record, published_slots.DEMO_TRACK, study_id)
        for arcname, data_bytes in _figure2_table1_bundle_contents(figure2_table1, study_id=study_id):
            contents.append((arcname, data_bytes))
            file_list.append({"path": arcname, "sha256": hashlib.sha256(data_bytes).hexdigest(), "size_bytes": len(data_bytes)})

        # Threshold sensitivity (0.025/0.05/0.10, B=8): actual selected
        # thresholds/statuses/full sweep/frozen-primary-and-sensitivity test
        # decisions for the 4 primary action-distance coordinates.
        threshold_sensitivity = study.build_threshold_sensitivity_report(_study_paths(), study_manifest)
        ts_bytes = json.dumps(sanitizer.sanitize_value(threshold_sensitivity), indent=2, sort_keys=True, default=str).encode("utf-8")
        contents.append(("data/threshold_sensitivity.json", ts_bytes))
        file_list.append({"path": "data/threshold_sensitivity.json", "sha256": hashlib.sha256(ts_bytes).hexdigest(), "size_bytes": len(ts_bytes)})

        demo_status = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        deployed_bundle_identity = _input_bundle_identity(
            _population_dir_for_track(paths.deployed_algorithms_root, run_id, published_slots.DEMO_TRACK),
            run_id, record.full_config_hash, "deployed_algorithm_bundle_id", "deployed_algorithm_bundle_checksum",
            zip_sha256_key="deployed_algorithm_input_zip_sha256",
        )
        llm_bundle_identity = _input_bundle_identity(
            _population_dir_for_track(paths.llm_case_study_root, run_id, published_slots.DEMO_TRACK),
            run_id, record.full_config_hash, "llm_input_bundle_id", "llm_input_bundle_checksum",
            zip_sha256_key="llm_input_zip_sha256",
        )
        manifest = build_bundle_manifest(
            bundle_type="main_results", bundle_filename=demo_export_filename(BUNDLE_FILENAMES["main_results"]), run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=demo_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=demo_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": demo_status.get("input_zip_sha256"), 
                "study_id": study_id,
                "result_ids": sorted({c["result_id"] for c in study_manifest["coordinates"].values() if c.get("result_id")}),
                **deployed_bundle_identity, **llm_bundle_identity,
            },
            file_list=file_list,
            data_source=demo_status.get("data_source"), final_paper_eligible=False,
            readiness=READINESS_READY, blocking_reasons=[],
            analysis_complete=True, demo_ready=True, official_ready=False, paper_eligible=False,
            artifact_class="demo", official_result=False,
            execution_id=study_manifest.get("execution_id"),
        )
        readme_lines = [
            "DEMO ONLY -- NOT PAPER ELIGIBLE",
            f"RuleReveal Main Results DEMO bundle: {run_id}",
            f"Study: {study_id} | Full config hash: {record.full_config_hash}",
            "This bundle is demo_synthetic test data -- never an official seed-2099 scientific result.",
            "artifact_class=demo, official_result=false, paper_eligible=false throughout, regardless of what the",
            "underlying core matrix bundle's own data_source happens to be.",
            "Every threshold reported here is DEMO-FROZEN -- never described as an official threshold.",
            f"Includes {CANONICAL_CROSS_REGIME_FILENAME} (the wrong-deployment-regime analysis), the full",
            "combined three-panel Figure 1 (subset ambiguity, scheduling ambiguity, wrong-regime penalty), the",
            "combined two-panel Figure 2 (novelty by origin across both domains; selective risk, subset vs.",
            "scheduling), evaluated against this run's own published DEMO deployed-algorithm population (see",
            "data/figure2_source_data.json for the exact per-agent records behind Figure 2), and Table 1",
            "('exact selection against greedy on tiny instances', 200 per-instance records at",
            "data/table1_source_data.json) -- never confused with Figure 2's own supplementary signature-",
            "novelty/selective-prediction table.",
            "Every file below is an already-computed, saved artifact, except the figures/tables, which are a pure",
            "re-rendering of already-saved/already-recomputed rows -- nothing was recomputed to build this ZIP",
            "beyond the deployed-algorithm out-of-library evaluation Figure 2 and the tiny-instance Table 1 sweep.",
        ]
        zip_bytes = build_bundle_zip(manifest=manifest, contents=contents, readme_lines=readme_lines, sanitizer=sanitizer)
        filename = demo_export_filename(BUNDLE_FILENAMES["main_results"])
        return Response(
            content=zip_bytes, media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/runs/{run_id}/paper-bundles/robustness/manifest")
    def get_robustness_manifest_preview(run_id: str):
        record = _resolve_run(run_id)
        core_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        readiness = get_robustness_readiness(run_id)
        manifest = build_bundle_manifest(
            bundle_type="robustness", bundle_filename=BUNDLE_FILENAMES["robustness"], run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=core_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=core_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": core_status.get("input_zip_sha256"), }, file_list=[],
            data_source=core_status.get("data_source"), final_paper_eligible=readiness["paper_eligible"],
            readiness=readiness["readiness"], blocking_reasons=readiness["blocking_reasons"],
            analysis_complete=readiness["analysis_complete"], demo_ready=readiness["demo_ready"],
            official_ready=readiness["official_ready"], paper_eligible=readiness["paper_eligible"],
            artifact_class="official", official_result=True,
        )
        return sanitizer.sanitize_value(manifest)

    @app.get("/api/runs/{run_id}/paper-bundles/robustness/download")
    def download_robustness_bundle(run_id: str):
        record = _resolve_run(run_id)
        stored = _stored_official_bundle(run_id, BUNDLE_FILENAMES["robustness"])
        if stored is not None:
            return _serve_stored_artifact(stored, BUNDLE_FILENAMES["robustness"], disposition="stored")
        readiness = get_robustness_readiness(run_id)
        _require_ready_or_409(readiness)

        official_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        matrix_bundle_id = official_status.get("matrix_bundle_id")
        analysis_dir = _robustness_official_dir(run_id, matrix_bundle_id)
        # Official-track filenames are clean (no "_demo" suffix) -- real
        # paper-eligible evidence must never look like Demo/rehearsal output.
        files = [BundleFile(f, analysis_dir / f) for f in ROBUSTNESS_OFFICIAL_FILES]
        contents, file_list = _read_bundle_files_or_409(files)

        cross_regime_path = analysis_dir / cross_regime_filename(official=True)
        cross_regime_payload = json.loads(cross_regime_path.read_text(encoding="utf-8")) if cross_regime_path.is_file() else {}
        manifest = build_bundle_manifest(
            bundle_type="robustness", bundle_filename=BUNDLE_FILENAMES["robustness"], run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=matrix_bundle_id,
            matrix_bundle_checksums=official_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": official_status.get("input_zip_sha256"), "upstream_main_results_study_id": cross_regime_payload.get("upstream_main_results_study_id")},
            file_list=file_list,
            data_source=official_status.get("data_source"), final_paper_eligible=True,
            readiness=READINESS_READY, blocking_reasons=[],
            analysis_complete=True, demo_ready=False, official_ready=True, paper_eligible=True,
            artifact_class="official", official_result=True,
            execution_id=cross_regime_payload.get("execution_id"),
        )
        readme_lines = [
            f"RuleReveal Robustness OFFICIAL bundle: {run_id}",
            "artifact_class=official, official_result=true, computed from the published Official Matrix Bundle.",
            # DERIVED from the bootstrap's own record, never asserted. This
            # line previously hard-coded "a SMOKE-TEST repetition count (not
            # the paper's own claimed replicate count)", which became false
            # the moment the official bootstrap was re-run at paper scale --
            # and it shipped inside a submission bundle saying the opposite of
            # what bootstrap_summary.json beside it recorded.
            *bootstrap_scale_readme_lines(analysis_dir, official=True),
            "Every file below was computed once by 'Build Official Robustness Analysis' and saved -- nothing was",
            "recomputed to build this ZIP; downloading never re-runs the analysis.",
        ]
        zip_bytes = build_bundle_zip(manifest=manifest, contents=contents, readme_lines=readme_lines, sanitizer=sanitizer)
        return _publish_and_serve_official_bundle(run_id, BUNDLE_FILENAMES["robustness"], zip_bytes)

    @app.get("/api/runs/{run_id}/paper-bundles/robustness/demo-manifest")
    def get_robustness_demo_manifest_preview(run_id: str):
        record = _resolve_run(run_id)
        demo_status = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        readiness = get_robustness_demo_readiness(run_id)
        manifest = build_bundle_manifest(
            bundle_type="robustness", bundle_filename=demo_export_filename(BUNDLE_FILENAMES["robustness"]), run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=demo_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=demo_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": demo_status.get("input_zip_sha256"), }, file_list=[],
            data_source=demo_status.get("data_source"), final_paper_eligible=False,
            readiness=readiness["readiness"], blocking_reasons=readiness["blocking_reasons"],
            analysis_complete=readiness["analysis_complete"], demo_ready=readiness["demo_ready"],
            official_ready=readiness["official_ready"], paper_eligible=readiness["paper_eligible"],
            artifact_class="demo", official_result=False,
        )
        return sanitizer.sanitize_value(manifest)

    @app.get("/api/runs/{run_id}/paper-bundles/robustness/demo-download")
    def download_robustness_demo_bundle(run_id: str):
        record = _resolve_run(run_id)
        readiness = get_robustness_demo_readiness(run_id)
        _require_ready_or_409(readiness)

        demo_status = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        matrix_bundle_id = demo_status.get("matrix_bundle_id")
        analysis_dir = _robustness_demo_dir(run_id, matrix_bundle_id)
        files = [BundleFile(f, analysis_dir / f) for f in _ROBUSTNESS_DEMO_FILES]
        contents, file_list = _read_bundle_files_or_409(files)

        # execution_id/upstream_main_results_study_id were embedded in the
        # already-built artifacts (see build_robustness_files) -- read back
        # from one of them rather than left None, so this bundle's own
        # manifest carries the same provenance every one of its packaged
        # files already does.
        cross_regime_path = analysis_dir / "cross_regime_demo.json"
        cross_regime_payload = json.loads(cross_regime_path.read_text(encoding="utf-8")) if cross_regime_path.is_file() else {}
        manifest = build_bundle_manifest(
            bundle_type="robustness", bundle_filename=demo_export_filename(BUNDLE_FILENAMES["robustness"]), run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=matrix_bundle_id,
            matrix_bundle_checksums=demo_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": demo_status.get("input_zip_sha256"), "upstream_main_results_study_id": cross_regime_payload.get("upstream_main_results_study_id")},
            file_list=file_list,
            data_source=demo_status.get("data_source"), final_paper_eligible=False,
            readiness=READINESS_READY, blocking_reasons=[],
            analysis_complete=True, demo_ready=True, official_ready=False, paper_eligible=False,
            artifact_class="demo", official_result=False,
            execution_id=cross_regime_payload.get("execution_id"),
        )
        readme_lines = [
            "DEMO ONLY -- NOT PAPER ELIGIBLE",
            f"RuleReveal Robustness DEMO bundle: {run_id}",
            "artifact_class=demo, official_result=false, paper_eligible=false throughout.",
            # Derived, for the same reason the Official branch derives it: the
            # Demo bootstrap's replicate count is a setting, so asserting it
            # here would go stale the moment that setting changes.
            *bootstrap_scale_readme_lines(analysis_dir, official=False),
            "Every file below was computed once by 'Build Demo Robustness Analysis' and saved -- nothing was",
            "recomputed to build this ZIP; downloading never re-runs the analysis.",
        ]
        zip_bytes = build_bundle_zip(manifest=manifest, contents=contents, readme_lines=readme_lines, sanitizer=sanitizer)
        filename = demo_export_filename(BUNDLE_FILENAMES["robustness"])
        return Response(
            content=zip_bytes, media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/runs/{run_id}/paper-bundles/llm-case-study/manifest")
    def get_llm_case_study_manifest_preview(
        run_id: str, main_results_result_id: str | None = None, selected_menu_checksum: str | None = None,
        calibration_analysis_id: str | None = None, frozen_threshold_id: str | None = None,
        main_results_study_id: str | None = None,
    ):
        record = _resolve_run(run_id)
        core_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        readiness = get_llm_case_study_readiness(
            run_id, main_results_result_id, selected_menu_checksum, calibration_analysis_id, frozen_threshold_id,
            main_results_study_id,
        )
        llm_bundle_identity = _input_bundle_identity(
            _population_dir_for_track(paths.llm_case_study_root, run_id, published_slots.EXTERNAL_TRACK),
            run_id, record.full_config_hash, "llm_input_bundle_id", "llm_input_bundle_checksum",
            zip_sha256_key="llm_input_zip_sha256",
        )
        upstream_study_manifest = _study_manifest_or_none(main_results_study_id)
        manifest = build_bundle_manifest(
            bundle_type="llm_case_study", bundle_filename=BUNDLE_FILENAMES["llm_case_study"], run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=core_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=core_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": core_status.get("input_zip_sha256"), "main_results_result_id": main_results_result_id, "selected_menu_checksum": selected_menu_checksum,
                          "calibration_analysis_id": calibration_analysis_id, "frozen_threshold_id": frozen_threshold_id,
                          "main_results_study_id": main_results_study_id,
                          "upstream_main_results_execution_id": (upstream_study_manifest or {}).get("execution_id"),
                          **llm_bundle_identity},
            file_list=[], data_source=core_status.get("data_source"), final_paper_eligible=readiness["paper_eligible"],
            readiness=readiness["readiness"], blocking_reasons=readiness["blocking_reasons"],
            analysis_complete=readiness["analysis_complete"], demo_ready=readiness["demo_ready"],
            official_ready=readiness["official_ready"], paper_eligible=readiness["paper_eligible"],
            artifact_class="official", official_result=True,
        )
        return sanitizer.sanitize_value(manifest)

    @app.get("/api/runs/{run_id}/paper-bundles/llm-case-study/download")
    def download_llm_case_study_bundle(
        run_id: str, main_results_result_id: str | None = None, selected_menu_checksum: str | None = None,
        calibration_analysis_id: str | None = None, frozen_threshold_id: str | None = None,
        main_results_study_id: str | None = None,
    ):
        record = _resolve_run(run_id)
        stored = _stored_official_bundle(run_id, BUNDLE_FILENAMES["llm_case_study"])
        if stored is not None:
            return _serve_stored_artifact(stored, BUNDLE_FILENAMES["llm_case_study"], disposition="stored")
        readiness = get_llm_case_study_readiness(
            run_id, main_results_result_id, selected_menu_checksum, calibration_analysis_id, frozen_threshold_id,
            main_results_study_id,
        )
        _require_ready_or_409(readiness)

        # Resolve the same way readiness just did, so the manifest records the
        # identity this bundle was actually built against rather than the raw
        # (possibly empty) query params -- a bundle that passed the identity
        # check must never ship with those fields blank.
        identity_fields = _resolved_llm_identity(
            main_results_result_id, selected_menu_checksum, calibration_analysis_id,
            frozen_threshold_id, main_results_study_id,
        )
        main_results_result_id = identity_fields["main_results_result_id"]
        selected_menu_checksum = identity_fields["selected_menu_checksum"]
        calibration_analysis_id = identity_fields["calibration_analysis_id"]
        frozen_threshold_id = identity_fields["frozen_threshold_id"]

        bundle_dir = _population_dir_for_track(paths.llm_case_study_root, run_id, published_slots.EXTERNAL_TRACK)
        analysis = _llm_case_study_analysis_or_none(run_id, record, published_slots.EXTERNAL_TRACK, main_results_study_id)
        analysis_bytes = json.dumps(analysis, indent=2, default=str).encode("utf-8")

        bundle_manifest_path = bundle_dir / "manifest.json"
        ingestion_mode = None
        if bundle_manifest_path.is_file():
            try:
                ingestion_mode = json.loads(bundle_manifest_path.read_text(encoding="utf-8")).get("ingestion_mode")
            except json.JSONDecodeError:
                ingestion_mode = None

        contents: list[tuple[str, bytes]] = [
            (LLM_BUNDLE_REGISTRY_FILE, (bundle_dir / LLM_BUNDLE_REGISTRY_FILE).read_bytes()),
            ("consistency_screening_and_final_evaluation.json", analysis_bytes),
        ]
        if ingestion_mode == "pre_parsed":
            # No per-attempt raw-text records exist for this bundle (a
            # declared schema gap -- see rulereveal.llm_ingestion's pre-
            # parsed ingestion mode), so build_raw_response_manifest's
            # cross-reference between api_call_metadata.csv and captured
            # attempt records does not apply here: there is nothing to
            # cross-reference against. Package the bundle's own pre-parsed
            # per-decision audit trail (llm_repetitions.csv's flags/
            # outcome_status columns) instead of a fabricated/empty
            # raw-response manifest.
            for extra_name in ("llm_repetitions.csv", "llm_repetition_stability.csv"):
                extra_path = bundle_dir / extra_name
                if extra_path.is_file():
                    contents.append((extra_name, extra_path.read_bytes()))
        else:
            raw_response_manifest = build_raw_response_manifest(bundle_dir, (analysis or {}).get("attempt_records", {}).get("all_attempts", []))
            contents.append((LLM_BUNDLE_API_METADATA_FILE, (bundle_dir / LLM_BUNDLE_API_METADATA_FILE).read_bytes()))
            contents.append((LLM_BUNDLE_RESPONSES_FILE, (bundle_dir / LLM_BUNDLE_RESPONSES_FILE).read_bytes()))
            contents.append((RAW_RESPONSE_MANIFEST_FILE, json.dumps(raw_response_manifest, indent=2, default=str).encode("utf-8")))
        # The seven-repeat pass's own per-call record, independent of
        # ingestion mode. It is published in the LLM slot and the supplement
        # quantifies it (957 calls, 482,149 tokens), but no code path ever
        # packaged it -- so the shipped 04 carried it only because it had been
        # added by hand, and every rebuild silently dropped 1.1 MB of the
        # evidence behind that claim. Guarded by is_file(), so a bundle with
        # no repeat pass is unaffected.
        packaged_repeat_pass: list[str] = []
        for repeat_name in REPEAT_PASS_FILES:
            repeat_path = bundle_dir / repeat_name
            if repeat_path.is_file():
                contents.append((repeat_name, repeat_path.read_bytes()))
                packaged_repeat_pass.append(repeat_name)
        file_list = [
            {"path": arcname, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
            for arcname, data in contents
        ]

        core_status = _core_status_for_track(run_id, record, published_slots.EXTERNAL_TRACK)
        llm_bundle_identity = _input_bundle_identity(
            bundle_dir, run_id, record.full_config_hash, "llm_input_bundle_id", "llm_input_bundle_checksum",
            zip_sha256_key="llm_input_zip_sha256",
        )
        upstream_study_manifest = _study_manifest_or_none(main_results_study_id)
        manifest = build_bundle_manifest(
            bundle_type="llm_case_study", bundle_filename=BUNDLE_FILENAMES["llm_case_study"], run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=core_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=core_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": core_status.get("input_zip_sha256"), "main_results_result_id": main_results_result_id, "selected_menu_checksum": selected_menu_checksum,
                          "calibration_analysis_id": calibration_analysis_id, "frozen_threshold_id": frozen_threshold_id,
                          "main_results_study_id": main_results_study_id,
                          "upstream_main_results_execution_id": (upstream_study_manifest or {}).get("execution_id"),
                          **llm_bundle_identity},
            file_list=file_list, data_source=core_status.get("data_source"), final_paper_eligible=True,
            readiness=READINESS_READY, blocking_reasons=[],
            analysis_complete=True, demo_ready=False, official_ready=True, paper_eligible=True,
            artifact_class="official", official_result=True,
            # This bundle has no independent "build" step of its own (its
            # analysis is always computed live from the upstream Main
            # Results execution) -- that upstream execution IS the
            # execution this bundle is a product of.
            execution_id=(upstream_study_manifest or {}).get("execution_id"),
        )
        if packaged_repeat_pass:
            # Declared as well as packaged. The hand-patched bundle carried
            # both this list and the note; without them a reader has two
            # unexplained CSVs and no way to know that BOTH halves are needed
            # or that the flat token columns undercount.
            manifest["repeat_pass_files"] = packaged_repeat_pass
            manifest["repeat_pass_note"] = REPEAT_PASS_MANIFEST_NOTE
        readme_lines = [
            f"RuleReveal LLM Case Study OFFICIAL bundle: {run_id}",
            "artifact_class=official, official_result=true, computed from the published Official subset LLM Case",
            "Study input and the fresh Official Main Results study named above.",
            "Scope: subset selection only -- the paper's own declared LLM case-study scope. Scheduling LLM",
            "evaluation is intentionally out of scope, not missing.",
            "consistency_screening_and_final_evaluation.json carries stability screening, an oracle-match check, AND",
            "quantitative_evaluation -- real matched/shifted regret/novelty/selective-risk for every stable final",
            "agent, each computed from that regime's own real deployment-bank evidence (never duplicated or",
            "fabricated).",
            "Every file below reads already-published data -- these are deterministic local computations (never a",
            "live LLM API call, never a RuleReveal selection re-run); downloading never recomputes a selection.",
        ]
        zip_bytes = build_bundle_zip(manifest=manifest, contents=contents, readme_lines=readme_lines, sanitizer=sanitizer)
        return _publish_and_serve_official_bundle(run_id, BUNDLE_FILENAMES["llm_case_study"], zip_bytes)

    @app.get("/api/runs/{run_id}/paper-bundles/llm-case-study/demo-manifest")
    def get_llm_case_study_demo_manifest_preview(run_id: str, main_results_study_id: str | None = None):
        record = _resolve_run(run_id)
        demo_status = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        readiness = get_llm_case_study_demo_readiness(run_id, main_results_study_id)
        llm_bundle_identity = _input_bundle_identity(
            _population_dir_for_track(paths.llm_case_study_root, run_id, published_slots.DEMO_TRACK),
            run_id, record.full_config_hash, "llm_input_bundle_id", "llm_input_bundle_checksum",
            zip_sha256_key="llm_input_zip_sha256",
        )
        upstream_study_manifest = _study_manifest_or_none(main_results_study_id)
        manifest = build_bundle_manifest(
            bundle_type="llm_case_study", bundle_filename=demo_export_filename(BUNDLE_FILENAMES["llm_case_study"]), run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=demo_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=demo_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": demo_status.get("input_zip_sha256"), "main_results_study_id": main_results_study_id,
                          "upstream_main_results_execution_id": (upstream_study_manifest or {}).get("execution_id"),
                          **llm_bundle_identity},
            file_list=[], data_source=demo_status.get("data_source"), final_paper_eligible=False,
            readiness=readiness["readiness"], blocking_reasons=readiness["blocking_reasons"],
            analysis_complete=readiness["analysis_complete"], demo_ready=readiness["demo_ready"],
            official_ready=readiness["official_ready"], paper_eligible=readiness["paper_eligible"],
            artifact_class="demo", official_result=False,
        )
        return sanitizer.sanitize_value(manifest)

    @app.get("/api/runs/{run_id}/paper-bundles/llm-case-study/demo-download")
    def download_llm_case_study_demo_bundle(run_id: str, main_results_study_id: str | None = None):
        record = _resolve_run(run_id)
        readiness = get_llm_case_study_demo_readiness(run_id, main_results_study_id)
        _require_ready_or_409(readiness)

        bundle_dir = _population_dir_for_track(paths.llm_case_study_root, run_id, published_slots.DEMO_TRACK)
        analysis = _llm_case_study_demo_analysis_or_none(run_id, record, main_results_study_id)
        analysis_bytes = json.dumps(analysis, indent=2, default=str).encode("utf-8")

        bundle_manifest_path = bundle_dir / "manifest.json"
        ingestion_mode = None
        if bundle_manifest_path.is_file():
            try:
                ingestion_mode = json.loads(bundle_manifest_path.read_text(encoding="utf-8")).get("ingestion_mode")
            except json.JSONDecodeError:
                ingestion_mode = None

        contents: list[tuple[str, bytes]] = [
            (LLM_BUNDLE_REGISTRY_FILE, (bundle_dir / LLM_BUNDLE_REGISTRY_FILE).read_bytes()),
            ("consistency_screening_and_final_evaluation_demo.json", analysis_bytes),
        ]
        if ingestion_mode == "pre_parsed":
            # See the Official download route's identical handling: no
            # per-attempt raw-text records exist for a pre-parsed bundle,
            # so package its own pre-parsed per-decision audit trail
            # instead of a fabricated/empty raw-response manifest.
            for extra_name in ("llm_repetitions.csv", "llm_repetition_stability.csv"):
                extra_path = bundle_dir / extra_name
                if extra_path.is_file():
                    contents.append((extra_name, extra_path.read_bytes()))
        else:
            raw_response_manifest = build_raw_response_manifest(bundle_dir, (analysis or {}).get("attempt_records", {}).get("all_attempts", []))
            contents.append((LLM_BUNDLE_API_METADATA_FILE, (bundle_dir / LLM_BUNDLE_API_METADATA_FILE).read_bytes()))
            contents.append((LLM_BUNDLE_RESPONSES_FILE, (bundle_dir / LLM_BUNDLE_RESPONSES_FILE).read_bytes()))
            contents.append((RAW_RESPONSE_MANIFEST_FILE, json.dumps(raw_response_manifest, indent=2, default=str).encode("utf-8")))
        # The seven-repeat pass's own per-call record, independent of
        # ingestion mode. It is published in the LLM slot and the supplement
        # quantifies it (957 calls, 482,149 tokens), but no code path ever
        # packaged it -- so the shipped 04 carried it only because it had been
        # added by hand, and every rebuild silently dropped 1.1 MB of the
        # evidence behind that claim. Guarded by is_file(), so a bundle with
        # no repeat pass is unaffected.
        packaged_repeat_pass: list[str] = []
        for repeat_name in REPEAT_PASS_FILES:
            repeat_path = bundle_dir / repeat_name
            if repeat_path.is_file():
                contents.append((repeat_name, repeat_path.read_bytes()))
                packaged_repeat_pass.append(repeat_name)
        file_list = [
            {"path": arcname, "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
            for arcname, data in contents
        ]

        demo_status = _core_status_for_track(run_id, record, published_slots.DEMO_TRACK)
        llm_bundle_identity = _input_bundle_identity(
            bundle_dir, run_id, record.full_config_hash, "llm_input_bundle_id", "llm_input_bundle_checksum",
            zip_sha256_key="llm_input_zip_sha256",
        )
        upstream_study_manifest = _study_manifest_or_none(main_results_study_id)
        manifest = build_bundle_manifest(
            bundle_type="llm_case_study", bundle_filename=demo_export_filename(BUNDLE_FILENAMES["llm_case_study"]), run_id=run_id,
            full_config_hash=record.full_config_hash, matrix_bundle_id=demo_status.get("matrix_bundle_id"),
            matrix_bundle_checksums=demo_status.get("matrix_bundle_checksums"), source_snapshot=_source_snapshot(),
            analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
            upstream_ids={"core_matrices_input_zip_sha256": demo_status.get("input_zip_sha256"), "main_results_study_id": main_results_study_id,
                          "upstream_main_results_execution_id": (upstream_study_manifest or {}).get("execution_id"),
                          **llm_bundle_identity},
            file_list=file_list, data_source=demo_status.get("data_source"), final_paper_eligible=False,
            readiness=READINESS_READY, blocking_reasons=[],
            analysis_complete=True, demo_ready=True, official_ready=False, paper_eligible=False,
            artifact_class="demo", official_result=False,
            execution_id=(upstream_study_manifest or {}).get("execution_id"),
        )
        if packaged_repeat_pass:
            # Declared as well as packaged. The hand-patched bundle carried
            # both this list and the note; without them a reader has two
            # unexplained CSVs and no way to know that BOTH halves are needed
            # or that the flat token columns undercount.
            manifest["repeat_pass_files"] = packaged_repeat_pass
            manifest["repeat_pass_note"] = REPEAT_PASS_MANIFEST_NOTE
        readme_lines = [
            "DEMO ONLY -- NOT PAPER ELIGIBLE",
            f"RuleReveal LLM Case Study DEMO bundle: {run_id}",
            "artifact_class=demo, official_result=false, paper_eligible=false throughout.",
            "consistency_screening_and_final_evaluation_demo.json carries both 'final_evaluation' (a cheap",
            "supplementary oracle-match check) AND 'quantitative_evaluation' -- real regret/novelty/selective-risk",
            "for every stable final agent, evaluated across the full final selected-menu set (via",
            "rulereveal.llm_analysis.evaluate_llm_agent, the same machinery as the deployed-algorithm case study).",
            "Every file below reads already-published/already-generated data -- the consistency-screening and",
            "quantitative-evaluation computations are deterministic lookups/recomputes over already-supplied",
            "responses (never a live LLM API call, never a RuleReveal selection re-run) -- downloading never",
            "recomputes a selection.",
            "raw_response_manifest.json maps every captured response attempt to its response ID, response hash",
            "(independently reverified against api_call_metadata.csv), retry/supersession relationship,",
            "parse/feasibility/final outcome, whether it is the final attempt, and penalty fields, in one place.",
        ]
        zip_bytes = build_bundle_zip(manifest=manifest, contents=contents, readme_lines=readme_lines, sanitizer=sanitizer)
        filename = demo_export_filename(BUNDLE_FILENAMES["llm_case_study"])
        return Response(
            content=zip_bytes, media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # --- 05 Content-Freeze Verification bundle (Official + Demo) -------------
    # --- An audit OF bundles 01-04, so its readiness is "are all four of -----
    # --- this track's subject bundles ready" plus the one design ------------
    # --- requirement its own analyses assert: the bootstrap must have run at -
    # --- paper scale (rulereveal.content_freeze.REQUIRED_BOOTSTRAP_ ---------
    # --- REPETITIONS). That requirement is checked HERE, as readiness, ------
    # --- rather than left to surface as an exception from a download: a -----
    # --- smoke-scale bootstrap is a legitimate state for a track to be in, --
    # --- and the card must be able to say so instead of 500-ing. -------------
    # --- The build itself goes through rulereveal.content_freeze unchanged, --
    # --- the same entry point scripts/build_content_freeze_bundle.py uses, ---
    # --- so this button and the CLI can never diverge in what they produce. --

    def _content_freeze_sub_readiness(
        run_id: str, *, official: bool, study_id: str | None, main_results_study_id: str | None,
    ) -> dict[str, dict]:
        """The four audited subject bundles, for this track.

        Deliberately the same four this track's Reproducibility Package
        aggregates -- 05 audits exactly the set 06 packages, so the two cards
        can never disagree about whether the inputs exist.
        """
        return _reproducibility_package_sub_readiness(
            run_id, official=official, study_id=study_id, main_results_study_id=main_results_study_id,
        )

    def _bootstrap_replicate_shortfall(run_id: str, record, *, official: bool) -> list[str]:
        """Coordinates whose frozen bootstrap ran below paper scale.

        Read from the robustness analysis the track already saved, never
        recomputed here. A missing summary is reported as its own shortfall
        rather than silently treated as satisfied.
        """
        from rulereveal.content_freeze import REQUIRED_BOOTSTRAP_REPETITIONS  # noqa: F401

        track = published_slots.EXTERNAL_TRACK if official else published_slots.DEMO_TRACK
        status = _core_status_for_track(run_id, record, track)
        matrix_bundle_id = status.get("matrix_bundle_id")
        if not matrix_bundle_id:
            return ["no published matrix bundle for this track, so no bootstrap has been run"]
        analysis_dir = (
            _robustness_official_dir(run_id, matrix_bundle_id) if official
            else _robustness_demo_dir(run_id, matrix_bundle_id)
        )
        summary_path = analysis_dir / robustness_filename_for_track(
            "bootstrap_demo_summary.json", official=official,
        )
        if not summary_path.is_file():
            return [f"{summary_path.name} not found -- build this track's Robustness analysis first"]
        payload = json.loads(summary_path.read_text(encoding="utf-8"))
        short = [
            f"{key} ran {entry.get('num_repetitions')} bootstrap replicates, "
            f"content-freeze Task 3 requires {REQUIRED_BOOTSTRAP_REPETITIONS}"
            for key, entry in (payload.get("by_domain_regime") or {}).items()
            if int(entry.get("num_repetitions") or 0) < REQUIRED_BOOTSTRAP_REPETITIONS
        ]
        return short

    def _content_freeze_readiness(
        run_id: str, *, official: bool, study_id: str | None, main_results_study_id: str | None,
    ) -> dict:
        record = _resolve_run(run_id)
        sub = _content_freeze_sub_readiness(
            run_id, official=official, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        missing: list[str] = []
        for name, status in sub.items():
            if status["readiness"] != READINESS_READY:
                reason = "; ".join(status.get("blocking_reasons") or status.get("missing_components") or [status["readiness"]])
                missing.append(f"{name} bundle is not ready ({status['readiness']}): {reason}")
        # Paper scale is a requirement of the OFFICIAL bundle only. On Demo the
        # analyses record the shortfall in the deliverable instead of failing
        # (ContentFreezeSources.shortfall), so blocking the Demo card on it
        # would withhold the very file set the Demo track exists to show.
        shortfall = _bootstrap_replicate_shortfall(run_id, record, official=official)
        if official:
            missing.extend(shortfall)

        completed = [f"{name} bundle ready" for name, s in sub.items() if s["readiness"] == READINESS_READY]
        if not shortfall:
            completed.append("bootstrap ran at paper scale")
        elif not official:
            completed.append(
                "bootstrap is below paper scale; the Demo bundle records this in bootstrap_stability.csv "
                "rather than omitting the file"
            )
        all_ready = not missing
        readiness_value = (
            READINESS_READY if all_ready
            else READINESS_BLOCKED if any(s["readiness"] == READINESS_BLOCKED for s in sub.values())
            else READINESS_INCOMPLETE
        )
        core_status = sub["Core Matrices"]
        return {
            "bundle_filename": (
                BUNDLE_FILENAMES["content_freeze_verification"] if official
                else demo_export_filename(BUNDLE_FILENAMES["content_freeze_verification"])
            ),
            "run_id": run_id, "full_config_hash": record.full_config_hash,
            "matrix_bundle_id": core_status.get("matrix_bundle_id"),
            "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
            "source_snapshot": _source_snapshot(),
            "readiness": readiness_value,
            "analysis_complete": all_ready,
            "demo_ready": (not official) and all_ready,
            "official_ready": official and all_ready,
            "paper_eligible": official and all_ready,
            "required_inputs": [f"{name} bundle ready" for name in sub] + ["bootstrap ran at paper scale"],
            "completed_components": completed,
            "missing_components": missing,
            "blocking_reasons": missing,
        }

    @app.get("/api/runs/{run_id}/paper-bundles/content-freeze-verification/readiness")
    def get_content_freeze_readiness(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        return sanitizer.sanitize_value(_content_freeze_readiness(
            run_id, official=True, study_id=study_id, main_results_study_id=main_results_study_id,
        ))

    @app.post("/api/runs/{run_id}/paper-bundles/content-freeze-verification/validate")
    def validate_content_freeze(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        return get_content_freeze_readiness(run_id, study_id, main_results_study_id)

    @app.get("/api/runs/{run_id}/paper-bundles/content-freeze-verification/demo-readiness")
    def get_content_freeze_demo_readiness(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        return sanitizer.sanitize_value(_content_freeze_readiness(
            run_id, official=False, study_id=study_id, main_results_study_id=main_results_study_id,
        ))

    @app.post("/api/runs/{run_id}/paper-bundles/content-freeze-verification/demo-validate")
    def validate_content_freeze_demo(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        return get_content_freeze_demo_readiness(run_id, study_id, main_results_study_id)

    def _content_freeze_zip(
        run_id: str, *, official: bool, study_id: str | None, main_results_study_id: str | None,
        bundle_bytes: dict[str, bytes] | None = None,
    ) -> bytes:
        """Extract this track's four subject bundles and audit them.

        The four ZIPs come from the same download endpoints the cards expose,
        so 05 audits byte-for-byte what a reader would download -- never a
        separate re-derivation that could differ from the published artifact.

        ``bundle_bytes`` lets a caller that has ALREADY built those four pass
        them in. Bundle manifests carry a build timestamp, so rebuilding 01-04
        yields different bytes every time; without this, the 05 embedded in a
        Reproducibility Package would record audited checksums that do not
        match the 01-04 embedded beside it in that very ZIP. The reader would
        then hold a package whose own audit says it audited something else.
        """
        from rulereveal.content_freeze import ContentFreezeSources, run_content_freeze
        from rulereveal.content_freeze_bundle import build_content_freeze_bundle

        record = _resolve_run(run_id)
        if bundle_bytes is None:
            bundle_bytes = _reproducibility_package_bundle_bytes(
                run_id, official=official, study_id=study_id, main_results_study_id=main_results_study_id,
            )
        track = published_slots.EXTERNAL_TRACK if official else published_slots.DEMO_TRACK
        core_status = _core_status_for_track(run_id, record, track)
        matrix_bundle_id = core_status.get("matrix_bundle_id")
        analysis_dir = (
            _robustness_official_dir(run_id, matrix_bundle_id) if official
            else _robustness_demo_dir(run_id, matrix_bundle_id)
        )
        llm_slot = _population_dir_for_track(paths.llm_case_study_root, run_id, track)

        with tempfile.TemporaryDirectory(prefix="content-freeze-audit-") as tmp:
            extracted = Path(tmp)
            checksums: dict[str, str] = {}
            for bundle_type, payload in bundle_bytes.items():
                with zipfile.ZipFile(io.BytesIO(payload)) as archive:
                    archive.extractall(extracted / bundle_type)
                filename = (
                    BUNDLE_FILENAMES[bundle_type] if official
                    else demo_export_filename(BUNDLE_FILENAMES[bundle_type])
                )
                checksums[filename] = hashlib.sha256(payload).hexdigest()

            sources = ContentFreezeSources(
                core_matrices=extracted / "core_matrices",
                main_results=extracted / "main_results",
                # The bootstrap's replicate-level .npy arrays are written
                # beside the robustness run, not into the 03 ZIP, so Task 3
                # reads them from the saved analysis directory.
                robustness=analysis_dir,
                llm_case_study=extracted / "llm_case_study",
                menu_banks=record.run_dir,
                llm_published_slot=llm_slot if llm_slot is not None else _absent_dir(run_id),
                run_id=run_id,
                official=official,
            )
            result = run_content_freeze(sources, extracted / "deliverables", source_snapshot=_source_snapshot())
            return build_content_freeze_bundle(
                result,
                run_id=run_id,
                full_config_hash=record.full_config_hash,
                matrix_bundle_id=matrix_bundle_id,
                source_snapshot=_source_snapshot(),
                analysis_implementation_version=ANALYSIS_IMPLEMENTATION_VERSION,
                audited_bundle_checksums=checksums,
                # Both must follow the track, or a Demo build ships claiming
                # to be Official paper evidence.
                official=official,
                data_source=core_status.get("data_source") or ("external" if official else "demo_synthetic"),
                menu_bank_hash=core_status.get("menu_bank_hash"),
                agent_registry_hash=_agent_registry_sha256_from_core_status(core_status),
            )

    @app.get("/api/runs/{run_id}/paper-bundles/content-freeze-verification/download")
    def download_content_freeze_bundle(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        stored = _stored_official_bundle(run_id, BUNDLE_FILENAMES["content_freeze_verification"])
        if stored is not None:
            return _serve_stored_artifact(stored, BUNDLE_FILENAMES["content_freeze_verification"], disposition="stored")
        readiness = _content_freeze_readiness(
            run_id, official=True, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        _require_ready_or_409(readiness)
        zip_bytes = _content_freeze_zip(
            run_id, official=True, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        return _publish_and_serve_official_bundle(run_id, BUNDLE_FILENAMES["content_freeze_verification"], zip_bytes)

    @app.get("/api/runs/{run_id}/paper-bundles/content-freeze-verification/demo-download")
    def download_content_freeze_demo_bundle(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        readiness = _content_freeze_readiness(
            run_id, official=False, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        _require_ready_or_409(readiness)
        zip_bytes = _content_freeze_zip(
            run_id, official=False, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        filename = demo_export_filename(BUNDLE_FILENAMES["content_freeze_verification"])
        return Response(
            content=zip_bytes, media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # --- Reproducibility Package (06): wraps the four subject bundles --------
    # --- above, plus the content-freeze verification bundle (05) when it -----
    # --- exists for this track. Never recomputes anything itself -- ----------
    # --- readiness is simply "are all four subject bundles for this track ----
    # --- ready", and download simply ---------------------------------------
    # --- repackages their already-built bytes (rulereveal.reproducibility_ ---
    # --- package, shared with scripts/build_reproducibility_package.py so ----
    # --- the CLI and this button can never diverge in what they produce). ----

    def _reproducibility_package_sub_readiness(
        run_id: str, *, official: bool, study_id: str | None, main_results_study_id: str | None,
    ) -> dict[str, dict]:
        # Both tracks thread the study id into the LLM Case Study call, so
        # this aggregate's readiness can never disagree with the four cards
        # above it. Official previously omitted it and therefore reported the
        # LLM bundle as permanently identity-less, contradicting a card that
        # was passed a study.
        if official:
            return {
                "Core Matrices": get_core_matrices_readiness(run_id),
                "Main Results": get_main_results_readiness(run_id, study_id),
                "Robustness": get_robustness_readiness(run_id),
                "LLM Case Study": get_llm_case_study_readiness(
                    run_id, main_results_study_id=main_results_study_id or study_id,
                ),
            }
        return {
            "Core Matrices": get_core_matrices_demo_readiness(run_id),
            "Main Results": get_main_results_demo_readiness(run_id, study_id),
            "Robustness": get_robustness_demo_readiness(run_id),
            "LLM Case Study": get_llm_case_study_demo_readiness(run_id, main_results_study_id),
        }

    def _reproducibility_package_readiness(
        run_id: str, *, official: bool, study_id: str | None, main_results_study_id: str | None,
    ) -> dict:
        record = _resolve_run(run_id)
        sub = _reproducibility_package_sub_readiness(
            run_id, official=official, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        completed = [name for name, r in sub.items() if r["readiness"] == READINESS_READY]
        missing: list[str] = []
        for name, r in sub.items():
            if r["readiness"] != READINESS_READY:
                reason = "; ".join(r.get("blocking_reasons") or r.get("missing_components") or [r["readiness"]])
                missing.append(f"{name} bundle is not ready ({r['readiness']}): {reason}")
        all_ready = len(completed) == len(sub)
        readiness_value = (
            READINESS_READY if all_ready
            else READINESS_BLOCKED if any(r["readiness"] == READINESS_BLOCKED for r in sub.values())
            else READINESS_INCOMPLETE
        )
        core_status = sub["Core Matrices"]
        return {
            "bundle_filename": reproducibility_package_filename(official=official),
            "run_id": run_id, "full_config_hash": record.full_config_hash,
            "matrix_bundle_id": core_status.get("matrix_bundle_id"),
            "analysis_implementation_version": ANALYSIS_IMPLEMENTATION_VERSION,
            "source_snapshot": _source_snapshot(),
            "readiness": readiness_value,
            "analysis_complete": all_ready,
            "demo_ready": (not official) and all_ready,
            "official_ready": official and all_ready,
            "paper_eligible": official and all_ready,
            "required_inputs": [f"{name} bundle ready" for name in sub],
            "completed_components": [f"{name} bundle ready" for name in completed],
            "missing_components": missing,
            "blocking_reasons": missing,
        }

    @app.get("/api/runs/{run_id}/paper-bundles/reproducibility-package/readiness")
    def get_reproducibility_package_readiness(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        return sanitizer.sanitize_value(_reproducibility_package_readiness(
            run_id, official=True, study_id=study_id, main_results_study_id=main_results_study_id,
        ))

    @app.post("/api/runs/{run_id}/paper-bundles/reproducibility-package/validate")
    def validate_reproducibility_package(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        return get_reproducibility_package_readiness(run_id, study_id, main_results_study_id)

    @app.get("/api/runs/{run_id}/paper-bundles/reproducibility-package/demo-readiness")
    def get_reproducibility_package_demo_readiness(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        return sanitizer.sanitize_value(_reproducibility_package_readiness(
            run_id, official=False, study_id=study_id, main_results_study_id=main_results_study_id,
        ))

    @app.post("/api/runs/{run_id}/paper-bundles/reproducibility-package/demo-validate")
    def validate_reproducibility_package_demo(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        return get_reproducibility_package_demo_readiness(run_id, study_id, main_results_study_id)

    def _reproducibility_package_bundle_bytes(
        run_id: str, *, official: bool, study_id: str | None, main_results_study_id: str | None,
    ) -> dict[str, bytes]:
        if official:
            return {
                "core_matrices": download_core_matrices_bundle(run_id).body,
                "main_results": download_main_results_bundle(run_id, study_id).body,
                "robustness": download_robustness_bundle(run_id).body,
                # The study id has to reach 04 too. Omitting it left the
                # Official LLM bundle with no upstream identity at all, so an
                # aggregate build could never get past it -- the Demo branch
                # below always threaded it, which is why only Demo worked.
                "llm_case_study": download_llm_case_study_bundle(
                    run_id, main_results_study_id=main_results_study_id or study_id,
                ).body,
            }
        return {
            "core_matrices": download_core_matrices_demo_bundle(run_id).body,
            "main_results": download_main_results_demo_bundle(run_id, study_id).body,
            "robustness": download_robustness_demo_bundle(run_id).body,
            "llm_case_study": download_llm_case_study_demo_bundle(run_id, main_results_study_id).body,
        }

    def _reproducibility_package_zip(
        run_id: str, *, official: bool, study_id: str | None, main_results_study_id: str | None,
    ) -> bytes:
        bundle_bytes = _reproducibility_package_bundle_bytes(
            run_id, official=official, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        # 05 is added HERE rather than inside _reproducibility_package_bundle_
        # bytes: that helper is also what _content_freeze_zip consumes to get
        # the four bundles it audits, so putting 05 in it would make building
        # 05 require 05. Its absence stays a recorded omission
        # (MANIFEST.json's optional_bundles_omitted) rather than a silent one,
        # which is what makes an unready 05 visible instead of invisible.
        if _content_freeze_readiness(
            run_id, official=official, study_id=study_id, main_results_study_id=main_results_study_id,
        )["readiness"] == READINESS_READY:
            # Pass the four bundles this package will actually embed, so the
            # 05 inside it audits exactly those bytes rather than a freshly
            # rebuilt, differently-timestamped set.
            bundle_bytes["content_freeze_verification"] = _content_freeze_zip(
                run_id, official=official, study_id=study_id, main_results_study_id=main_results_study_id,
                bundle_bytes=dict(bundle_bytes),
            )
        frozen_requirements_path = REPO_ROOT / "requirements-frozen.txt"
        requirements_bytes = frozen_requirements_path.read_bytes() if frozen_requirements_path.is_file() else b""
        return build_reproducibility_package(
            bundle_bytes, official=official, requirements_frozen_bytes=requirements_bytes, source_snapshot=_source_snapshot(),
        )

    @app.get("/api/runs/{run_id}/paper-bundles/reproducibility-package/download")
    def download_reproducibility_package(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        stored = _stored_official_bundle(run_id, reproducibility_package_filename(official=True))
        if stored is not None:
            return _serve_stored_artifact(stored, reproducibility_package_filename(official=True), disposition="stored")
        readiness = _reproducibility_package_readiness(
            run_id, official=True, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        _require_ready_or_409(readiness)
        zip_bytes = _reproducibility_package_zip(
            run_id, official=True, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        return _publish_and_serve_official_bundle(run_id, reproducibility_package_filename(official=True), zip_bytes)

    @app.get("/api/runs/{run_id}/paper-bundles/reproducibility-package/demo-download")
    def download_reproducibility_package_demo(
        run_id: str, study_id: str | None = None, main_results_study_id: str | None = None,
    ):
        readiness = _reproducibility_package_readiness(
            run_id, official=False, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        _require_ready_or_409(readiness)
        zip_bytes = _reproducibility_package_zip(
            run_id, official=False, study_id=study_id, main_results_study_id=main_results_study_id,
        )
        filename = reproducibility_package_filename(official=False)
        return Response(
            content=zip_bytes, media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    @app.get("/api/runs/{run_id}/menus/{domain}/{bank}/{menu_id}")
    def get_menu_detail(run_id: str, domain: str, bank: str, menu_id: str):
        record = _resolve_run(run_id)
        detail = _load_menu_detail(record, domain, bank, menu_id, include_paired=True)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"menu {menu_id!r} not found in {domain}/{bank}")
        return detail

    # --- Static preview routing (read-only; only cataloged run IDs and known --
    # --- preview file keys are ever served -- see previews/catalog.json) ------

    if paths.previews_root is not None:

        @app.get("/api/previews/{run_id}/{file_key}")
        def get_static_preview(run_id: str, file_key: str):
            if not is_valid_run_id(run_id):
                raise HTTPException(status_code=400, detail="invalid run_id")
            if file_key not in _PREVIEW_FILE_KEYS:
                raise HTTPException(status_code=400, detail=f"invalid file_key, expected one of {sorted(_PREVIEW_FILE_KEYS)}")
            catalog_path = paths.previews_root / "catalog.json"
            if not catalog_path.exists():
                raise HTTPException(status_code=404, detail="no preview catalog available")
            catalog = json.loads(catalog_path.read_text(encoding="utf-8"))
            entry = next((r for r in catalog.get("runs", []) if r["run_id"] == run_id), None)
            if entry is None or file_key not in entry.get("files", {}):
                raise HTTPException(status_code=404, detail="preview not found for this run")
            relative_path = entry["files"][file_key]  # always "runs/<run_id>/<filename>", from our own generated catalog
            root = paths.previews_root.resolve()
            candidate = (paths.previews_root / relative_path).resolve()
            try:
                candidate.relative_to(root)
            except ValueError:
                raise HTTPException(status_code=400, detail="invalid preview path") from None
            if not candidate.is_file():
                raise HTTPException(status_code=404, detail="preview file not found")
            return HTMLResponse(candidate.read_text(encoding="utf-8"))

    # --- Deterministic, server-generated preview PDF export --------------------
    # Reads a run's bank CSVs directly (like the routes above -- never the
    # static previews_root), so this is available regardless of whether
    # static HTML previews are configured. See rulereveal.menu_preview_pdf's
    # module docstring for why this exists: browser print-to-PDF against
    # the HTML preview cannot guarantee every displayed menu survives
    # pagination, so this bypasses browser pagination entirely.

    @app.get("/api/previews/{run_id}/{file_key}/pdf")
    def get_preview_pdf(run_id: str, file_key: str):
        record = _resolve_run(run_id)
        if file_key not in _PREVIEW_SPEC_BY_FILE_KEY:
            raise HTTPException(status_code=400, detail=f"invalid file_key, expected one of {sorted(_PREVIEW_SPEC_BY_FILE_KEY)}")
        bank, domain, title, subtitle = _PREVIEW_SPEC_BY_FILE_KEY[file_key]
        bank_dir = record.run_dir / bank / domain
        if not (bank_dir / "menus.csv").exists():
            raise HTTPException(status_code=404, detail="bank not found for this run")
        run_context = RunContext(run_id=record.run_id, root_seed=record.root_seed, short_config_hash=record.short_config_hash)
        pdf_bytes = render_bank_preview_pdf(record.run_dir, bank, domain, paths.menus_per_preview, run_context, title, subtitle)
        filename = f"{run_id}-{file_key}-preview.pdf"
        return Response(
            content=pdf_bytes, media_type="application/pdf",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

    # --- Configuration validation / stage running ------------------------------

    @app.post("/api/validate-configuration")
    def validate_configuration(cfg: ExperimentConfigIn):
        full_config = _resolve_full_config(cfg)
        try:
            validate_experiment_config(full_config)
            data = load_rule_reveal_data(full_config["menu_run_dir"], full_config["matrix_run_dir"])
            summary = validate_rule_reveal_data(data)
            # Applies the same agent-id-coverage check run-required-stages
            # would apply, so a bad prior override is caught here too, not
            # only when actually launching a (possibly long) experiment job.
            resolve_agent_priors(data["reference_agents"], cfg.reference_priors)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        return {"valid": True, "summary": summary}

    @app.post("/api/run-required-stages")
    def run_required_stages(cfg: ExperimentConfigIn):
        full_config = _resolve_full_config(cfg)
        try:
            expected_result_dir = compute_expected_result_dir(full_config)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

        if expected_result_dir.is_dir() and ensure_current_format_result(expected_result_dir):
            # Reusable only once confirmed (or upgraded in place) to the
            # current result schema -- an identical scientific config
            # hashes to the same directory regardless of which code
            # version produced it, so "the directory exists" alone is
            # never sufficient (see rulereveal.j6.ensure_current_format_result).
            # A directory that exists but could not be safely migrated
            # falls through below and gets a real, fresh recompute instead
            # of being served stale.
            return {"status": "cached", "result_id": str(expected_result_dir.relative_to(paths.results_root))}

        dedup_key = _config_dedup_key(full_config)
        existing = jobs.find_active(dedup_key)
        if existing is not None:
            return {"status": "job", "job_id": existing.job_id, "job_status": existing.status}

        job = jobs.create(full_config, dedup_key)
        thread = threading.Thread(target=_job_thread, args=(job,), daemon=True)
        thread.start()
        return {"status": "job", "job_id": job.job_id, "job_status": job.status}

    # --- Jobs -------------------------------------------------------------------

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return {
            "job_id": job.job_id, "kind": job.kind, "status": job.status, "stage": job.stage,
            "result_id": job.result_dir, "error": job.error, "payload": job.payload,
            "created_at": job.created_at, "started_at": job.started_at, "finished_at": job.finished_at,
        }

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        if job.status in ("completed", "failed", "cancelled"):
            return {"job_id": job_id, "status": job.status, "cancel_requested": False}
        job.cancel_event.set()
        return {"job_id": job_id, "status": job.status, "cancel_requested": True}

    # --- Studies (batch experiment grid) -------------------------------------------
    #
    # A study is a server-orchestrated batch of independent, already-
    # immutable Stage-A results (see rulereveal.study's module docstring).
    # This block only resolves paths/HTTP concerns; all grid/manifest/
    # execution/locking logic lives in rulereveal.study, which never
    # imports this module (server.py -> study.py, one direction only).

    def _study_paths() -> study.StudyPaths:
        return study.StudyPaths(studies_root=paths.studies_root, results_root=paths.results_root)

    def _resolve_study_dir(study_id: str) -> Path:
        try:
            study_directory = study.resolve_study_dir(_study_paths(), study_id)
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid study_id") from None
        if not (study_directory / "study_manifest.json").is_file():
            raise HTTPException(status_code=404, detail=f"study {study_id!r} not found")
        return study_directory

    def _load_study_or_404(study_id: str) -> dict:
        _resolve_study_dir(study_id)
        return study.load_study_manifest(_study_paths(), study_id)

    @app.post("/api/studies")
    def create_study_endpoint(body: CreateStudyIn):
        record = _resolve_run(body.run_id)
        matrix_dir = _matrix_dir_for(body.run_id)
        if body.include_threshold_sensitivity and body.epsilon is None:
            raise HTTPException(status_code=400, detail="epsilon is required when include_threshold_sensitivity is true")
        if not body.methods:
            raise HTTPException(status_code=400, detail="methods must be a nonempty list")
        try:
            manifest = study.create_study(
                _study_paths(), run_id=body.run_id, menu_run_dir=record.run_dir, matrix_run_dir=matrix_dir,
                full_config_hash=record.full_config_hash, budget_max=body.budget_max, methods=body.methods,
                reference_priors=body.reference_priors, include_threshold_sensitivity=body.include_threshold_sensitivity,
                epsilon=body.epsilon, reuse_cached_results=body.reuse_cached_results, seed=body.seed,
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        study.start_study_driver_async(_study_paths(), manifest["study_id"], sanitizer)
        return {"study_id": manifest["study_id"], "coordinate_count": len(manifest["coordinates"])}

    @app.get("/api/studies")
    def list_studies_endpoint():
        return {"studies": study.list_studies(_study_paths())}

    @app.get("/api/studies/{study_id}")
    def get_study_endpoint(study_id: str):
        return _load_study_or_404(study_id)

    @app.post("/api/studies/{study_id}/retry")
    def retry_study_endpoint(study_id: str, body: RetryCoordinatesIn):
        manifest = _load_study_or_404(study_id)
        if body.coordinate_ids is not None:
            unknown = [c for c in body.coordinate_ids if c not in manifest["coordinates"]]
            if unknown:
                raise HTTPException(status_code=400, detail=f"unknown coordinate_id(s): {unknown}")
        return study.retry_coordinates(_study_paths(), study_id, body.coordinate_ids)

    @app.post("/api/studies/{study_id}/coordinates/{coordinate_id}/retry")
    def retry_one_coordinate_endpoint(study_id: str, coordinate_id: str):
        manifest = _load_study_or_404(study_id)
        if coordinate_id not in manifest["coordinates"]:
            raise HTTPException(status_code=404, detail=f"coordinate {coordinate_id!r} not found in this study")
        return study.retry_coordinates(_study_paths(), study_id, [coordinate_id])

    @app.post("/api/studies/{study_id}/resume")
    def resume_study_endpoint(study_id: str):
        _resolve_study_dir(study_id)
        study.resume_study(_study_paths(), study_id, sanitizer)
        return {"status": "resuming"}

    @app.post("/api/studies/{study_id}/cancel")
    def cancel_study_endpoint(study_id: str):
        _resolve_study_dir(study_id)
        return study.cancel_study(_study_paths(), study_id)

    @app.get("/api/studies/{study_id}/summary")
    def get_study_summary_endpoint(study_id: str):
        manifest = _load_study_or_404(study_id)
        return {"study_id": study_id, "rows": study.build_study_summary_rows(_study_paths(), manifest)}

    @app.get("/api/studies/{study_id}/summary.csv")
    def get_study_summary_csv_endpoint(study_id: str):
        manifest = _load_study_or_404(study_id)
        rows = study.build_study_summary_rows(_study_paths(), manifest)
        return Response(
            content=study.study_summary_csv_bytes(rows), media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{study_id}__study_summary.csv"'},
        )

    @app.get("/api/studies/{study_id}/progress.csv")
    def get_study_progress_csv_endpoint(study_id: str):
        manifest = _load_study_or_404(study_id)
        rows = [
            {"coordinate_id": cid, **{k: v for k, v in c.items() if k != "retry_history"}}
            for cid, c in sorted(manifest["coordinates"].items())
        ]
        content = pd.DataFrame(rows).to_csv(index=False).encode("utf-8")
        return Response(
            content=content, media_type="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{study_id}__progress.csv"'},
        )

    @app.post("/api/studies/{study_id}/freeze-all")
    def freeze_all_endpoint(study_id: str, body: ConfirmIn):
        if not body.confirm:
            raise HTTPException(
                status_code=400,
                detail="freezing all eligible primary thresholds requires explicit confirmation (confirm=true)",
            )
        _resolve_study_dir(study_id)
        return study.freeze_all_eligible(_study_paths(), study_id, sanitizer)

    @app.post("/api/studies/{study_id}/run-all-tests")
    def run_all_tests_endpoint(study_id: str, body: ConfirmIn):
        if not body.confirm:
            raise HTTPException(
                status_code=400,
                detail="running all eligible test evaluations requires explicit confirmation (confirm=true)",
            )
        _resolve_study_dir(study_id)
        return study.run_all_eligible_tests(_study_paths(), study_id, sanitizer)

    @app.get("/api/studies/{study_id}/download")
    def download_study_package(study_id: str):
        """The full study package: study_manifest.json, study_summary.csv,
        README.txt, contents.json, and -- per completed/cached coordinate
        -- its Stage-A files plus calibration/threshold/test subfolders
        ONLY for the exact IDs this study itself recorded (never an
        inferred "latest"). Reuses the exact per-file read helpers/
        allowlists download_result_package already uses for a single
        result, rather than reimplementing file selection.
        """
        manifest = _load_study_or_404(study_id)
        summary_rows = study.build_study_summary_rows(_study_paths(), manifest)
        results_root = paths.results_root
        included: list[str] = []
        missing: list[str] = []
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(
                "study_manifest.json",
                json.dumps(sanitizer.sanitize_value(manifest), indent=2, sort_keys=True, default=str),
            )
            zf.writestr("study_summary.csv", study.study_summary_csv_bytes(summary_rows))
            for cid, c in sorted(manifest["coordinates"].items()):
                folder = study.coordinate_zip_folder(cid)
                if c["status"] not in ("complete", "cached") or not c.get("result_id"):
                    missing.append(f"results/{folder}/ (coordinate status: {c['status']})")
                    continue
                result_dir = _safe_result_dir(c["result_id"])
                config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
                for filename in _RESULT_FILE_SPECS:
                    file_path = result_dir / filename
                    arcname = f"results/{folder}/{filename}"
                    if file_path.is_file():
                        zf.writestr(arcname, _export_file_bytes(result_dir, config, filename))
                        included.append(arcname)
                    else:
                        missing.append(arcname)
                if c.get("calibration_analysis_id"):
                    analysis_dir = result_dir / "calibration" / c["calibration_analysis_id"]
                    for filename in _CALIBRATION_FILE_SPECS:
                        arcname = f"results/{folder}/calibration/{filename}"
                        file_path = analysis_dir / filename
                        if file_path.is_file():
                            zf.writestr(arcname, file_path.read_bytes())
                            included.append(arcname)
                    if c.get("frozen_threshold_id"):
                        threshold_dir = analysis_dir / "thresholds" / c["frozen_threshold_id"]
                        for filename in _THRESHOLD_FILE_SPECS:
                            arcname = f"results/{folder}/threshold/{filename}"
                            file_path = threshold_dir / filename
                            if file_path.is_file():
                                zf.writestr(arcname, file_path.read_bytes())
                                included.append(arcname)
                        if c.get("test_evaluation_id"):
                            test_dir = threshold_dir / "test" / c["test_evaluation_id"]
                            for filename in _TEST_EVALUATION_FILE_SPECS:
                                arcname = f"results/{folder}/test/{filename}"
                                file_path = test_dir / filename
                                if file_path.is_file():
                                    zf.writestr(arcname, file_path.read_bytes())
                                    included.append(arcname)
            readme_lines = [
                f"RuleReveal study package: {study_id}",
                f"Menu run: {manifest.get('menu_run_id')} | Budget: {manifest.get('budget_max')} | "
                f"Downstream primary method: {manifest.get('downstream_primary_method')}",
                f"Pair-weighting schemes: {', '.join(manifest.get('pair_weighting_schemes') or [])}",
                "",
                "Identity chain: study -> result -> calibration analysis -> frozen threshold -> test evaluation.",
                "Only the exact IDs this study itself recorded below are included -- never an inferred \"latest\".",
                "", "Included files:",
            ]
            readme_lines += [f"  - {name}" for name in included]
            if missing:
                readme_lines += ["", "Excluded (not computed / not yet reached for this study -- see reason above):"]
                readme_lines += [f"  - {name}" for name in missing]
            zf.writestr("README.txt", sanitizer.sanitize_text("\n".join(readme_lines)))
            zf.writestr(
                "contents.json",
                json.dumps({"study_id": study_id, "included": included, "excluded": missing}, indent=2, sort_keys=True),
            )
        return Response(
            content=buffer.getvalue(), media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{study_id}-study-package.zip"'},
        )

    # --- Results ------------------------------------------------------------------
    #
    # Registration order matters here: Starlette matches path routes in the
    # order they were added, and {result_id:path} greedily matches slashes.
    # The specific /budget, /novelty, /risk-coverage suffix routes must be
    # registered BEFORE the bare /api/results/{result_id:path} route, or the
    # bare route would swallow "X/budget/2" whole as result_id="X/budget/2"
    # and this endpoint would never be reached.

    # --- Stage B/C: calibration analysis, threshold freeze, test evaluation --------

    def _load_data_for_result(result_dir: Path) -> tuple[dict, dict]:
        config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
        data = load_rule_reveal_data(config["menu_run_dir"], config["matrix_run_dir"])
        return data, config

    # Provenance carried into a new calibration analysis/frozen threshold is
    # built by rulereveal.study.stage_a_provenance (moved there so the batch
    # freeze-all/run-all-tests actions and these single-result endpoints
    # share one implementation -- see that module's docstring).
    _stage_a_provenance = study.stage_a_provenance

    def _safe_child_id(parent_dir: Path, subdir_name: str, child_id: str) -> Path:
        """Path-containment safeguard for a calibration_analysis_id/
        frozen_threshold_id/test_evaluation_id path segment -- the id must
        look like a hash this server itself would have produced, and the
        resolved path must stay strictly inside parent_dir/subdir_name.
        Never accepts a client-supplied arbitrary path.
        """
        if not _HEX_ID_RE.match(child_id):
            raise HTTPException(status_code=400, detail="invalid identifier")
        root = (parent_dir / subdir_name).resolve()
        candidate = (parent_dir / subdir_name / child_id).resolve()
        try:
            candidate.relative_to(root)
        except ValueError:
            raise HTTPException(status_code=400, detail="invalid identifier") from None
        if not candidate.is_dir():
            raise HTTPException(status_code=404, detail=f"{subdir_name} not found")
        return candidate

    def _read_active_pointer(result_dir: Path, section: str, key: str) -> str | None:
        pointer_path = result_dir / "active_pointers.json"
        if not pointer_path.is_file():
            return None
        try:
            payload = json.loads(pointer_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None
        return payload.get(section, {}).get(key)

    def _read_source_data_status(target_dir: Path) -> dict | None:
        """Whether this specific directory (a Stage-A result, calibration
        analysis, frozen threshold, or test evaluation) was marked as
        depending on demo/synthetic source data that has since been
        archived/deleted -- see delete_demo_matrices_endpoint. Never
        inferred from run_id alone; only ever set by that endpoint after
        an explicit checksum match, so an unrelated artifact under the
        same run_id is never mislabeled.
        """
        status_path = target_dir / "source_data_status.json"
        if not status_path.is_file():
            return None
        try:
            return json.loads(status_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return None

    @app.get("/api/results/{result_id:path}/calibration")
    def get_result_calibration(
        result_id: str, method: str, maximum_calibration_mae: float = DEFAULT_MAXIMUM_CALIBRATION_MAE,
        compute_if_missing: bool = True,
    ):
        """compute_if_missing=false: read-only -- returns {"status":
        "not_computed", ...} instead of computing a new calibration
        analysis when one doesn't already exist on disk. Used by the
        Result Explorer (rulereveal.study's batch workflow already
        computes rulereveal_direct's calibration automatically after
        Stage A; navigating to a method the batch workflow never
        calibrated must never silently compute one as a side effect of
        merely viewing a result). Default true preserves the existing
        Advanced/Single-run tab behavior exactly.
        """
        result_dir = _safe_result_dir(result_id)
        try:
            data, config = _load_data_for_result(result_dir)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        provenance = _stage_a_provenance(result_dir, result_id, config)
        analysis = compute_or_get_calibration_analysis(
            result_dir, method, data, config["domain"], config["deployment_condition"], provenance,
            maximum_calibration_mae, compute_if_missing=compute_if_missing,
        )
        if analysis["status"] != "computed":
            return analysis
        analysis_dir = analysis["analysis_dir"]
        predictions = pd.read_csv(analysis_dir / "calibration_predictions.csv")
        novelty_scores = pd.read_csv(analysis_dir / "calibration_novelty_scores.csv")
        risk_coverage = pd.read_csv(analysis_dir / "calibration_risk_coverage.csv")
        return {
            **{k: v for k, v in analysis.items() if k != "analysis_dir"},
            "predictions": _records_with_nan_as_none(predictions),
            "novelty_scores": _records_with_nan_as_none(novelty_scores),
            "risk_coverage": _records_with_nan_as_none(risk_coverage),
            "source_data_status": _read_source_data_status(analysis_dir),
        }

    def _ensure_calibration_sensitivity_csv(analysis_dir: Path) -> list[dict]:
        """Idempotently compute (or load) calibration_threshold_sensitivity.csv
        for an already-computed calibration analysis directory, from that
        analysis's own saved calibration_predictions.csv -- never a separate
        calibration analysis per tolerance, and never inspects test-partition
        data. Shared by the sensitivity endpoint and the full result-package
        download, so the sensitivity artifact is guaranteed present in the
        bundled package whenever a calibration_analysis_id is included, not
        only when a user happened to open the sensitivity view first.
        """
        sensitivity_path = analysis_dir / "calibration_threshold_sensitivity.csv"
        if sensitivity_path.is_file():
            # An abstain_all row's blank "threshold" cell round-trips through
            # CSV as NaN, not None -- must be converted back (NaN is not
            # valid JSON) exactly like every other CSV-backed endpoint here.
            return _records_with_nan_as_none(pd.read_csv(sensitivity_path))
        predictions = pd.read_csv(analysis_dir / "calibration_predictions.csv")
        novelty_by_agent = dict(zip(predictions["agent_id"], predictions["novelty_score"]))
        actual_by_agent = dict(zip(predictions["agent_id"], predictions["actual_regret"]))
        predicted_by_agent = dict(zip(predictions["agent_id"], predictions["predicted_regret"]))
        sensitivity_rows = compute_threshold_sensitivity(novelty_by_agent, actual_by_agent, predicted_by_agent)
        pd.DataFrame(sensitivity_rows).to_csv(sensitivity_path, index=False)
        return sensitivity_rows

    @app.get("/api/results/{result_id:path}/calibration/sensitivity")
    def get_result_calibration_sensitivity(result_id: str, method: str):
        """Threshold sensitivity at the confirmed MAE tolerances (0.025,
        0.05, 0.10 -- see rulereveal.schemas.CALIBRATION_SENSITIVITY_TOLERANCES),
        computed from the PRIMARY (confirmed, tolerance=0.05) calibration
        analysis's own saved predictions -- never a separate calibration
        analysis per tolerance, and never inspects test-partition data.
        Idempotently persists calibration_threshold_sensitivity.csv inside
        that same primary analysis directory so it downloads alongside the
        other calibration_* artifacts.
        """
        result_dir = _safe_result_dir(result_id)
        try:
            data, config = _load_data_for_result(result_dir)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        provenance = _stage_a_provenance(result_dir, result_id, config)
        analysis = compute_or_get_calibration_analysis(
            result_dir, method, data, config["domain"], config["deployment_condition"],
            provenance, CONFIRMED_CALIBRATION_MAE_TOLERANCE,
        )
        if analysis["status"] != "computed":
            return analysis
        sensitivity_rows = _ensure_calibration_sensitivity_csv(analysis["analysis_dir"])
        return {
            "calibration_analysis_id": analysis["calibration_analysis_id"],
            "minimum_accepted_count": MIN_ACCEPTED_CALIBRATION_COUNT,
            "primary_tolerance": CONFIRMED_CALIBRATION_MAE_TOLERANCE,
            "tolerances": list(CALIBRATION_SENSITIVITY_TOLERANCES),
            "rows": sensitivity_rows,
        }

    @app.get("/api/results/{result_id:path}/calibration/{calibration_analysis_id}/data")
    def get_historical_calibration_analysis(result_id: str, calibration_analysis_id: str):
        """Read one SPECIFIC, already-computed calibration analysis
        directly from its own saved files -- never reloads or recomputes
        against current matrix data. This is what keeps a historical
        analysis viewable (per its own already-known ID) even after its
        source agent data has since been archived/deleted, unlike
        GET .../calibration?method=..., which always (re)resolves the
        current calibration_analysis_id for the given method against
        whatever data is active right now and legitimately fails if none
        is available.
        """
        result_dir = _safe_result_dir(result_id)
        analysis_dir = _safe_child_id(result_dir, "calibration", calibration_analysis_id)
        analysis_json = analysis_dir / "calibration_analysis.json"
        if not analysis_json.is_file():
            raise HTTPException(status_code=404, detail="calibration analysis not found")
        analysis_payload = json.loads(analysis_json.read_text(encoding="utf-8"))
        predictions = pd.read_csv(analysis_dir / "calibration_predictions.csv")
        novelty_scores = pd.read_csv(analysis_dir / "calibration_novelty_scores.csv")
        risk_coverage = pd.read_csv(analysis_dir / "calibration_risk_coverage.csv")
        return {
            "status": "computed", **analysis_payload,
            "predictions": _records_with_nan_as_none(predictions),
            "novelty_scores": _records_with_nan_as_none(novelty_scores),
            "risk_coverage": _records_with_nan_as_none(risk_coverage),
            "source_data_status": _read_source_data_status(analysis_dir),
        }

    @app.post("/api/results/{result_id:path}/calibration/freeze-threshold")
    def freeze_threshold_endpoint(result_id: str, body: FreezeThresholdIn):
        if not body.confirm:
            raise HTTPException(status_code=400, detail="freezing an abstention threshold requires explicit confirmation (confirm=true)")
        if body.maximum_calibration_mae != CONFIRMED_CALIBRATION_MAE_TOLERANCE:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"only the confirmed primary tolerance ({CONFIRMED_CALIBRATION_MAE_TOLERANCE}) may be frozen "
                    "for final test evaluation -- 0.025/0.10 are sensitivity-only, see "
                    "GET .../calibration/sensitivity"
                ),
            )
        result_dir = _safe_result_dir(result_id)
        config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
        try:
            # Shared core with rulereveal.study's batch freeze-all action --
            # see study.freeze_threshold_for_result's docstring for why this
            # logic lives there rather than being duplicated here.
            outcome = study.freeze_threshold_for_result(
                result_dir, result_id, body.method, body.calibration_analysis_id, body.maximum_calibration_mae,
                Path(config["menu_run_dir"]), Path(config["matrix_run_dir"]),
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        if outcome["outcome"] == "not_available":
            raise HTTPException(status_code=409, detail=f"calibration analysis is not available: {outcome.get('reason')}")
        if outcome["outcome"] == "stale":
            raise HTTPException(
                status_code=409,
                detail="calibration data has changed since this calibration_analysis_id was computed -- "
                "re-fetch calibration before freezing",
            )
        return {k: v for k, v in outcome.items() if k not in ("threshold_dir", "outcome")}

    @app.get("/api/results/{result_id:path}/calibration/{calibration_analysis_id}/threshold")
    def get_threshold_endpoint(result_id: str, calibration_analysis_id: str):
        result_dir = _safe_result_dir(result_id)
        analysis_dir = _safe_child_id(result_dir, "calibration", calibration_analysis_id)
        thresholds_root = analysis_dir / "thresholds"
        if not thresholds_root.is_dir():
            return {"status": "not_frozen", "historical": []}
        frozen_list = []
        for d in sorted(thresholds_root.iterdir()):
            threshold_path = d / "abstention_threshold.json"
            if threshold_path.is_file():
                payload = json.loads(threshold_path.read_text(encoding="utf-8"))
                source_data_status = _read_source_data_status(d)
                if source_data_status:
                    payload = {**payload, "source_data_status": source_data_status}
                frozen_list.append(payload)
        if not frozen_list:
            return {"status": "not_frozen", "historical": []}
        active_id = _read_active_pointer(result_dir, "frozen_threshold_id_by_calibration_analysis", calibration_analysis_id)
        if active_id is None:
            # No active pointer -- either never frozen, or explicitly
            # unfrozen. Every historical frozen_threshold_id remains
            # readable below, but NONE of them is silently promoted to
            # "the" active threshold -- that would violate "never silently
            # select a different historical threshold."
            return {"status": "not_frozen", "historical": frozen_list}
        active = next((f for f in frozen_list if f["frozen_threshold_id"] == active_id), None)
        if active is None:
            # The pointer refers to an id that no longer resolves (should
            # not happen in practice, since ids are content-addressed and
            # never deleted) -- fail honest, never guess a substitute.
            return {"status": "not_frozen", "historical": frozen_list}
        return {"status": "frozen", "active": active, "all": frozen_list}

    @app.post("/api/results/{result_id:path}/calibration/{calibration_analysis_id}/unfreeze-threshold")
    def unfreeze_threshold_endpoint(result_id: str, calibration_analysis_id: str, body: ConfirmIn):
        if not body.confirm:
            raise HTTPException(status_code=400, detail="unfreezing an abstention threshold requires explicit confirmation (confirm=true)")
        result_dir = _safe_result_dir(result_id)
        _safe_child_id(result_dir, "calibration", calibration_analysis_id)  # validates the id, raises 404 if unknown
        return unfreeze_threshold(result_dir, calibration_analysis_id)

    @app.post("/api/results/{result_id:path}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}/run-test-evaluation")
    def run_test_evaluation_endpoint(result_id: str, calibration_analysis_id: str, frozen_threshold_id: str, body: RunTestEvaluationIn):
        if not body.confirm:
            raise HTTPException(status_code=400, detail="running test evaluation requires explicit confirmation (confirm=true)")
        result_dir = _safe_result_dir(result_id)
        analysis_dir = _safe_child_id(result_dir, "calibration", calibration_analysis_id)
        threshold_dir = _safe_child_id(analysis_dir, "thresholds", frozen_threshold_id)
        active_id = _read_active_pointer(result_dir, "frozen_threshold_id_by_calibration_analysis", calibration_analysis_id)
        if active_id != frozen_threshold_id:
            raise HTTPException(
                status_code=409,
                detail=(
                    "no compatible active frozen threshold -- this threshold is not currently active "
                    "(it may have been unfrozen, or a different threshold is now active); freeze a threshold "
                    "before running test evaluation"
                ),
            )
        config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
        try:
            # Shared core with rulereveal.study's batch run-all-tests action.
            result = study.run_test_evaluation_for_result(
                result_dir, body.method, threshold_dir, frozen_threshold_id,
                Path(config["menu_run_dir"]), Path(config["matrix_run_dir"]),
                config["domain"], config["deployment_condition"],
            )
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        return {k: v for k, v in result.items() if k != "test_dir"}

    @app.get("/api/results/{result_id:path}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}/test-evaluation")
    def get_test_evaluation_endpoint(
        result_id: str, calibration_analysis_id: str, frozen_threshold_id: str, test_evaluation_id: str | None = None,
    ):
        result_dir = _safe_result_dir(result_id)
        analysis_dir = _safe_child_id(result_dir, "calibration", calibration_analysis_id)
        threshold_dir = _safe_child_id(analysis_dir, "thresholds", frozen_threshold_id)
        test_root = threshold_dir / "test"
        if not test_root.is_dir():
            return {"status": "not_available"}
        if test_evaluation_id is None:
            test_evaluation_id = _read_active_pointer(result_dir, "test_evaluation_id_by_threshold", frozen_threshold_id)
        if test_evaluation_id is None:
            candidates = sorted(d for d in test_root.iterdir() if d.is_dir())
            if not candidates:
                return {"status": "not_available"}
            test_dir = candidates[-1]
        else:
            test_dir = _safe_child_id(threshold_dir, "test", test_evaluation_id)
        payload_path = test_dir / "test_evaluation.json"
        if not payload_path.is_file():
            return {"status": "not_available"}
        payload = json.loads(payload_path.read_text(encoding="utf-8"))
        predictions = pd.read_csv(test_dir / "test_predictions.csv")
        decisions = pd.read_csv(test_dir / "test_abstention_decisions.csv")
        return {
            "status": "computed", **payload,
            "predictions": _records_with_nan_as_none(predictions), "decisions": _records_with_nan_as_none(decisions),
            "source_data_status": _read_source_data_status(test_dir),
        }

    def _calibration_artifact_path(
        result_dir: Path, calibration_analysis_id: str, filename: str,
        frozen_threshold_id: str | None = None, test_evaluation_id: str | None = None,
    ) -> Path:
        analysis_dir = _safe_child_id(result_dir, "calibration", calibration_analysis_id)
        if frozen_threshold_id is None:
            if filename not in _CALIBRATION_FILE_SPECS:
                raise HTTPException(status_code=400, detail=f"unknown calibration file {filename!r}")
            return analysis_dir / filename
        threshold_dir = _safe_child_id(analysis_dir, "thresholds", frozen_threshold_id)
        if test_evaluation_id is None:
            if filename not in _THRESHOLD_FILE_SPECS:
                raise HTTPException(status_code=400, detail=f"unknown threshold file {filename!r}")
            return threshold_dir / filename
        test_dir = _safe_child_id(threshold_dir, "test", test_evaluation_id)
        if filename not in _TEST_EVALUATION_FILE_SPECS:
            raise HTTPException(status_code=400, detail=f"unknown test-evaluation file {filename!r}")
        return test_dir / filename

    @app.get("/api/results/{result_id:path}/calibration/{calibration_analysis_id}/download/{filename}")
    def download_calibration_file(result_id: str, calibration_analysis_id: str, filename: str):
        result_dir = _safe_result_dir(result_id)
        file_path = _calibration_artifact_path(result_dir, calibration_analysis_id, filename)
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail=f"{filename} is not available for this calibration analysis")
        content_type, _label = _CALIBRATION_FILE_SPECS[filename]
        safe_stub = f"{result_id}__{calibration_analysis_id}".replace("/", "-")
        return Response(
            content=file_path.read_bytes(), media_type=content_type,
            headers={"Content-Disposition": f'attachment; filename="{safe_stub}__{filename}"'},
        )

    @app.get("/api/results/{result_id:path}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}/download/{filename}")
    def download_threshold_file(result_id: str, calibration_analysis_id: str, frozen_threshold_id: str, filename: str):
        result_dir = _safe_result_dir(result_id)
        file_path = _calibration_artifact_path(result_dir, calibration_analysis_id, filename, frozen_threshold_id=frozen_threshold_id)
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail=f"{filename} is not available for this frozen threshold")
        content_type, _label = _THRESHOLD_FILE_SPECS[filename]
        safe_stub = f"{result_id}__{frozen_threshold_id}".replace("/", "-")
        return Response(
            content=file_path.read_bytes(), media_type=content_type,
            headers={"Content-Disposition": f'attachment; filename="{safe_stub}__{filename}"'},
        )

    @app.get(
        "/api/results/{result_id:path}/calibration/{calibration_analysis_id}/threshold/{frozen_threshold_id}"
        "/test/{test_evaluation_id}/download/{filename}"
    )
    def download_test_evaluation_file(
        result_id: str, calibration_analysis_id: str, frozen_threshold_id: str, test_evaluation_id: str, filename: str,
    ):
        result_dir = _safe_result_dir(result_id)
        file_path = _calibration_artifact_path(
            result_dir, calibration_analysis_id, filename, frozen_threshold_id=frozen_threshold_id,
            test_evaluation_id=test_evaluation_id,
        )
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail=f"{filename} is not available for this test evaluation")
        content_type, _label = _TEST_EVALUATION_FILE_SPECS[filename]
        safe_stub = f"{result_id}__{test_evaluation_id}".replace("/", "-")
        return Response(
            content=file_path.read_bytes(), media_type=content_type,
            headers={"Content-Disposition": f'attachment; filename="{safe_stub}__{filename}"'},
        )



    @app.get("/api/results/{result_id:path}/budget/{budget}")
    def get_result_budget(result_id: str, budget: int):
        result_dir = _safe_result_dir(result_id)
        curve = pd.read_csv(result_dir / "budget_curve.csv")
        rows = curve[curve["budget"] == budget]
        if rows.empty:
            raise HTTPException(status_code=404, detail=f"budget {budget} not in the cached curve")
        # Plateaued rows (past a method's stopping point) have no
        # menu_index/menu_id -- pandas reads that back as NaN, which is not
        # valid JSON; represent it as null instead.
        return _records_with_nan_as_none(rows)

    @app.get("/api/results/{result_id:path}/selection-trace")
    def get_result_selection_trace(result_id: str):
        result_dir = _safe_result_dir(result_id)
        trace_path = result_dir / "selection_trace.csv"
        if not trace_path.exists():
            # A result computed before selection_trace.csv existed -- never a
            # crash, just an honest "not recorded for this older result".
            return {"status": "not_recorded"}
        df = pd.read_csv(trace_path)
        return {"status": "computed", "records": _records_with_nan_as_none(df)}

    def _sanitize_config(config: dict) -> dict:
        """config.json/API response with machine-specific absolute local
        paths removed -- never applied to the authoritative on-disk file,
        only to what is served over the API or exported for download.
        menu_run_dir/matrix_run_dir are server-local filesystem paths
        (this machine's username/directory layout); a recipient (the matrix producer,
        the professor, or a browser inspecting the API response) has no
        use for them and they are not portable to another machine, so
        they are dropped entirely rather than exposed as a broken path.
        Every other field (including run_id, the actually-useful portable
        identifier) is kept unchanged.
        """
        return {k: v for k, v in config.items() if k not in ("menu_run_dir", "matrix_run_dir")}

    def _sanitized_config_bytes(config: dict) -> bytes:
        return json.dumps(_sanitize_config(config), indent=2, sort_keys=True, default=str).encode("utf-8")

    def _enriched_selected_menus_csv_bytes(result_dir: Path, config: dict) -> bytes:
        """selected_menus.csv, with candidate_condition ("standard" |
        "stress") joined in from the menu bank's own candidate/menus.csv --
        so the downloaded file is independently interpretable without the
        dashboard (which otherwise enriches this same column only in its
        own in-browser table via a separate API call).
        """
        df = pd.read_csv(result_dir / "selected_menus.csv")
        try:
            menu_run_dir = config.get("menu_run_dir")
            domain = config.get("domain")
            if menu_run_dir and domain:
                menus_path = Path(menu_run_dir) / "candidate" / domain / "menus.csv"
                if menus_path.is_file():
                    menus_df = pd.read_csv(menus_path, keep_default_na=False, usecols=lambda c: c in ("menu_id", "candidate_condition"))
                    condition_by_menu = dict(zip(menus_df["menu_id"], menus_df["candidate_condition"]))
                    df["candidate_condition"] = df["menu_id"].map(condition_by_menu)
        except (OSError, KeyError, ValueError):
            pass  # best-effort enrichment only -- never blocks the download itself
        return df.to_csv(index=False).encode("utf-8")

    def _export_file_bytes(result_dir: Path, config: dict, filename: str) -> bytes:
        if filename == "config.json":
            return _sanitized_config_bytes(config)
        if filename == "selected_menus.csv":
            return _enriched_selected_menus_csv_bytes(result_dir, config)
        return (result_dir / filename).read_bytes()

    @app.get("/api/results/{result_id:path}/download/{filename}")
    def download_result_file(result_id: str, filename: str):
        if filename not in _RESULT_FILE_SPECS:
            raise HTTPException(status_code=400, detail=f"unknown result file {filename!r}")
        result_dir = _safe_result_dir(result_id)
        file_path = result_dir / filename
        if not file_path.is_file():
            raise HTTPException(status_code=404, detail=f"{filename} is not available for this result")
        config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
        content_type, _label = _RESULT_FILE_SPECS[filename]
        safe_stub = result_id.replace("/", "-")
        return Response(
            content=_export_file_bytes(result_dir, config, filename), media_type=content_type,
            headers={"Content-Disposition": f'attachment; filename="{safe_stub}__{filename}"'},
        )

    @app.get("/api/results/{result_id:path}/download-all")
    def download_result_package(
        result_id: str,
        calibration_analysis_id: str | None = None,
        frozen_threshold_id: str | None = None,
        test_evaluation_id: str | None = None,
    ):
        """The complete result package: Stage A's own files, plus --
        ONLY if the caller explicitly identifies them by ID (never a
        server-side guess at "the latest") -- the calibration analysis,
        frozen threshold, and test evaluation belonging to that exact
        identity chain. contents.json always records every ID actually
        included, so the package is self-describing about exactly which
        snapshot it contains.
        """
        result_dir = _safe_result_dir(result_id)
        config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
        included: list[str] = []
        missing: list[str] = []
        identity_chain: dict[str, str] = {"result_id": result_id}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for filename in _RESULT_FILE_SPECS:
                file_path = result_dir / filename
                if file_path.is_file():
                    zf.writestr(filename, _export_file_bytes(result_dir, config, filename))
                    included.append(filename)
                else:
                    missing.append(filename)

            if calibration_analysis_id:
                analysis_dir = _safe_child_id(result_dir, "calibration", calibration_analysis_id)
                identity_chain["calibration_analysis_id"] = calibration_analysis_id
                if (analysis_dir / "calibration_predictions.csv").is_file():
                    # Guarantee the sensitivity artifact is bundled whenever a
                    # calibration analysis is included, not only if a user
                    # happened to open the sensitivity view first.
                    _ensure_calibration_sensitivity_csv(analysis_dir)
                for filename in _CALIBRATION_FILE_SPECS:
                    arcname = f"calibration/{filename}"
                    file_path = analysis_dir / filename
                    if file_path.is_file():
                        zf.writestr(arcname, file_path.read_bytes())
                        included.append(arcname)
                    else:
                        missing.append(arcname)

                if frozen_threshold_id:
                    threshold_dir = _safe_child_id(analysis_dir, "thresholds", frozen_threshold_id)
                    identity_chain["frozen_threshold_id"] = frozen_threshold_id
                    for filename in _THRESHOLD_FILE_SPECS:
                        arcname = f"threshold/{filename}"
                        file_path = threshold_dir / filename
                        if file_path.is_file():
                            zf.writestr(arcname, file_path.read_bytes())
                            included.append(arcname)
                        else:
                            missing.append(arcname)

                    if test_evaluation_id:
                        test_dir = _safe_child_id(threshold_dir, "test", test_evaluation_id)
                        identity_chain["test_evaluation_id"] = test_evaluation_id
                        for filename in _TEST_EVALUATION_FILE_SPECS:
                            arcname = f"test/{filename}"
                            file_path = test_dir / filename
                            if file_path.is_file():
                                zf.writestr(arcname, file_path.read_bytes())
                                included.append(arcname)
                            else:
                                missing.append(arcname)

            readme_lines = [
                f"RuleReveal result package: {result_id}",
                f"Run: {config.get('run_id', 'unknown')} | Domain: {config.get('domain')} | "
                f"Deployment: {config.get('deployment_condition')}",
                f"Distance: {config.get('distance_type')} | Mode: {config.get('mode')} | "
                f"Requested maximum budget: {config.get('budget_max')} | Seed: {config.get('seed')}",
                "",
                "Identity chain included in this package (never a silently-chosen \"latest\" -- only what was",
                "explicitly active in the dashboard at download time):",
            ]
            for key, value in identity_chain.items():
                readme_lines.append(f"  - {key}: {value}")
            if "calibration_analysis_id" not in identity_chain:
                readme_lines.append("  - (no calibration analysis was active/specified -- calibration/threshold/test not included)")
            elif "frozen_threshold_id" not in identity_chain:
                readme_lines.append("  - (no frozen threshold was active/specified -- threshold/test not included)")
            elif "test_evaluation_id" not in identity_chain:
                readme_lines.append("  - (no test evaluation was active/specified -- test not included)")
            readme_lines += ["", "Included files:"]
            all_specs = {**_RESULT_FILE_SPECS, **{f"calibration/{k}": v for k, v in _CALIBRATION_FILE_SPECS.items()},
                         **{f"threshold/{k}": v for k, v in _THRESHOLD_FILE_SPECS.items()},
                         **{f"test/{k}": v for k, v in _TEST_EVALUATION_FILE_SPECS.items()}}
            for filename in included:
                label = all_specs.get(filename, ("", ""))[1]
                readme_lines.append(f"  - {filename}: {label}")
            if missing:
                readme_lines += [
                    "",
                    "Not included (not computed for this result -- e.g. an older result predating a field, "
                    "an optional analysis with no suitable data for this run, or simply not part of the "
                    "identity chain specified above):",
                ]
                for filename in missing:
                    label = all_specs.get(filename, ("", ""))[1]
                    readme_lines.append(f"  - {filename}: {label}")
            readme_lines += [
                "",
                "Chart image files (budget curve, calibration novelty distribution, calibration risk-coverage) "
                "are NOT bundled in this package -- use the \"Download chart\" (SVG/PNG) buttons next to each "
                "chart in the dashboard, which export the exact chart rendered on screen for this same result.",
            ]
            zf.writestr("README.txt", "\n".join(readme_lines))
            zf.writestr(
                "contents.json",
                json.dumps(
                    {"result_id": result_id, "identity_chain": identity_chain, "included": included, "not_included": missing},
                    indent=2, sort_keys=True,
                ),
            )
        safe_stub = result_id.replace("/", "-")
        return Response(
            content=buffer.getvalue(), media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{safe_stub}-result-package.zip"'},
        )

    @app.get("/api/results/{result_id:path}")
    def get_result(result_id: str):
        result_dir = _safe_result_dir(result_id)
        config = json.loads((result_dir / "config.json").read_text(encoding="utf-8"))
        method_summary = pd.read_csv(result_dir / "method_summary.csv").to_dict("records")
        runtime_path = result_dir / "runtime.json"
        memory_path = result_dir / "memory.json"
        provenance_path = result_dir / "provenance.json"
        source_snapshot_path = result_dir / "source_snapshot.txt"
        runtime = json.loads(runtime_path.read_text(encoding="utf-8")) if runtime_path.exists() else None
        memory = json.loads(memory_path.read_text(encoding="utf-8")) if memory_path.exists() else None
        provenance = json.loads(provenance_path.read_text(encoding="utf-8")) if provenance_path.exists() else None
        result_source_snapshot = None
        if source_snapshot_path.exists():
            result_source_snapshot = source_snapshot_path.read_text(encoding="utf-8").strip() or None
        # A result dir computed before the source-snapshot change may carry
        # only a legacy git_commit.txt. Its value is a publicly resolvable
        # repository commit id, so it is deliberately NEVER surfaced: the
        # field simply reads as absent for such results.

        # Matrix data-source provenance ("demo_synthetic" vs. an externally
        # supplied bundle): read from the SNAPSHOT this result's own
        # config.json recorded at compute time (rulereveal.j6.run_experiment's
        # matrix_provenance_snapshot) -- never by re-reading the matrix
        # manifest live. A later external upload replacing an earlier demo
        # bundle for the same run_id/domain must never retroactively
        # relabel an already-computed historical result; only a snapshot
        # frozen at compute time can guarantee that. Falls back to a live
        # read, clearly best-effort, only for a result computed before this
        # snapshot field existed (analysis_implementation_version < 2).
        snapshot = config.get("matrix_provenance_snapshot")
        if snapshot is not None:
            matrix_data_source = snapshot.get("data_source")
            data_source_by_split = snapshot.get("data_source_by_split")
        else:
            matrix_data_source = None
            data_source_by_split = None
            matrix_run_dir = config.get("matrix_run_dir")
            if matrix_run_dir:
                manifest_path = Path(matrix_run_dir) / "manifest.json"
                if manifest_path.exists():
                    try:
                        live_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                        matrix_data_source = live_manifest.get("data_source")
                        data_source_by_split = live_manifest.get("data_source_by_split")
                    except json.JSONDecodeError:
                        pass

        return {
            "config": _sanitize_config(config), "method_summary": method_summary, "runtime": runtime, "memory": memory,
            "provenance": provenance, "source_snapshot": result_source_snapshot, "matrix_data_source": matrix_data_source,
            "data_source_by_split": data_source_by_split,
            "matrix_provenance_is_snapshot": snapshot is not None,
            "source_data_status": _read_source_data_status(result_dir),
        }

    return app
