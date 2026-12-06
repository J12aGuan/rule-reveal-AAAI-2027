"""Readiness/dependency model for the three paper-deliverable bundles:
02_main_results, 03_robustness, 04_llm_case_study.

This is the ONE canonical place that maps "what does bundle X need" and
"is bundle X ready" -- both the API and the dashboard read from this
module's output, so there is never a second, manually-duplicated frontend
file/requirement list (see the paper-bundle spec's "single canonical
mapping" requirement).

Dependency edges (data, not enforcement logic -- enforcement happens in
evaluate_bundle_readiness/upstream_bundle_blocking_reasons below):

  02_main_results  -> valid, externally-sourced core matrices only.
  03_robustness    -> valid, externally-sourced core matrices + completed
                      reference analyses. Never depends on LLM calls.
  04_llm_case_study -> valid, externally-sourced core matrices + a READY
                      02_main_results bundle (frozen selected menus +
                      frozen primary abstention threshold) + independently
                      supplied LLM call outputs.

The "is the core matrix bundle valid" check reuses
rulereveal.matrix_upload.validate_staged_bundle unchanged -- the exact
same structural/cross-referential validation (canonical action IDs
against each menu's real item/job set, raw-vs-normalized regret
reconciliation against menu_summary.csv, agent-registry split integrity)
already used everywhere else in the app. This module adds only the
"and every split's data_source must be external" paper-eligibility gate
and the multi-bundle dependency/staleness bookkeeping -- it never
reimplements or relaxes what validate_staged_bundle already checks.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rulereveal.generators.common import sha256_of_file
from rulereveal.matrix_upload import no_bundle_checklist, validate_staged_bundle

BUNDLE_TYPES = ("core_matrices", "main_results", "robustness", "llm_case_study")

READINESS_READY = "ready"
READINESS_BLOCKED = "blocked"
READINESS_INCOMPLETE = "incomplete"
READINESS_STALE = "stale"
READINESS_STATES = (READINESS_READY, READINESS_BLOCKED, READINESS_INCOMPLETE, READINESS_STALE)

# Documentation-level dependency edges -- see module docstring. Not itself
# enforced here; enforcement lives in evaluate_bundle_readiness (the core-
# matrix gate) and upstream_bundle_blocking_reasons (the cross-bundle
# gate for 04 -> 02).
BUNDLE_DEPENDENCIES: dict[str, dict[str, Any]] = {
    "core_matrices": {
        "depends_on_bundles": [],
        "depends_on": ["a published, validated core matrix bundle of this track"],
    },
    "main_results": {
        "depends_on_bundles": [],
        "depends_on": ["valid, externally-sourced core matrices"],
    },
    "robustness": {
        "depends_on_bundles": [],
        "depends_on": ["valid, externally-sourced core matrices", "completed reference analyses"],
    },
    "llm_case_study": {
        "depends_on_bundles": ["main_results"],
        "depends_on": [
            "valid, externally-sourced core matrices",
            "a ready 02_main_results bundle (frozen selected menus + frozen primary abstention threshold)",
            "independently supplied LLM call outputs",
        ],
    },
}


# External sourcing is an OFFICIAL-ONLY gate. The Demo track deliberately
# accepts any structurally valid published Demo Core bundle (see
# evaluate_demo_bundle_readiness' docstring), so describing a Demo
# dependency as "externally-sourced core matrices" states a requirement the
# Demo track does not have and never enforces -- it reads as a blocker the
# user cannot clear. Demo cards therefore describe the same dependency in
# the terms the Demo track actually applies.
_DEMO_DEPENDENCY_REWRITES = {
    "valid, externally-sourced core matrices": "valid published Demo Core matrices",
}


def demo_depends_on(bundle_type: str) -> list[str]:
    """BUNDLE_DEPENDENCIES[bundle_type]["depends_on"], restated for the Demo
    track. Only the Official-only external-sourcing phrasing is rewritten;
    every other dependency is identical across tracks."""
    return [
        _DEMO_DEPENDENCY_REWRITES.get(dep, dep)
        for dep in BUNDLE_DEPENDENCIES[bundle_type]["depends_on"]
    ]


@dataclass(frozen=True)
class RequiredComponent:
    """One bundle-specific required input/component, evaluated by the
    caller (e.g. rulereveal.main_results_bundle) against already-computed,
    already-saved artifacts -- this module never computes these itself,
    since it must stay agnostic to any one bundle's internal pipeline.
    """

    name: str
    present: bool
    detail: str = ""


def matrix_bundle_checksums(matrices_dir: Path) -> dict[str, str]:
    """sha256 for every file in a published matrices/<run_id>/ tree,
    keyed by path relative to matrices_dir -- the "matrix bundle
    checksums" every bundle manifest must record.
    """
    if not matrices_dir.is_dir():
        return {}
    return {
        p.relative_to(matrices_dir).as_posix(): sha256_of_file(p)
        for p in sorted(matrices_dir.rglob("*"))
        if p.is_file()
    }


def core_matrix_bundle_status(
    matrices_root: Path, run_id: str, menu_run_dir: Path, matrices_dir: Path | None = None,
) -> dict[str, Any]:
    """Is the published core matrix bundle valid AND paper-eligible?

    Reuses rulereveal.matrix_upload.validate_staged_bundle (the same full
    structural/cross-referential/provenance check used everywhere else in
    the app) against whatever is CURRENTLY published -- never a "staged"
    or "latest uploaded" copy, and never a guess. Adds the bundle's own
    content checksums and (if present) its recorded bundle_id.

    matrices_dir, when given, is the exact published-slot directory to check
    (used by the track-aware Demo/External readiness paths in
    rulereveal.published_slots); when None it defaults to the historical
    primary slot matrices_root/<run_id>.
    """
    if matrices_dir is None:
        matrices_dir = matrices_root / run_id
    if not matrices_dir.is_dir():
        checklist = no_bundle_checklist()
    else:
        checklist = validate_staged_bundle(matrices_dir, menu_run_dir)

    return {
        **checklist,
        "matrices_dir_exists": matrices_dir.is_dir(),
        "matrix_bundle_id": bundle_id_from_manifest(matrices_dir),
        "matrix_bundle_checksums": matrix_bundle_checksums(matrices_dir),
        "input_zip_sha256": input_zip_sha256_from_manifest(matrices_dir),
    }


def bundle_id_from_manifest(matrices_dir: Path) -> str | None:
    """Read the published bundle's own recorded bundle_id, if any --
    never derived or invented here (see rulereveal.matrix_upload.
    derive_bundle_id for the one place a missing bundle_id is ever
    computed, at publish time)."""
    import json

    manifest_path = matrices_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest.get("bundle_id")


def input_zip_sha256_from_manifest(matrices_dir: Path) -> str | None:
    """Read the published bundle's own recorded input_zip_sha256, if any --
    the SHA-256 of the exact ZIP bytes that were staged and published
    (see rulereveal.server's stage/publish endpoints, which capture this
    from the raw uploaded archive before it is ever extracted or deleted).

    Deliberately a SEPARATE concept from bundle_id/matrix_bundle_id
    (derive_bundle_id above): bundle_id is a content-derived identity that
    is stable across re-zipping (different compression, member order, or
    timestamps still yield the same bundle_id for identical file contents),
    while input_zip_sha256 is the literal checksum of the ingested archive
    bytes and changes with any of those. Never computed by re-zipping
    extracted files here -- only ever read back from what publish already
    recorded.
    """
    import json

    manifest_path = matrices_dir / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return manifest.get("input_zip_sha256")


def core_matrix_blocking_reasons(core_matrix_status: dict[str, Any]) -> list[str]:
    """Human-readable blocking reasons contributed by the core-matrix
    gate alone (never invented text -- built from the checklist's own
    fields).
    """
    reasons: list[str] = []
    if not core_matrix_status.get("matrices_dir_exists"):
        reasons.append("No matrix bundle is present for this run at all.")
        return reasons
    if not core_matrix_status.get("valid"):
        errors = core_matrix_status.get("bundle_errors") or ["the matrix bundle failed structural validation"]
        reasons.extend(f"Core matrix bundle invalid: {e}" for e in errors)
    if not core_matrix_status.get("final_paper_eligible"):
        reason = core_matrix_status.get("final_paper_ineligible_reason") or "matrices are not paper-eligible"
        reasons.append(f"Core matrix bundle is not paper-eligible: {reason}.")
    return reasons


def detect_core_matrix_staleness(recorded_checksums: dict[str, str], current_checksums: dict[str, str]) -> list[str]:
    """Compare a previously-built bundle's recorded matrix checksums
    against the currently-published matrix bundle's checksums.

    Returns human-readable mismatch descriptions (empty if unchanged). Any
    difference -- an added, removed, or modified file -- means the
    upstream matrix bundle changed since the paper bundle was built, so
    the paper bundle must be marked stale and regenerated, never served
    as-is (see the "never silently use the currently active, newest, or
    latest artifact" requirement).
    """
    if recorded_checksums == current_checksums:
        return []
    reasons = []
    added = sorted(set(current_checksums) - set(recorded_checksums))
    removed = sorted(set(recorded_checksums) - set(current_checksums))
    changed = sorted(
        p for p in (set(current_checksums) & set(recorded_checksums)) if current_checksums[p] != recorded_checksums[p]
    )
    if added:
        reasons.append(f"matrix bundle gained file(s) since this bundle was built: {added}")
    if removed:
        reasons.append(f"matrix bundle lost file(s) since this bundle was built: {removed}")
    if changed:
        reasons.append(f"matrix bundle file(s) changed since this bundle was built: {changed}")
    return reasons


def _split_required_components(required_components: list[RequiredComponent]) -> tuple[list[str], list[str], bool]:
    missing = [c for c in required_components if not c.present]
    completed = [c.name for c in required_components if c.present]
    missing_names_with_reason = [f"{c.name} ({c.detail})" if c.detail else c.name for c in missing]
    analysis_complete = not missing
    return completed, missing_names_with_reason, analysis_complete


def evaluate_bundle_readiness(
    *,
    bundle_type: str,
    core_matrix_status: dict[str, Any],
    required_components: list[RequiredComponent],
    upstream_blocking_reasons: list[str] | None = None,
    stale_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """Combine the core-matrix gate, this bundle's own required
    components, and (for 04) upstream-bundle blocking reasons into one
    OFFICIAL readiness decision. See evaluate_demo_bundle_readiness for the
    parallel Demo track, which allows non-external (demo/synthetic) core
    matrices and never gates on paper-eligibility.

    Precedence: an existing, previously-built bundle that is now stale
    (an upstream artifact changed) is reported "stale" even if every
    component still looks individually present, since a stale bundle must
    be regenerated before it can be trusted. Otherwise: core-matrix/
    upstream-bundle problems make the bundle "blocked" (no path forward
    without external action); missing bundle-specific components make it
    "incomplete" (the pipeline just hasn't been run/frozen yet); only when
    every gate passes and every component is present is it "ready".
    """
    if bundle_type not in BUNDLE_TYPES:
        raise ValueError(f"bundle_type must be one of {BUNDLE_TYPES}, got {bundle_type!r}")

    blocking_reasons: list[str] = []
    blocking_reasons.extend(core_matrix_blocking_reasons(core_matrix_status))
    blocking_reasons.extend(upstream_blocking_reasons or [])

    completed, missing_names_with_reason, analysis_complete = _split_required_components(required_components)

    if stale_reasons:
        readiness = READINESS_STALE
    elif blocking_reasons:
        readiness = READINESS_BLOCKED
    elif not analysis_complete:
        readiness = READINESS_INCOMPLETE
    else:
        readiness = READINESS_READY

    paper_eligible = bool(core_matrix_status.get("final_paper_eligible")) and readiness == READINESS_READY

    return {
        "bundle_type": bundle_type,
        "artifact_class": "official",
        "official_result": True,
        "readiness": readiness,
        "analysis_complete": analysis_complete,
        "paper_eligible": paper_eligible,
        "official_ready": readiness == READINESS_READY,
        "demo_ready": False,
        "stale": bool(stale_reasons),
        "required_inputs": BUNDLE_DEPENDENCIES[bundle_type]["depends_on"] + [c.name for c in required_components],
        "completed_components": completed,
        "missing_components": missing_names_with_reason,
        "blocking_reasons": blocking_reasons + list(stale_reasons or []),
        "depends_on_bundles": BUNDLE_DEPENDENCIES[bundle_type]["depends_on_bundles"],
    }


def evaluate_demo_bundle_readiness(
    *,
    bundle_type: str,
    demo_matrix_status: dict[str, Any],
    required_components: list[RequiredComponent],
    upstream_blocking_reasons: list[str] | None = None,
    stale_reasons: list[str] | None = None,
) -> dict[str, Any]:
    """The Demo-track counterpart to evaluate_bundle_readiness.

    Demo readiness allows ANY structurally valid core matrix bundle
    (demo_synthetic, hybrid, or even external -- data source never gates
    the Demo track) -- only STRUCTURAL validity (demo_matrix_status["valid"])
    is required, never final_paper_eligible/"externally sourced". The
    existence of demo input data alone is never sufficient: analysis_complete
    (every bundle-specific required_component present) must ALSO hold, same
    as the Official track -- this is what prevents "synthetic data merely
    existing" from being confused with "the demo workflow is done".

    demo_ready = analysis_complete AND demo_eligible AND not stale, mirroring
    official_ready = analysis_complete AND paper_eligible AND not stale.
    """
    if bundle_type not in BUNDLE_TYPES:
        raise ValueError(f"bundle_type must be one of {BUNDLE_TYPES}, got {bundle_type!r}")

    blocking_reasons: list[str] = []
    if not demo_matrix_status.get("matrices_dir_exists"):
        blocking_reasons.append("No core matrix bundle is present for this run at all -- even a demo bundle needs one.")
    elif not demo_matrix_status.get("valid"):
        errors = demo_matrix_status.get("bundle_errors") or ["the matrix bundle failed structural validation"]
        blocking_reasons.extend(f"Core matrix bundle invalid: {e}" for e in errors)
    blocking_reasons.extend(upstream_blocking_reasons or [])

    completed, missing_names_with_reason, analysis_complete = _split_required_components(required_components)

    if stale_reasons:
        readiness = READINESS_STALE
    elif blocking_reasons:
        readiness = READINESS_BLOCKED
    elif not analysis_complete:
        readiness = READINESS_INCOMPLETE
    else:
        readiness = READINESS_READY

    demo_eligible = bool(demo_matrix_status.get("matrices_dir_exists")) and bool(demo_matrix_status.get("valid"))

    return {
        "bundle_type": bundle_type,
        "artifact_class": "demo",
        "official_result": False,
        "readiness": readiness,
        "analysis_complete": analysis_complete,
        "paper_eligible": False,
        "official_ready": False,
        "demo_eligible": demo_eligible,
        "demo_ready": readiness == READINESS_READY,
        "stale": bool(stale_reasons),
        "required_inputs": demo_depends_on(bundle_type) + [c.name for c in required_components],
        "completed_components": completed,
        "missing_components": missing_names_with_reason,
        "blocking_reasons": blocking_reasons + list(stale_reasons or []),
        "depends_on_bundles": BUNDLE_DEPENDENCIES[bundle_type]["depends_on_bundles"],
    }


def upstream_bundle_blocking_reasons(upstream_bundle_type: str, upstream_readiness: dict[str, Any] | None) -> list[str]:
    """Blocking reasons a dependent bundle (currently only 04_llm_case_study,
    which depends on 02_main_results) inherits from an upstream bundle that
    is not itself ready.

    upstream_readiness is the OTHER bundle's own evaluate_bundle_readiness
    output, or None if it has never even been evaluated. Never infers
    "latest"/"probably fine" -- an unevaluated or not-ready upstream bundle
    always produces an explicit reason.
    """
    if upstream_readiness is None:
        return [f"Upstream bundle '{upstream_bundle_type}' has not been evaluated yet."]
    if upstream_readiness.get("readiness") != READINESS_READY:
        return [
            f"Upstream bundle '{upstream_bundle_type}' is not ready (status: "
            f"{upstream_readiness.get('readiness')}) -- frozen selected-menu/threshold identity is required first."
        ]
    return []
