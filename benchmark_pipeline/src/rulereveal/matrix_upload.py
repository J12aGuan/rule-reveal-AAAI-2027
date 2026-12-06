"""Safe ZIP bundle upload/staging/validation for the matrix producer's (or demo)
agent-matrix deliveries.

A bundle is never trusted directly: every archive member is checked
against a strict allow-list of expected paths (derived from the same
contract rulereveal.j2_data enforces -- never hardcoded separately in the
frontend), rejecting absolute paths, `..` traversal, symlinks, duplicate
members, oversized files, and executable-looking content, before a single
byte is written. Extraction always goes to an isolated staging directory
first; nothing is ever written directly into matrices_root. Publishing
(moving a staged, already-fully-validated bundle into place) is a
deliberately separate step -- see rulereveal.server's
/api/runs/{run_id}/matrix-upload/{stage,publish,discard} endpoints.

Validation reuses the exact same loader the matrix producer's real matrices (and demo
matrices) must pass -- rulereveal.j2_data.load_rule_reveal_data /
validate_rule_reveal_data -- never a second, separately-maintained
implementation of the data contract.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any, Callable

import pandas as pd

from rulereveal.j2_data import (
    REQUIRED_MATRIX_MANIFEST_KEYS,
    load_actions_csv,
    load_agent_registry_csv,
    load_evaluation_actions_csv,
    load_evaluation_deployment_regret_csv,
    load_heldout_predictions_csv,
    load_raw_regret_csv,
    load_reference_agents_csv,
    load_regret_csv,
    load_rule_reveal_data,
    validate_rule_reveal_data,
)
from rulereveal.schemas import BANKS, DOMAINS, SPLITS_FOR_PROVENANCE
from rulereveal.validation import ValidationError

# Re-exported from rulereveal.zip_staging (the shared, content-agnostic
# ZIP safety/staging module every bundle-upload flow uses) so existing
# imports of these names from rulereveal.matrix_upload keep working
# unchanged.
from rulereveal.zip_staging import (  # noqa: E402
    DEFAULT_STAGING_CLEANUP_MIN_AGE_SECONDS,
    MAX_ARCHIVE_MEMBERS,
    MAX_MEMBER_SIZE,
    MAX_TOTAL_BUNDLE_SIZE,
    BundleSecurityError,
    cleanup_abandoned_staging_dirs,
)
from rulereveal.zip_staging import stage_zip_bundle as _stage_zip_bundle


def required_bundle_paths() -> list[str]:
    """The 14 files currently required by the contract: reference_agents.csv
    + manifest.json + 6 actions.csv + 6 regret.csv."""
    paths = ["reference_agents.csv", "manifest.json"]
    for domain in DOMAINS:
        for bank in BANKS:
            paths.append(f"{domain}/{bank}/actions.csv")
            paths.append(f"{domain}/{bank}/regret.csv")
    return paths


def optional_bundle_paths() -> list[str]:
    """Optional companion files: shared agent_registry.csv and legacy
    heldout_predictions.csv, a per-bank raw_regret.csv, and (new)
    evaluation_actions.csv (candidate bank only, per domain) plus
    evaluation_deployment_regret.csv (per deployment bank, per domain) --
    calibration/test agents' own behavior. the matrix producer may initially deliver
    only reference agents; the rest can arrive later or come from demo
    fallback (see rulereveal.matrix_upload.compose_hybrid_bundle)."""
    paths = ["agent_registry.csv", "heldout_predictions.csv"]
    for domain in DOMAINS:
        for bank in BANKS:
            paths.append(f"{domain}/{bank}/raw_regret.csv")
        paths.append(f"{domain}/candidate/evaluation_actions.csv")
        for bank in ("matched_deployment", "shifted_deployment"):
            paths.append(f"{domain}/{bank}/evaluation_deployment_regret.csv")
    return paths


def stage_bundle(zip_path: str | Path, staging_dir: str | Path) -> Path:
    """Matrix-bundle-specific thin wrapper over rulereveal.zip_staging.
    stage_zip_bundle, using this contract's own required+optional path
    set as the expected-path allow-list. See that function for the full
    safety-check contract (BundleSecurityError on any traversal, symlink,
    duplicate, oversized, executable-looking, or unexpected-path member).
    """
    expected = set(required_bundle_paths()) | set(optional_bundle_paths())
    # Forward this module's own (re-exported, monkeypatch-able) size/count
    # limits explicitly -- never rely on zip_staging's own defaults, so a
    # caller patching rulereveal.matrix_upload.MAX_MEMBER_SIZE (etc.)
    # still takes effect exactly as it did before this function delegated
    # to the shared implementation.
    return _stage_zip_bundle(
        zip_path, staging_dir, expected,
        max_member_size=MAX_MEMBER_SIZE, max_total_size=MAX_TOTAL_BUNDLE_SIZE, max_members=MAX_ARCHIVE_MEMBERS,
    )


def _structural_check_one_file(path: str, full_path: Path) -> None:
    context = "/".join(path.split("/")[:-1]) or "top-level"
    if path == "reference_agents.csv":
        load_reference_agents_csv(full_path)
    elif path == "manifest.json":
        try:
            manifest = json.loads(full_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ValidationError(f"manifest.json is not valid JSON: {exc}") from exc
        missing = REQUIRED_MATRIX_MANIFEST_KEYS - manifest.keys()
        if missing:
            raise ValidationError(f"manifest.json is missing required keys: {sorted(missing)}")
    elif path == "agent_registry.csv":
        load_agent_registry_csv(full_path)
    elif path == "heldout_predictions.csv":
        load_heldout_predictions_csv(full_path)
    elif path.endswith("/actions.csv"):
        load_actions_csv(full_path, context)
    elif path.endswith("/regret.csv"):
        load_regret_csv(full_path, context)
    elif path.endswith("/raw_regret.csv"):
        load_raw_regret_csv(full_path, context)
    elif path.endswith("/evaluation_actions.csv"):
        load_evaluation_actions_csv(full_path, context)
    elif path.endswith("/evaluation_deployment_regret.csv"):
        load_evaluation_deployment_regret_csv(full_path, context)
    else:  # pragma: no cover -- guarded by the expected-paths allow-list in stage_bundle
        raise ValidationError(f"unrecognized bundle path {path!r}")


def _error_mentions_path(path: str, message: str) -> bool:
    if path in message:
        return True
    parts = path.split("/")
    if len(parts) == 3:
        return f"{parts[0]}/{parts[1]}" in message
    return False


def validate_staged_bundle(staged_dir: str | Path, menu_run_dir: str | Path) -> dict[str, Any]:
    """Full per-file checklist plus overall bundle validity, and a
    presentation-ready summary that keeps three separate concepts
    separate: whether the bundle is VALID, where its data came from
    (SOURCE), and whether it is eligible to be called a final-paper
    result -- these are never conflated into one label.

    Returns:
        {
            "valid": bool,
            "data_source": str | None,   # overall: "external" | "demo_synthetic" | "hybrid" | None
            "data_source_by_split": {"reference": ..., "calibration": ..., "test": ...} | None,
            "final_paper_eligible": bool,
            "final_paper_ineligible_reason": str | None,
            "split_composition": {split: {"present", "count", "source"}},
            "still_needed_from_producer": [str, ...],
            "files": [{"path", "required", "requirement", "source", "status", "reason", "details"}, ...],
            "bundle_errors": [str, ...],
            "provenance_by_split": {...},  # kept for backward compatibility
        }

    status is one of "missing", "invalid", "structurally_valid",
    "provenance_verified", "not_applicable" (legacy-only files that are
    absent -- never reported as a missing deliverable). A file only
    reaches "provenance_verified" once the *entire* bundle passes the same
    cross-referential validation (labels, ordering, canonical actions,
    run-ID/config-hash provenance) the matrix producer's real matrices and demo
    matrices are both held to -- rulereveal.j2_data.validate_rule_reveal_data,
    never a separate check.
    """
    staged_dir = Path(staged_dir)
    menu_run_dir = Path(menu_run_dir)
    required = required_bundle_paths()
    optional = optional_bundle_paths()

    files: dict[str, dict[str, Any]] = {}
    for path in required + optional:
        full_path = staged_dir / path
        if not full_path.exists():
            files[path] = {"path": path, "required": path in required, "status": "missing", "reason": None}
            continue
        try:
            _structural_check_one_file(path, full_path)
            files[path] = {"path": path, "required": path in required, "status": "structurally_valid", "reason": None}
        except ValidationError as exc:
            files[path] = {"path": path, "required": path in required, "status": "invalid", "reason": str(exc)}

    missing_required = [p for p in required if files[p]["status"] == "missing"]
    if missing_required:
        return _finalize_checklist(
            staged_dir, files, valid=False, data_source=None,
            bundle_errors=[f"missing required file(s): {missing_required}"],
        )

    invalid = [p for p in files if files[p]["status"] == "invalid"]
    if invalid:
        return _finalize_checklist(
            staged_dir, files, valid=False, data_source=None,
            bundle_errors=[f"structurally invalid file(s): {invalid}"],
        )

    try:
        data = load_rule_reveal_data(menu_run_dir, staged_dir)
        # verify_oracle_recompute=True: every chosen action must be a
        # genuinely feasible action for its exact menu, and its regret must
        # match an independent oracle recompute from this run's own
        # item/job/constraint data -- not merely reference real items/jobs
        # or be proportional to menu_summary.csv's bounds. This is the one
        # place a real or demo bundle actually earns "provenance_verified".
        validate_rule_reveal_data(data, verify_oracle_recompute=True)
    except ValidationError as exc:
        message = str(exc)
        for path in files:
            if files[path]["status"] != "missing" and _error_mentions_path(path, message):
                files[path] = {**files[path], "status": "invalid", "reason": message}
        return _finalize_checklist(staged_dir, files, valid=False, data_source=None, bundle_errors=[message])

    for path in files:
        if files[path]["status"] != "missing":
            files[path] = {**files[path], "status": "provenance_verified", "reason": None}

    data_source = None
    try:
        manifest = json.loads((staged_dir / "manifest.json").read_text(encoding="utf-8"))
        data_source = manifest.get("data_source")
    except json.JSONDecodeError:
        pass

    return _finalize_checklist(staged_dir, files, valid=True, data_source=data_source, bundle_errors=[])


# --- Checklist presentation: validation status / source / eligibility are -----
# --- always kept as three separate, never-conflated concepts. ----------------

_REQUIREMENT_REFERENCE = "required_for_reference"
_REQUIREMENT_CALIBRATION_TEST = "required_for_calibration_test"
_REQUIREMENT_OPTIONAL_RAW_REGRET = "optional_raw_regret"
_REQUIREMENT_LEGACY_ONLY = "legacy_only"


def _file_requirement(path: str) -> str:
    if path == "heldout_predictions.csv":
        return _REQUIREMENT_LEGACY_ONLY
    if path.endswith("/raw_regret.csv"):
        return _REQUIREMENT_OPTIONAL_RAW_REGRET
    if path.endswith("/evaluation_actions.csv") or path.endswith("/evaluation_deployment_regret.csv") or path == "agent_registry.csv":
        return _REQUIREMENT_CALIBRATION_TEST
    return _REQUIREMENT_REFERENCE  # reference_agents.csv, manifest.json, actions.csv, regret.csv


def _file_split_scope(path: str) -> str:
    """Which split(s) a file's data belongs to, for source attribution --
    "calibration_test" for the two evaluation files (which may mix rows
    from different sources for calibration vs. test within one physical
    file, in a hybrid bundle), "all" for agent_registry.csv (spans every
    split), "legacy" for heldout_predictions.csv (predates the split
    concept entirely), "reference" for everything else."""
    if path == "heldout_predictions.csv":
        return "legacy"
    if path.endswith("/evaluation_actions.csv") or path.endswith("/evaluation_deployment_regret.csv"):
        return "calibration_test"
    if path == "agent_registry.csv":
        return "all"
    return "reference"


def _data_source_by_split_from_manifest(staged_dir: Path, overall_data_source: str | None) -> dict[str, str] | None:
    manifest_path = staged_dir / "manifest.json"
    if not manifest_path.exists():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    by_split = manifest.get("data_source_by_split")
    if by_split:
        return dict(by_split)
    # Legacy/simple bundles (pre-hybrid) never recorded a per-split map --
    # every split present shares the one overall data_source.
    if overall_data_source:
        registry_path = staged_dir / "agent_registry.csv"
        if registry_path.exists():
            try:
                registry_df = pd.read_csv(registry_path)
                return {s: overall_data_source for s in SPLITS_FOR_PROVENANCE if (registry_df["split"] == s).any()}
            except (OSError, pd.errors.ParserError, KeyError):
                pass
        return {"reference": overall_data_source}
    return None


def _file_source_label(scope: str, status: str, data_source_by_split: dict[str, str] | None) -> str:
    if status == "missing":
        return "not_present"
    if scope == "legacy":
        return "legacy"
    if not data_source_by_split:
        return "unknown"
    if scope == "all":
        values = set(data_source_by_split.values())
        return next(iter(values)) if len(values) == 1 else "hybrid"
    if scope == "calibration_test":
        cal = data_source_by_split.get("calibration")
        test = data_source_by_split.get("test")
        if cal and test:
            return cal if cal == test else f"calibration: {cal}; test: {test}"
        return cal or test or "unknown"
    return data_source_by_split.get(scope, "unknown")


def _file_details(path: str, requirement: str, source: str, status: str, reason: str | None) -> str | None:
    if status == "invalid":
        return reason
    if requirement == _REQUIREMENT_LEGACY_ONLY:
        return "Legacy-only file; the matrix producer does not need to provide this for new runs. RuleReveal computes predictions from raw matrices."
    if status == "missing":
        if requirement == _REQUIREMENT_OPTIONAL_RAW_REGRET:
            return "Optional raw regret file -- regret.csv alone remains a complete, valid delivery."
        if requirement == _REQUIREMENT_CALIBRATION_TEST:
            return "Missing -- required for calibration/test analysis; provide via matrix upload or demo generation."
        return None
    if source == "demo_synthetic":
        return "Valid demo file; replace with external data for final-paper results."
    if source == "hybrid" or (isinstance(source, str) and source.startswith("calibration:")):
        return "Valid, composed from mixed sources; replace any demo-sourced split with external data for final-paper results."
    if requirement == _REQUIREMENT_OPTIONAL_RAW_REGRET:
        return "Optional raw regret file."
    return None


def _final_paper_eligibility(data_source_by_split: dict[str, str] | None, overall_valid: bool) -> tuple[bool, str | None]:
    if not overall_valid:
        return False, "bundle is not valid"
    if not data_source_by_split:
        return False, "no calibration/test agent data is present (reference-only bundle)"
    non_external = sorted(
        split for split in SPLITS_FOR_PROVENANCE if data_source_by_split.get(split) != "external"
    )
    if non_external:
        return False, f"the following split(s) are not externally sourced: {non_external}"
    return True, None


def _still_needed_from_producer(data_source_by_split: dict[str, str] | None) -> list[str]:
    if not data_source_by_split:
        return [f"{split} agents (no agent_registry.csv / evaluation data present)" for split in ("calibration", "test")]
    needed = []
    for split in SPLITS_FOR_PROVENANCE:
        source = data_source_by_split.get(split)
        if source != "external":
            needed.append(f"{split} agents (currently {source or 'not present'})")
    return needed


def no_bundle_checklist() -> dict[str, Any]:
    """The same enriched checklist shape as validate_staged_bundle's return,
    for the "no matrix bundle at all" case -- so callers (the Agent Data
    tab) never need a second, differently-shaped response to handle.
    """
    required = required_bundle_paths()
    optional = optional_bundle_paths()
    files: dict[str, dict[str, Any]] = {
        p: {"path": p, "required": p in required, "status": "missing", "reason": None} for p in required + optional
    }
    return _finalize_checklist(
        Path("."), files, valid=False, data_source=None, bundle_errors=["no matrix bundle is present for this run"],
    )


def _finalize_checklist(
    staged_dir: Path, files: dict[str, dict[str, Any]], valid: bool, data_source: str | None, bundle_errors: list[str],
) -> dict[str, Any]:
    data_source_by_split = _data_source_by_split_from_manifest(staged_dir, data_source) if valid else None

    enriched_files = []
    for path, entry in files.items():
        requirement = _file_requirement(path)
        scope = _file_split_scope(path)
        status = entry["status"]
        # A legacy-only file that is simply absent is "not_applicable" --
        # never presented as a missing deliverable the matrix producer owes us.
        if requirement == _REQUIREMENT_LEGACY_ONLY and status == "missing":
            status = "not_applicable"
        source = _file_source_label(scope, entry["status"], data_source_by_split)
        details = _file_details(path, requirement, source, status, entry.get("reason"))
        enriched_files.append({**entry, "status": status, "requirement": requirement, "source": source, "details": details})

    final_paper_eligible, ineligible_reason = _final_paper_eligibility(data_source_by_split, valid)
    provenance_by_split = _provenance_by_split(staged_dir) if valid else {
        s: {"present": False, "count": 0, "agent_ids": []} for s in SPLITS_FOR_PROVENANCE
    }
    split_composition = {
        split: {
            "present": provenance_by_split.get(split, {}).get("present", False),
            "count": provenance_by_split.get(split, {}).get("count", 0),
            "source": (data_source_by_split or {}).get(split, "not_present" if split != "reference" or not valid else data_source),
        }
        for split in SPLITS_FOR_PROVENANCE
    }

    return {
        "valid": valid,
        "data_source": data_source,
        "data_source_by_split": data_source_by_split,
        "final_paper_eligible": final_paper_eligible,
        "final_paper_ineligible_reason": ineligible_reason,
        "split_composition": split_composition,
        "still_needed_from_producer": _still_needed_from_producer(data_source_by_split),
        "files": enriched_files,
        "bundle_errors": bundle_errors,
        "provenance_by_split": provenance_by_split,
    }


def _provenance_by_split(staged_dir: Path) -> dict[str, dict[str, Any]]:
    """{split: {"present": bool, "count": int, "agent_ids": [...]}} for a
    validated bundle -- additive diagnostic info, never itself part of the
    pass/fail decision above."""
    registry_path = staged_dir / "agent_registry.csv"
    if not registry_path.exists():
        return {split: {"present": False, "count": 0, "agent_ids": []} for split in SPLITS_FOR_PROVENANCE}
    registry_df = pd.read_csv(registry_path)
    result = {}
    for split in SPLITS_FOR_PROVENANCE:
        agent_ids = sorted(registry_df.loc[registry_df["split"] == split, "agent_id"].unique().tolist())
        result[split] = {"present": bool(agent_ids), "count": len(agent_ids), "agent_ids": agent_ids}
    return result


# --- Hybrid bundle composition: external + demo fallback, per split ---------


def _reference_relative_paths() -> list[str]:
    paths = ["reference_agents.csv", "manifest.json"]
    for domain in DOMAINS:
        for bank in BANKS:
            paths.append(f"{domain}/{bank}/actions.csv")
            paths.append(f"{domain}/{bank}/regret.csv")
            paths.append(f"{domain}/{bank}/raw_regret.csv")
    return paths


def _evaluation_relative_paths() -> list[str]:
    paths = []
    for domain in DOMAINS:
        paths.append(f"{domain}/candidate/evaluation_actions.csv")
        for bank in ("matched_deployment", "shifted_deployment"):
            paths.append(f"{domain}/{bank}/evaluation_deployment_regret.csv")
    return paths


def _bundle_valid_splits(staged_dir: Path, menu_run_dir: Path) -> dict[str, bool]:
    """Which splits (reference/calibration/test) a staged bundle has
    complete, usable data for.

    Reference is valid only if the WHOLE bundle passes the same full
    structural + cross-referential validation used everywhere else
    (reference_agents.csv/actions.csv/regret.csv are required, so a bundle
    is reference-valid essentially all-or-nothing). Calibration/test are
    checked independently and more lightly (registry rows present + at
    least one domain's evaluation_actions.csv exists) so a bundle that
    supplies only reference data, or only calibration/test data, is still
    correctly recognized for whichever split it actually has.
    """
    try:
        reference_valid = validate_staged_bundle(staged_dir, menu_run_dir)["valid"]
    except Exception:
        reference_valid = False

    calibration_valid = False
    test_valid = False
    registry_path = staged_dir / "agent_registry.csv"
    if registry_path.exists():
        try:
            registry_df = pd.read_csv(registry_path)
            has_evaluation_files = any(
                (staged_dir / domain / "candidate" / "evaluation_actions.csv").exists() for domain in DOMAINS
            )
            calibration_valid = has_evaluation_files and bool((registry_df["split"] == "calibration").any())
            test_valid = has_evaluation_files and bool((registry_df["split"] == "test").any())
        except (OSError, pd.errors.ParserError, KeyError):
            pass

    return {"reference": reference_valid, "calibration": calibration_valid, "test": test_valid}


def _copy_reference_files(source_dir: Path, target_dir: Path) -> None:
    for rel in _reference_relative_paths():
        src = source_dir / rel
        if not src.exists():
            continue
        dst = target_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)


def _copy_evaluation_split_rows(source_dir: Path, target_dir: Path, split: str) -> None:
    """Copy only ONE split's rows out of evaluation_actions.csv /
    evaluation_deployment_regret.csv -- never the whole file, since two
    different sources may each own one split within the same physical file
    shape. Rows for other splits already copied into target_dir (from a
    different source) are preserved, never overwritten."""
    registry_df = pd.read_csv(source_dir / "agent_registry.csv")
    split_agent_ids = set(registry_df.loc[registry_df["split"] == split, "agent_id"])
    for rel in _evaluation_relative_paths():
        src = source_dir / rel
        if not src.exists():
            continue
        df = pd.read_csv(src)
        rows = df[df["agent_id"].isin(split_agent_ids)]
        if rows.empty:
            continue
        dst = target_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            existing = pd.read_csv(dst)
            combined = pd.concat([existing, rows], ignore_index=True).drop_duplicates(subset=["agent_id"])
            combined.to_csv(dst, index=False)
        else:
            rows.to_csv(dst, index=False)


def _count_registry_split(source_dir: Path, split: str) -> int:
    registry_df = pd.read_csv(source_dir / "agent_registry.csv")
    return int(registry_df.loc[registry_df["split"] == split, "agent_id"].nunique())


def _dir_content_checksum(source_dir: Path, relative_paths: list[str]) -> str:
    parts = {}
    for rel in relative_paths:
        p = source_dir / rel
        if p.exists():
            parts[rel] = hashlib.sha256(p.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("utf-8")).hexdigest()


def derive_bundle_id(staged_dir: str | Path, run_id: str, full_config_hash: str) -> str:
    """Derive a canonical, content-based bundle ID for an external upload
    whose own manifest.json carries `bundle_id: null` (or omits it).

    Used only at staging/publication time, on the server's own validated
    (already staged, never the original ZIP) copy of the bundle -- the
    original uploaded ZIP is never modified. Hashes the SHA-256 checksum of
    every real content file in the bundle (every file except manifest.json
    itself, which would be self-referential) together with run_id and
    full_config_hash, so:

      - identical validated contents for the same run/config always produce
        the same derived bundle_id (walking the same file set, hashing the
        same bytes, in a fixed sort order);
      - any changed file (added, removed, or modified) produces a different
        bundle_id;
      - the same file contents published under a different run_id or a
        different full_config_hash (a different generator config) also
        produce a different bundle_id, since a bundle is only ever
        meaningful in the context of the exact run it was validated
        against.

    This is the same identity convention rulereveal.demo_matrices and
    compose_hybrid_bundle's own bundle_id already document: a checksum over
    {run identity, content}, never merely a label -- see
    _dir_content_checksum (used there for the narrower per-split case) and
    rulereveal.demo_matrices.generate_demo_matrices's own bundle_id.
    """
    staged_dir = Path(staged_dir)
    file_checksums: dict[str, str] = {}
    for path in sorted(staged_dir.rglob("*")):
        if not path.is_file() or path.name == "manifest.json":
            continue
        rel = path.relative_to(staged_dir).as_posix()
        file_checksums[rel] = hashlib.sha256(path.read_bytes()).hexdigest()
    return derive_bundle_id_from_checksums(file_checksums, run_id, full_config_hash)


def derive_bundle_id_from_checksums(file_checksums: dict[str, str], run_id: str, full_config_hash: str) -> str:
    """The exact hashing formula behind derive_bundle_id, factored out so
    callers that already have a per-file checksum dict in hand (e.g. a
    staged bundle held in memory as ZIP entries, never written to disk)
    can derive the identical canonical bundle_id without re-reading files
    from a staged_dir -- there must be exactly one bundle_id formula for
    a given (run_id, full_config_hash, file contents) triple, never a
    second ad hoc one that can silently drift out of sync with this one.
    """
    payload = {"run_id": run_id, "full_config_hash": full_config_hash, "file_checksums": file_checksums}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


def compose_hybrid_bundle(
    menu_run_dir: str | Path,
    matrices_root: str | Path,
    run_id: str,
    external_staged_dir: str | Path | None,
    demo_generate: Callable[[tuple[str, ...], Path, str], dict],
    demo_fallback_enabled: bool = True,
) -> dict:
    """Compose ONE final matrices_root/<run_id>/-shaped tree from an
    external bundle (possibly None or partial) and demo fallback for
    genuinely-missing splits, per split.

    demo_generate(missing_splits, target_dir, run_id) must write a demo-only
    bundle for exactly those splits into target_dir (a thin wrapper around
    rulereveal.demo_matrices.generate_demo_matrices(..., splits=missing_splits,
    run_id=run_id) -- the target run_id is always passed explicitly, never
    inferred from target_dir's basename, since target_dir here is a
    temporary staging location, not the final published directory) and
    return its summary dict. Never mutates external_staged_dir -- this
    function only ever reads from it and writes to a new temp location,
    published atomically. Never merges demo and external agents within the
    same split.

    Returns {"status": "composed", "data_source_by_split", "hybrid_provenance",
    "bundle_id", "final_dir"} on success, or
    {"status": "incomplete_fallback_disabled", "missing_splits", "valid_splits"}
    if fallback is disabled and a split is genuinely missing -- an honest
    unavailable state, never an error.
    """
    menu_run_dir = Path(menu_run_dir)
    matrices_root = Path(matrices_root)
    external_staged_dir = Path(external_staged_dir) if external_staged_dir else None

    if external_staged_dir is not None:
        valid_splits = _bundle_valid_splits(external_staged_dir, menu_run_dir)
    else:
        valid_splits = {"reference": False, "calibration": False, "test": False}

    missing_splits = tuple(s for s in SPLITS_FOR_PROVENANCE if not valid_splits[s])
    if missing_splits and not demo_fallback_enabled:
        return {
            "status": "incomplete_fallback_disabled",
            "missing_splits": list(missing_splits),
            "valid_splits": dict(valid_splits),
        }

    # tmp_dir's own final path component must be run_id (never a ".tmp-"
    # prefixed name) -- validate_rule_reveal_data/validate_matrix_manifest
    # both check that the directory name matches manifest.json's run_id,
    # so pre-publish validation of the assembled tree must happen under
    # that exact name; it is the PARENT directory that is the temp/staging
    # location, never published directly.
    staging_root = matrices_root / f".tmp-compose-{run_id}"
    tmp_dir = staging_root / run_id
    demo_dir = matrices_root / f".tmp-{run_id}-demo"
    for d in (staging_root, demo_dir):
        if d.exists():
            shutil.rmtree(d)
    tmp_dir.mkdir(parents=True)

    try:
        if missing_splits:
            demo_generate(missing_splits, demo_dir, run_id)

        data_source_by_split: dict[str, str] = {}
        hybrid_provenance: dict[str, dict] = {}

        reference_source = external_staged_dir if valid_splits["reference"] else demo_dir
        reference_label = "external" if valid_splits["reference"] else "demo_synthetic"
        _copy_reference_files(reference_source, tmp_dir)
        data_source_by_split["reference"] = reference_label
        hybrid_provenance["reference"] = {
            "source": reference_label, "count": _count_registry_split(reference_source, "reference"),
            "source_checksum": _dir_content_checksum(reference_source, _reference_relative_paths()),
        }

        registry_frames = [
            pd.read_csv(reference_source / "agent_registry.csv").pipe(lambda d: d[d["split"] == "reference"])
        ]
        for split in ("calibration", "test"):
            source_dir = external_staged_dir if valid_splits[split] else demo_dir
            source_label = "external" if valid_splits[split] else "demo_synthetic"
            if not (source_dir / "agent_registry.csv").exists():
                continue
            _copy_evaluation_split_rows(source_dir, tmp_dir, split)
            reg = pd.read_csv(source_dir / "agent_registry.csv")
            reg = reg[reg["split"] == split]
            if reg.empty:
                continue
            registry_frames.append(reg)
            data_source_by_split[split] = source_label
            hybrid_provenance[split] = {
                "source": source_label, "count": _count_registry_split(source_dir, split),
                "source_checksum": _dir_content_checksum(source_dir, _evaluation_relative_paths()),
            }

        combined_registry = pd.concat(registry_frames, ignore_index=True)
        combined_registry.to_csv(tmp_dir / "agent_registry.csv", index=False)

        base_manifest = json.loads((reference_source / "manifest.json").read_text(encoding="utf-8"))
        distinct_sources = set(data_source_by_split.values())
        overall_source = next(iter(distinct_sources)) if len(distinct_sources) == 1 else "hybrid"
        bundle_id = hashlib.sha256(
            json.dumps({"run_id": run_id, "data_source_by_split": data_source_by_split}, sort_keys=True).encode("utf-8")
        ).hexdigest()
        manifest = {
            **base_manifest,
            "run_id": run_id,
            "data_source": overall_source,
            "data_source_by_split": data_source_by_split,
            "hybrid_provenance": hybrid_provenance,
            "bundle_id": bundle_id,
        }
        (tmp_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

        # Full validation of the assembled tree before it is ever published.
        check = validate_staged_bundle(tmp_dir, menu_run_dir)
        if not check["valid"]:
            raise ValidationError(f"composed hybrid bundle failed validation: {check['bundle_errors']}")

        final_dir = matrices_root / run_id
        if final_dir.exists():
            shutil.rmtree(final_dir)
        matrices_root.mkdir(parents=True, exist_ok=True)
        tmp_dir.rename(final_dir)
    finally:
        for d in (staging_root, demo_dir):
            if d.exists():
                shutil.rmtree(d)

    return {
        "status": "composed", "data_source_by_split": data_source_by_split,
        "hybrid_provenance": hybrid_provenance, "bundle_id": bundle_id, "final_dir": str(final_dir),
    }
