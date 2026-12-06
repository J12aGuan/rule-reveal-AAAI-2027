"""The official, selected-run-scoped pre-generation identity report.

Unlike rulereveal.generation_validation.validate_generation_config (which
checks a *proposed* seed against the repository's *current* configuration
files -- the Generate tab's draft check), this module validates a
specific, already-published run's own recorded identity fields against
each other, and against nothing else. It never reads configs/*.yaml (live
or historical), never reads a browser-supplied seed, and never
substitutes today's repository configuration for a run that may predate
it.

Two tiers of information, both sourced exclusively from this run's own
on-disk artifacts:

1. Identity checks -- always available, computed from manifest.json's own
   recorded fields (root_seed, full/short configuration hash, generator
   version, config_checksums presence). See evaluate_run_pregeneration_identity.

2. The detailed configuration checklist (ranges, parity, thresholds,
   coefficients) -- available only for runs generated after this feature
   existed, which additionally save (see
   rulereveal.generation_runner._generate_and_publish_run):
     - resolved_generation_config.json: the complete, normalized
       subset/scheduling configuration actually used.
     - pre_generation_validation.json: the exact
       validate_generation_config() output computed at generation time
       (the full detailed checklist).
     - pre_generation_validation.pdf: the rendered PDF of the same.
   manifest.json records each file's SHA-256 checksum in a
   "pregeneration_artifacts" entry; this module re-verifies every
   checksum against the file on disk before trusting (and ever
   presenting) their content -- a tampered or incomplete artifact bundle
   is reported as a failed integrity check, never partially or silently
   trusted. Older runs (e.g. a frozen run predating this feature) simply
   have no "pregeneration_artifacts" manifest entry; those are reported
   with the same honest "unavailable" warning as before, and are never
   modified to backfill one.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from rulereveal.generators.common import sha256_of_file
from rulereveal.run_identity import build_run_id

# Bump only if the shape of resolved_generation_config.json or
# pre_generation_validation.json ever changes -- independent of
# rulereveal.run_identity.RUN_SCHEMA_VERSION (the overall run/manifest
# structure), since these two evolve on their own schedule.
PREGENERATION_ARTIFACT_SCHEMA_VERSION = 1

RESOLVED_CONFIG_FILENAME = "resolved_generation_config.json"
DETAILED_VALIDATION_FILENAME = "pre_generation_validation.json"
DETAILED_VALIDATION_PDF_FILENAME = "pre_generation_validation.pdf"

_ARTIFACT_FILE_KEYS = {
    "resolved_config_json": RESOLVED_CONFIG_FILENAME,
    "validation_json": DETAILED_VALIDATION_FILENAME,
    "validation_pdf": DETAILED_VALIDATION_PDF_FILENAME,
}

_INTEGRITY_REQUIREMENT = "Saved pre-generation validation artifacts pass integrity verification"
_DETAILED_CHECKLIST_REQUIREMENT = "Detailed configuration checklist (ranges, parity, thresholds, coefficients)"


def _check(requirement: str, target: str, actual: str, status: str, explanation: str) -> dict:
    return {"requirement": requirement, "target": target, "actual": actual, "status": status, "explanation": explanation}


def build_pregeneration_artifacts_manifest_entry(run_dir: str | Path) -> dict[str, Any]:
    """Build the manifest["pregeneration_artifacts"] entry for the three
    files a run directory is expected to already contain at this point
    (see rulereveal.generation_runner._generate_and_publish_run, which
    writes them into its temp directory before calling this). Every
    checksum is computed fresh off disk -- the manifest never just trusts
    an in-memory string.
    """
    run_dir = Path(run_dir)
    checksums = {key: sha256_of_file(run_dir / rel_path) for key, rel_path in _ARTIFACT_FILE_KEYS.items()}
    return {
        "schema_version": PREGENERATION_ARTIFACT_SCHEMA_VERSION,
        "files": dict(_ARTIFACT_FILE_KEYS),
        "checksums": checksums,
    }


def _verify_pregeneration_artifacts(run_dir: Path, artifacts: dict[str, Any]) -> list[str]:
    """Return a list of problem descriptions (empty if every recorded file
    exists and its SHA-256 checksum matches the file on disk).
    """
    problems: list[str] = []
    files = artifacts.get("files") or {}
    checksums = artifacts.get("checksums") or {}
    for key, rel_path in files.items():
        file_path = run_dir / rel_path
        if not file_path.is_file():
            problems.append(f"{key} ({rel_path}) is missing")
            continue
        expected = checksums.get(key)
        actual = sha256_of_file(file_path)
        if expected != actual:
            problems.append(f"{key} ({rel_path}): recorded checksum does not match the file on disk")
    return problems


def load_verified_detailed_validation(run_dir: str | Path, manifest: dict[str, Any]) -> tuple[dict[str, Any] | None, list[dict]]:
    """Attempt to load this run's saved, checksum-verified detailed
    pre-generation validation (validate_generation_config's exact output,
    captured at generation time -- see
    rulereveal.generation_runner._generate_and_publish_run).

    Returns (detailed_validation_or_None, integrity_checks):
      - If manifest has no "pregeneration_artifacts" entry at all (an
        older/legacy run), returns (None, []) -- the caller adds the
        honest "unavailable" row itself.
      - If artifacts are recorded but any file is missing or its checksum
        doesn't match, returns (None, [<fail check>]) -- never partially
        trusts a tampered or incomplete bundle.
      - If every checksum matches but the JSON fails to parse, returns
        (None, [<fail check>]).
      - Otherwise returns (parsed_validation_dict, [<pass check>]).
    """
    artifacts = manifest.get("pregeneration_artifacts")
    if not artifacts:
        return None, []

    run_dir = Path(run_dir)
    problems = _verify_pregeneration_artifacts(run_dir, artifacts)
    if problems:
        return None, [_check(
            _INTEGRITY_REQUIREMENT, "recorded checksums match files on disk",
            f"{len(problems)} problem(s) found", "fail",
            "; ".join(problems) + " -- refusing to present a detailed checklist built from a possibly-tampered or incomplete artifact.",
        )]

    validation_path = run_dir / artifacts["files"]["validation_json"]
    try:
        detailed_validation = json.loads(validation_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, KeyError) as exc:
        return None, [_check(
            _INTEGRITY_REQUIREMENT, "recorded checksums match files on disk", "parse error", "fail",
            f"{DETAILED_VALIDATION_FILENAME} matched its recorded checksum but failed to load: {exc}",
        )]

    return detailed_validation, [_check(
        _INTEGRITY_REQUIREMENT, "recorded checksums match files on disk", "checksums match", "pass",
        "Every recorded pre-generation artifact file's SHA-256 checksum matches the file on disk.",
    )]


def evaluate_run_pregeneration_identity(manifest: dict[str, Any], run_dir: str | Path | None = None) -> dict[str, Any]:
    """Evaluate one already-published run's pre-generation identity, using
    only fields already recorded in `manifest` plus (if `run_dir` is
    given) this run's own saved, checksum-verified artifact files --
    never a live config file, never a client-supplied seed, never any
    path outside this run's own directory.

    Returns:
        {
            "valid": bool,
            "run_id", "root_seed", "full_config_hash", "short_config_hash",
            "generator_version", "run_schema_version", "run_status",
            "checks": [{"requirement", "target", "actual", "status", "explanation"}, ...],
            "detailed_checklist_available": bool,
            "detailed_validation": {...} | None,  # validate_generation_config-shaped, only if verified
        }
    """
    checks: list[dict] = []

    run_id = manifest.get("run_id")
    root_seed = manifest.get("root_seed")
    full_hash = manifest.get("full_config_hash")
    short_hash = manifest.get("short_config_hash")

    if isinstance(root_seed, int) and not isinstance(root_seed, bool) and isinstance(full_hash, str) and full_hash:
        predicted_run_id = build_run_id(root_seed, full_hash)
        match = predicted_run_id == run_id
        checks.append(_check(
            "Recorded run ID matches recorded seed and configuration hash", str(run_id), predicted_run_id,
            "pass" if match else "fail",
            "Recomputing seed_<seed>_cfg_<hash> from this run's own stored root_seed and full_config_hash "
            f"{'matches' if match else 'does NOT match'} its stored run_id -- an identity/integrity check over "
            "already-recorded fields, never a re-derivation from live configuration.",
        ))
    else:
        checks.append(_check(
            "Recorded run ID matches recorded seed and configuration hash", str(run_id), "unavailable", "fail",
            "manifest.json is missing a valid root_seed or full_config_hash -- identity cannot be verified.",
        ))

    if isinstance(short_hash, str) and isinstance(full_hash, str) and full_hash.startswith(short_hash) and short_hash:
        checks.append(_check(
            "Recorded short configuration hash is a prefix of the recorded full hash", "prefix", "prefix", "pass",
            "short_config_hash matches the leading characters of full_config_hash in the stored manifest.",
        ))
    else:
        checks.append(_check(
            "Recorded short configuration hash is a prefix of the recorded full hash", "prefix", "mismatch", "fail",
            "short_config_hash is not a prefix of full_config_hash in the stored manifest.",
        ))

    generator_version = manifest.get("generator_version")
    checks.append(_check(
        "Generator version is recorded", "recorded", generator_version or "not recorded",
        "pass" if generator_version else "fail",
        "manifest.json records the generator version used to produce this run.",
    ))

    config_checksums = manifest.get("config_checksums")
    if config_checksums:
        checks.append(_check(
            "Generation-config file checksums were recorded at generation time", "recorded",
            f"{len(config_checksums)} file(s) recorded", "pass",
            "manifest.json recorded a SHA-256 checksum of each generation-config file as it existed at "
            "generation time (shown by logical filename only, never a local filesystem path).",
        ))
    else:
        checks.append(_check(
            "Generation-config file checksums were recorded at generation time", "recorded", "not recorded", "warn",
            "This run's manifest.json does not include config_checksums (an older schema version, or a run "
            "generated before this field existed) -- generation-config file identity cannot be independently "
            "confirmed for this run.",
        ))

    # --- Detailed configuration checklist: only from a verified, saved artifact -----
    detailed_validation: dict[str, Any] | None = None
    has_artifacts_entry = bool(manifest.get("pregeneration_artifacts"))
    if run_dir is not None:
        detailed_validation, integrity_checks = load_verified_detailed_validation(run_dir, manifest)
        checks.extend(integrity_checks)

    if detailed_validation is not None:
        detailed_checks = detailed_validation.get("checks", [])
        checks.append(_check(
            _DETAILED_CHECKLIST_REQUIREMENT, "reconstructable from this run's own saved configuration",
            f"{len(detailed_checks)} check(s) recorded at generation time", "pass",
            "Loaded from this run's own saved pre_generation_validation.json, verified against its recorded "
            "SHA-256 checksum -- the exact detailed checklist produced when this run was generated. Never "
            "recomputed against the current repository configuration.",
        ))
    elif has_artifacts_entry and run_dir is None:
        # Artifacts are recorded, but this evaluation wasn't given the run
        # directory to verify them -- never presented as either available
        # or silently unavailable; explicitly note why.
        checks.append(_check(
            _DETAILED_CHECKLIST_REQUIREMENT, "reconstructable from this run's own saved configuration",
            "not verified in this context", "warn",
            "This run's manifest.json records saved pre-generation validation artifacts, but this evaluation "
            "was not given the run's own directory to checksum-verify them.",
        ))
    elif not has_artifacts_entry:
        # Deliberately honest: never substitutes today's repository
        # configuration for what this run actually used. See module
        # docstring -- this is the older/legacy-run path (e.g. a run
        # frozen before this feature existed, such as seed_2099).
        checks.append(_check(
            _DETAILED_CHECKLIST_REQUIREMENT, "reconstructable from this run's own saved configuration", "unavailable", "warn",
            "This run's manifest.json does not record saved pre-generation validation artifacts (an older run, "
            "generated before this feature existed). Reconstructing the detailed pre-generation checklist "
            "would require either this run's original YAML files (not preserved) or substituting today's "
            "repository configuration -- unsafe, since it may have changed since this run was generated. This "
            "report never makes that substitution; only the identity checks above were verified, entirely "
            "from this run's own stored manifest fields.",
        ))
    # else: artifacts were recorded but failed integrity verification --
    # the integrity-check row above already explains why the detailed
    # checklist isn't shown; a second, differently-worded "unavailable"
    # row here would be redundant.

    valid = all(c["status"] != "fail" for c in checks)
    return {
        "valid": valid,
        "run_id": run_id,
        "root_seed": root_seed,
        "full_config_hash": full_hash,
        "short_config_hash": short_hash,
        "generator_version": generator_version,
        "run_schema_version": manifest.get("run_schema_version"),
        "run_status": manifest.get("run_status", "unknown"),
        "checks": checks,
        "detailed_checklist_available": detailed_validation is not None,
        "detailed_validation": detailed_validation,
    }
