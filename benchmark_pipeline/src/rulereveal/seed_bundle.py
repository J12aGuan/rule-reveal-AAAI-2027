"""One core Seed-package operation shared by the dashboard and the CLI.

The Seed package is the exact generated menu-bank run, zipped verbatim:
manifest.json plus every bank CSV the run's own manifest records (the same
file list run_catalog.verify_run_files checksums -- never a raw directory
walk), plus the post-generation validation PDF rendered from the run's own
saved manifest.

Persistence contract (rulereveal.artifact_store):

  * generate once -> publish the exact bytes to Seed/<run_id>/seed_package.zip
  * identical re-publish is an idempotent reuse
  * a different package for the same run id is a hard conflict
  * downloads serve the stored bytes; they never rebuild when a stored
    package exists (the PDF render is time-stamped, so a rebuild would
    produce different bytes -- persist-once is what makes download stable)
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

from rulereveal import run_catalog
from rulereveal.artifact_store import SEED_PACKAGE_FILENAME, ArtifactStore, PublishResult
from rulereveal.path_sanitizer import PathSanitizer
from rulereveal.pdf_report import render_postgeneration_pdf
from rulereveal.run_requirements import evaluate_run_requirements, profile_differs_from_defaults
from rulereveal.validation_profile_store import load_profile_overrides

# Fixed member timestamp: zip bytes must not vary with wall-clock time at
# build. (The PDF payload itself is rendered fresh and carries its own
# creation date; persist-once, serve-stored is what makes downloads stable.)
_ZIP_DATE_TIME = (2026, 1, 1, 0, 0, 0)


def requirements_with_freeze_eligibility(record: run_catalog.RunRecord, validation_profile_path: Path) -> tuple[dict, bool, dict]:
    """(active-profile result, freeze_eligible, custom_targets) -- the same
    evaluation the dashboard displays; freeze eligibility always reflects the
    confirmed default targets regardless of the active display profile."""
    overrides = load_profile_overrides(validation_profile_path)
    active_result = evaluate_run_requirements(record.run_dir, overrides)
    if not overrides:
        return active_result, active_result["valid"], {}
    default_result = evaluate_run_requirements(record.run_dir, None)
    custom_targets = profile_differs_from_defaults(active_result["profile"])
    return active_result, default_result["valid"], custom_targets


def build_official_seed_pdf(record: run_catalog.RunRecord, validation_profile_path: Path, sanitizer: PathSanitizer) -> bytes:
    result, freeze_eligible, custom_targets = requirements_with_freeze_eligibility(record, validation_profile_path)
    run_meta = {
        "run_id": record.run_id, "root_seed": record.root_seed, "full_config_hash": record.full_config_hash,
        "generator_version": record.generator_version, "run_schema_version": record.manifest.get("run_schema_version"),
        "run_status": record.manifest.get("run_status", "unknown"),
    }
    return render_postgeneration_pdf(
        sanitizer.sanitize_value(result), sanitizer.sanitize_value(run_meta),
        freeze_eligible=freeze_eligible, custom_targets=custom_targets,
    )


def build_seed_package_bytes(record: run_catalog.RunRecord, pdf_bytes: bytes) -> bytes:
    """Zip the run verbatim, manifest-driven, with deterministic member
    order and timestamps."""
    run_id = record.run_id
    members: list[tuple[str, bytes]] = [(f"{run_id}/manifest.json", (record.run_dir / "manifest.json").read_bytes())]
    rel_paths: list[str] = []
    for domain_banks in record.manifest["banks"].values():
        for bank_entry in domain_banks.values():
            rel_paths.extend(bank_entry["files"].values())
    for rel_path in sorted(set(rel_paths)):
        members.append((f"{run_id}/{rel_path}", (record.run_dir / rel_path).read_bytes()))
    members.append((f"{run_id}/postgeneration_validation.pdf", pdf_bytes))

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, data in members:
            info = zipfile.ZipInfo(name, date_time=_ZIP_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, data)
    return buffer.getvalue()


def persist_seed_package(
    store: ArtifactStore,
    record: run_catalog.RunRecord,
    validation_profile_path: Path,
    sanitizer: PathSanitizer,
) -> PublishResult:
    """The single generate-and-persist path. Reuses a stored package without
    rebuilding; otherwise builds once and publishes atomically."""
    existing = store.try_resolve("Seed", record.run_id, SEED_PACKAGE_FILENAME)
    if existing is not None:
        from rulereveal.artifact_store import sha256_file

        return PublishResult(path=existing, sha256=sha256_file(existing), reused=True)
    pdf_bytes = build_official_seed_pdf(record, validation_profile_path, sanitizer)
    zip_bytes = build_seed_package_bytes(record, pdf_bytes)
    return store.publish_bytes("Seed", record.run_id, SEED_PACKAGE_FILENAME, zip_bytes)
