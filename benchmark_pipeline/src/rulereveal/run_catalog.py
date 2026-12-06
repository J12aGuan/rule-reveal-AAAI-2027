"""Run discovery, manifest/checksum verification, and catalog building.

A "catalog" is a small JSON index (data/generated/catalog.json or
previews/catalog.json) listing every *valid* run under runs/. This module
is the only place that walks the runs/ directory, reads manifest.json
files, verifies recorded checksums, and assembles those catalogs -- so
run-discovery logic never leaks into the subset/scheduling generators or
into the CLI scripts themselves.

Discovery is manifest-driven, not directory-name-driven: a directory only
becomes a catalog entry if its manifest.json parses, is internally
consistent with its own directory name, and every file it records exists
on disk with a matching SHA-256 checksum. Anything else (temp directories,
half-written runs, hand-edited or corrupted runs) is silently excluded from
the catalog -- callers that need a hard failure for a *specific* run they
were asked to reuse (scripts/generate_menu_banks.py without --force) call
load_and_validate_run_manifest directly instead of discover_runs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from rulereveal.generators.common import sha256_of_file
from rulereveal.run_identity import is_valid_run_id, parse_run_id
from rulereveal.validation import ValidationError
from rulereveal.visualization import PREVIEW_SPECS

CATALOG_VERSION = 1

REQUIRED_MANIFEST_KEYS = {
    "run_id",
    "root_seed",
    "full_config_hash",
    "short_config_hash",
    "generator_version",
    "run_schema_version",
    "generation_timestamp",
    "banks",
}


@dataclass(frozen=True)
class RunRecord:
    """One validated run: identity fields plus its parsed manifest."""

    run_id: str
    root_seed: int
    full_config_hash: str
    short_config_hash: str
    generator_version: str
    generation_timestamp: str
    run_dir: Path
    manifest: dict


def verify_run_files(run_dir: Path, manifest: dict) -> None:
    """Verify every CSV file a manifest records exists and matches its checksum.

    Naming-agnostic (does not check the manifest's run_id against run_dir's
    name), so it can validate a not-yet-published temporary directory before
    an atomic rename, as well as a fully published run.
    """
    for domain_banks in manifest["banks"].values():
        for bank_entry in domain_banks.values():
            for file_key, rel_path in bank_entry["files"].items():
                file_path = run_dir / rel_path
                if not file_path.exists():
                    raise ValidationError(f"Missing recorded file in {run_dir}: {rel_path}")
                expected_checksum = bank_entry["checksums"][file_key]
                actual_checksum = sha256_of_file(file_path)
                if actual_checksum != expected_checksum:
                    raise ValidationError(
                        f"Checksum mismatch in {run_dir} for {rel_path}: "
                        f"manifest says {expected_checksum}, file is actually {actual_checksum}"
                    )


def load_and_validate_run_manifest(run_dir: Path) -> RunRecord:
    """Load one run's manifest.json and verify it against the files on disk.

    Checks: the manifest exists and parses as JSON; it has every required
    identity field; its run_id matches the directory name; its root_seed
    and short_config_hash match what the run_id itself encodes; its
    short_config_hash is a genuine prefix of its full_config_hash; every
    CSV file it records exists; and every recorded SHA-256 checksum matches
    the file's actual current contents.

    Raises ValidationError with a specific, actionable message on the first
    problem found. Never repairs or ignores a mismatch.
    """
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.exists():
        raise ValidationError(f"Run directory {run_dir} has no manifest.json")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"Run directory {run_dir} has a corrupt manifest.json: {exc}") from exc

    missing_keys = REQUIRED_MANIFEST_KEYS - manifest.keys()
    if missing_keys:
        raise ValidationError(f"manifest.json in {run_dir} is missing keys: {sorted(missing_keys)}")

    run_id = manifest["run_id"]
    if run_id != run_dir.name:
        raise ValidationError(
            f"manifest.json run_id {run_id!r} does not match its directory name {run_dir.name!r}"
        )

    try:
        expected_seed, expected_short_hash = parse_run_id(run_id)
    except ValueError as exc:
        raise ValidationError(f"manifest.json in {run_dir} has an invalid run_id: {exc}") from exc

    if manifest["root_seed"] != expected_seed:
        raise ValidationError(
            f"manifest.json root_seed {manifest['root_seed']!r} does not match run_id {run_id!r} in {run_dir}"
        )
    if manifest["short_config_hash"] != expected_short_hash:
        raise ValidationError(
            f"manifest.json short_config_hash {manifest['short_config_hash']!r} "
            f"does not match run_id {run_id!r} in {run_dir}"
        )
    if manifest["full_config_hash"][: len(expected_short_hash)] != manifest["short_config_hash"]:
        raise ValidationError(f"manifest.json short_config_hash is not a prefix of full_config_hash in {run_dir}")

    verify_run_files(run_dir, manifest)

    return RunRecord(
        run_id=run_id,
        root_seed=manifest["root_seed"],
        full_config_hash=manifest["full_config_hash"],
        short_config_hash=manifest["short_config_hash"],
        generator_version=manifest["generator_version"],
        generation_timestamp=manifest["generation_timestamp"],
        run_dir=run_dir,
        manifest=manifest,
    )


def sort_records(records: list[RunRecord]) -> list[RunRecord]:
    """Sort run records deterministically: root seed, then config hash, then run ID."""
    return sorted(records, key=lambda r: (r.root_seed, r.short_config_hash, r.run_id))


def describe_existing_run(run_id: str, expected_full_config_hash: str, runs_root: Path) -> dict:
    """Describe whatever (if anything) already exists at runs_root/run_id.

    This is deliberately separate from configuration validity: a
    deterministic run ID matching an already-published run is the expected,
    correct outcome of generating the same seed against the same
    configuration again -- never itself a configuration error. Callers
    (generation_validation.validate_generation_config, the dashboard's
    Generate tab, the /api/generate-run endpoint) use this to decide how to
    present or gate generation, independently of the config-validity
    checklist.

    Returns one of five statuses:
      - "none": no directory exists at this run ID -- generation would
        create a brand-new run.
      - "valid_identical": a directory exists, its manifest/checksums are
        valid, and its full_config_hash matches -- this really is the same
        run; generating again would just reuse it, writing nothing new.
      - "frozen_identical": same as "valid_identical", but the run is
        frozen -- protected from archiving; only reuse or a different seed
        are offered, never "archive and regenerate".
      - "hash_mismatch": a directory exists at this run ID and its manifest
        is internally valid, but its recorded full_config_hash does not
        match what this configuration actually computes -- a short-hash
        collision between two different configurations, never treated as
        the same run. Blocks generation; must be resolved by hand.
      - "corrupted": a directory exists at this run ID but its
        manifest/checksums do not validate at all. Blocks generation; must
        be resolved by hand (this function never repairs, deletes, or
        archives anything itself).
    """
    run_dir = Path(runs_root) / run_id
    if not run_dir.is_dir():
        return {
            "status": "none", "run_id": run_id, "run_dir": str(run_dir),
            "explanation": f"No run currently exists at {run_dir}.",
        }

    try:
        record = load_and_validate_run_manifest(run_dir)
    except ValidationError as exc:
        return {
            "status": "corrupted", "run_id": run_id, "run_dir": str(run_dir),
            "explanation": (
                f"A directory already exists at this run ID ({run_dir}), but its manifest or file "
                f"checksums do not validate: {exc} This must be resolved manually before generating -- "
                "nothing was deleted, archived, or overwritten."
            ),
        }

    if record.full_config_hash != expected_full_config_hash:
        return {
            "status": "hash_mismatch", "run_id": run_id, "run_dir": str(run_dir),
            "existing_full_config_hash": record.full_config_hash,
            "explanation": (
                f"A directory already exists at this run ID ({run_dir}), but its recorded full_config_hash "
                f"({record.full_config_hash}) does not match the hash this configuration actually computes "
                f"({expected_full_config_hash}). This is a short-hash collision between two different "
                "configurations and must never be treated as the same run. This must be resolved manually."
            ),
        }

    run_status = record.manifest.get("run_status", "unknown")
    frozen = run_status == "frozen"
    return {
        "status": "frozen_identical" if frozen else "valid_identical",
        "run_id": run_id, "run_dir": str(run_dir), "run_status": run_status,
        "root_seed": record.root_seed, "full_config_hash": record.full_config_hash,
        "generator_version": record.generator_version, "generation_timestamp": record.generation_timestamp,
        "explanation": (
            f"This seed and configuration reproduce an existing, valid{' and frozen' if frozen else ''} run "
            f"({run_id}). Generating again would simply reuse it -- nothing new would be written."
        ),
    }


def discover_runs(runs_root: Path) -> list[RunRecord]:
    """Discover every valid run directory under runs_root.

    A directory is only included if its name matches the run-ID pattern
    (this alone excludes temporary directories, which are always named with
    a leading dot) and its manifest fully validates via
    load_and_validate_run_manifest. Invalid or corrupted runs are silently
    skipped rather than raised, so one bad run never breaks catalog
    generation for the others. De-duplicates by run_id defensively.
    """
    if not runs_root.exists():
        return []

    records: dict[str, RunRecord] = {}
    for entry in sorted(runs_root.iterdir()):
        if not entry.is_dir() or not is_valid_run_id(entry.name):
            continue
        try:
            record = load_and_validate_run_manifest(entry)
        except ValidationError:
            continue
        records[record.run_id] = record

    return sort_records(list(records.values()))


def build_data_catalog(records: list[RunRecord]) -> dict:
    """Build the data/generated/catalog.json structure from validated records."""
    return {
        "catalog_version": CATALOG_VERSION,
        "runs": [
            {
                "run_id": r.run_id,
                "root_seed": r.root_seed,
                "full_config_hash": r.full_config_hash,
                "short_config_hash": r.short_config_hash,
                "generator_version": r.generator_version,
                "generation_timestamp": r.generation_timestamp,
                "manifest_path": f"runs/{r.run_id}/manifest.json",
            }
            for r in sort_records(records)
        ],
    }


def build_preview_catalog(records: list[RunRecord], preview_runs_root: Path) -> dict:
    """Build the previews/catalog.json structure.

    Only includes a run if all six of its preview HTML files currently
    exist under preview_runs_root/<run_id>/ -- a run generated with
    --skip-previews (or not yet previewed) simply does not appear here
    until its previews are generated, rather than appearing with broken
    links.
    """
    entries = []
    for r in sort_records(records):
        run_preview_dir = preview_runs_root / r.run_id
        files: dict[str, str] = {}
        complete = True
        for bank, domain, filename, _title, _subtitle in PREVIEW_SPECS:
            file_path = run_preview_dir / filename
            if not file_path.exists():
                complete = False
                break
            files[f"{bank}_{domain}"] = f"runs/{r.run_id}/{filename}"
        if not complete:
            continue
        entries.append(
            {
                "run_id": r.run_id,
                "root_seed": r.root_seed,
                "full_config_hash": r.full_config_hash,
                "short_config_hash": r.short_config_hash,
                "generator_version": r.generator_version,
                "generation_timestamp": r.generation_timestamp,
                "files": files,
            }
        )
    return {"catalog_version": CATALOG_VERSION, "runs": entries}


def write_catalog(catalog: dict, path: Path) -> None:
    """Write a catalog dict to disk as stable, human-readable JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(catalog, indent=2, sort_keys=True), encoding="utf-8")
