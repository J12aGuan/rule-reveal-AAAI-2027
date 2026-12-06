#!/usr/bin/env python3
"""One-time legacy migration/audit: build the four-category live store from a
legacy artifact source (Seed zip + combined Input bundles).

This is the ONLY code allowed to read the legacy migration source; normal
runtime never touches it. It constructs:

    Seed/<run_id>/seed_package.zip           deterministic repack of the legacy
                                             Seed payload (member bytes verbatim)
    Generated_Input/<run_id>/01_core_matrices.zip    legacy core bundle, member
                                             bytes verbatim (manifest.json is the
                                             single exception: the public-resolvable
                                             code_commit field is removed)
    Generated_Input/<run_id>/03_deployed_algorithm.zip   same treatment
    Generated_Input/<run_id>/04_llm_derived.zip      \\  the combined legacy LLM
    Collected_Input/<run_id>/04_llm_collection.zip   /  bundle split by the audited
                                             classification (rulereveal.llm_split),
                                             member bytes verbatim, with lineage and
                                             a declared dependency checksum binding
                                             the pair

Output bundles are NOT migrated: they must be regenerated through the normal
pipeline (the legacy Outputs serve only as comparison oracles).

Every published artifact is written through the store contract (atomic,
idempotent on identical bytes, fail-closed on conflict, no force option). A
machine-readable migration report with per-member lineage (legacy source
SHA-256 -> new member SHA-256) is written to --report.

Usage:
    python3 scripts/migrate_legacy_inputs.py \\
        --legacy-source /path/to/legacy_reference_artifacts_source \\
        --artifact-root /path/to/reference_artifacts \\
        --run-id seed_2099_cfg_8f11d6007bac \\
        --report /path/to/migration_report.json
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from rulereveal.artifact_store import (  # noqa: E402
    COLLECTED_LLM_FILENAME,
    GENERATED_CORE_FILENAME,
    GENERATED_DEPLOYED_FILENAME,
    GENERATED_LLM_FILENAME,
    SEED_PACKAGE_FILENAME,
    ArtifactStore,
    sha256_bytes,
    sha256_file,
    validate_run_id,
)
from rulereveal.llm_split import split_combined_llm_bundle  # noqa: E402
from rulereveal.official_artifacts import _safe_member_relpath  # noqa: E402

_ZIP_DATE_TIME = (2026, 1, 1, 0, 0, 0)

# The only manifest fields the migration removes: a legacy code_commit is a
# publicly resolvable development-repository commit id and never belongs in
# submission-facing artifacts; a legacy source_snapshot (the anonymous
# checksum that replaced it) is stripped too so migrated Input manifests stay
# fully anonymous under either key name. No scientific member is ever altered.
STRIPPED_MANIFEST_KEYS = ("code_commit", "source_snapshot")


def _read_zip_members(zip_path: Path) -> dict[str, bytes]:
    members: dict[str, bytes] = {}
    with zipfile.ZipFile(zip_path) as zf:
        for zi in zf.infolist():
            if zi.is_dir():
                continue
            rel = _safe_member_relpath(zi.filename)
            if not rel or rel.startswith("__MACOSX") or rel.rsplit("/", 1)[-1] == ".DS_Store":
                continue
            members[rel] = zf.read(zi)
    return members


def _zip_deterministic(members: list[tuple[str, bytes]]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, data in members:
            zi = zipfile.ZipInfo(name, date_time=_ZIP_DATE_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, data)
    return buf.getvalue()


def migrate_seed(legacy_zip: Path, run_id: str) -> tuple[bytes, dict]:
    """Deterministic repack of the legacy Seed payload: manifest first, bank
    files in sorted order, validation PDF last -- the canonical
    seed_package.zip member order. Member bytes are copied verbatim."""
    raw = _read_zip_members(legacy_zip)
    # Legacy zips may wrap the payload in a <run_id>/ directory already.
    payload: dict[str, bytes] = {}
    for name, data in raw.items():
        parts = name.split("/")
        if parts[0] == run_id:
            parts = parts[1:]
        if not parts:
            continue
        payload["/".join(parts)] = data
    if "manifest.json" not in payload:
        raise SystemExit(f"legacy Seed zip has no manifest.json (members e.g. {sorted(payload)[:3]})")
    manifest = json.loads(payload["manifest.json"].decode("utf-8"))
    if manifest.get("run_id") != run_id:
        raise SystemExit(f"legacy Seed manifest names run {manifest.get('run_id')!r}, not {run_id!r}")
    rel_paths: list[str] = []
    for domain_banks in manifest["banks"].values():
        for bank_entry in domain_banks.values():
            rel_paths.extend(bank_entry["files"].values())
    missing = [p for p in rel_paths if p not in payload]
    if missing:
        raise SystemExit(f"legacy Seed zip is missing {len(missing)} bank files, e.g. {missing[:3]}")
    ordered: list[tuple[str, bytes]] = [(f"{run_id}/manifest.json", payload["manifest.json"])]
    for rel in sorted(set(rel_paths)):
        ordered.append((f"{run_id}/{rel}", payload[rel]))
    if "postgeneration_validation.pdf" in payload:
        ordered.append((f"{run_id}/postgeneration_validation.pdf", payload["postgeneration_validation.pdf"]))
    lineage = {
        "legacy_zip_sha256": sha256_file(legacy_zip),
        "member_sha256": {name: sha256_bytes(data) for name, data in ordered},
        "members_byte_preserved": True,
        "transformation": "deterministic repack only (canonical member order/timestamps); payload bytes verbatim",
    }
    return _zip_deterministic(ordered), lineage


def migrate_generated_bundle(legacy_zip: Path, run_id: str) -> tuple[bytes, dict]:
    """Legacy core/deployed bundle -> Generated_Input package: every member
    byte-preserved; the manifest's public-resolvable code_commit field (when
    present) is removed and the removal is recorded in lineage."""
    members = _read_zip_members(legacy_zip)
    transformation = "none (member bytes verbatim; deterministic repack)"
    if "manifest.json" in members:
        manifest = json.loads(members["manifest.json"].decode("utf-8"))
        if manifest.get("run_id") not in (None, run_id):
            raise SystemExit(f"{legacy_zip.name} manifest names run {manifest.get('run_id')!r}, not {run_id!r}")
        stripped = [k for k in STRIPPED_MANIFEST_KEYS if k in manifest]
        if stripped:
            for key in stripped:
                del manifest[key]
            members["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
            transformation = (
                f"manifest.json only: removed public-resolvable field(s) {stripped}; all other members verbatim"
            )
    ordered = sorted(members.items())
    lineage = {
        "legacy_zip_sha256": sha256_file(legacy_zip),
        "member_sha256": {name: sha256_bytes(data) for name, data in ordered},
        "transformation": transformation,
    }
    return _zip_deterministic(ordered), lineage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--legacy-source", type=Path, required=True)
    parser.add_argument("--artifact-root", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()

    run_id = validate_run_id(args.run_id)
    legacy = args.legacy_source
    store = ArtifactStore(args.artifact_root)
    report: dict = {"run_id": run_id, "legacy_source": str(legacy), "artifacts": {}}

    seed_zip = legacy / "Seed" / f"{run_id}.zip"
    core_zip = legacy / "Input" / f"01_core_matrices_{run_id.split('_cfg_')[0].replace('seed_', 'seed')}_REPACKAGED.zip"
    # Resolve legacy Input bundles by prefix, tolerant of naming variants.
    def _find_input(prefix: str) -> Path:
        candidates = sorted((legacy / "Input").glob(f"{prefix}*.zip"))
        if len(candidates) != 1:
            raise SystemExit(f"expected exactly one legacy Input bundle matching {prefix}*.zip, found {candidates}")
        return candidates[0]

    core_zip = _find_input("01_")
    deployed_zip = _find_input("03_")
    llm_zip = _find_input("04_")
    if not seed_zip.is_file():
        seeds = sorted((legacy / "Seed").glob("*.zip"))
        if len(seeds) != 1:
            raise SystemExit(f"expected exactly one legacy Seed zip, found {seeds}")
        seed_zip = seeds[0]

    seed_bytes, seed_lineage = migrate_seed(seed_zip, run_id)
    result = store.publish_bytes("Seed", run_id, SEED_PACKAGE_FILENAME, seed_bytes)
    report["artifacts"][f"Seed/{SEED_PACKAGE_FILENAME}"] = {
        "sha256": result.sha256, "reused": result.reused, "lineage": seed_lineage,
    }
    print(f"Seed: {'reused' if result.reused else 'published'} {result.path} ({result.sha256})")

    for legacy_path, filename in ((core_zip, GENERATED_CORE_FILENAME), (deployed_zip, GENERATED_DEPLOYED_FILENAME)):
        data, lineage = migrate_generated_bundle(legacy_path, run_id)
        result = store.publish_bytes("Generated_Input", run_id, filename, data)
        report["artifacts"][f"Generated_Input/{filename}"] = {
            "sha256": result.sha256, "reused": result.reused, "lineage": lineage,
        }
        print(f"Generated_Input/{filename}: {'reused' if result.reused else 'published'} ({result.sha256})")

    split = split_combined_llm_bundle(llm_zip, run_id=run_id, legacy_source_sha256=sha256_file(llm_zip))
    result = store.publish_bytes("Collected_Input", run_id, COLLECTED_LLM_FILENAME, split["collection_zip"])
    report["artifacts"][f"Collected_Input/{COLLECTED_LLM_FILENAME}"] = {
        "sha256": result.sha256, "reused": result.reused,
        "lineage": split["collection_manifest"]["lineage"],
    }
    print(f"Collected_Input/{COLLECTED_LLM_FILENAME}: {'reused' if result.reused else 'published'} ({result.sha256})")
    result = store.publish_bytes("Generated_Input", run_id, GENERATED_LLM_FILENAME, split["derived_zip"])
    report["artifacts"][f"Generated_Input/{GENERATED_LLM_FILENAME}"] = {
        "sha256": result.sha256, "reused": result.reused,
        "lineage": split["derived_manifest"]["lineage"],
        "collected_input_dependencies": split["derived_manifest"]["collected_input_dependencies"],
    }
    print(f"Generated_Input/{GENERATED_LLM_FILENAME}: {'reused' if result.reused else 'published'} ({result.sha256})")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    print(f"migration report: {args.report}")


if __name__ == "__main__":
    main()
