"""Split a legacy combined LLM case-study bundle into the two new-category
packages, with per-member lineage and dependency-checksum declarations.

The historical bundle 04 mixed two kinds of members:

  * externally observed evidence that cannot be recreated by rerunning
    offline code (raw/parsed API-call records, the collection protocol
    registry, and the collection provenance documents) -- Collected_Input;
  * data deterministically derived from that evidence (screening views,
    matrices, summaries) -- Generated_Input.

This module partitions the members by the audited classification below,
byte-preserving every member (no transformation is necessary), and builds
two deterministic ZIPs:

    Collected_Input/<run_id>/04_llm_collection.zip
    Generated_Input/<run_id>/04_llm_derived.zip

The derived package's manifest declares the exact collection archive it
belongs to (collected_input_dependencies), so the two can never be silently
mixed across runs or revisions. This is a migration of structure, not a
change to scientific content: member bytes are copied verbatim and each new
manifest records the SHA-256 lineage from every member to its legacy source.

Used by the one-time legacy migration tool (scripts/migrate_legacy_inputs.py)
and by the legacy-import path of the combined LLM upload endpoint. Normal
runtime code consumes only the split packages.
"""

from __future__ import annotations

import csv
import io
import json
import zipfile
from pathlib import Path

from rulereveal.artifact_store import COLLECTED_LLM_FILENAME, GENERATED_LLM_FILENAME, sha256_bytes

# Deterministic packaging: fixed timestamp, sorted member order.
_ZIP_DATE_TIME = (2026, 1, 1, 0, 0, 0)

# Externally observed evidence and original collection provenance. None of
# these can be recreated by rerunning offline code (see GAPS.md/INGESTION.md
# inside the bundle itself: raw reply text for the main collection was never
# retained, so even parsed_actions_LONG.csv is surviving primary evidence,
# not a regenerable derivative).
COLLECTED_MEMBERS = frozenset({
    "llm_responses.csv",
    "api_call_metadata.csv",
    "parsed_actions_LONG.csv",
    "provenance_calls.csv",
    "provenance_calls_extra.csv",
    "model_prompt_registry.csv",
    "GAPS.md",
    "INGESTION.md",
    "REPEAT_PASS_ADDENDUM.md",
})

# Deterministic derivatives of the collected evidence (+ the frozen Seed
# banks for the regret matrices).
DERIVED_MEMBERS = frozenset({
    "llm_repetitions.csv",
    "llm_repetition_stability.csv",
    "matrices/llm_agent_summary.csv",
    "matrices/registry_llm_subset.csv",
    "PROVENANCE_SUMMARY_2099.json",
    "PROVENANCE_SENSITIVITY_2099.json",
    *(
        f"matrices/llm/subset/{bank}/{name}.csv"
        for bank in ("candidate", "matched_deployment", "shifted_deployment")
        for name in ("actions", "raw_regret", "regret")
    ),
})

# The legacy combined manifest is packaging metadata: recorded in lineage,
# replaced by the two new manifests.
LEGACY_MANIFEST = "manifest.json"

# Manifest keys copied from the legacy combined manifest into the new
# manifests when present (scientific/protocol descriptors -- never
# public-resolvable provenance such as a legacy code_commit key, and not
# even a legacy manifest's own source_snapshot: only these listed keys
# are ever carried).
_CARRIED_IDENTITY_KEYS = ("run_id", "full_config_hash", "population_type", "domain")
_CARRIED_COLLECTION_KEYS = (
    "base_models_screened", "configurations_screened", "configurations_completed_screen",
    "configurations_completed_evaluation", "configurations_passed_consistency",
    "screen_menus", "screen_repetitions", "menus_per_final_agent", "total_recorded_calls",
    "parsed_actions_rows", "duplicate_resolution", "schema_gaps", "schema_gap_note",
    "providers", "provenance_pass", "repetition_files", "ingestion_mode", "read_first",
)


class LlmSplitError(RuntimeError):
    pass


def _read_members(source: Path | dict[str, bytes]) -> dict[str, bytes]:
    """Member name -> bytes from a combined bundle: a ZIP path, an extracted
    directory, or an in-memory mapping."""
    if isinstance(source, dict):
        return dict(source)
    source = Path(source)
    members: dict[str, bytes] = {}
    if source.is_file():
        with zipfile.ZipFile(source) as zf:
            for zi in zf.infolist():
                if zi.is_dir():
                    continue
                name = "/".join(p for p in zi.filename.split("/") if p not in ("", "."))
                if name.startswith("__MACOSX") or name.rsplit("/", 1)[-1] == ".DS_Store":
                    continue
                members[name] = zf.read(zi)
    elif source.is_dir():
        for path in sorted(source.rglob("*")):
            if not path.is_file():
                continue
            name = path.relative_to(source).as_posix()
            if name.rsplit("/", 1)[-1] in (".DS_Store", "original_upload.zip") or name.startswith("__MACOSX"):
                continue
            members[name] = path.read_bytes()
    else:
        raise LlmSplitError(f"combined LLM bundle source not found: {source}")
    return members


def classify_members(members: dict[str, bytes]) -> tuple[dict[str, bytes], dict[str, bytes], dict | None]:
    """Partition combined-bundle members into (collected, derived, legacy
    manifest). Unknown members abort: an unclassified file must be audited
    before it can be placed in either category."""
    collected: dict[str, bytes] = {}
    derived: dict[str, bytes] = {}
    legacy_manifest: dict | None = None
    unknown: list[str] = []
    for name, data in members.items():
        if name == LEGACY_MANIFEST:
            try:
                legacy_manifest = json.loads(data.decode("utf-8"))
            except ValueError as exc:
                raise LlmSplitError(f"legacy combined manifest.json is not valid JSON: {exc}") from None
        elif name in COLLECTED_MEMBERS:
            collected[name] = data
        elif name in DERIVED_MEMBERS:
            derived[name] = data
        else:
            unknown.append(name)
    if unknown:
        raise LlmSplitError(
            "combined LLM bundle carries members outside the audited classification; refusing to "
            f"guess their category: {sorted(unknown)}"
        )
    return collected, derived, legacy_manifest


def _require(members: dict[str, bytes], names: tuple[str, ...], what: str) -> None:
    missing = [n for n in names if n not in members]
    if missing:
        raise LlmSplitError(f"{what} is missing required members: {missing}")


def _csv_rows(data: bytes) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8"))))


def _coverage(collected: dict[str, bytes], run_id: str) -> dict:
    """Coverage summary computed from the evidence itself; also validates
    run identity on every member that carries a run_id column (cross-run
    mixing is rejected, never repaired)."""
    coverage: dict = {"rows_per_member": {n: max(0, data.count(b"\n") - 1) for n, data in sorted(collected.items()) if n.endswith(".csv")}}
    if "parsed_actions_LONG.csv" in collected:
        parsed = _csv_rows(collected["parsed_actions_LONG.csv"])
        coverage["parsed_actions"] = {
            "rows": len(parsed),
            "agents": len({r["agent_id"] for r in parsed}),
            "menus": len({(r["domain"], r["bank"], r["menu_id"]) for r in parsed}),
            "repetitions": len({r["repetition"] for r in parsed}),
            "domains": sorted({r["domain"] for r in parsed}),
        }
    for name in ("provenance_calls.csv", "provenance_calls_extra.csv"):
        if name not in collected:
            continue
        rows = _csv_rows(collected[name])
        alien = sorted({r["run_id"] for r in rows if r.get("run_id") and r["run_id"] != run_id})
        if alien:
            raise LlmSplitError(f"{name} carries rows from other runs {alien}; cross-run mixing is rejected")
        coverage[name.removesuffix(".csv")] = {
            "rows": len(rows),
            "agents": len({r["agent_id"] for r in rows}),
            "menus": len({r["menu_id"] for r in rows}),
        }
    return coverage


def _zip_bytes(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(members):
            zi = zipfile.ZipInfo(name, date_time=_ZIP_DATE_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, members[name])
    return buf.getvalue()


def _lineage(members: dict[str, bytes], legacy_source_sha256: str | None) -> dict:
    entry = {
        "member_sha256": {name: sha256_bytes(data) for name, data in sorted(members.items())},
        "members_byte_preserved": True,
    }
    if legacy_source_sha256:
        entry["legacy_combined_bundle_sha256"] = legacy_source_sha256
    return entry


def split_combined_llm_bundle(
    source: Path | dict[str, bytes],
    *,
    run_id: str,
    full_config_hash: str | None = None,
    legacy_source_sha256: str | None = None,
) -> dict:
    """Build the two split packages from a combined legacy LLM bundle.

    Returns {"collection_zip": bytes, "derived_zip": bytes,
    "collection_manifest": dict, "derived_manifest": dict}. Fails closed on
    unknown members, missing required members, run-identity mismatches, or
    cross-run evidence rows. Member bytes are preserved verbatim.
    """
    members = _read_members(source)
    collected, derived, legacy_manifest = classify_members(members)
    # Structural validity of the combined upload is policed by the staging
    # validator before this runs; the split itself only requires that some
    # collected evidence exists to anchor the Collected_Input package.
    if not collected:
        raise LlmSplitError("combined LLM bundle carries no collected-evidence members to split out")
    legacy = legacy_manifest or {}
    manifest_run = legacy.get("run_id")
    if manifest_run is not None and manifest_run != run_id:
        raise LlmSplitError(f"combined bundle manifest names run {manifest_run!r}, not {run_id!r}")
    config_hash = full_config_hash or legacy.get("full_config_hash")
    identity = {k: legacy[k] for k in _CARRIED_IDENTITY_KEYS if k in legacy}
    identity["run_id"] = run_id
    if config_hash:
        identity["full_config_hash"] = config_hash

    collection_manifest = {
        **identity,
        "artifact_class": "collected_input",
        "collection_type": "llm_api_collection",
        "data_source": "external",
        "data_source_note": (
            "externally observed LLM API evidence: cannot be recreated by rerunning offline code. "
            "Known evidence gaps are documented in GAPS.md inside this package."
        ),
        "menu_suite": {"run_id": run_id, "full_config_hash": config_hash},
        "coverage": _coverage(collected, run_id),
        **{k: legacy[k] for k in _CARRIED_COLLECTION_KEYS if k in legacy},
        "lineage": _lineage(collected, legacy_source_sha256),
    }
    collection_members = dict(collected)
    collection_members[LEGACY_MANIFEST] = (json.dumps(collection_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    collection_zip = _zip_bytes(collection_members)
    collection_sha = sha256_bytes(collection_zip)

    if not derived:
        return {
            "collection_zip": collection_zip,
            "collection_sha256": collection_sha,
            "collection_manifest": collection_manifest,
            "derived_zip": None,
            "derived_sha256": None,
            "derived_manifest": None,
            "collection_filename": COLLECTED_LLM_FILENAME,
            "derived_filename": GENERATED_LLM_FILENAME,
        }

    derived_manifest = {
        **identity,
        "artifact_class": "generated_input",
        "upstream_source": "Collected_Input",
        "data_source": "external",
        "data_source_note": (
            "deterministically derived from the externally collected LLM evidence named in "
            "collected_input_dependencies (plus the frozen Seed menu banks for regret matrices)"
        ),
        "collected_input_dependencies": {COLLECTED_LLM_FILENAME: collection_sha},
        "menu_suite": {"run_id": run_id, "full_config_hash": config_hash},
        "lineage": _lineage(derived, legacy_source_sha256),
    }
    derived_members = dict(derived)
    derived_members[LEGACY_MANIFEST] = (json.dumps(derived_manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    derived_zip = _zip_bytes(derived_members)

    return {
        "collection_zip": collection_zip,
        "collection_sha256": collection_sha,
        "collection_manifest": collection_manifest,
        "derived_zip": derived_zip,
        "derived_sha256": sha256_bytes(derived_zip),
        "derived_manifest": derived_manifest,
        "collection_filename": COLLECTED_LLM_FILENAME,
        "derived_filename": GENERATED_LLM_FILENAME,
    }


def _package_validation(
    members: dict[str, bytes],
    *,
    run_id: str,
    full_config_hash: str | None,
    allowed: frozenset[str],
    required: tuple[str, ...],
    what: str,
) -> dict:
    problems: list[str] = []
    manifest: dict | None = None
    if LEGACY_MANIFEST in members:
        try:
            manifest = json.loads(members[LEGACY_MANIFEST].decode("utf-8"))
        except ValueError as exc:
            problems.append(f"manifest.json is not valid JSON: {exc}")
    else:
        problems.append("package carries no manifest.json")
    payload = {n for n in members if n != LEGACY_MANIFEST}
    unknown = sorted(payload - allowed)
    if unknown:
        problems.append(f"members outside the audited {what} classification: {unknown}")
    missing = sorted(n for n in required if n not in members)
    if missing:
        problems.append(f"missing required members: {missing}")
    if isinstance(manifest, dict):
        manifest_run = manifest.get("run_id")
        if manifest_run is not None and manifest_run != run_id:
            problems.append(f"manifest names run {manifest_run!r}, not {run_id!r}")
        manifest_hash = manifest.get("full_config_hash")
        if manifest_hash is not None and full_config_hash is not None and manifest_hash != full_config_hash:
            problems.append("manifest full_config_hash does not match this run's configuration (menu-suite mismatch)")
    return {"valid": not problems, "problems": problems, "manifest": manifest, "members": sorted(members)}


def validate_collected_llm_package(
    source: Path | dict[str, bytes], *, run_id: str, full_config_hash: str | None = None,
) -> dict:
    """Validate an uploaded Collected_Input LLM package (new split format):
    audited member set, required evidence present, run/menu-suite identity,
    no cross-run evidence rows. Reports problems; never repairs."""
    members = _read_members(source)
    report = _package_validation(
        members, run_id=run_id, full_config_hash=full_config_hash,
        allowed=COLLECTED_MEMBERS,
        required=("parsed_actions_LONG.csv", "model_prompt_registry.csv", "llm_responses.csv", "api_call_metadata.csv"),
        what="Collected_Input",
    )
    if report["valid"]:
        try:
            report["coverage"] = _coverage(members, run_id)
        except (LlmSplitError, KeyError) as exc:
            report["valid"] = False
            report["problems"].append(str(exc))
    return report


def validate_derived_llm_package(
    source: Path | dict[str, bytes], *, run_id: str,
    full_config_hash: str | None = None, stored_collection_sha256: str | None = None,
) -> dict:
    """Validate an uploaded Generated_Input LLM-derived package (recovery
    upload): audited member set, required members, run/menu-suite identity,
    and -- when the stored collection archive's checksum is supplied -- the
    declared collected_input_dependencies binding must match it exactly."""
    members = _read_members(source)
    report = _package_validation(
        members, run_id=run_id, full_config_hash=full_config_hash,
        allowed=DERIVED_MEMBERS,
        required=("llm_repetitions.csv", "llm_repetition_stability.csv", "matrices/registry_llm_subset.csv"),
        what="Generated_Input LLM-derived",
    )
    manifest = report.get("manifest")
    deps = manifest.get("collected_input_dependencies") if isinstance(manifest, dict) else None
    declared = deps.get(COLLECTED_LLM_FILENAME) if isinstance(deps, dict) else None
    if declared is None:
        report["valid"] = False
        report["problems"].append(
            f"manifest declares no collected_input_dependencies[{COLLECTED_LLM_FILENAME!r}]; a derived "
            "LLM bundle must name the exact collection archive it was computed from"
        )
    elif stored_collection_sha256 is not None and declared != stored_collection_sha256:
        report["valid"] = False
        report["problems"].append(
            f"declared collection dependency sha256 {declared} does not match the stored "
            f"{COLLECTED_LLM_FILENAME} sha256 {stored_collection_sha256}"
        )
    report["declared_collection_sha256"] = declared
    return report
