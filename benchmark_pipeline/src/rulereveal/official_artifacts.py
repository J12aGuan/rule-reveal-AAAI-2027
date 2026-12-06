"""Official input resolution against the run-scoped live artifact store.

The authoritative sources for an official run's external inputs are

    reference_artifacts/Generated_Input/<run_id>/
        01_core_matrices.zip        core reference/calibration/test matrices
        03_deployed_algorithm.zip   deployed-algorithm actions
        04_llm_derived.zip          LLM-derived data (matrices, screening
                                    views, provenance summaries) produced by
                                    deterministic offline processing of the
                                    collected LLM evidence
    reference_artifacts/Collected_Input/<run_id>/
        04_llm_collection.zip       externally observed LLM evidence (raw
                                    replies, API-call records, parsed-action
                                    evidence, collection provenance) --
                                    cannot be recreated by rerunning code

These ZIPs are the sole authoritative official inputs. Official consumers
open them through short-lived temporary workspaces (OfficialInputWorkspace
below) -- never by copying them into a persistent project directory. A
missing component is reported as missing; there is no other store and no
fallback. Core/deployed generation never requires Collected_Input; the LLM
case study requires BOTH its Generated_Input (derived) and Collected_Input
(collection) components, and the derived bundle must declare and match the
collection bundle's checksum before the two are ever presented together.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from pathlib import Path

from rulereveal.artifact_store import (
    COLLECTED_LLM_FILENAME,
    GENERATED_CORE_FILENAME,
    GENERATED_DEPLOYED_FILENAME,
    GENERATED_LLM_FILENAME,
    ArtifactStore,
    sha256_file,
)


class OfficialInputError(RuntimeError):
    """A live input archive is unsafe, misidentified, or structurally
    unusable for the requested run/component."""

# component key -> (store category, canonical live filename)
OFFICIAL_COMPONENTS: dict[str, tuple[str, str]] = {
    "core_matrices": ("Generated_Input", GENERATED_CORE_FILENAME),
    "deployed_algorithm": ("Generated_Input", GENERATED_DEPLOYED_FILENAME),
    "llm_derived": ("Generated_Input", GENERATED_LLM_FILENAME),
    "llm_collection": ("Collected_Input", COLLECTED_LLM_FILENAME),
}

# The virtual merged component: scientific consumers of the LLM case study
# see ONE directory holding the union of the collection evidence and the
# derived data (the historical combined layout), assembled strictly from the
# two stored archives.
LLM_MERGED_COMPONENT = "llm_case_study"
LLM_COMPONENTS = ("llm_derived", "llm_collection")

# The filename under which the collection archive's own manifest appears in
# the merged view (the derived archive's manifest keeps the manifest.json
# name and carries the dependency declaration).
COLLECTION_MANIFEST_NAME = "collection_manifest.json"

# Key in the derived bundle's manifest declaring its Collected_Input
# dependencies as {collected filename: sha256-of-archive}.
COLLECTED_DEPENDENCIES_KEY = "collected_input_dependencies"

# Components required for non-LLM official analysis. The LLM case study is a
# separate population: its absence blocks only LLM-dependent outputs (bundle
# 04 and the LLM rows of downstream analyses), never the core/deployed track.
CORE_TRACK_COMPONENTS = ("core_matrices", "deployed_algorithm")


def peek_bundle_manifest(zip_path: Path) -> dict | None:
    """The bundle's own manifest.json, parsed leniently for identity checks
    only. Returns None when absent/unreadable -- deep validation happens at
    ingest through the real validators, not here."""
    try:
        with zipfile.ZipFile(zip_path) as zf:
            for name in ("manifest.json",):
                try:
                    return json.loads(zf.read(name).decode("utf-8"))
                except KeyError:
                    continue
    except (OSError, zipfile.BadZipFile, ValueError):
        return None
    return None


def component_status(store: ArtifactStore, run_id: str, component: str, *, full_config_hash: str | None) -> dict:
    category, filename = OFFICIAL_COMPONENTS[component]
    path = store.try_resolve(category, run_id, filename)
    if path is None:
        return {
            "component": component, "category": category, "filename": filename, "status": "missing",
            "expected_path": str(store.run_dir(category, run_id) / filename),
        }
    entry: dict = {
        "component": component, "category": category, "filename": filename, "path": str(path),
        "sha256": sha256_file(path),
    }
    manifest = peek_bundle_manifest(path)
    manifest_run = manifest.get("run_id") if isinstance(manifest, dict) else None
    manifest_hash = manifest.get("full_config_hash") if isinstance(manifest, dict) else None
    if manifest_run is not None and manifest_run != run_id:
        entry.update(status="conflicting", problem=(
            f"bundle manifest names run {manifest_run!r} but it is stored under {category}/{run_id}/ -- "
            "components from different runs are never mixed"))
        return entry
    if manifest_hash is not None and full_config_hash is not None and manifest_hash != full_config_hash:
        entry.update(status="conflicting", problem=(
            "bundle manifest full_config_hash does not match this run's configuration; "
            "a conflicting scientific run must use a new run ID"))
        return entry
    entry["status"] = "present"
    return entry


def _safe_member_relpath(name: str) -> str:
    """Validate one archive member path: relative, no drive/UNC syntax, no
    parent traversal, no backslashes."""
    if not name or name.startswith("/") or name.startswith("\\") or "\\" in name or ":" in name.split("/", 1)[0]:
        raise OfficialInputError(f"unsafe archive member path {name!r}")
    parts = [p for p in name.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise OfficialInputError(f"archive member escapes extraction directory: {name!r}")
    return "/".join(parts)


def _check_llm_dependency(derived_manifest: dict, collection_sha: str) -> None:
    """The derived bundle must declare which collection archive it was
    computed from, and that declaration must match the stored collection
    archive byte-for-byte (by SHA-256) before the merged view exists."""
    deps = derived_manifest.get(COLLECTED_DEPENDENCIES_KEY)
    if not isinstance(deps, dict) or COLLECTED_LLM_FILENAME not in deps:
        raise OfficialInputError(
            "llm_derived manifest declares no Collected_Input dependency "
            f"({COLLECTED_DEPENDENCIES_KEY}[{COLLECTED_LLM_FILENAME!r}]); a derived LLM bundle "
            "must name the exact collection archive it was computed from"
        )
    declared = deps[COLLECTED_LLM_FILENAME]
    if declared != collection_sha:
        raise OfficialInputError(
            "llm_derived bundle was computed from a different collection archive: "
            f"declared dependency sha256 {declared} != stored {COLLECTED_LLM_FILENAME} sha256 {collection_sha}. "
            "Regenerate the derived bundle from the stored collection (or publish the matching pair "
            "under a new run ID)."
        )


class OfficialInputWorkspace:
    """Short-lived materialization of live input ZIPs for scientific code
    that expects extracted directories.

    The stored ZIPs under reference_artifacts/{Generated_Input,
    Collected_Input}/<run_id>/ stay the sole source of truth and are never
    modified or re-zipped. When an official consumer needs a directory, the
    archive is validated (safe member paths, run/component identity against
    its own manifest) and extracted into a unique process-private temporary
    directory, keyed by the archive's SHA-256 so a changed store artifact is
    never served from a stale extraction. The virtual "llm_case_study"
    component merges the collection and derived archives into one directory
    (after validating that the derived bundle declares and matches the
    stored collection archive's checksum); ambiguous duplicate member paths
    abort the merge. close() removes everything; callers register it for
    both normal shutdown and interpreter exit, and the one-shot context
    manager below guarantees removal on success and on exceptions alike.
    Nothing is ever extracted into a persistent project directory.
    """

    def __init__(self, store_factory):
        self._store_factory = store_factory
        self._tmp_root: Path | None = None
        self._extracted: dict[tuple[str, str], tuple[str, Path]] = {}

    def _root(self) -> Path:
        if self._tmp_root is None or not self._tmp_root.is_dir():
            self._tmp_root = Path(tempfile.mkdtemp(prefix="rulereveal-official-inputs-"))
        return self._tmp_root

    def invalidate(self, run_id: str) -> None:
        for key in [k for k in self._extracted if k[1] == run_id]:
            _, extraction_dir = self._extracted.pop(key)
            shutil.rmtree(extraction_dir.parent, ignore_errors=True)

    def close(self) -> None:
        self._extracted.clear()
        if self._tmp_root is not None:
            shutil.rmtree(self._tmp_root, ignore_errors=True)
            self._tmp_root = None

    def _extract_archive_into(self, zip_path: Path, target: Path, *, rename_manifest_to: str | None = None) -> None:
        with zipfile.ZipFile(zip_path) as zf:
            for zi in zf.infolist():
                rel = _safe_member_relpath(zi.filename)
                if not rel or zi.is_dir():
                    continue
                if rename_manifest_to is not None and rel == "manifest.json":
                    rel = rename_manifest_to
                dest = target / rel
                if dest.exists():
                    raise OfficialInputError(
                        f"ambiguous duplicate member path {rel!r} while merging LLM archives; "
                        "the collection and derived bundles must not both carry it"
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(zi))

    def materialized_dir(self, component: str, run_id: str, *, full_config_hash: str | None = None) -> Path | None:
        """The extracted directory for this run's component archive (or the
        merged LLM view), or None when the live store holds no such
        archive(s) (a readiness gap for the caller -- never satisfied from
        anywhere else)."""
        if component == LLM_MERGED_COMPONENT:
            return self._materialized_llm_dir(run_id, full_config_hash=full_config_hash)
        store = self._store_factory()
        category, filename = OFFICIAL_COMPONENTS[component]
        zip_path = store.try_resolve(category, run_id, filename)
        if zip_path is None:
            return None
        archive_sha = sha256_file(zip_path)
        cached = self._extracted.get((component, run_id))
        if cached is not None and cached[0] == archive_sha and cached[1].is_dir():
            return cached[1]
        if cached is not None:
            self.invalidate(run_id)
        extraction_parent = self._root() / component / archive_sha[:16]
        work = extraction_parent.with_name(extraction_parent.name + ".extracting")
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(extraction_parent, ignore_errors=True)
        target = work / run_id
        target.mkdir(parents=True)
        try:
            self._extract_archive_into(zip_path, target)
            self._check_identity_and_stamp(component, run_id, target, archive_sha, full_config_hash)
            work.replace(extraction_parent)
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
        final_dir = extraction_parent / run_id
        self._extracted[(component, run_id)] = (archive_sha, final_dir)
        return final_dir

    def _materialized_llm_dir(self, run_id: str, *, full_config_hash: str | None = None) -> Path | None:
        """Merged view of the LLM collection + derived archives. Requires
        BOTH; validates the derived bundle's declared collection dependency
        checksum against the stored collection archive before merging."""
        store = self._store_factory()
        derived_cat, derived_name = OFFICIAL_COMPONENTS["llm_derived"]
        collected_cat, collected_name = OFFICIAL_COMPONENTS["llm_collection"]
        derived_zip = store.try_resolve(derived_cat, run_id, derived_name)
        collected_zip = store.try_resolve(collected_cat, run_id, collected_name)
        if derived_zip is None or collected_zip is None:
            return None
        derived_sha = sha256_file(derived_zip)
        collected_sha = sha256_file(collected_zip)
        combined_sha = f"{derived_sha}:{collected_sha}"
        cached = self._extracted.get((LLM_MERGED_COMPONENT, run_id))
        if cached is not None and cached[0] == combined_sha and cached[1].is_dir():
            return cached[1]
        if cached is not None:
            self.invalidate(run_id)
        derived_manifest = peek_bundle_manifest(derived_zip)
        if not isinstance(derived_manifest, dict):
            raise OfficialInputError("llm_derived archive carries no readable manifest.json")
        _check_llm_dependency(derived_manifest, collected_sha)
        extraction_parent = self._root() / LLM_MERGED_COMPONENT / (derived_sha[:8] + collected_sha[:8])
        work = extraction_parent.with_name(extraction_parent.name + ".extracting")
        shutil.rmtree(work, ignore_errors=True)
        shutil.rmtree(extraction_parent, ignore_errors=True)
        target = work / run_id
        target.mkdir(parents=True)
        try:
            self._extract_archive_into(collected_zip, target, rename_manifest_to=COLLECTION_MANIFEST_NAME)
            self._extract_archive_into(derived_zip, target)
            self._check_identity_and_stamp(LLM_MERGED_COMPONENT, run_id, target, derived_sha, full_config_hash)
            # The merged view recreates the interface the historical combined
            # bundle presented: its manifest.json is the derived manifest
            # (identity + dependency declaration) UNIONed with the collection
            # manifest's evidence descriptors (schema_gaps, protocol counts,
            # coverage notes ...) that scientific validators read from the
            # top-level manifest. Derived keys win on collision; both true
            # archive checksums are stamped so every dependent output bundle
            # can propagate the exact stored-input identities. All of this
            # touches the EXTRACTED copies only -- never the stored archives.
            manifest_path = target / "manifest.json"
            collection_manifest_path = target / COLLECTION_MANIFEST_NAME
            if manifest_path.is_file():
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if collection_manifest_path.is_file():
                    try:
                        collection_manifest = json.loads(collection_manifest_path.read_text(encoding="utf-8"))
                    except ValueError as exc:
                        raise OfficialInputError(f"collection archive manifest is not valid JSON: {exc}") from None
                    if isinstance(collection_manifest, dict):
                        for key, value in collection_manifest.items():
                            if key not in manifest and key != "lineage":
                                manifest[key] = value
                manifest["generated_input_zip_sha256"] = derived_sha
                manifest["collected_input_zip_sha256"] = collected_sha
                manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
            work.replace(extraction_parent)
        except BaseException:
            shutil.rmtree(work, ignore_errors=True)
            raise
        final_dir = extraction_parent / run_id
        self._extracted[(LLM_MERGED_COMPONENT, run_id)] = (combined_sha, final_dir)
        return final_dir

    def _check_identity_and_stamp(
        self, component: str, run_id: str, extracted_dir: Path, archive_sha: str, full_config_hash: str | None,
    ) -> None:
        """Reject run/config mismatches, then stamp provenance fields the
        downstream readers expect (input_zip_sha256; a content-derived
        bundle_id for core bundles that lack one) into the EXTRACTED
        manifest copy only -- the stored archive is never touched."""
        manifest_path = extracted_dir / "manifest.json"
        if not manifest_path.is_file():
            return
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except ValueError as exc:
            raise OfficialInputError(f"{component} archive manifest.json is not valid JSON: {exc}") from None
        manifest_run = manifest.get("run_id")
        if manifest_run is not None and manifest_run != run_id:
            raise OfficialInputError(
                f"{component} archive names run {manifest_run!r} but is stored under the {run_id} run directory; "
                "components from different runs are never mixed"
            )
        manifest_hash = manifest.get("full_config_hash")
        if manifest_hash is not None and full_config_hash is not None and manifest_hash != full_config_hash:
            raise OfficialInputError(
                f"{component} archive full_config_hash does not match this run's configuration"
            )
        changed = False
        if manifest.get("input_zip_sha256") != archive_sha:
            manifest["input_zip_sha256"] = archive_sha
            changed = True
        if component == "core_matrices" and not manifest.get("bundle_id"):
            from rulereveal.matrix_upload import derive_bundle_id

            manifest["bundle_id"] = derive_bundle_id(extracted_dir, run_id, manifest_hash or (full_config_hash or ""))
            manifest["bundle_id_derived"] = True
            changed = True
        if changed:
            manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")


@contextmanager
def official_input_workspace(store: ArtifactStore):
    """One-shot workspace for CLI/tests: removed on success and on error."""
    workspace = OfficialInputWorkspace(lambda: store)
    try:
        yield workspace
    finally:
        workspace.close()


def official_input_report(store: ArtifactStore, run_id: str, *, full_config_hash: str | None) -> dict:
    components = {
        name: component_status(store, run_id, name, full_config_hash=full_config_hash)
        for name in OFFICIAL_COMPONENTS
    }
    missing = sorted(n for n, c in components.items() if c["status"] == "missing")
    conflicting = sorted(n for n, c in components.items() if c["status"] == "conflicting")
    core_track_ready = all(components[n]["status"] == "present" for n in CORE_TRACK_COMPONENTS)
    llm_ready = all(components[n]["status"] == "present" for n in LLM_COMPONENTS)
    return {
        "run_id": run_id,
        "generated_input_root": str(store.run_dir("Generated_Input", run_id)),
        "collected_input_root": str(store.run_dir("Collected_Input", run_id)),
        "components": components,
        "missing": missing,
        "conflicting": conflicting,
        "core_track_ready": core_track_ready,
        "llm_derived_ready": components["llm_derived"]["status"] == "present",
        "llm_collection_ready": components["llm_collection"]["status"] == "present",
        "llm_ready": llm_ready,
        "note": (
            "reference_artifacts/Generated_Input/<run_id>/ and Collected_Input/<run_id>/ are the sole "
            "authoritative official input sources; there is no other store and no fallback"
        ),
    }
