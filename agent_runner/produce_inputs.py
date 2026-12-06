#!/usr/bin/env python3
"""Offline entry point: run-scoped Seed -> Generated_Input bundles.

Reads the authoritative Seed bundle from the live artifact store, runs the
existing deterministic scientific producers against it, packages each
component with an anonymous, deterministic manifest, validates the payload,
and publishes the finished bundle atomically to

    <artifact-root>/Generated_Input/<run_id>/01_core_matrices.zip
    <artifact-root>/Generated_Input/<run_id>/03_deployed_algorithm.zip
    <artifact-root>/Generated_Input/<run_id>/04_llm_derived.zip   (--components llm)

Core and deployed generation require ONLY the Seed. The llm component is the
offline-processing path: it requires the externally collected evidence at
<artifact-root>/Collected_Input/<run_id>/04_llm_collection.zip (validated,
never re-collected -- no API calls of any kind), derives the LLM data
deterministically from it plus the Seed banks (see llm_derive_2099.py), and
declares the exact collection archive checksum in its manifest.

Usage:
    python3 produce_inputs.py --run-id seed_2099_cfg_8f11d6007bac \\
        --components all [--artifact-root ../reference_artifacts] \\
        [--staging-dir /tmp/agent_runner_staging]

Notes on scientific behavior (unchanged by design):
  * The menu/run seed lives in the Seed bundle itself (e.g. 2099).
  * The reference-agent library keeps its own internal construction seed
    (2027 default inside rulereveal.agents) and the calibration/test split
    keeps its frozen split seed (2029) -- those are intentional and are NOT
    replaced by the run seed.
  * Producers are the existing modules (run_n3 / core_export /
    rulereveal.algorithmic / the committed LLM converter conventions), only
    re-pointed at the resolved Seed instead of the retired hard-coded
    machine paths.
  * The LLM COLLECTION is intentionally NOT producible here: it is
    externally observed evidence, published to Collected_Input through the
    benchmark dashboard. Only its deterministic offline processing runs
    here.

The publication contract (idempotent reuse / conflict / atomicity / frozen
rejection) comes from artifact_resolver.py, the thin mirror of
benchmark_pipeline's rulereveal.artifact_store.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE / "scripts"))

from artifact_resolver import (  # noqa: E402
    COLLECTED_LLM_FILENAME,
    COLLECTED_LLM_RAW_CACHE_FILENAME,
    GENERATED_CORE_FILENAME,
    GENERATED_DEPLOYED_FILENAME,
    GENERATED_LLM_FILENAME,
    GENERATED_TIE_FILENAME,
    SEED_PACKAGE_FILENAME,
    ArtifactStore,
    sha256_bytes,
    sha256_file,
    validate_run_id,
)

_ZIP_DATE_TIME = (2026, 1, 1, 0, 0, 0)

BANKS = ("candidate", "matched_deployment", "shifted_deployment")
DOMAINS = ("subset", "scheduling")

# Full official Core Input contract: 26 payload members (packaging adds the
# anonymous manifest as the 27th).
CORE_REQUIRED_MEMBERS = (
    ["reference_agents.csv", "agent_registry.csv"]
    + [f"{domain}/{bank}/{name}.csv" for domain in DOMAINS for bank in BANKS
       for name in ("actions", "regret", "raw_regret")]
    + [f"{domain}/candidate/evaluation_actions.csv" for domain in DOMAINS]
    + [f"{domain}/{bank}/evaluation_deployment_regret.csv" for domain in DOMAINS
       for bank in ("matched_deployment", "shifted_deployment")]
)
DEPLOYED_REQUIRED_MEMBERS = ["deployed_algorithm_registry.csv"] + [
    f"{domain}/{bank}_actions.csv" for domain in DOMAINS for bank in BANKS
]

LLM_REQUIRED_MEMBERS = (
    ["llm_repetitions.csv", "llm_repetition_stability.csv",
     "matrices/registry_llm_subset.csv", "matrices/llm_agent_summary.csv"]
    + [f"matrices/llm/subset/{bank}/{name}.csv"
       for bank in BANKS for name in ("actions", "regret", "raw_regret")]
)

COMPONENTS = {
    "core": {
        "filename": GENERATED_CORE_FILENAME,
        "required": CORE_REQUIRED_MEMBERS,
        # Real (non-demo) externally-produced population: the literal
        # data_source the benchmark's Official/paper-eligible gates require.
        "manifest_extra": {"data_source": "external", "population_type": "core_reference_calibration_test",
                           "upstream_source": "Seed"},
    },
    "deployed": {
        "filename": GENERATED_DEPLOYED_FILENAME,
        "required": DEPLOYED_REQUIRED_MEMBERS,
        "manifest_extra": {"data_source": "external", "population_type": "deployed_algorithm", "deterministic": True,
                           "upstream_source": "Seed"},
    },
    "llm": {
        "filename": GENERATED_LLM_FILENAME,
        "required": LLM_REQUIRED_MEMBERS,
        "manifest_extra": {"data_source": "external", "population_type": "llm",
                           "upstream_source": "Collected_Input"},
    },
    # Compact tie-possibility record: derived from the Seed and the agents'
    # recorded objectives (exact arithmetic), transcribing the published Core's
    # selections. Produced automatically after every core generation.
    "tie": {
        "filename": GENERATED_TIE_FILENAME,
        "required": ["tie_structure.json"],
        "manifest_extra": {"data_source": "external", "population_type": "core_tie_structure",
                           "deterministic": True, "upstream_source": "Seed"},
    },
}


def source_snapshot_checksum() -> str:
    """Anonymous, deterministic identifier of the producing source tree:
    sha256 over sorted (relative path, file sha256) pairs of this project's
    Python sources. Deliberately NOT a Git commit hash -- commit ids of the
    development repositories are publicly resolvable and never belong in
    submission-facing manifests."""
    entries = []
    for base in (HERE / "rulereveal", HERE / "scripts"):
        for path in sorted(base.rglob("*.py")):
            entries.append((str(path.relative_to(HERE)), sha256_file(path)))
    for path in sorted(HERE.glob("*.py")):
        entries.append((path.name, sha256_file(path)))
    digest = hashlib.sha256()
    for rel, sha in sorted(entries):
        digest.update(rel.encode("utf-8"))
        digest.update(sha.encode("utf-8"))
    return digest.hexdigest()


def resolve_and_extract_seed(store: ArtifactStore, run_id: str, staging_dir: Path) -> Path:
    """Resolve Seed/<run_id>/seed_package.zip, extract it into a derived
    cache under the staging dir (the stored ZIP itself is never modified),
    validate manifest identity plus all six banks, and return the extracted
    run directory."""
    seed_zip = store.resolve("Seed", run_id, SEED_PACKAGE_FILENAME)
    # Keyed by the stored package's content hash, not the run id alone: a
    # regenerated Seed for the same run id (e.g. after a delete/regenerate
    # cycle) must never be served from a stale extraction of the old bytes.
    cache = staging_dir / "seed_cache" / f"{run_id}_{sha256_file(seed_zip)[:16]}"
    if not cache.is_dir():
        tmp = cache.with_name(cache.name + ".extracting")
        if tmp.exists():
            import shutil

            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        with zipfile.ZipFile(seed_zip) as zf:
            for zi in zf.infolist():
                name = zi.filename
                target = (tmp / name).resolve()
                if not str(target).startswith(str(tmp.resolve())):
                    raise SystemExit(f"seed archive member escapes extraction dir: {name!r}")
                if zi.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(zi))
        tmp.replace(cache)
    run_dir = cache / run_id if (cache / run_id).is_dir() else cache
    manifest_path = run_dir / "manifest.json"
    if not manifest_path.is_file():
        raise SystemExit(f"seed bundle has no manifest.json under {run_dir}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("run_id") != run_id:
        raise SystemExit(
            f"seed manifest names run {manifest.get('run_id')!r} but was resolved for {run_id!r}; refusing to mix runs"
        )
    missing = []
    for domain_banks in manifest["banks"].values():
        for bank_entry in domain_banks.values():
            for rel in bank_entry["files"].values():
                if not (run_dir / rel).is_file():
                    missing.append(rel)
    if missing:
        raise SystemExit(f"seed bundle is missing {len(missing)} bank files, e.g. {missing[:3]}")
    return run_dir


# --- scientific producers (existing modules, re-pointed; imported lazily) ----


def _produce_core(seed_run_dir: Path, out_dir: Path) -> None:
    """The committed core export (run_core_2099 wiring, parameterized):
    core_export.run against the resolved Seed with the generator's EMPTY
    sentinel and per-bank sizing. Library seed stays at its intentional
    internal default (2027)."""
    import pandas as pd  # noqa: F401 -- fail early if the env lacks deps

    import run_n3
    run_n3.ROOT = str(seed_run_dir)
    import core_export as EJ
    EJ.RUN_ID = seed_run_dir.name

    def element_lookup(bank: str, domain: str):
        base = Path(seed_run_dir) / bank / domain
        if domain == "subset":
            t = pd.read_csv(base / "items.csv"); k, v = "item_index", "item_id"
        else:
            t = pd.read_csv(base / "jobs.csv"); k, v = "job_index", "job_id"
        return {m: dict(zip(g[k].astype(int), g[v])) for m, g in t.groupby("menu_id")}

    def encode(action, lookup, domain):
        prefix = "subset" if domain == "subset" else "schedule"
        if not action:
            return f"{prefix}:EMPTY"
        ids = [lookup[i] for i in action]
        if domain == "subset":
            ids = sorted(ids)
        return f"{prefix}:" + "|".join(ids)

    EJ.element_lookup = element_lookup
    EJ.encode = encode
    bank_n = {"candidate": 500, "matched_deployment": 1000, "shifted_deployment": 1000}
    load_full_orig = run_n3.load_full

    def load_full_sized(bank, domain, n=None):
        return load_full_orig(bank, domain, bank_n.get(bank, n))

    run_n3.load_full = load_full_sized
    EJ.load_full = load_full_sized
    EJ.run(out_root=str(out_dir), n_menus=500)
    exported = out_dir / seed_run_dir.name
    if exported.is_dir():
        # flatten <out>/<run_id>/... to <out>/... so packaging sees the members
        for child in exported.iterdir():
            child.rename(out_dir / child.name)
        exported.rmdir()
    # Deterministic bundle bookkeeping on top of the export: registry with the
    # frozen calibration/test split, raw regrets, evaluation files.
    import core_bundle_2099

    core_bundle_2099.assemble(Path(out_dir), Path(seed_run_dir), run_n3.load_full)


def _produce_deployed(seed_run_dir: Path, out_dir: Path) -> None:
    """The committed deployed-algorithm run (run_deployed_2099.main,
    parameterized): deterministic closed-form algorithms from
    rulereveal.algorithmic -- no training, no checkpoints, no network. The
    scientific logic is exactly the script's; only its retired hard-coded
    machine paths are re-pointed at the resolved Seed and the staging dir,
    and the packaging step (not the producer) supplies the anonymous
    manifest."""
    import run_n3
    run_n3.ROOT = str(seed_run_dir)
    import run_deployed_2099 as RD

    RD.BANK = str(seed_run_dir)
    RD.RUN_ID = seed_run_dir.name
    RD.OUT = Path(out_dir)
    RD.run_n3.ROOT = str(seed_run_dir)
    RD.main()
    # The script's own manifest.json carries a wall-clock generated_at and is
    # superseded by the anonymous deterministic packaging manifest; its
    # _validation/ extras are working evidence, not bundle members.
    import shutil

    manifest = Path(out_dir) / "manifest.json"
    if manifest.exists():
        manifest.unlink()
    validation_dir = Path(out_dir) / "_validation"
    if validation_dir.is_dir():
        shutil.rmtree(validation_dir)


def _extract_collection(store: ArtifactStore, run_id: str, staging_dir: Path) -> tuple[Path, str]:
    """Resolve and extract Collected_Input/<run_id>/04_llm_collection.zip
    into a staging directory (the stored ZIP is never modified). Returns
    (extracted dir, archive sha256). A missing archive is an explicit error:
    LLM-derived generation never runs without its collected evidence."""
    collection_zip = store.resolve("Collected_Input", run_id, COLLECTED_LLM_FILENAME)
    archive_sha = sha256_file(collection_zip)
    target = staging_dir / "llm_collection" / archive_sha[:16]
    if not target.is_dir():
        import shutil

        tmp = target.with_name(target.name + ".extracting")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        with zipfile.ZipFile(collection_zip) as zf:
            for zi in zf.infolist():
                name = zi.filename
                dest = (tmp / name).resolve()
                if not str(dest).startswith(str(tmp.resolve())):
                    raise SystemExit(f"collection archive member escapes extraction dir: {name!r}")
                if zi.is_dir():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(zi))
        tmp.replace(target)
    manifest_path = target / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("run_id") not in (None, run_id):
            raise SystemExit(
                f"collection archive names run {manifest.get('run_id')!r} but was resolved for {run_id!r}; "
                "refusing to mix runs"
            )
    return target, archive_sha


def _extract_raw_cache(store: ArtifactStore, run_id: str, staging_dir: Path) -> tuple[Path, str] | None:
    """Resolve and extract the optional Collected_Input raw harness cache
    (04_llm_raw_cache.zip: the original *_full*.jsonl part files preserved
    with their filenames and line order). Returns (extracted dir, archive
    sha256), or None when the run has no raw cache -- derivation then falls
    back to the exported-collection convention."""
    raw_zip = store.try_resolve("Collected_Input", run_id, COLLECTED_LLM_RAW_CACHE_FILENAME)
    if raw_zip is None:
        return None
    archive_sha = sha256_file(raw_zip)
    target = staging_dir / "llm_raw_cache" / archive_sha[:16]
    if not target.is_dir():
        import shutil

        tmp = target.with_name(target.name + ".extracting")
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        with zipfile.ZipFile(raw_zip) as zf:
            for zi in zf.infolist():
                name = zi.filename
                dest = (tmp / name).resolve()
                if not str(dest).startswith(str(tmp.resolve())):
                    raise SystemExit(f"raw cache archive member escapes extraction dir: {name!r}")
                if zi.is_dir():
                    continue
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(zf.read(zi))
        tmp.replace(target)
    manifest_path = target / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("run_id") not in (None, run_id):
            raise SystemExit(
                f"raw cache archive names run {manifest.get('run_id')!r} but was resolved for {run_id!r}; "
                "refusing to mix runs"
            )
    return target, archive_sha


def _produce_tie(seed_run_dir: Path, out_dir: Path, store: ArtifactStore, run_id: str) -> None:
    """Build the compact tie-possibility record (tie_structure.json).

    Derived only from the resolved Seed and the agents' recorded objectives
    (exact rational arithmetic); the selected_action column transcribes the
    just-published Core matrices, resolved back from the store so the record
    always describes the canonical artifact bytes. No historical artifact is
    read and the production selector is not involved beyond a per-cell
    consistency assertion that the Core matrices match the library's own
    selections.
    """
    import numpy as np
    import pandas as pd

    import run_n3
    run_n3.ROOT = str(seed_run_dir)
    import tie_structure
    from rulereveal.agents import build_library

    core_zip = store.resolve("Generated_Input", run_id, GENERATED_CORE_FILENAME)
    core_sha = sha256_file(core_zip)
    bank_n = {"candidate": 500, "matched_deployment": 1000, "shifted_deployment": 1000}

    frames: dict[str, dict[str, "pd.DataFrame"]] = {}
    with zipfile.ZipFile(core_zip) as zf:
        for domain in DOMAINS:
            frames[domain] = {
                bank: pd.read_csv(
                    io.BytesIO(zf.read(f"{domain}/{bank}/actions.csv")),
                    dtype=str, keep_default_na=False,
                )
                for bank in BANKS
            }

    def element_lookup(bank: str, domain: str):
        base = Path(seed_run_dir) / bank / domain
        if domain == "subset":
            t = pd.read_csv(base / "items.csv"); k, v = "item_index", "item_id"
        else:
            t = pd.read_csv(base / "jobs.csv"); k, v = "job_index", "job_id"
        return {m: dict(zip(g[k].astype(int), g[v])) for m, g in t.groupby("menu_id")}

    records = []
    for domain in DOMAINS:
        banks = {b: run_n3.load_full(b, domain, bank_n[b]) for b in BANKS}
        w_true = np.array(banks["candidate"][0]["w"])
        design, _held_in, _held_out = build_library(w_true, domain)
        n_rows = len(frames[domain]["candidate"])
        n_learned = n_rows - len(design)
        if n_learned < 0:
            raise SystemExit(
                f"{domain}: core matrices have {n_rows} agent rows but the "
                f"library builds {len(design)} design agents"
            )
        # Learned rows need no trained model: their exact ties arise only from
        # identical feature rows, and their selections are transcribed from the
        # Core. Opaque sentinels keep row alignment without retraining.
        design = list(design) + [object() for _ in range(n_learned)]
        lookups = {bank: element_lookup(bank, domain) for bank in BANKS}

        def encode_action(bank, menu, action, domain=domain, lookups=lookups):
            prefix = "subset" if domain == "subset" else "schedule"
            if not action:
                return f"{prefix}:EMPTY"
            ids = [lookups[bank][menu["mid"]][i] for i in action]
            if domain == "subset":
                ids = sorted(ids)
            return f"{prefix}:" + "|".join(ids)

        # Consistency assertion: the Core's recorded selection at every linear
        # cell equals the library's own float-argmax selection.
        for bank in BANKS:
            frame = frames[domain][bank]
            for m, menu in enumerate(banks[bank]):
                for i, agent in enumerate(design):
                    if not hasattr(agent, "act"):
                        continue
                    k = agent.act(menu["F"], menu["aux"], menu["raw"], menu["index"])
                    recorded = frame.iat[i, 1 + m]
                    selected = encode_action(bank, menu, menu["acts"][k])
                    if recorded != selected:
                        raise SystemExit(
                            f"core/library mismatch at {domain}/{bank}/"
                            f"{menu['mid']} agent row {i}: core records "
                            f"{recorded!r}, library selects {selected!r}"
                        )
        records.append(
            tie_structure.build_domain_tie_record(
                domain, banks, design, encode_action, frames[domain]
            )
        )

    payload = tie_structure.build_tie_structure(
        run_id,
        {"seed_package_sha256": sha256_file(store.resolve("Seed", run_id, SEED_PACKAGE_FILENAME)),
         "core_matrices_sha256": core_sha},
        records,
    )
    out = json.dumps(payload, indent=1, sort_keys=True) + "\n"
    (out_dir / "tie_structure.json").write_text(out, encoding="utf-8")


def expand_components(components: list[str]) -> list[str]:
    """Every Core generation automatically also produces the compact
    tie-possibility record, immediately after the core is published."""
    components = list(components)
    if "core" in components and "tie" not in components:
        components.insert(components.index("core") + 1, "tie")
    return components


PRODUCERS = {"core": _produce_core, "deployed": _produce_deployed}


# --- packaging + publication -------------------------------------------------


def build_component_zip(component: str, payload_dir: Path, run_id: str, full_config_hash: str, seed_sha256: str,
                        seed_generation_timestamp: str | None = None,
                        manifest_extra: dict | None = None) -> bytes:
    spec = COMPONENTS[component]
    members = sorted(
        str(p.relative_to(payload_dir)).replace("\\", "/")
        for p in payload_dir.rglob("*")
        if p.is_file() and p.name != "manifest.json"
    )
    missing = [m for m in spec["required"] if m not in members]
    if missing:
        raise SystemExit(f"{component} payload is missing required members: {missing}")
    manifest = {
        "schema": "rulereveal-input-bundle/1",
        "component": component,
        "run_id": run_id,
        "full_config_hash": full_config_hash,
        "seed_package_sha256": seed_sha256,
        "source_snapshot": source_snapshot_checksum(),
        "files": {m: sha256_file(payload_dir / m) for m in members},
        **spec.get("manifest_extra", {}),
        **(manifest_extra or {}),
    }
    if component == "core":
        # Required by the benchmark's J2 matrix-manifest schema. generated_at
        # is pinned to the Seed run's own recorded generation time so the
        # bundle stays deterministic across rebuilds (never wall-clock).
        manifest["matrix_schema_version"] = 1
        manifest["generated_at"] = seed_generation_timestamp or "2026-01-01T00:00:00+00:00"
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ["manifest.json"] + members:
            info = zipfile.ZipInfo(name, date_time=_ZIP_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            data = manifest_bytes if name == "manifest.json" else (payload_dir / name).read_bytes()
            zf.writestr(info, data)
    return buffer.getvalue()


def produce(run_id: str, components: list[str], artifact_root: Path | None, staging_dir: Path,
            producers=None) -> dict[str, dict]:
    store = ArtifactStore(artifact_root)
    # The automatic core->tie expansion applies to the production producers
    # only; callers that inject custom producers (tests, rehearsals) keep
    # exact control over the component list.
    if producers is None:
        components = expand_components(components)
    producers = producers or PRODUCERS
    staging_dir.mkdir(parents=True, exist_ok=True)
    seed_run_dir = resolve_and_extract_seed(store, run_id, staging_dir)
    seed_sha = sha256_file(store.resolve("Seed", run_id, SEED_PACKAGE_FILENAME))
    manifest = json.loads((seed_run_dir / "manifest.json").read_text(encoding="utf-8"))
    full_config_hash = manifest["full_config_hash"]
    results: dict[str, dict] = {}
    for component in components:
        payload_dir = staging_dir / f"{component}_payload"
        if payload_dir.exists():
            import shutil

            shutil.rmtree(payload_dir)
        payload_dir.mkdir(parents=True)
        manifest_extra: dict = {}
        if component == "llm":
            # Offline processing of externally collected evidence: never a
            # fresh collection, never an API call. The manifest binds the
            # derived bundle to the exact collection archive it came from.
            collection_dir, collection_sha = _extract_collection(store, run_id, staging_dir)
            import llm_derive_2099

            deps = {COLLECTED_LLM_FILENAME: collection_sha}
            raw_cache = _extract_raw_cache(store, run_id, staging_dir)
            raw_cache_dir = None
            if raw_cache is not None:
                raw_cache_dir, raw_cache_sha = raw_cache
                deps[COLLECTED_LLM_RAW_CACHE_FILENAME] = raw_cache_sha
            llm_derive_2099.derive(collection_dir, seed_run_dir, payload_dir, raw_cache_dir=raw_cache_dir)
            manifest_extra["collected_input_dependencies"] = deps
        elif component == "tie" and "tie" not in producers:
            _produce_tie(seed_run_dir, payload_dir, store, run_id)
        else:
            producers[component](seed_run_dir, payload_dir)
        zip_bytes = build_component_zip(component, payload_dir, run_id, full_config_hash, seed_sha,
                                        seed_generation_timestamp=manifest.get("generation_timestamp"),
                                        manifest_extra=manifest_extra)
        published = store.publish_bytes("Generated_Input", run_id, COMPONENTS[component]["filename"], zip_bytes)
        results[component] = {
            "path": str(published.path), "sha256": published.sha256,
            "reused": published.reused,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Produce run-scoped core/deployed Input bundles from the stored Seed.")
    parser.add_argument("--run-id", required=True, help="Explicit canonical run id (never inferred from 'latest').")
    parser.add_argument("--artifact-root", type=Path, default=None,
                        help="Live artifact store root; defaults to RULEREVEAL_ARTIFACT_ROOT or <repo>/reference_artifacts.")
    parser.add_argument("--components", default="all", choices=["core", "deployed", "llm", "tie", "all"])
    parser.add_argument("--staging-dir", type=Path, default=HERE / "_staging",
                        help="Scratch directory for seed extraction and payload staging.")
    args = parser.parse_args()

    run_id = validate_run_id(args.run_id)
    # "all" produces the Seed-derived components; the llm component is opt-in
    # because it additionally requires the stored Collected_Input evidence.
    components = ["core", "deployed"] if args.components == "all" else [args.components]
    results = produce(run_id, components, args.artifact_root, args.staging_dir)
    for component, info in results.items():
        state = "reused existing" if info["reused"] else "published"
        print(f"{component}: {state} {info['path']} (sha256 {info['sha256']})")


if __name__ == "__main__":
    main()
