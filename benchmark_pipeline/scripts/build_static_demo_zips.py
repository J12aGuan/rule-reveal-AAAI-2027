"""Offline maintenance builder for the three maintained static DEMO_ONLY
Agent Data input ZIPs.

Builds the core / deployed-algorithm / LLM demo input datasets against the
FROZEN seed-2099 menu banks (read-only), embeds unmistakable DEMO_ONLY
provenance into every manifest, validates each ZIP through the REAL
production validators, and writes them to
``static/demo_data/<run_id>/``.

This is an EXPLICIT repository-maintenance action. Production download
behavior only streams the resulting files -- the server never runs this and
never regenerates a missing ZIP. Re-run this script (and commit the result)
whenever a maintained demo input dataset must change.

Usage:
    python scripts/build_static_demo_zips.py
"""
from __future__ import annotations

import hashlib
import io
import json
import tempfile
import zipfile
from pathlib import Path

import pandas as pd

from rulereveal import demo_bundle_export as dbe
from rulereveal.deployed_algorithm_ingestion import (
    stage_deployed_algorithm_bundle,
    validate_staged_deployed_algorithm_bundle,
)
from rulereveal.llm_ingestion import stage_llm_bundle, validate_staged_llm_bundle
from rulereveal.matrix_upload import derive_bundle_id_from_checksums, stage_bundle, validate_staged_bundle
from rulereveal.server import MAINTAINED_DEMO_INPUT_FILENAMES

REPO = Path(__file__).resolve().parent.parent
RUN_ID = "seed_2099_cfg_8f11d6007bac"
FULL_HASH = "8f11d6007bac9374d14de170bfe78e29bce7b9c9907562691d1278b47af1d67e"
MENU_RUN_DIR = REPO / "data" / "generated" / "runs" / RUN_ID
OUT_DIR = REPO / "static" / "demo_data" / RUN_ID

DEMO_WARNING = (
    "DEMO_ONLY -- SYNTHETIC demo_synthetic data. NOT paper-eligible and NOT an "
    "official seed-2099 scientific result. For rehearsing the ingestion/analysis "
    "pipeline only; never use these numbers as paper evidence."
)


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _valid_choice_ids(menu_run_dir: Path) -> dict[str, dict[str, set[str]]]:
    choice_file_by_domain = {"subset": ("items.csv", "item_id"), "scheduling": ("jobs.csv", "job_id")}
    result: dict[str, dict[str, set[str]]] = {}
    for domain, (choice_file, choice_col) in choice_file_by_domain.items():
        by_menu: dict[str, set[str]] = {}
        for bank in ("candidate", "matched_deployment", "shifted_deployment"):
            df = pd.read_csv(menu_run_dir / bank / domain / choice_file)
            for menu_id, group in df.groupby("menu_id"):
                by_menu.setdefault(menu_id, set()).update(group[choice_col])
        result[domain] = by_menu
    return result


def _provenance(manifest: dict, population_type: str, non_manifest_checksums: dict[str, str]) -> dict:
    merged = dict(manifest)
    # dataset_id must be the SAME canonical bundle identity every downstream
    # bundle's provenance references (rulereveal.matrix_upload.derive_bundle_
    # id, computed by server.py's _input_bundle_identity at real bundle-build
    # time) -- never a second, differently-formulaed id, or an input's own
    # manifest and the bundles that reference it silently disagree on "the"
    # id for the identical file content.
    dataset_id = merged.get("bundle_id") or derive_bundle_id_from_checksums(
        non_manifest_checksums, RUN_ID, FULL_HASH,
    )
    merged.update({
        "artifact_class": "demo_input",
        "data_source": "demo_synthetic",
        "paper_eligible": False,
        "not_paper_eligible": True,
        "official_result": False,
        "run_id": RUN_ID,
        "full_config_hash": FULL_HASH,
        "population_type": merged.get("population_type", population_type),
        "bundle_id": dataset_id,
        "dataset_id": dataset_id,
        "schema_version": merged.get("schema_version", 1),
        "maintained_static_demo_input": True,
        "deterministic": True,
        "demo_warning": DEMO_WARNING,
        "demo_input_file_checksums": non_manifest_checksums,
    })
    return merged


def _augment_zip_bytes(zip_bytes: bytes, population_type: str) -> bytes:
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        entries = {name: zf.read(name) for name in zf.namelist()}
    checksums = {name: _sha256(data) for name, data in entries.items() if name != "manifest.json"}
    manifest = json.loads(entries.get("manifest.json", b"{}"))
    entries["manifest.json"] = json.dumps(
        _provenance(manifest, population_type, checksums), indent=2, sort_keys=True
    ).encode()
    out = io.BytesIO()
    with zipfile.ZipFile(out, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(entries):
            zf.writestr(name, entries[name])
    return out.getvalue()


def build_core(tmp: Path) -> bytes:
    staging = tmp / "core" / RUN_ID
    dbe.build_demo_core_matrix_bundle(MENU_RUN_DIR, staging)
    manifest = json.loads((staging / "manifest.json").read_text())
    checksums = {
        str(p.relative_to(staging)): _sha256(p.read_bytes())
        for p in sorted(staging.rglob("*")) if p.is_file() and p.name != "manifest.json"
    }
    (staging / "manifest.json").write_text(
        json.dumps(_provenance(manifest, "core_agents", checksums), indent=2, sort_keys=True)
    )
    return dbe.zip_core_matrix_bundle(staging)


def build_deployed(tmp: Path) -> bytes:
    staging = tmp / "core_for_alg" / RUN_ID
    dbe.build_demo_core_matrix_bundle(MENU_RUN_DIR, staging)
    raw = dbe.build_demo_deployed_algorithm_bundle(MENU_RUN_DIR, staging, FULL_HASH, RUN_ID)
    return _augment_zip_bytes(raw, "deployed_algorithm")


# The real, deterministic subset/matched_deployment selected-menu suite for
# this exact frozen run (RUN_ID/FULL_HASH) under the controlled-channel
# reference roster (rulereveal.controlled_demo_fixture) at budget=8 --
# empirically verified by actually running rulereveal.j3.rulereveal_greedy
# against this frozen run's real 500-menu subset candidate bank. Used so the
# demo LLM Case Study input's responses cover the SAME menus a Main Results
# demo study actually selects, letting Bundle 04's quantitative evaluation
# (regret/novelty/selective-risk across the full final selected-menu set)
# run against real, matching data rather than an arbitrary unrelated menu.
# If the reference roster or menu bank configuration ever changes, this list
# must be regenerated by rerunning the real selection (never hand-adjusted).
SUBSET_MATCHED_SELECTED_MENU_IDS = [
    "SUB-CAND-000017", "SUB-CAND-000020", "SUB-CAND-000010", "SUB-CAND-000005",
    "SUB-CAND-000029", "SUB-CAND-000001", "SUB-CAND-000008", "SUB-CAND-000018",
]

# Real menu IDs from the matched_deployment/shifted_deployment subset banks
# (NOT the candidate bank the selected-menu IDs above come from) -- give the
# stable "final" demo LLM agent real, independently-sourced deployment
# evidence so Bundle 04's quantitative evaluation can compute genuine
# matched vs shifted actual regret rather than being blocked for missing
# deployment evidence. Items I01/I02 are present on every one of these
# menus (verified against the real frozen bank), matching the same
# response pattern used for the candidate/selected menus above.
SUBSET_MATCHED_DEPLOYMENT_SAMPLE_MENU_IDS = ["SUB-MATCH-000001", "SUB-MATCH-000002", "SUB-MATCH-000003"]
SUBSET_SHIFTED_DEPLOYMENT_SAMPLE_MENU_IDS = ["SUB-SHIFT-000001", "SUB-SHIFT-000002", "SUB-SHIFT-000003"]


def build_llm(tmp: Path) -> bytes:
    raw = dbe.build_demo_llm_case_study_bundle(
        SUBSET_MATCHED_SELECTED_MENU_IDS, FULL_HASH, RUN_ID,
        matched_deployment_menu_ids=SUBSET_MATCHED_DEPLOYMENT_SAMPLE_MENU_IDS,
        shifted_deployment_menu_ids=SUBSET_SHIFTED_DEPLOYMENT_SAMPLE_MENU_IDS,
    )
    return _augment_zip_bytes(raw, "llm")


def validate_core(tmp: Path, zip_bytes: bytes) -> dict:
    zp = tmp / "v_core.zip"; zp.write_bytes(zip_bytes)
    staged = stage_bundle(zp, tmp / "vs_core" / RUN_ID)
    return validate_staged_bundle(staged, MENU_RUN_DIR)


def validate_deployed(tmp: Path, zip_bytes: bytes) -> dict:
    staging = tmp / "core_ids" / RUN_ID
    dbe.build_demo_core_matrix_bundle(MENU_RUN_DIR, staging)
    reg = pd.read_csv(staging / "agent_registry.csv")
    zp = tmp / "v_alg.zip"; zp.write_bytes(zip_bytes)
    staged = stage_deployed_algorithm_bundle(zp, tmp / "vs_alg")
    return validate_staged_deployed_algorithm_bundle(
        staged, valid_choice_ids_by_domain_and_menu=_valid_choice_ids(MENU_RUN_DIR),
        reference_agent_ids=set(reg[reg["split"] == "reference"]["agent_id"]),
        calibration_agent_ids=set(reg[reg["split"] == "calibration"]["agent_id"]),
        test_agent_ids=set(reg[reg["split"] == "test"]["agent_id"]),
    )


def validate_llm(tmp: Path, zip_bytes: bytes) -> dict:
    zp = tmp / "v_llm.zip"; zp.write_bytes(zip_bytes)
    staged = stage_llm_bundle(zp, tmp / "vs_llm")
    return validate_staged_llm_bundle(
        staged, valid_choice_ids_by_domain_and_menu=_valid_choice_ids(MENU_RUN_DIR), min_repetitions=3,
    )


def main() -> None:
    targets = {
        MAINTAINED_DEMO_INPUT_FILENAMES["core"]: (build_core, validate_core, "core_agents"),
        MAINTAINED_DEMO_INPUT_FILENAMES["deployed_algorithm"]: (build_deployed, validate_deployed, "deployed_algorithm"),
        MAINTAINED_DEMO_INPUT_FILENAMES["llm_case_study"]: (build_llm, validate_llm, "llm"),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        for filename, (builder, validator, _pop) in targets.items():
            zb = builder(tmp)
            result = validator(tmp, zb)
            assert result.get("valid"), f"{filename} FAILED real validator: {result.get('bundle_errors')}"
            assert result.get("final_paper_eligible") is False, f"{filename} unexpectedly paper-eligible"
            (OUT_DIR / filename).write_bytes(zb)
            print(f"OK  {filename}  size={len(zb)}  sha256={_sha256(zb)}")
    print(f"\nWritten to: {OUT_DIR}")


if __name__ == "__main__":
    main()
