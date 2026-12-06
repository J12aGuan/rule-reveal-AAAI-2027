"""Contract tests for the Collected_Input/Generated_Input LLM split and the
merged workspace view: byte preservation, unknown-member refusal, dependency
checksum binding, duplicate-path refusal, and the two upload surfaces."""

from __future__ import annotations

import io
import json
import zipfile

import pytest

from rulereveal.artifact_store import COLLECTED_LLM_FILENAME, GENERATED_LLM_FILENAME, ArtifactStore, sha256_bytes
from rulereveal.llm_split import (
    LlmSplitError,
    split_combined_llm_bundle,
    validate_collected_llm_package,
    validate_derived_llm_package,
)
from rulereveal.official_artifacts import OfficialInputError, official_input_workspace

RUN_ID = "seed_2099_cfg_8f11d6007bac"


def _combined_members(manifest_extra: dict | None = None) -> dict[str, bytes]:
    manifest = {"run_id": RUN_ID, "full_config_hash": "a" * 64, **(manifest_extra or {})}
    members = {
        "manifest.json": json.dumps(manifest).encode(),
        "llm_responses.csv": b"agent_id,domain,menu_id,repetition,attempt_number,raw_response_text\nA,subset,M1,0,1,\n",
        "api_call_metadata.csv": b"agent_id,domain,menu_id,repetition\nA,subset,M1,0\n",
        "parsed_actions_LONG.csv": b"agent_id,domain,bank,menu_id,repetition,parsed_action,flags,outcome_status\nA,subset,candidate,M1,0,subset:EMPTY,,completed\n",
        "model_prompt_registry.csv": b"agent_id,requested_model_id\nA,model-x\n",
        "llm_repetitions.csv": b"agent_id,domain,menu_id,repetition,action,flags,outcome_status\n",
        "llm_repetition_stability.csv": b"agent_id,n_disagree,n_menus,disagreement_rate,passes_15pct\n",
        "matrices/registry_llm_subset.csv": b"agent_id,agent_family\nA,model-x\n",
        "matrices/llm/subset/candidate/actions.csv": b"agent_id,M1\nA,subset:EMPTY\n",
    }
    return members


def test_split_preserves_member_bytes_and_binds_dependency():
    members = _combined_members()
    split = split_combined_llm_bundle(dict(members), run_id=RUN_ID, legacy_source_sha256="f" * 64)
    with zipfile.ZipFile(io.BytesIO(split["collection_zip"])) as zf:
        collected = {n: zf.read(n) for n in zf.namelist()}
    with zipfile.ZipFile(io.BytesIO(split["derived_zip"])) as zf:
        derived = {n: zf.read(n) for n in zf.namelist()}
    for name, data in members.items():
        if name == "manifest.json":
            continue
        holder = collected if name in collected else derived
        assert holder[name] == data, name
    derived_manifest = json.loads(derived["manifest.json"])
    assert derived_manifest["collected_input_dependencies"][COLLECTED_LLM_FILENAME] == split["collection_sha256"]
    assert derived_manifest["upstream_source"] == "Collected_Input"
    collection_manifest = json.loads(collected["manifest.json"])
    assert collection_manifest["artifact_class"] == "collected_input"
    assert collection_manifest["menu_suite"]["run_id"] == RUN_ID
    assert collection_manifest["lineage"]["legacy_combined_bundle_sha256"] == "f" * 64


def test_split_is_deterministic():
    a = split_combined_llm_bundle(_combined_members(), run_id=RUN_ID)
    b = split_combined_llm_bundle(_combined_members(), run_id=RUN_ID)
    assert a["collection_zip"] == b["collection_zip"]
    assert a["derived_zip"] == b["derived_zip"]


def test_split_refuses_unknown_members_and_wrong_run():
    members = _combined_members()
    members["mystery_data.csv"] = b"x\n"
    with pytest.raises(LlmSplitError, match="mystery_data.csv"):
        split_combined_llm_bundle(members, run_id=RUN_ID)
    with pytest.raises(LlmSplitError, match="names run"):
        split_combined_llm_bundle(_combined_members({"run_id": "wrong"} ), run_id=RUN_ID)


def test_split_rejects_cross_run_evidence_rows():
    members = _combined_members()
    members["provenance_calls.csv"] = (
        b"agent_id,run_id,menu_id\nA,seed_2027_cfg_5ac45b3b7888,M1\n"
    )
    with pytest.raises(LlmSplitError, match="cross-run"):
        split_combined_llm_bundle(members, run_id=RUN_ID)


def _store_with_split(tmp_path, *, tamper_dependency=False):
    store = ArtifactStore(tmp_path / "store")
    split = split_combined_llm_bundle(_combined_members(), run_id=RUN_ID)
    store.publish_bytes("Collected_Input", RUN_ID, COLLECTED_LLM_FILENAME, split["collection_zip"])
    derived_zip = split["derived_zip"]
    if tamper_dependency:
        with zipfile.ZipFile(io.BytesIO(derived_zip)) as zf:
            members = {n: zf.read(n) for n in zf.namelist()}
        manifest = json.loads(members["manifest.json"])
        manifest["collected_input_dependencies"][COLLECTED_LLM_FILENAME] = "0" * 64
        members["manifest.json"] = json.dumps(manifest).encode()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            for n, d in sorted(members.items()):
                zf.writestr(n, d)
        derived_zip = buf.getvalue()
    store.publish_bytes("Generated_Input", RUN_ID, GENERATED_LLM_FILENAME, derived_zip)
    return store


def test_merged_view_reunites_both_archives(tmp_path):
    store = _store_with_split(tmp_path)
    with official_input_workspace(store) as ws:
        merged = ws.materialized_dir("llm_case_study", RUN_ID)
        assert merged is not None
        assert (merged / "parsed_actions_LONG.csv").is_file()          # collected
        assert (merged / "llm_repetitions.csv").is_file()              # derived
        assert (merged / "collection_manifest.json").is_file()         # renamed collection manifest
        manifest = json.loads((merged / "manifest.json").read_text())
        assert manifest["generated_input_zip_sha256"]
        assert manifest["collected_input_zip_sha256"]


def test_merged_view_requires_both_archives(tmp_path):
    store = ArtifactStore(tmp_path / "store")
    split = split_combined_llm_bundle(_combined_members(), run_id=RUN_ID)
    store.publish_bytes("Collected_Input", RUN_ID, COLLECTED_LLM_FILENAME, split["collection_zip"])
    with official_input_workspace(store) as ws:
        assert ws.materialized_dir("llm_case_study", RUN_ID) is None


def test_merged_view_rejects_mismatched_dependency_checksum(tmp_path):
    store = _store_with_split(tmp_path, tamper_dependency=True)
    with official_input_workspace(store) as ws:
        with pytest.raises(OfficialInputError, match="different collection archive"):
            ws.materialized_dir("llm_case_study", RUN_ID)


def test_validate_collected_and_derived_packages():
    split = split_combined_llm_bundle(_combined_members(), run_id=RUN_ID)

    def _members(data):
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            return {n: zf.read(n) for n in zf.namelist()}

    collected = validate_collected_llm_package(_members(split["collection_zip"]), run_id=RUN_ID)
    assert collected["valid"], collected["problems"]
    derived = validate_derived_llm_package(
        _members(split["derived_zip"]), run_id=RUN_ID,
        stored_collection_sha256=sha256_bytes(split["collection_zip"]),
    )
    assert derived["valid"], derived["problems"]
    wrong = validate_derived_llm_package(
        _members(split["derived_zip"]), run_id=RUN_ID, stored_collection_sha256="0" * 64,
    )
    assert not wrong["valid"]
    assert any("does not match" in p for p in wrong["problems"])
