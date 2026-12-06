"""Tests for the paper-deliverable bundle endpoints added to server.py:
deployed-algorithm / LLM upload (stage -> validate -> publish, reusing
the shared rulereveal.zip_staging infrastructure), and the three bundles'
readiness / validate / manifest / download endpoints.

Reuses test_server.py's `menu_run_dir` / `server_env` fixtures so these
tests exercise the exact same small, fast fixture run.
"""

from __future__ import annotations

import io
import json
import zipfile

import pandas as pd
import pytest

from tests.test_server import menu_run_dir, server_env  # noqa: F401


def _deployed_algorithm_zip(tmp_path, menu_run_dir, agent_id="ALG-1", data_source="external"):
    menus_df = pd.read_csv(menu_run_dir / "matched_deployment" / "subset" / "menus.csv", keep_default_na=False)
    matched_menu_ids = menus_df["menu_id"].tolist()
    shifted_df = pd.read_csv(menu_run_dir / "shifted_deployment" / "subset" / "menus.csv", keep_default_na=False)
    shifted_menu_ids = shifted_df["menu_id"].tolist()
    candidate_df = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv", keep_default_na=False)
    candidate_menu_ids = candidate_df["menu_id"].tolist()[:2]

    items_df = pd.read_csv(menu_run_dir / "candidate" / "subset" / "items.csv")
    first_item = items_df.iloc[0]["item_id"]

    registry_row = {
        "algorithm_agent_id": agent_id, "domain": "subset", "algorithm_family": "greedy_reward",
        "algorithm_name": "greedy_reward_v1", "algorithm_variant": "default", "implementation_version": "1.0",
        "deterministic": "true", "random_seed": "", "parameter_checksum": "abc123", "source_snapshot": "deadbeef",
        "represented_family": "false", "population_type": "deployed_algorithm", "source": "test",
    }

    zip_path = tmp_path / "deployed_algorithm_bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("deployed_algorithm_registry.csv", pd.DataFrame([registry_row]).to_csv(index=False))
        zf.writestr("manifest.json", json.dumps({"data_source": data_source}))
        for domain in ("subset", "scheduling"):
            choice_action = f"subset:{first_item}" if domain == "subset" else "schedule:EMPTY"
            candidate_actions = pd.DataFrame({"algorithm_agent_id": [agent_id]}).set_index("algorithm_agent_id")
            for menu_id in candidate_menu_ids:
                candidate_actions[menu_id] = choice_action
            zf.writestr(f"{domain}/candidate_actions.csv", candidate_actions.to_csv())

            matched_actions = pd.DataFrame({"algorithm_agent_id": [agent_id]}).set_index("algorithm_agent_id")
            for menu_id in matched_menu_ids:
                matched_actions[menu_id] = choice_action
            zf.writestr(f"{domain}/matched_deployment_actions.csv", matched_actions.to_csv())

            shifted_actions = pd.DataFrame({"algorithm_agent_id": [agent_id]}).set_index("algorithm_agent_id")
            for menu_id in shifted_menu_ids:
                shifted_actions[menu_id] = choice_action
            zf.writestr(f"{domain}/shifted_deployment_actions.csv", shifted_actions.to_csv())
    return zip_path


def _llm_bundle_zip(tmp_path, agent_id="LLM-1", data_source="external"):
    import hashlib

    template_text = "You are an assistant selecting items from a menu."
    registry_row = {
        "agent_id": agent_id, "provider": "openai", "requested_model_id": "gpt-4o-2024-08-06",
        "returned_model_id": "gpt-4o-2024-08-06", "dated_model_release": "2024-08-06", "base_model_identity": "gpt-4o",
        "prompt_config_id": "cfg1", "prompt_type": "reward",
        "prompt_template_text": template_text,
        "prompt_template_checksum": hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
        "domain": "subset", "status": "screening", "represented_family": "false", "population_type": "llm",
    }
    raw_response_text = "SELECTED: EMPTY"
    responses = [{"agent_id": agent_id, "domain": "subset", "menu_id": "M1", "repetition": 0, "attempt_number": 1, "raw_response_text": raw_response_text}]
    metadata_row = {
        "agent_id": agent_id, "domain": "subset", "menu_id": "M1", "repetition": 0, "attempt_number": 1,
        "prompt_template_id": "cfg1",
        "prompt_template_checksum": hashlib.sha256(template_text.encode("utf-8")).hexdigest(),
        "raw_response_id": f"{agent_id}-M1-0-1",
        "requested_model_id": "gpt-4o-2024-08-06", "returned_model_id": "gpt-4o-2024-08-06",
        "decoding_settings": "temperature=0", "randomness_statement": "minimized where supported",
        "timestamp": "2024-08-06T00:00:00Z", "prompt_tokens": 100, "completion_tokens": 5,
        "cost": 0.0005, "currency": "USD", "latency_seconds": 0.5, "provider_call_id": "call-1",
        "response_checksum": hashlib.sha256(raw_response_text.encode("utf-8")).hexdigest(),
        "parser_version": "1", "outcome_status": "completed",
    }
    zip_path = tmp_path / "llm_bundle.zip"
    with zipfile.ZipFile(zip_path, "w") as zf:
        zf.writestr("model_prompt_registry.csv", pd.DataFrame([registry_row]).to_csv(index=False))
        zf.writestr("api_call_metadata.csv", pd.DataFrame([metadata_row]).to_csv(index=False))
        zf.writestr("llm_responses.csv", pd.DataFrame(responses).to_csv(index=False))
        zf.writestr("manifest.json", json.dumps({"data_source": data_source}))
    return zip_path


# --- Deployed-algorithm upload --------------------------------------------------


def test_deployed_algorithm_upload_stage_and_publish_end_to_end(tmp_path, server_env, menu_run_dir):
    client, run_id, paths = server_env
    zip_path = _deployed_algorithm_zip(tmp_path, menu_run_dir)
    with open(zip_path, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/deployed-algorithm-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    assert stage_resp.status_code == 200
    body = stage_resp.json()
    assert body["valid"] is True
    staging_id = body["staging_id"]

    get_resp = client.get(f"/api/deployed-algorithm-uploads/{staging_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["valid"] is True

    publish_resp = client.post(f"/api/runs/{run_id}/deployed-algorithm-upload/publish", json={"staging_id": staging_id, "confirm": True})
    assert publish_resp.status_code == 200
    assert publish_resp.json()["published"] is True
    # External (official) bundles publish to the live artifact store only;
    # no persistent legacy slot is created.
    assert publish_resp.json()["published_to"] == "artifact_store"
    assert not (paths.deployed_algorithms_root / run_id).exists()
    from rulereveal.artifact_store import GENERATED_DEPLOYED_FILENAME, ArtifactStore

    assert ArtifactStore(None).try_resolve("Generated_Input", run_id, GENERATED_DEPLOYED_FILENAME) is not None

    checklist = client.get(f"/api/runs/{run_id}/deployed-algorithm-checklist")
    assert checklist.status_code == 200
    assert checklist.json()["valid"] is True
    assert checklist.json()["final_paper_eligible"] is True


def test_deployed_algorithm_upload_publish_requires_confirmation(tmp_path, server_env, menu_run_dir):
    client, run_id, _ = server_env
    zip_path = _deployed_algorithm_zip(tmp_path, menu_run_dir)
    with open(zip_path, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/deployed-algorithm-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    staging_id = stage_resp.json()["staging_id"]
    resp = client.post(f"/api/runs/{run_id}/deployed-algorithm-upload/publish", json={"staging_id": staging_id, "confirm": False})
    assert resp.status_code == 400


def test_deployed_algorithm_upload_discard(tmp_path, server_env, menu_run_dir):
    client, run_id, _ = server_env
    zip_path = _deployed_algorithm_zip(tmp_path, menu_run_dir)
    with open(zip_path, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/deployed-algorithm-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    staging_id = stage_resp.json()["staging_id"]
    discard_resp = client.post(f"/api/runs/{run_id}/deployed-algorithm-upload/discard", json={"staging_id": staging_id})
    assert discard_resp.status_code == 200
    assert client.get(f"/api/deployed-algorithm-uploads/{staging_id}").status_code == 404


def test_deployed_algorithm_checklist_no_bundle_published(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/deployed-algorithm-checklist")
    assert resp.status_code == 200
    assert resp.json()["valid"] is False


def test_deployed_algorithm_upload_demo_synthetic_not_paper_eligible(tmp_path, server_env, menu_run_dir):
    client, run_id, _ = server_env
    zip_path = _deployed_algorithm_zip(tmp_path, menu_run_dir, data_source="demo_synthetic")
    with open(zip_path, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/deployed-algorithm-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    body = stage_resp.json()
    assert body["valid"] is True
    assert body["final_paper_eligible"] is False


# --- LLM case-study upload ------------------------------------------------------


def test_llm_upload_stage_and_publish_end_to_end(tmp_path, server_env):
    client, run_id, paths = server_env
    zip_path = _llm_bundle_zip(tmp_path)
    with open(zip_path, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/llm-case-study-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    assert stage_resp.status_code == 200
    body = stage_resp.json()
    assert body["valid"] is True
    staging_id = body["staging_id"]

    publish_resp = client.post(f"/api/runs/{run_id}/llm-case-study-upload/publish", json={"staging_id": staging_id, "confirm": True})
    assert publish_resp.status_code == 200
    # External (official) combined LLM bundles are split at publication into
    # the two live-store categories (collected evidence + derived data); no
    # persistent legacy slot is created and member bytes are preserved.
    body = publish_resp.json()
    assert body["published_to"] == "artifact_store_split"
    assert not (paths.llm_case_study_root / run_id).exists()
    import io as _io
    import zipfile as _zipfile

    from rulereveal.artifact_store import COLLECTED_LLM_FILENAME, GENERATED_LLM_FILENAME, ArtifactStore

    store = ArtifactStore(None)
    collected = store.try_resolve("Collected_Input", run_id, COLLECTED_LLM_FILENAME)
    derived = store.try_resolve("Generated_Input", run_id, GENERATED_LLM_FILENAME)
    # This minimal bundle carries only collected-evidence members, so no
    # derived package is produced -- evidence never invents derivatives.
    assert collected is not None and derived is None

    def _member_map(data: bytes) -> dict:
        with _zipfile.ZipFile(_io.BytesIO(data)) as zf:
            return {zi.filename: zf.read(zi) for zi in zf.infolist() if not zi.is_dir() and zi.filename != "manifest.json"}

    uploaded = _member_map(zip_path.read_bytes())
    assert _member_map(collected.read_bytes()) == uploaded

    checklist = client.get(f"/api/runs/{run_id}/llm-case-study-checklist")
    assert checklist.status_code == 200
    assert checklist.json()["valid"] is True


def test_llm_upload_discard(tmp_path, server_env):
    client, run_id, _ = server_env
    zip_path = _llm_bundle_zip(tmp_path)
    with open(zip_path, "rb") as f:
        stage_resp = client.post(f"/api/runs/{run_id}/llm-case-study-upload/stage", files={"file": ("bundle.zip", f, "application/zip")})
    staging_id = stage_resp.json()["staging_id"]
    discard_resp = client.post(f"/api/runs/{run_id}/llm-case-study-upload/discard", json={"staging_id": staging_id})
    assert discard_resp.status_code == 200
    assert client.get(f"/api/llm-case-study-uploads/{staging_id}").status_code == 404


def test_llm_checklist_no_bundle_published(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/llm-case-study-checklist")
    assert resp.status_code == 200
    assert resp.json()["valid"] is False


# --- Demo/example ZIP downloads (rulereveal.demo_bundle_export, reused --------
# --- unchanged -- never a second, competing generator) -------------------------


def test_deployed_algorithm_demo_download_stages_and_validates_via_real_endpoint(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/deployed-algorithm-upload/demo-download")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert 'filename="DEMO_ONLY_deployed_algorithm_seed2099.zip"' in resp.headers["content-disposition"]

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["data_source"] == "demo_synthetic"
    assert manifest["run_id"] == run_id
    assert "DEMO_ONLY" in manifest["note"]
    assert "deployed_algorithm_registry.csv" in names

    # The exact same real stage/validate pipeline a human upload goes
    # through -- never a separate, hand-simulated check, and never a
    # special bypass just because it is a maintained Demo ZIP.
    stage_resp = client.post(
        f"/api/runs/{run_id}/deployed-algorithm-upload/stage",
        files={"file": ("demo.zip", io.BytesIO(resp.content), "application/zip")},
    )
    assert stage_resp.status_code == 200
    body = stage_resp.json()
    assert body["valid"] is True, body["bundle_errors"]
    assert body["data_source"] == "demo_synthetic"
    assert body["final_paper_eligible"] is False


def test_demo_download_streams_static_without_requiring_published_matrices(tmp_path, menu_run_dir):
    # Downloading a maintained static Demo ZIP is a pure byte-stream: it
    # never requires (or reads) any published matrix bundle, and never
    # stages/validates/publishes anything.
    from fastapi.testclient import TestClient

    from rulereveal.server import ServerPaths, create_app
    from tests.test_server import write_maintained_demo_zips

    data_root = menu_run_dir.parent.parent
    demo_data_root = tmp_path / "demo_data"
    write_maintained_demo_zips(menu_run_dir, demo_data_root)
    paths = ServerPaths(
        data_root=data_root, matrices_root=tmp_path / "no_matrices_here",
        results_root=tmp_path / "results", demo_data_root=demo_data_root,
    )
    client = TestClient(create_app(paths))
    resp = client.get(f"/api/runs/{menu_run_dir.name}/deployed-algorithm-upload/demo-download")
    assert resp.status_code == 200
    assert not (tmp_path / "no_matrices_here").exists()  # download created nothing


def test_demo_download_missing_maintained_zip_is_a_clear_error_not_regenerated(tmp_path, menu_run_dir):
    from fastapi.testclient import TestClient

    from rulereveal.server import ServerPaths, create_app

    data_root = menu_run_dir.parent.parent
    empty_demo_root = tmp_path / "empty_demo_data"  # deliberately no maintained ZIPs
    paths = ServerPaths(
        data_root=data_root, matrices_root=tmp_path / "matrices",
        results_root=tmp_path / "results", demo_data_root=empty_demo_root,
    )
    client = TestClient(create_app(paths))
    resp = client.get(f"/api/runs/{menu_run_dir.name}/deployed-algorithm-upload/demo-download")
    assert resp.status_code == 500
    assert "missing" in resp.json()["detail"].lower()


def test_llm_case_study_demo_download_stages_and_validates_via_real_endpoint(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/llm-case-study-upload/demo-download")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == "application/zip"
    assert 'filename="DEMO_ONLY_llm_case_study_seed2099.zip"' in resp.headers["content-disposition"]

    with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
        names = zf.namelist()
        manifest = json.loads(zf.read("manifest.json"))
    assert manifest["data_source"] == "demo_synthetic"
    assert manifest["run_id"] == run_id
    assert "DEMO_ONLY" in manifest["note"]
    assert "model_prompt_registry.csv" in names

    stage_resp = client.post(
        f"/api/runs/{run_id}/llm-case-study-upload/stage",
        files={"file": ("demo.zip", io.BytesIO(resp.content), "application/zip")},
    )
    assert stage_resp.status_code == 200
    body = stage_resp.json()
    assert body["valid"] is True, body["bundle_errors"]
    assert body["data_source"] == "demo_synthetic"
    assert body["final_paper_eligible"] is False


# --- Paper-bundle readiness/validate/manifest/download -------------------------


def test_main_results_readiness_blocked_without_study(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/readiness")
    assert resp.status_code == 200
    body = resp.json()
    assert body["readiness"] == "blocked"
    assert body["paper_eligible"] is False
    assert body["bundle_filename"] == "02_main_results_seed2099.zip"
    assert len(body["blocking_reasons"]) > 0


def test_main_results_validate_matches_readiness(server_env):
    client, run_id, _ = server_env
    readiness = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/readiness").json()
    validated = client.post(f"/api/runs/{run_id}/paper-bundles/main-results/validate").json()
    assert readiness["readiness"] == validated["readiness"]
    assert readiness["blocking_reasons"] == validated["blocking_reasons"]


def test_main_results_manifest_preview_reports_blocked(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/manifest")
    assert resp.status_code == 200
    body = resp.json()
    assert body["readiness"] == "blocked"
    assert body["final_paper_eligible"] is False
    assert body["file_list"] == []


def test_main_results_download_returns_409_when_blocked(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/main-results/download", params={"study_id": "00000000-0000-0000-0000-000000000000"})
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["readiness"] == "blocked"
    assert len(detail["blocking_reasons"]) > 0


def test_robustness_readiness_blocked_and_incomplete(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/readiness")
    assert resp.status_code == 200
    body = resp.json()
    assert body["readiness"] == "blocked"
    assert body["bundle_filename"] == "03_robustness_seed2099.zip"
    assert "deployment-bank bootstrap outputs" in " ".join(body["missing_components"])


def test_robustness_download_returns_409_when_blocked(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/robustness/download")
    assert resp.status_code == 409


def test_llm_case_study_readiness_blocked_without_upstream_identity(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/llm-case-study/readiness")
    assert resp.status_code == 200
    body = resp.json()
    assert body["readiness"] == "blocked"
    assert body["bundle_filename"] == "04_llm_case_study_seed2099.zip"
    assert any("main_results" in r for r in body["blocking_reasons"])


def test_llm_case_study_readiness_reports_upstream_identity_explicitly(server_env):
    client, run_id, _ = server_env
    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/llm-case-study/readiness",
        params={"main_results_result_id": "r1", "selected_menu_checksum": "c1", "calibration_analysis_id": "cal1", "frozen_threshold_id": "thr1"},
    )
    body = resp.json()
    assert body["upstream_identity"] == {
        "result_id": "r1", "selected_menu_checksum": "c1", "calibration_analysis_id": "cal1", "frozen_threshold_id": "thr1",
    }
    # Identity is fully recorded even though the bundle overall stays blocked (core matrices still demo_synthetic).
    assert "exact upstream identity chain explicitly recorded (never 'latest')" in body["completed_components"]


def test_llm_case_study_download_returns_409_when_blocked(server_env):
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/llm-case-study/download")
    assert resp.status_code == 409


def test_paper_bundle_get_endpoints_never_write_to_results_root(server_env):
    # Confirms readiness/manifest GETs never trigger recomputation --
    # results_root stays exactly as empty as it started.
    client, run_id, paths = server_env
    before = list(paths.results_root.rglob("*")) if paths.results_root.exists() else []
    client.get(f"/api/runs/{run_id}/paper-bundles/main-results/readiness")
    client.get(f"/api/runs/{run_id}/paper-bundles/main-results/manifest")
    client.get(f"/api/runs/{run_id}/paper-bundles/robustness/readiness")
    client.get(f"/api/runs/{run_id}/paper-bundles/llm-case-study/readiness")
    client.get(f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/readiness")
    client.get(f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/demo-readiness")
    after = list(paths.results_root.rglob("*")) if paths.results_root.exists() else []
    assert before == after


# --- 05 Content-Freeze Verification -----------------------------------------


def test_content_freeze_readiness_reports_each_unready_subject_bundle(server_env):
    """05 audits 01-04, so its readiness must name which of them is not ready
    rather than reporting a bare "blocked" a user cannot act on."""
    client, run_id, _ = server_env
    resp = client.get(f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/readiness")
    assert resp.status_code == 200
    body = resp.json()
    assert body["readiness"] in ("blocked", "incomplete")
    assert body["bundle_filename"] == "05_content_freeze_verification_seed2099.zip"
    joined = " ".join(body["missing_components"])
    assert "bundle is not ready" in joined
    assert body["paper_eligible"] is False


def test_content_freeze_demo_readiness_uses_the_demo_filename(server_env):
    client, run_id, _ = server_env
    body = client.get(f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/demo-readiness").json()
    assert body["bundle_filename"] == "DEMO_ONLY_05_content_freeze_verification_seed2099.zip"
    assert body["official_ready"] is False


def test_paper_scale_bootstrap_blocks_official_but_not_demo(server_env):
    """Paper scale is a requirement of the Official bundle only.

    Task 3 asserts REQUIRED_BOOTSTRAP_REPETITIONS on Official, so a
    below-design run there is a real blocker. On Demo the analyses record the
    shortfall inside the deliverable instead of raising, so blocking the Demo
    card on it would withhold exactly the file set that track exists to show.
    Neither track may quietly count the requirement as satisfied.
    """
    client, run_id, _ = server_env
    official = client.get(f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/readiness").json()
    demo = client.get(f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/demo-readiness").json()

    # This env has no robustness analysis at all -- a shortfall on both tracks.
    assert "bootstrap ran at paper scale" not in official["completed_components"]
    assert "bootstrap ran at paper scale" not in demo["completed_components"]
    # Official blocks on it; Demo names it without blocking on it.
    assert any("bootstrap" in m.lower() for m in official["missing_components"])
    assert not any("bootstrap" in m.lower() for m in demo["missing_components"])
    assert any("below paper scale" in c for c in demo["completed_components"])


def test_content_freeze_download_returns_409_when_not_ready(server_env):
    client, run_id, _ = server_env
    for suffix in ("download", "demo-download"):
        resp = client.get(f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/{suffix}")
        assert resp.status_code == 409, suffix


def test_content_freeze_validate_matches_readiness(server_env):
    client, run_id, _ = server_env
    for validate, readiness in (("validate", "readiness"), ("demo-validate", "demo-readiness")):
        posted = client.post(f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/{validate}").json()
        got = client.get(f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/{readiness}").json()
        assert posted == got, validate


def test_llm_identity_is_not_invented_when_no_study_is_named(server_env):
    """Naming no study must still yield no identity.

    The identity chain may be read out of a study the caller named; it may
    never be conjured from whatever happens to be on disk. With no study id
    the four fields stay None and the bundle stays unbuildable.
    """
    client, run_id, _ = server_env
    body = client.get(f"/api/runs/{run_id}/paper-bundles/llm-case-study/readiness").json()
    assert body["upstream_identity"] == {
        "result_id": None, "selected_menu_checksum": None,
        "calibration_analysis_id": None, "frozen_threshold_id": None,
    }
    assert any("identity" in c for c in body["missing_components"])


def test_llm_identity_prefers_an_explicitly_pinned_field_over_the_study(server_env):
    """A hand-pinned field is never overridden by the study's own value."""
    client, run_id, _ = server_env
    body = client.get(
        f"/api/runs/{run_id}/paper-bundles/llm-case-study/readiness",
        params={"main_results_result_id": "pinned-by-hand", "main_results_study_id": "no-such-study"},
    ).json()
    assert body["upstream_identity"]["result_id"] == "pinned-by-hand"


def test_llm_identity_from_an_unknown_study_is_empty_not_an_error(server_env):
    client, run_id, _ = server_env
    resp = client.get(
        f"/api/runs/{run_id}/paper-bundles/llm-case-study/readiness",
        params={"main_results_study_id": "0000-not-a-study"},
    )
    assert resp.status_code == 200
    assert resp.json()["upstream_identity"]["calibration_analysis_id"] is None


def _write_bootstrap_summary(analysis_dir, *, official, replicates, paper_eligible):
    from rulereveal.robustness_bundle import robustness_filename_for_track

    analysis_dir.mkdir(parents=True, exist_ok=True)
    name = robustness_filename_for_track("bootstrap_demo_summary.json", official=official)
    (analysis_dir / name).write_text(
        json.dumps({
            "final_paper_eligible": paper_eligible,
            "by_domain_regime": {
                f"c{i}": {"num_repetitions": n} for i, n in enumerate(replicates)
            },
        }),
        encoding="utf-8",
    )
    return name


@pytest.mark.parametrize("official", [True, False])
def test_bootstrap_readme_line_reports_paper_scale_as_paper_scale(tmp_path, official):
    """A paper-scale bootstrap must not be described as a smoke test.

    The Official README hard-coded "a SMOKE-TEST repetition count (not the
    paper's own claimed replicate count)". Once the official bootstrap was
    re-run at 500 replicates that line shipped inside a submission bundle
    saying the opposite of the bootstrap_summary.json packaged beside it.
    """
    from rulereveal.robustness_bundle import (
        PAPER_SCALE_BOOTSTRAP_REPLICATES,
        bootstrap_scale_readme_lines,
    )

    _write_bootstrap_summary(
        tmp_path, official=official,
        replicates=[PAPER_SCALE_BOOTSTRAP_REPLICATES], paper_eligible=True,
    )
    text = " ".join(bootstrap_scale_readme_lines(tmp_path, official=official))
    assert str(PAPER_SCALE_BOOTSTRAP_REPLICATES) in text
    assert "smoke-test" not in text.lower()
    assert "at or above" in text


@pytest.mark.parametrize("official", [True, False])
def test_bootstrap_readme_line_reports_smoke_scale_as_smoke_scale(tmp_path, official):
    from rulereveal.robustness_bundle import bootstrap_scale_readme_lines

    _write_bootstrap_summary(tmp_path, official=official, replicates=[20], paper_eligible=False)
    text = " ".join(bootstrap_scale_readme_lines(tmp_path, official=official))
    assert "20 replicates" in text
    assert "smoke-test" in text.lower()
    assert "BELOW" in text


def test_bootstrap_readme_line_reports_a_range_when_coordinates_disagree(tmp_path):
    """A partially re-run bootstrap must not be described by one coordinate's
    count as if it applied to all of them."""
    from rulereveal.robustness_bundle import bootstrap_scale_readme_lines

    _write_bootstrap_summary(tmp_path, official=True, replicates=[20, 500], paper_eligible=True)
    text = " ".join(bootstrap_scale_readme_lines(tmp_path, official=True))
    assert "20-500 replicates" in text
    # The weakest coordinate governs: a set containing a 20-replicate
    # coordinate is not paper scale.
    assert "BELOW" in text


def test_bootstrap_readme_line_names_the_file_when_the_summary_is_unreadable(tmp_path):
    """Saying nothing is correct; guessing a scale is what must not happen."""
    from rulereveal.robustness_bundle import bootstrap_scale_readme_lines

    text = " ".join(bootstrap_scale_readme_lines(tmp_path / "nonexistent", official=True))
    assert "bootstrap_summary.json" in text
    assert "smoke-test" not in text.lower()
    assert "at or above" not in text


def test_content_freeze_audits_exactly_the_set_the_reproducibility_package_wraps(server_env):
    """05 and 06 must never disagree about whether the inputs exist.

    They read the same four subject bundles, so any divergence in which four
    they consult would let one card call the set ready while the other does
    not.
    """
    client, run_id, _ = server_env
    five = client.get(f"/api/runs/{run_id}/paper-bundles/content-freeze-verification/readiness").json()
    six = client.get(f"/api/runs/{run_id}/paper-bundles/reproducibility-package/readiness").json()
    subject_inputs = [i for i in five["required_inputs"] if i.endswith("bundle ready")]
    assert subject_inputs == six["required_inputs"]
