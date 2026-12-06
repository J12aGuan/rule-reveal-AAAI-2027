"""The optional Collected_Input raw harness cache (04_llm_raw_cache.zip):
staging-rule replay semantics in agent_runner/llm_derive_2099.stage_raw_cache
and the produce_inputs plumbing that resolves, extracts and manifest-binds the
archive. No scientific execution, no agents, no APIs."""

from __future__ import annotations

import importlib.util
import io
import json
import sys
import zipfile
from pathlib import Path

import pytest

from rulereveal.artifact_store import ArtifactStore
from tests.conftest import REPO_ROOT

AGENT_RUNNER = REPO_ROOT.parent / "agent_runner"
RUN_ID = "seed_2099_cfg_8f11d6007bac"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    saved = list(sys.path)
    sys.path.insert(0, str(AGENT_RUNNER))
    sys.path.insert(0, str(AGENT_RUNNER / "scripts"))
    try:
        spec.loader.exec_module(module)
    finally:
        sys.path[:] = saved
    return module


@pytest.fixture()
def llm_derive():
    return _load("llm_derive_2099_under_test", AGENT_RUNNER / "llm_derive_2099.py")


@pytest.fixture()
def produce_inputs():
    return _load("produce_inputs_under_test", AGENT_RUNNER / "produce_inputs.py")


def _record(bank: str, menu: str, action: str, model="gpt-test", persona="terse", flags=None):
    return json.dumps({
        "cache_key": "0" * 24, "run_id": RUN_ID, "backend": "test",
        "model_pinned": model, "persona": persona, "bank": bank,
        "menu_id": menu, "action": action, "flags": flags or [], "ts": 1.0,
    })


# --- staging-rule replay ------------------------------------------------------


def test_stage_raw_cache_last_write_wins_across_files_and_lines(tmp_path, llm_derive):
    cache = tmp_path / "llm_runs_2099"
    cache.mkdir()
    # Same (bank, menu) key three times: two lines in _full_p0, one in _full_p1.
    (cache / "test_gpt-test_terse_full_p0.jsonl").write_text(
        _record("candidate", "M1", "subset:I01") + "\n" + _record("candidate", "M1", "subset:I02") + "\n"
    )
    (cache / "test_gpt-test_terse_full_p1.jsonl").write_text(
        _record("candidate", "M1", "subset:I03") + "\n" + _record("candidate", "M2", "subset:I01") + "\n"
    )
    cells = llm_derive.stage_raw_cache(cache)
    assert list(cells) == ["test_gpt-test_terse"]
    recs = cells["test_gpt-test_terse"]
    # Later file wins over both earlier lines; line order wins within a file.
    assert recs[("candidate", "M1")]["action"] == "subset:I03"
    assert recs[("candidate", "M2")]["action"] == "subset:I01"


def test_stage_raw_cache_sorts_part_files_lexicographically(tmp_path, llm_derive):
    # The committed rule sorts filenames as strings: "_full_p10" < "_full_p2".
    cache = tmp_path / "llm_runs_2099"
    cache.mkdir()
    (cache / "cell_full_p10.jsonl").write_text(_record("candidate", "M1", "subset:I01") + "\n")
    (cache / "cell_full_p2.jsonl").write_text(_record("candidate", "M1", "subset:I02") + "\n")
    cells = llm_derive.stage_raw_cache(cache)
    assert cells["cell"][("candidate", "M1")]["action"] == "subset:I02"


def test_stage_raw_cache_ignores_screen_files_and_requires_part_files(tmp_path, llm_derive):
    cache = tmp_path / "llm_runs_2099"
    cache.mkdir()
    (cache / "cell_c1.jsonl").write_text(_record("candidate", "M1", "subset:I01") + "\n")
    with pytest.raises(llm_derive.LlmDeriveError):
        llm_derive.stage_raw_cache(cache)
    (cache / "cell_full.jsonl").write_text(_record("candidate", "M1", "subset:I02") + "\n")
    cells = llm_derive.stage_raw_cache(cache)
    # The two-pass screen files (_c1/_c2) are never staging input.
    assert cells["cell"][("candidate", "M1")]["action"] == "subset:I02"


def test_stage_raw_cache_tolerates_zero_length_part_files(tmp_path, llm_derive):
    cache = tmp_path / "llm_runs_2099"
    cache.mkdir()
    (cache / "cell_full.jsonl").write_text("")  # harness wrote empty placeholders
    (cache / "cell_full_p0.jsonl").write_text(_record("candidate", "M1", "subset:I01") + "\n")
    cells = llm_derive.stage_raw_cache(cache)
    assert len(cells["cell"]) == 1


# --- produce_inputs plumbing --------------------------------------------------


def _publish_raw_cache_zip(store: ArtifactStore, run_id: str, manifest_run_id=None):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        if manifest_run_id is not None:
            zf.writestr("manifest.json", json.dumps({"run_id": manifest_run_id}))
        zf.writestr("llm_runs_2099/cell_full_p0.jsonl", _record("candidate", "M1", "subset:I01") + "\n")
    return store.publish_bytes("Collected_Input", run_id, "04_llm_raw_cache.zip", buffer.getvalue())


def test_extract_raw_cache_absent_returns_none(tmp_path, produce_inputs):
    store = ArtifactStore(tmp_path / "store")
    assert produce_inputs._extract_raw_cache(store, RUN_ID, tmp_path / "staging") is None


def test_extract_raw_cache_extracts_and_hashes(tmp_path, produce_inputs):
    store = ArtifactStore(tmp_path / "store")
    published = _publish_raw_cache_zip(store, RUN_ID, manifest_run_id=RUN_ID)
    result = produce_inputs._extract_raw_cache(store, RUN_ID, tmp_path / "staging")
    assert result is not None
    extracted, sha = result
    assert sha == published.sha256
    assert (extracted / "llm_runs_2099" / "cell_full_p0.jsonl").is_file()


def test_extract_raw_cache_rejects_foreign_run(tmp_path, produce_inputs):
    store = ArtifactStore(tmp_path / "store")
    _publish_raw_cache_zip(store, RUN_ID, manifest_run_id="seed_2027_cfg_5ac45b3b7888")
    with pytest.raises(SystemExit, match="refusing to mix runs"):
        produce_inputs._extract_raw_cache(store, RUN_ID, tmp_path / "staging")


def test_derive_cross_checks_cache_agents_against_collection(tmp_path, llm_derive):
    """A raw cache naming different eligible agents than the exported
    collection is an evidence inconsistency, not something to silently
    reconcile."""
    collection = tmp_path / "collection"
    collection.mkdir()
    header = "agent_id,domain,bank,menu_id,repetition,parsed_action,flags,outcome_status\n"
    (collection / "parsed_actions_LONG.csv").write_text(
        header + "\n".join(
            f"LLM-gpt-test-terse,subset,{bank},M{i},0,subset:I01,,ok"
            for bank, n in (("candidate", 500), ("matched", 250), ("shifted", 250))
            for i in range(n)
        ) + "\n"
    )
    (collection / "model_prompt_registry.csv").write_text(
        "agent_id,requested_model_id\nLLM-gpt-test-terse,gpt-test\n"
    )
    cache = tmp_path / "cache" / "llm_runs_2099"
    cache.mkdir(parents=True)
    # 1000 complete cells, but for a DIFFERENT persona than the collection's.
    lines = [
        _record(bank, f"M{i}", "subset:I01", persona="satisficer")
        for bank, n in (("candidate", 500), ("matched", 250), ("shifted", 250))
        for i in range(n)
    ]
    (cache / "test_gpt-test_satisficer_full.jsonl").write_text("\n".join(lines) + "\n")
    # The cross-check fires before any science runs; stub the scientific
    # imports (agent_runner's run_n3 / rulereveal.domains shadow different
    # packages inside the benchmark test env).
    import types

    import rulereveal as benchmark_rulereveal

    stub_run_n3 = types.ModuleType("run_n3")
    stub_run_n3.ROOT = ""
    stub_domains = types.ModuleType("rulereveal.domains")
    stub_domains.exact_regret_vector = lambda F, w: None
    saved_modules = {k: sys.modules.get(k) for k in ("run_n3", "rulereveal.domains")}
    sys.modules["run_n3"] = stub_run_n3
    sys.modules["rulereveal.domains"] = stub_domains
    benchmark_rulereveal.domains = stub_domains
    try:
        with pytest.raises(llm_derive.LlmDeriveError, match="disagree on eligible agents"):
            llm_derive.derive(collection, tmp_path / "seed", tmp_path / "out",
                              raw_cache_dir=tmp_path / "cache")
    finally:
        del benchmark_rulereveal.domains
        for k, v in saved_modules.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
