"""Tests for the scientific-input fingerprint and the historical-witness
binding.

Positive tests prove the fingerprint IGNORES harmless differences (freeze /
generation timestamps, the rendered validation PDF, zip packaging order,
the tie artifact's embedded zip-level provenance checksums). Negative tests
prove it REJECTS every scientific change: Seed CSV content, configuration
identity, tie-structure content, and witness substitution — each raising
``ScientificInputMismatchError`` (an input-compatibility rejection distinct
from any software error) with the changed component named.
"""
from __future__ import annotations

import io
import json
import os
import zipfile
from pathlib import Path

import pytest

from rulereveal import scientific_fingerprint as sf

RUN_ID = "seed_2099_cfg_8f11d6007bac"


def _seed_zip_bytes(
    *,
    csv_rows: str = "menu_id,reward\nM-1,5\n",
    frozen_at: str = "2026-01-01T00:00:00+00:00",
    generation_timestamp: str = "2026-01-01T00:00:00+00:00",
    full_config_hash: str = "c" * 64,
    config_checksums: dict | None = None,
    pdf_bytes: bytes = b"%PDF-1.4 fake",
    member_order: tuple[str, ...] = ("manifest.json", "candidate/scheduling/menus.csv", "postgeneration_validation.pdf"),
) -> bytes:
    manifest = {
        "run_id": RUN_ID,
        "root_seed": 2099,
        "full_config_hash": full_config_hash,
        "config_checksums": config_checksums or {"configs/scheduling_generation.yaml": "a" * 64},
        "frozen_at": frozen_at,
        "generation_timestamp": generation_timestamp,
        "run_status": "frozen",
    }
    payload = {
        "manifest.json": json.dumps(manifest, sort_keys=True).encode(),
        "candidate/scheduling/menus.csv": csv_rows.encode(),
        "postgeneration_validation.pdf": pdf_bytes,
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for base in member_order:
            zf.writestr(f"{RUN_ID}/{base}", payload[base])
    return buffer.getvalue()


def _tie_zip_bytes(*, seed_package_sha: str = "e" * 64, cutoff: float = 1e-6) -> bytes:
    record = {
        "schema_version": "1.0",
        "artifact": "core_tie_structure",
        "run_id": RUN_ID,
        "float_margin_cutoff": cutoff,
        "derived_from": {"note": "n", "seed": {"seed_package_sha256": seed_package_sha,
                                               "core_matrices_sha256": "f" * 64}},
        "domains": {"scheduling": {"exact_ties": []}},
    }
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("tie_structure.json", json.dumps(record, sort_keys=True))
    return buffer.getvalue()


# ---------------------------------------------------------------- positive


def test_fingerprint_ignores_timestamps_pdf_and_packaging_order():
    base = sf.seed_scientific_fingerprint(_seed_zip_bytes())
    assert base == sf.seed_scientific_fingerprint(_seed_zip_bytes(
        frozen_at="2027-12-31T23:59:59+00:00",
        generation_timestamp="2027-12-31T23:59:59+00:00",
    ))
    assert base == sf.seed_scientific_fingerprint(_seed_zip_bytes(pdf_bytes=b"%PDF other render"))
    assert base == sf.seed_scientific_fingerprint(_seed_zip_bytes(
        member_order=("postgeneration_validation.pdf", "manifest.json", "candidate/scheduling/menus.csv"),
    ))


def test_tie_scientific_sha_ignores_embedded_zip_level_provenance():
    a = sf.tie_structure_scientific_sha256(_tie_zip_bytes(seed_package_sha="1" * 64))
    b = sf.tie_structure_scientific_sha256(_tie_zip_bytes(seed_package_sha="2" * 64))
    assert a == b


def test_binding_verifies_against_matching_inputs(tmp_path):
    seed = _seed_zip_bytes()
    tie = _tie_zip_bytes()
    witness = tmp_path / "witness.json.gz"
    witness.write_bytes(b"witness-bytes")
    binding = sf.build_binding(run_id=RUN_ID, seed_zip=seed, tie_zip=tie, witness_path=witness)
    fp = sf.verify_binding(
        binding, run_id=RUN_ID,
        seed_zip=_seed_zip_bytes(frozen_at="2028-01-01T00:00:00+00:00"),
        tie_zip=_tie_zip_bytes(seed_package_sha="9" * 64),
        witness_path=witness,
    )
    assert fp.combined == binding["combined_fingerprint"]


# ---------------------------------------------------------------- negative


def _binding(tmp_path):
    witness = tmp_path / "witness.json.gz"
    witness.write_bytes(b"witness-bytes")
    return (
        sf.build_binding(run_id=RUN_ID, seed_zip=_seed_zip_bytes(), tie_zip=_tie_zip_bytes(),
                         witness_path=witness),
        witness,
    )


def _mismatched_components(exc: sf.ScientificInputMismatchError) -> set[str]:
    return {m["component"] for m in exc.mismatches}


def test_changed_seed_csv_rejects_witness(tmp_path):
    binding, witness = _binding(tmp_path)
    with pytest.raises(sf.ScientificInputMismatchError) as err:
        sf.verify_binding(binding, run_id=RUN_ID,
                          seed_zip=_seed_zip_bytes(csv_rows="menu_id,reward\nM-1,6\n"),
                          tie_zip=_tie_zip_bytes(), witness_path=witness)
    assert "seed_scientific_fingerprint" in _mismatched_components(err.value)


def test_changed_configuration_identity_rejects_witness(tmp_path):
    binding, witness = _binding(tmp_path)
    with pytest.raises(sf.ScientificInputMismatchError) as err:
        sf.verify_binding(binding, run_id=RUN_ID,
                          seed_zip=_seed_zip_bytes(full_config_hash="d" * 64),
                          tie_zip=_tie_zip_bytes(), witness_path=witness)
    assert "seed_scientific_fingerprint" in _mismatched_components(err.value)


def test_changed_frozen_split_rejects_witness(tmp_path):
    binding, witness = _binding(tmp_path)
    with pytest.raises(sf.ScientificInputMismatchError) as err:
        sf.verify_binding(binding, run_id=RUN_ID, seed_zip=_seed_zip_bytes(),
                          tie_zip=_tie_zip_bytes(), witness_path=witness,
                          split_csv=b"agent_id,split\nX-1,calibration\n")
    assert "split_csv_sha256" in _mismatched_components(err.value)


def test_changed_tie_structure_rejects_witness(tmp_path):
    binding, witness = _binding(tmp_path)
    with pytest.raises(sf.ScientificInputMismatchError) as err:
        sf.verify_binding(binding, run_id=RUN_ID, seed_zip=_seed_zip_bytes(),
                          tie_zip=_tie_zip_bytes(cutoff=1e-5), witness_path=witness)
    assert "tie_structure_scientific_sha256" in _mismatched_components(err.value)


def test_substituted_witness_file_rejected(tmp_path):
    binding, witness = _binding(tmp_path)
    witness.write_bytes(b"different-witness-bytes")
    with pytest.raises(sf.ScientificInputMismatchError) as err:
        sf.verify_binding(binding, run_id=RUN_ID, seed_zip=_seed_zip_bytes(),
                          tie_zip=_tie_zip_bytes(), witness_path=witness)
    assert "witness_file_sha256" in _mismatched_components(err.value)


def test_mismatch_error_is_specific_class_with_actionable_message(tmp_path):
    binding, witness = _binding(tmp_path)
    with pytest.raises(sf.ScientificInputMismatchError) as err:
        sf.verify_binding(binding, run_id="seed_2027_cfg_000000000000",
                          seed_zip=_seed_zip_bytes(), tie_zip=_tie_zip_bytes(),
                          witness_path=witness)
    message = str(err.value)
    assert "scientific inputs changed" in message
    assert "never" in message and "reused" in message


def test_manifest_missing_science_keys_is_ordinary_error():
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr(f"{RUN_ID}/manifest.json", json.dumps({"run_id": RUN_ID}))
        zf.writestr(f"{RUN_ID}/candidate/scheduling/menus.csv", "menu_id\nM-1\n")
    with pytest.raises(ValueError, match="scientific-identity keys"):
        sf.seed_scientific_fingerprint(buffer.getvalue())


# ---------------------------------------------------------------- live store


LIVE = pytest.mark.skipif(
    os.environ.get("RULEREVEAL_TEST_USE_CONFIGURED_STORE") != "1",
    reason="live-store fingerprint checks need the configured artifact store",
)


@LIVE
def test_live_binding_verifies_and_matches_shipped_binding_file():
    from rulereveal.artifact_store import SEED_PACKAGE_FILENAME, ArtifactStore
    from rulereveal.tie_validation import GENERATED_TIE_FILENAME, default_witness_path

    store = ArtifactStore(None)
    seed = store.try_resolve("Seed", RUN_ID, SEED_PACKAGE_FILENAME)
    tie = store.try_resolve("Generated_Input", RUN_ID, GENERATED_TIE_FILENAME)
    if seed is None or tie is None:
        pytest.skip("Seed / tie structure not present in the configured store")
    binding = sf.load_binding()
    fp = sf.verify_binding(binding, run_id=RUN_ID, seed_zip=seed, tie_zip=tie,
                           witness_path=default_witness_path())
    assert fp.combined == binding["combined_fingerprint"]


@LIVE
def test_live_tie_validation_inputs_enforce_binding(tmp_path, monkeypatch):
    from rulereveal import tie_validation as tv
    from rulereveal.artifact_store import ArtifactStore

    store = ArtifactStore(None)
    try:
        store.resolve("Generated_Input", RUN_ID, tv.GENERATED_TIE_FILENAME)
    except Exception:
        pytest.skip("tie structure not present in the configured store")
    # A binding recorded against DIFFERENT scientific inputs must reject the
    # witness before any computation.
    tampered = dict(sf.load_binding())
    tampered["seed_scientific_fingerprint"] = "0" * 64
    tampered["combined_fingerprint"] = "0" * 64
    tampered_path = tmp_path / sf.BINDING_FILENAME
    tampered_path.write_text(json.dumps(tampered), encoding="utf-8")
    with pytest.raises(sf.ScientificInputMismatchError):
        tv.TieValidationInputs(store, RUN_ID, binding_path=tampered_path)
