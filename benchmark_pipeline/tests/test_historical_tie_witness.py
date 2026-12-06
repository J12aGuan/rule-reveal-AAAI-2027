"""Provenance and admissibility tests for the preserved historical tie
witness (docs/provenance/historical_tie_witness.json.gz).

The witness is preserved historical Generated_Input EVIDENCE: extracted from
the checksum-verified historical Core that predates the tie audit. It is
never regenerated, never consulted by the production selector, and never
merged into the current Core; the tie-validation Output applies it only as an
explicit in-memory audit overlay.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import os
from pathlib import Path

import pytest

DOCS = Path(__file__).resolve().parents[1] / "docs" / "provenance"
WITNESS = DOCS / "historical_tie_witness.json.gz"
SIDECAR = DOCS / "historical_tie_witness.sha256"

# Provenance pins: the sha256 of the preserved historical Core the witness
# was extracted from, recorded at extraction time. This is provenance
# identity, not a scientific expectation.
HISTORICAL_CORE_SHA = "4c6724057310265331c74b882adc86ee7179a1005d75759080e7906aefac0dba"

BANK_ORDER = {"candidate": 0, "matched_deployment": 1, "shifted_deployment": 2}


@pytest.fixture(scope="module")
def witness():
    with gzip.open(WITNESS, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


def test_witness_file_and_sidecar_checksum():
    digest = hashlib.sha256(WITNESS.read_bytes()).hexdigest()
    recorded = SIDECAR.read_text().split()[0]
    assert digest == recorded


def test_witness_provenance_fields(witness):
    assert witness["schema_version"] == "1.0"
    assert witness["artifact_class"] == "preserved_historical_generated_input_evidence"
    assert witness["historical_core_source_sha256"] == HISTORICAL_CORE_SHA
    assert "not regenerated" in witness["not_to_be_confused_with"]
    proof = witness["completeness_proof"]
    assert proof["scheduling_cells_total"] == 305000
    assert proof["all_differing_cells_inside_recorded_tie_cells"] is True
    assert proof["subset_cells_identical_in_both_cores"] is True
    assert proof["every_differing_cell_action_proven_co_optimal"] is True


def test_witness_rows_complete_and_deterministically_ordered(witness):
    rows = witness["cells"]
    assert len(rows) == proofd_cells(witness)
    keys = [(BANK_ORDER[r["bank"]], r["agent_index"], r["menu_id"]) for r in rows]
    assert keys == sorted(keys)
    assert all(r["domain"] == "scheduling" for r in rows)
    differing = [r for r in rows if r["differs_from_current_default"]]
    assert len(differing) == witness["completeness_proof"]["cells_differing_between_cores"] == 26
    # every differing historical action is proven co-optimal
    assert all(r["co_optimal"] for r in differing)
    # rows whose action is not co-optimal are exactly the shared
    # float-preferred picks, and they never differ from the current default
    shared_float = [r for r in rows if not r["co_optimal"]]
    assert len(shared_float) == witness["completeness_proof"][
        "tie_cells_where_shared_pick_is_float_preferred"
    ]
    assert all(not r["differs_from_current_default"] for r in shared_float)


def proofd_cells(witness):
    return witness["completeness_proof"]["exact_tie_cells_recorded"]


def test_witness_never_consulted_by_selector_or_producers():
    repo = Path(__file__).resolve().parents[2]
    agents_src = (repo / "agent_runner" / "rulereveal" / "agents.py").read_text(encoding="utf-8")
    producer_src = (repo / "agent_runner" / "produce_inputs.py").read_text(encoding="utf-8")
    tie_src = (repo / "agent_runner" / "tie_structure.py").read_text(encoding="utf-8")
    for src in (agents_src, producer_src, tie_src):
        assert "historical_tie_witness" not in src


@pytest.mark.skipif(
    os.environ.get("RULEREVEAL_TEST_USE_CONFIGURED_STORE") != "1",
    reason="live-store admissibility check needs the configured artifact store",
)
def test_witness_admissible_against_live_tie_structure(witness):
    from rulereveal.artifact_store import ArtifactStore
    from rulereveal import tie_validation

    store = ArtifactStore(None)
    run_id = witness["run_id"]
    if store.try_resolve("Generated_Input", run_id, tie_validation.GENERATED_TIE_FILENAME) is None:
        pytest.skip("tie-structure artifact not yet published for this run")
    inputs = tie_validation.TieValidationInputs(store, run_id, witness_path=WITNESS)
    check = tie_validation.check_witness_against_tie_structure(inputs)
    assert check["aligned"]
    assert check["n_differing"] == 26
    assert check["every_differing_action_co_optimal"]
    assert not check["witness_actions_not_co_optimal_and_not_shared_pick"]
