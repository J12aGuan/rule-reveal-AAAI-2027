"""Tests for the compact tie-possibility record (agent_runner/tie_structure.py).

Contract under test: complete tie coverage, exact-score correctness,
deterministic ordering and byte-identical regeneration, no dependency on
historical actions, and no effect on the production selector.
"""
from __future__ import annotations

import json
import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

AGENT_RUNNER = Path(__file__).resolve().parents[2] / "agent_runner"
sys.path.insert(0, str(AGENT_RUNNER))

import tie_audit  # noqa: E402
import tie_structure  # noqa: E402


class _Linear:
    """Minimal stand-in matching the production LinearAgent duck type."""

    def __init__(self, w, filter_rule=None):
        self.w = np.asarray(w, dtype=float)
        self.filter_rule = filter_rule

    def act(self, feats, aux, raw, index):
        return int(np.argmax(feats @ self.w))


class _Opaque:
    """Learned-agent stand-in: no exposed objective."""


def _menu(mid, acts, feats):
    feats = np.asarray(feats, dtype=float)
    return {
        "mid": mid,
        "acts": [tuple(a) for a in acts],
        "F": feats,
        "aux": np.zeros(len(acts)),
        "raw": None,
        "index": {tuple(a): k for k, a in enumerate(acts)},
    }


def _encode(bank, menu, action):
    if not action:
        return "toy:EMPTY"
    return "toy:" + "|".join(f"E{i}" for i in action)


def _frames_for(banks, design, encode=_encode):
    """Core action frames exactly as the production selector would emit."""
    frames = {}
    for bank, menus in banks.items():
        cols = {"agent_id": [f"AGENT-{i:03d}" for i in range(len(design))]}
        for menu in menus:
            selections = []
            for agent in design:
                if hasattr(agent, "act"):
                    k = agent.act(menu["F"], menu["aux"], menu["raw"], menu["index"])
                else:
                    k = 0
                selections.append(encode(bank, menu, menu["acts"][k]))
            cols[menu["mid"]] = selections
        frames[bank] = pd.DataFrame(cols)
    return frames


@pytest.fixture()
def toy():
    # action 0 and 1 exactly tied under w=(1,1); action 2 strictly worse.
    menu_tied = _menu("M-001", [(0,), (1,), (2,)], [[2.0, 3.0], [3.0, 2.0], [1.0, 1.0]])
    # no tie
    menu_clear = _menu("M-002", [(0,), (1,)], [[5.0, 0.0], [1.0, 0.0]])
    # float-preferred near-tie: float(0.1+0.2) == 0.30000000000000004, so both
    # actions score float-equal and argmax keeps index 0 — but exactly,
    # 0.1+0.2 < 0.30000000000000004, so the production pick is exactly
    # suboptimal by ~2.8e-17.
    menu_float = _menu("M-003", [(0,), (1,)], [[0.1, 0.2], [0.30000000000000004, 0.0]])
    banks = {"alpha": [menu_tied, menu_clear, menu_float]}
    design = [_Linear([1.0, 1.0]), _Linear([1.0, 1.0]), _Linear([2.0, 0.5])]
    return banks, design


def _record(banks, design):
    frames = _frames_for(banks, design)
    return tie_structure.build_domain_tie_record("toy", banks, design, _encode, frames)


def test_complete_tie_coverage_and_exact_scores(toy):
    banks, design = toy
    record = _record(banks, design)
    tied = [c for c in record["exact_ties"] if c["menu_id"] == "M-001"]
    # both identical-weight agents tie on M-001; the third agent does not
    assert {c["agent_index"] for c in tied} == {0, 1}
    for cell in tied:
        assert cell["co_optimal_actions"] == ["toy:E0", "toy:E1"]
        assert cell["co_optimal_features"] == [[2.0, 3.0], [3.0, 2.0]]
        assert cell["tie_set_size"] == 2
        assert Fraction(cell["exact_optimal_score"]) == Fraction(5)
        assert cell["kind"] == "linear_exact"
    assert not any(c["menu_id"] == "M-002" for c in record["exact_ties"])
    assert record["cells_total"] == 9


def test_float_preferred_near_ties_recorded_separately(toy):
    banks, design = toy
    record = _record(banks, design)
    near = [c for c in record["float_preferred_near_ties"] if c["menu_id"] == "M-003"]
    # w=(1,1): float(0.1+0.2)=0.30000000000000004 > 0.3, but exactly
    # 0.1+0.2 < 0.3 as float64 rationals -> production pick is exactly suboptimal
    assert {c["agent_index"] for c in near} == {0, 1}
    for cell in near:
        assert cell["selected_action"] == "toy:E0"
        assert cell["exact_optimal_actions"] == ["toy:E1"]
        assert Fraction(cell["exact_score_deficit"]) > 0
    # near-ties never appear among exact ties
    keys_exact = {(c["agent_index"], c["menu_id"]) for c in record["exact_ties"]}
    assert not any((c["agent_index"], c["menu_id"]) in keys_exact for c in near)


def test_consistency_groups_capture_identical_scorers(toy):
    banks, design = toy
    record = _record(banks, design)
    tied = {c["agent_index"]: c for c in record["exact_ties"] if c["menu_id"] == "M-001"}
    assert tied[0]["consistency_group"] == tied[1]["consistency_group"]


def test_canonical_rule_selections_are_co_optimal_and_neutral(toy):
    banks, design = toy
    record = _record(banks, design)
    for cell in record["exact_ties"]:
        sels = cell["canonical_rule_selections"]
        assert set(sels) == set(tie_audit.CANONICAL_RULES)
        for action in sels.values():
            assert action in cell["co_optimal_actions"]
        # enumeration order in the toy data is index order
        assert sels["enumeration_first"] == "toy:E0"


def test_learned_rows_tie_only_via_identical_feature_rows():
    menu = _menu("M-DUP", [(0,), (1,), (2,)], [[1.0, 2.0], [1.0, 2.0], [9.0, 9.0]])
    banks = {"alpha": [menu]}
    design = [_Opaque()]
    frames = {"alpha": pd.DataFrame({"agent_id": ["AGENT-000"], "M-DUP": ["toy:E0"]})}
    record = tie_structure.build_domain_tie_record("toy", banks, design, _encode, frames)
    assert len(record["exact_ties"]) == 1
    cell = record["exact_ties"][0]
    assert cell["kind"] == "identical_feature_rows"
    assert cell["co_optimal_actions"] == ["toy:E0", "toy:E1"]
    assert cell["exact_optimal_score"] is None


def test_deterministic_ordering_and_byte_identical_regeneration(toy):
    banks, design = toy
    payload_a = tie_structure.build_tie_structure("seed_0_cfg_000000000000", {"seed": "x"}, [_record(banks, design)])
    payload_b = tie_structure.build_tie_structure("seed_0_cfg_000000000000", {"seed": "x"}, [_record(banks, design)])
    a = json.dumps(payload_a, sort_keys=True)
    b = json.dumps(payload_b, sort_keys=True)
    assert a == b
    cells = payload_a["domains"]["toy"]["exact_ties"]
    keys = [(c["bank"], c["agent_index"], c["menu_id"]) for c in cells]
    assert keys == sorted(keys)


def test_no_dependency_on_historical_actions(toy):
    """The builder consumes only (banks, design, encode, current frames);
    there is no historical input anywhere in its signature, and the payload
    declares Seed-only derivation."""
    banks, design = toy
    payload = tie_structure.build_tie_structure("seed_0_cfg_000000000000", {"seed": "x"}, [_record(banks, design)])
    assert "No historical artifact is read" in payload["derived_from"]["note"]
    src = (AGENT_RUNNER / "tie_structure.py").read_text(encoding="utf-8")
    # the module performs no file or store access at all: pure in-memory build
    for token in ("open(", "read_csv", "ZipFile", "resolve(", "historical_tie_witness"):
        assert token not in src, token


def test_production_selector_unaffected(toy):
    banks, design = toy
    before = [
        agent.act(menu["F"], menu["aux"], menu["raw"], menu["index"])
        for menu in banks["alpha"] for agent in design
    ]
    _record(banks, design)
    after = [
        agent.act(menu["F"], menu["aux"], menu["raw"], menu["index"])
        for menu in banks["alpha"] for agent in design
    ]
    assert before == after


def test_expand_components_appends_tie_after_core():
    sys.path.insert(0, str(AGENT_RUNNER))
    import produce_inputs

    assert produce_inputs.expand_components(["core", "deployed"]) == ["core", "tie", "deployed"]
    assert produce_inputs.expand_components(["deployed"]) == ["deployed"]
    assert produce_inputs.expand_components(["core", "tie"]) == ["core", "tie"]
    assert produce_inputs.expand_components(["tie"]) == ["tie"]


def test_prefilter_bound_guard_rejects_huge_magnitudes():
    menu = _menu("M-BIG", [(0,), (1,)], [[1e12, 1e12], [1e12, 1e12]])
    banks = {"alpha": [menu]}
    design = [_Linear([1e6, 1e6])]
    frames = _frames_for(banks, design)
    with pytest.raises(RuntimeError, match="float prefilter bound"):
        tie_structure.build_domain_tie_record("toy", banks, design, _encode, frames)
