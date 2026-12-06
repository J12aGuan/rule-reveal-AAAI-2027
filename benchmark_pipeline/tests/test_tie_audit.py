"""Regression tests for agent_runner/tie_audit.py (exact tie enumeration and
neutral canonical tie resolution).

The module is audit tooling: production action selection is unchanged. These
tests pin its mathematical contract: exact rational scoring, admissible-set
correctness on exact ties / near ties / non-ties, float-tie disambiguation,
canonical-rule behavior (including that rules never change non-tied cells and
that per-cell lookup behavior is impossible through the public API).
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "agent_runner"))

import tie_audit  # noqa: E402


def _scores(features, weights):
    return tie_audit.exact_scores(np.asarray(features, float), np.asarray(weights, float))


def test_exact_scores_are_exact_rationals():
    s = _scores([[1, 1, 0, 0], [3, 0, 0, 0]], [0.25, 0.5, 0.0, 0.0])
    assert s[0] == Fraction(3, 4)
    assert s[1] == Fraction(3, 4)


def test_admissible_set_reports_exact_tie_and_margin():
    feats = np.array([[2.0, 0, 0, 0], [0, 1.0, 0, 0], [1.0, 0, 0, 0]])
    adm, margin = tie_audit.admissible_optimal_set(feats, np.array([0.5, 1.0, 0.0, 0.0]))
    assert adm == [0, 1]  # both score exactly 1
    # runner-up (score 1/2) is outside the float prefilter window, so the
    # margin reports None, meaning "greater than FLOAT_MARGIN_CUTOFF"
    assert margin is None
    # a runner-up inside the window is reported exactly
    feats2 = np.array([[2.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 1.0 - 2.0 ** -30, 0, 0]])
    adm2, margin2 = tie_audit.admissible_optimal_set(feats2, np.array([0.5, 1.0, 0.0, 0.0]))
    assert adm2 == [0, 1]
    assert margin2 == Fraction(1, 2 ** 30)


def test_non_tie_yields_singleton_and_rules_do_not_change_it():
    feats = np.array([[5.0, 0, 0, 0], [1.0, 0, 0, 0]])
    adm, margin = tie_audit.admissible_optimal_set(feats, np.array([1.0, 0, 0, 0]))
    assert adm == [0] and margin is None  # runner-up beyond the float window
    actions = [(2, 1), (1,)]
    for rule in tie_audit.CANONICAL_RULES:
        assert tie_audit.apply_rule(adm, actions, rule) == 0


def test_float_tie_with_exact_difference_is_not_reported_as_tie():
    # float scores are bit-equal (0.1 + 0.2 == 0.30000000000000004 in float),
    # but the exact rational scores differ; the exact winner must be found.
    feats = np.array([[1.0, 1.0, 0, 0], [0, 0, 1.0, 0]])
    w = np.array([0.1, 0.2, 0.30000000000000004, 0.0])
    s_float = feats @ w
    assert s_float[0] == s_float[1]
    adm, margin = tie_audit.admissible_optimal_set(feats, w)
    assert adm == [1]
    assert margin is not None and margin > 0


def test_near_tie_below_cutoff_is_resolved_exactly():
    # margin far below any float display precision, still exactly nonzero
    feats = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])
    w = np.array([1.0, 1.0 - 2.0 ** -40, 0.0, 0.0])
    adm, margin = tie_audit.admissible_optimal_set(feats, w)
    assert adm == [0]
    assert margin == Fraction(1, 2 ** 40)


def test_latent_filter_replicated():
    feats = np.array([[1.0, 0, 0, 0], [5.0, 0, 0, 0]])
    aux = np.array([9.0, 3.0])
    adm, _ = tie_audit.admissible_optimal_set(
        feats, np.array([1.0, 0, 0, 0]), filter_rule=("min_ge", 5.0), aux=aux)
    assert adm == [0]  # row 1 is filtered out despite the higher score


def test_duplicate_row_groups_tie_every_scorer():
    feats = np.array([[1.0, 2, 3, 4], [1.0, 2, 3, 4], [9.0, 0, 0, 0]])
    groups = tie_audit.duplicate_row_groups(feats)
    assert groups[0] == [0, 1] and groups[1] == [0, 1] and groups[2] == [2]


def test_rules_are_order_invariant_in_admissible_listing():
    actions = [(3, 1), (1, 3), (1,), (2, 4)]
    for rule in tie_audit.CANONICAL_RULES:
        a = tie_audit.apply_rule([0, 1, 2], actions, rule)
        b = tie_audit.apply_rule([2, 0, 1], actions, rule)
        assert a == b


def test_rule_semantics():
    actions = [(3, 1), (1, 3), (1,), (2, 4)]
    adm = [0, 1, 2, 3]
    assert tie_audit.apply_rule(adm, actions, "enumeration_first") == 0
    assert tie_audit.apply_rule(adm, actions, "lex_smallest_tuple") == 2  # (1,) < (1,3)
    assert tie_audit.apply_rule(adm, actions, "shortest_then_lex") == 2


def test_no_per_cell_lookup_interface():
    # The only rules are the frozen global ones; anything else (a lookup
    # table, a reversed order, a historical-cell switch) is rejected.
    with pytest.raises(ValueError):
        tie_audit.apply_rule([0, 1], [(1,), (2,)], "historical_lookup")
    assert tie_audit.CANONICAL_RULES == ("enumeration_first", "lex_smallest_tuple", "shortest_then_lex")
