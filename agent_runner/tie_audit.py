"""Exact tie enumeration and neutral canonical tie-resolution (audit tooling).

Production action selection (`rulereveal.agents.LinearAgent.act`) scores every
feasible action with a float dot product and takes ``np.argmax``. When two
distinct actions have mathematically equal scores, the float summation order
decides the winner, so the selected action can vary between numerical
backends while remaining co-optimal. This module makes that tie structure
explicit and auditable:

* ``exact_scores`` — exact rational scores (``fractions.Fraction``) of every
  action under an agent's float weight vector. The weight is interpreted as
  the exact rational value of its float64 representation, i.e. exactly what
  the production code multiplies by; features must be exactly representable
  (integer-valued features are asserted by the caller where required).
* ``admissible_optimal_set`` — indices of every action attaining the exact
  maximum (after any latent-threshold filter), plus the exact margin to the
  best non-optimal action.
* ``duplicate_row_groups`` — identical-feature-row equivalence, the only
  mechanism by which learned/heuristic agent scores tie exactly. Full-library
  tie enumeration lives in ``tie_structure.py``, which packages the compact
  tie-possibility record published alongside every Core generation.
* ``apply_rule`` — predeclared neutral canonical tie resolutions. These are
  audit/experimental interfaces: nothing here changes production behavior.

No historical artifact is consulted anywhere in this module; admissibility is
derived from the Seed-derived features and the agents' own weights only.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np

#: Float top-2 margin below which exact rational verification is performed.
#: Scores here are sums of four products of exactly-representable values of
#: magnitude < 2^20, so the float evaluation error is < 2^-30; any cell whose
#: float margin exceeds this bound cannot hide an exact tie.
FLOAT_MARGIN_CUTOFF = 1e-6

CANONICAL_RULES = ("enumeration_first", "lex_smallest_tuple", "shortest_then_lex")


def exact_scores(features: np.ndarray, weights: np.ndarray) -> list[Fraction]:
    """Exact rational score of every action row under float weights."""
    wf = [Fraction(float(w)) for w in weights]
    out = []
    for row in features:
        s = Fraction(0)
        for value, w in zip(row, wf):
            s += Fraction(float(value)) * w
        out.append(s)
    return out


def _filter_mask(filter_rule, aux: np.ndarray) -> np.ndarray:
    """Boolean feasibility mask replicating LinearAgent's latent filter.

    The production tolerance (1e-12) is reproduced verbatim; for the shipped
    banks aux is integer-valued (or +/-inf) and every threshold ends in .0 or
    .5, so the tolerance is mathematically inert there.
    """
    if filter_rule is None:
        return np.ones(len(aux), dtype=bool)
    kind, th = filter_rule
    ok = (aux <= th + 1e-12) if kind == "max_le" else (aux >= th - 1e-12)
    return ok if ok.any() else np.ones(len(aux), dtype=bool)


def admissible_optimal_set(
    features: np.ndarray, weights: np.ndarray, filter_rule=None, aux: np.ndarray | None = None,
) -> tuple[list[int], Fraction | None]:
    """(sorted indices of all exactly-optimal actions, exact margin to the
    runner-up score). Margin is None when every feasible action is optimal.

    Fast path: only actions within FLOAT_MARGIN_CUTOFF of the float maximum
    are scored exactly; the cutoff is a proven bound on the float evaluation
    error for this feature/weight regime, so the set is exact, not heuristic.
    """
    mask = _filter_mask(filter_rule, aux) if aux is not None else np.ones(len(features), bool)
    s_float = features @ np.asarray(weights, dtype=float)
    s_masked = np.where(mask, s_float, -np.inf)
    top = float(s_masked.max())
    near = [int(i) for i in np.nonzero(mask & (s_masked >= top - FLOAT_MARGIN_CUTOFF))[0]]
    exact = {i: None for i in near}
    for i in near:
        s = Fraction(0)
        for value, w in zip(features[i], weights):
            s += Fraction(float(value)) * Fraction(float(w))
        exact[i] = s
    best = max(exact.values())
    optimal = sorted(i for i, s in exact.items() if s == best)
    runners = [s for s in exact.values() if s != best]
    margin = (best - max(runners)) if runners else None
    return optimal, margin


def duplicate_row_groups(features: np.ndarray) -> dict[int, list[int]]:
    """index -> sorted indices of all rows byte-identical to it. Identical
    feature rows receive identical scores from ANY deterministic scorer, so
    they are exactly tied for every agent, including learned networks."""
    seen: dict[bytes, list[int]] = {}
    for i, row in enumerate(np.asarray(features, dtype=float)):
        seen.setdefault(row.tobytes(), []).append(i)
    return {i: group for group in seen.values() for i in group}


def apply_rule(admissible: list[int], actions: list[tuple], rule: str) -> int:
    """Resolve a tie among admissible action indices with a canonical rule.

    enumeration_first   -- smallest enumeration index (the documented source
                           order: sizes ascending, then itertools order).
    lex_smallest_tuple  -- lexicographically smallest action tuple by stable
                           element identifiers, regardless of length.
    shortest_then_lex   -- fewest elements first (parsimony), then
                           lexicographically smallest tuple.
    """
    if rule == "enumeration_first":
        return min(admissible)
    if rule == "lex_smallest_tuple":
        return min(admissible, key=lambda i: tuple(actions[i]))
    if rule == "shortest_then_lex":
        return min(admissible, key=lambda i: (len(actions[i]), tuple(actions[i])))
    raise ValueError(f"unknown canonical rule {rule!r}; expected one of {CANONICAL_RULES}")
