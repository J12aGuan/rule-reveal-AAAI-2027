"""Compact tie-possibility record for the Core action matrices.

Built automatically alongside every Core generation. The record is derived
only from the Seed and the agents' recorded objectives (exact rational
arithmetic over the enumerated feasible actions); the current-default column
is a transcription of the freshly generated Core action matrices. It never
reads historical artifacts and it never influences the production selector.

For every exact tie the record stores the complete sorted set of co-optimal
actions, the exact optimal score, the tie-set size, and a consistency-group
identifier: cells whose enumerated actions carry identical exact score
profiles must resolve identically in any deterministic implementation, so
per-cell resolutions are not independent across a consistency group.
Float-preferred near-ties (the float argmax selecting an action whose exact
score trails the true optimum) are recorded separately from exact ties.
"""

from __future__ import annotations

import hashlib
import json
from fractions import Fraction

import numpy as np

from tie_audit import (
    CANONICAL_RULES,
    FLOAT_MARGIN_CUTOFF,
    admissible_optimal_set,
    apply_rule,
    duplicate_row_groups,
    exact_scores,
)

SCHEMA_VERSION = "1.0"

# The float prefilter is sound only if the float dot-product error cannot
# reach the cutoff; assert a conservative bound per menu instead of assuming.
_EPS = np.finfo(np.float64).eps


def _is_linear(agent) -> bool:
    """Linear agents expose the exact objective (weights + optional latent
    filter); anything else (trained models) can tie exactly only through
    identical feature rows."""
    return hasattr(agent, "w") and hasattr(agent, "filter_rule")


def _profile_group_id(action_strings, scores):
    """Consistency-group id: identical (actions, exact score profile) cells."""
    h = hashlib.sha256()
    h.update(json.dumps(action_strings, separators=(",", ":")).encode())
    h.update(b"\x00")
    h.update("|".join(str(s) for s in scores).encode())
    return h.hexdigest()[:16]


def _row_group_id(feature_row_bytes):
    return hashlib.sha256(feature_row_bytes).hexdigest()[:16]


def _prefilter_bound_ok(features, weights):
    prods = np.abs(np.asarray(features, dtype=float) * np.asarray(weights, dtype=float))
    worst = float(prods.sum(axis=1).max()) if prods.size else 0.0
    bound = prods.shape[1] * _EPS * worst if prods.size else 0.0
    return bound * 10.0 < FLOAT_MARGIN_CUTOFF


def build_domain_tie_record(domain, banks, design, encode_action, core_actions):
    """Build the tie record for one domain.

    banks: {bank_name: list of per-menu dicts from run_n3.load_full}
    design: the 122 reference agents in matrix row order
    encode_action(bank, menu, action_indices) -> canonical action string
    core_actions: {bank_name: DataFrame} freshly generated actions.csv frames
    """
    exact_cells = []
    near_cells = []
    counts = {b: 0 for b in banks}
    n_cells = 0

    for bank in sorted(banks):
        data = banks[bank]
        frame = core_actions[bank]
        menu_cols = list(frame.columns[1:])
        agent_ids = list(frame[frame.columns[0]])
        for m, menu in enumerate(data):
            feats = menu["F"]
            act_strings = [encode_action(bank, menu, a) for a in menu["acts"]]
            s_index = {s: i for i, s in enumerate(act_strings)}
            dup = None
            for i, agent in enumerate(design):
                n_cells += 1
                current = frame.iat[i, 1 + m]
                cur_k = s_index[current]
                if _is_linear(agent):
                    if not _prefilter_bound_ok(feats, agent.w):
                        raise RuntimeError(
                            f"float prefilter bound violated: {domain}/{bank}/{menu['mid']}"
                        )
                    adm, margin = admissible_optimal_set(
                        feats, agent.w, agent.filter_rule, menu["aux"]
                    )
                    if cur_k not in adm:
                        scores = exact_scores(feats, agent.w)
                        best = max(scores[k] for k in adm) if adm else max(scores)
                        deficit = best - scores[cur_k]
                        near_cells.append({
                            "domain": domain,
                            "bank": bank,
                            "agent_id": agent_ids[i],
                            "agent_index": i,
                            "menu_id": menu["mid"],
                            "selected_action": current,
                            "exact_optimal_actions": sorted(act_strings[k] for k in adm),
                            "exact_score_deficit": str(deficit),
                            "float_deficit": float(deficit),
                        })
                    if len(adm) > 1:
                        scores = exact_scores(feats, agent.w)
                        gid = _profile_group_id(act_strings, scores)
                        counts[bank] += 1
                        order = sorted(adm, key=lambda k: act_strings[k])
                        exact_cells.append({
                            "domain": domain,
                            "bank": bank,
                            "agent_id": agent_ids[i],
                            "agent_index": i,
                            "menu_id": menu["mid"],
                            "menu_index": m,
                            "selected_action": current,
                            "co_optimal_actions": [act_strings[k] for k in order],
                            # feature rows aligned with co_optimal_actions, so
                            # downstream audits can evaluate realizable global
                            # secondary criteria without re-enumerating menus
                            "co_optimal_features": [
                                [float(x) for x in feats[k]] for k in order
                            ],
                            "tie_set_size": len(adm),
                            "exact_optimal_score": str(scores[adm[0]]),
                            "exact_margin_to_runner_up": (
                                str(margin) if margin is not None else None
                            ),
                            "consistency_group": gid,
                            "kind": "linear_exact",
                            # Predeclared neutral canonical resolutions,
                            # evaluated here because enumeration order exists
                            # only at generation time. Audit data; never used
                            # by the production selector.
                            "canonical_rule_selections": {
                                rule: act_strings[apply_rule(adm, menu["acts"], rule)]
                                for rule in CANONICAL_RULES
                            },
                        })
                else:
                    # Learned agents: exact ties only through identical
                    # feature rows (any deterministic scorer maps identical
                    # rows to identical scores).
                    if dup is None:
                        dup = duplicate_row_groups(feats)
                    group = sorted(dup[cur_k])
                    if len(group) > 1:
                        counts[bank] += 1
                        row = np.ascontiguousarray(feats[cur_k], dtype=float)
                        gorder = sorted(group, key=lambda k: act_strings[k])
                        exact_cells.append({
                            "domain": domain,
                            "bank": bank,
                            "agent_id": agent_ids[i],
                            "agent_index": i,
                            "menu_id": menu["mid"],
                            "menu_index": m,
                            "selected_action": current,
                            "co_optimal_actions": [act_strings[k] for k in gorder],
                            "co_optimal_features": [
                                [float(x) for x in feats[k]] for k in gorder
                            ],
                            "tie_set_size": len(group),
                            "exact_optimal_score": None,
                            "exact_margin_to_runner_up": None,
                            "consistency_group": _row_group_id(row.tobytes()),
                            "kind": "identical_feature_rows",
                            "canonical_rule_selections": {
                                rule: act_strings[apply_rule(group, menu["acts"], rule)]
                                for rule in CANONICAL_RULES
                            },
                        })

    order = {b: k for k, b in enumerate(sorted(banks))}
    key = lambda c: (order[c["bank"]], c["agent_index"], c["menu_id"])
    return {
        "domain": domain,
        "cells_total": n_cells,
        "exact_tie_cells": {b: counts[b] for b in sorted(banks)},
        "exact_ties": sorted(exact_cells, key=key),
        "float_preferred_near_ties": sorted(near_cells, key=key),
    }


def build_tie_structure(run_id, seed_checksums, domain_records):
    """Assemble the full artifact payload from per-domain records."""
    return {
        "schema_version": SCHEMA_VERSION,
        "artifact": "core_tie_structure",
        "run_id": run_id,
        "derived_from": {
            "seed": seed_checksums,
            "note": (
                "Admissible sets and exact scores are derived from the Seed "
                "and the recorded agent objectives alone, in exact rational "
                "arithmetic. The selected_action column transcribes the "
                "freshly generated Core matrices. No historical artifact is "
                "read, and the production selector is unaffected."
            ),
        },
        "ordering": (
            "within each domain, cells sorted by (bank name ascending, "
            "agent_index, menu_id); domains listed alphabetically"
        ),
        "consistency_constraints": (
            "Cells sharing a consistency_group have identical exact score "
            "profiles over identically enumerated actions (or, for learned "
            "agents, identical feature rows); any deterministic "
            "implementation resolves them identically. Tie resolutions are "
            "therefore NOT independent across cells: the space of "
            "realizable Cores is the space of per-group choices, not "
            "per-cell choices. This record enumerates local admissible "
            "choices; it does not enumerate complete alternative Cores."
        ),
        "float_margin_cutoff": FLOAT_MARGIN_CUTOFF,
        "domains": {r["domain"]: r for r in domain_records},
    }
