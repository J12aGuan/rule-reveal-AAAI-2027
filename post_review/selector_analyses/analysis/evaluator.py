"""Pure, labeled downstream evaluator for the RuleReveal work packet.

This module never selects menus or mutates the production store. Selection and
cutoff fitting happen before ``evaluate_suite``. Construction reference targets
and evaluation targets are separate arguments; all predictions are computed
before evaluation targets are read. Candidate regret vectors must be exported
from frozen candidate actions/losses, never deployment responses.

Readout semantics match ``rulereveal.novelty.compute_predictions`` and
``rulereveal.content_freeze.predict_score_nearest_neighbour``: normalized
Hamming action distance, Python-sum L1 scalar distance, exact-distance ties,
lexicographically sorted complete tie sets, and a uniform mean over tied
reference target means. No floating-point tie tolerance is introduced.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence
import csv
import math

import numpy as np
import pandas as pd


READOUTS = ("action_signature", "score_nn_l1", "score_nn_l2", "library_mean")


@dataclass(frozen=True)
class TargetBank:
    """Agent-indexed, menu-column target regrets and optional deployment actions.

    ``regrets`` is the actual per-menu matrix, rather than aggregate means. A
    caller can use ``subset_menus`` to form construction/evaluation folds. Each
    bank may contain only the agents required for its role. Optional actions,
    when present, must cover evaluation agents and every selected library agent
    on exactly the same deployment-menu columns as ``regrets``.
    """

    bank_id: str
    regrets: pd.DataFrame
    actions: pd.DataFrame | None = None

    def subset_menus(self, menu_ids: Sequence[str], *, bank_id: str) -> "TargetBank":
        menus = _unique_ids(menu_ids, "target menu_ids")
        _require_labels(self.regrets, [], menus, "target regrets")
        if self.actions is not None:
            _require_labels(self.actions, [], menus, "target actions")
        return TargetBank(
            bank_id,
            self.regrets.loc[:, menus].copy(),
            self.actions.loc[:, menus].copy() if self.actions is not None else None,
        )


@dataclass(frozen=True)
class CutoffRule:
    """An already frozen cutoff, never inferred from evaluation errors.

    ``threshold=None`` denotes the distinct abstain-all state. Use
    ``CutoffRule('unconditional', 1.0)`` for unconditional prediction tables.
    ``source`` records whether a threshold was calibrated or is descriptive.
    """

    rule: str
    threshold: float | None
    source: str = "explicit"

    def __post_init__(self) -> None:
        if not self.rule:
            raise ValueError("cutoff rule must be named explicitly")
        if self.threshold is not None and (
            not math.isfinite(float(self.threshold)) or not 0 <= self.threshold <= 1
        ):
            raise ValueError("cutoff threshold must be finite in [0, 1], or None for abstain-all")

    def accepts(self, novelty: float) -> bool:
        return self.threshold is not None and novelty <= self.threshold


def read_labeled_csv(path: str | Path, *, numeric: bool) -> pd.DataFrame:
    """Read the submitted agent_id-first matrix format without float loss.

    Header duplicates are checked before pandas can silently rename them.
    Python ``float`` preserves the original round-trip representation.
    """
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, [])
        if len(header) < 2 or header[0] != "agent_id":
            raise ValueError(f"{path}: expected agent_id plus menu-id columns")
        _unique_ids(header[1:], f"{path}: menu IDs")
        rows = list(reader)
    if any(len(row) != len(header) for row in rows):
        raise ValueError(f"{path}: malformed matrix row length")
    _unique_ids([row[0] for row in rows], f"{path}: agent IDs")
    frame = pd.DataFrame([row[1:] for row in rows], index=[row[0] for row in rows], columns=header[1:])
    frame.index.name = "agent_id"
    return frame.astype(float) if numeric else frame


def _unique_ids(ids: Sequence[str], label: str, *, allow_empty: bool = False) -> list[str]:
    result = list(ids)
    if not allow_empty and not result:
        raise ValueError(f"{label} must not be empty")
    if any(not isinstance(value, str) or not value.strip() for value in result):
        raise ValueError(f"{label} must contain nonempty strings")
    if len(set(result)) != len(result):
        raise ValueError(f"{label} contains duplicate IDs")
    return result


def _require_labels(frame: pd.DataFrame, agents: Sequence[str], menus: Sequence[str], label: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{label} must be a labeled pandas DataFrame")
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f"{label} must have unique agent/menu labels")
    missing_agents = sorted(set(agents) - set(frame.index))
    missing_menus = sorted(set(menus) - set(frame.columns))
    if missing_agents or missing_menus:
        raise ValueError(f"{label}: missing agents={missing_agents}, menus={missing_menus}")


def _numeric_rows(frame: pd.DataFrame, agents: Sequence[str], menus: Sequence[str], label: str) -> dict[str, list[float]]:
    _require_labels(frame, agents, menus, label)
    cells = frame.loc[list(agents), list(menus)].to_numpy(dtype=float)
    if not np.isfinite(cells).all() or ((cells < 0) | (cells > 1)).any():
        raise ValueError(f"{label}: missing/non-finite regrets or regrets outside [0, 1]")
    return {agent: cells[i].tolist() for i, agent in enumerate(agents)}


def _action_rows(frame: pd.DataFrame, agents: Sequence[str], menus: Sequence[str], label: str) -> dict[str, list[str]]:
    _require_labels(frame, agents, menus, label)
    cells = frame.loc[list(agents), list(menus)]
    if cells.isna().any().any():
        raise ValueError(f"{label}: missing actions must be reported, never invented")
    out = {agent: [str(value) for value in cells.loc[agent]] for agent in agents}
    if any(not value.strip() for row in out.values() for value in row):
        raise ValueError(f"{label}: missing actions must be reported, never invented")
    return out


def _target_means(bank: TargetBank, agents: Sequence[str]) -> dict[str, float]:
    menus = _unique_ids(list(bank.regrets.columns), f"{bank.bank_id} target menu IDs")
    rows = _numeric_rows(bank.regrets, agents, menus, f"{bank.bank_id} target regrets")
    # Match production row-wise np.mean, rather than a different reduction.
    return {agent: float(np.asarray(rows[agent], dtype=float).mean()) for agent in agents}


def _nearest(distances: Mapping[str, float]) -> tuple[float, list[str]]:
    best = min(distances.values())
    return best, sorted(agent for agent, value in distances.items() if value == best)


def evaluate_suite(
    *,
    library_ids: Sequence[str],
    selected_menu_ids: Sequence[str],
    candidate_actions: pd.DataFrame,
    candidate_regrets: pd.DataFrame,
    construction_targets: TargetBank,
    test_targets: TargetBank,
    evaluation_ids: Sequence[str],
    cutoff_rule: CutoffRule,
    metadata_by_agent: Mapping[str, Mapping] | None = None,
    readouts: Sequence[str] = ("action_signature", "score_nn_l1"),
) -> pd.DataFrame:
    """Return individual predictions, errors and all ties before aggregation.

    All compared agents must be explicitly listed and complete for the chosen
    suite/readouts. Missing records raise an error so callers cannot silently
    compare different populations. Export a common complete population before
    invoking this function. ``library_mean`` is optional; a grid runner should
    evaluate/report it once per library/target rather than once per suite.

    Cutoffs always operate on action novelty, including scalar readouts. This
    makes the acceptance rule explicit and keeps the unconditional J1 readout
    comparison separate from cutoff sensitivity. No fitting occurs here.
    """
    library = _unique_ids(library_ids, "library IDs")
    menus = _unique_ids(selected_menu_ids, "selected menu IDs")
    evaluations = _unique_ids(evaluation_ids, "evaluation IDs")
    if set(library) & set(evaluations):
        raise ValueError("evaluation IDs overlap library IDs; remove held-out agents from the library")
    requested = _unique_ids(readouts, "readouts")
    if set(requested) - set(READOUTS):
        raise ValueError(f"unsupported readouts: {sorted(set(requested) - set(READOUTS))}")
    all_ids = library + evaluations
    action_rows = _action_rows(candidate_actions, all_ids, menus, "candidate actions")
    score_rows = None
    if any(readout.startswith("score_nn_") for readout in requested):
        score_rows = _numeric_rows(candidate_regrets, all_ids, menus, "candidate regrets")
    reference_mean = _target_means(construction_targets, library)
    null_prediction = sum(reference_mean.values()) / len(reference_mean)

    # Prediction phase: no evaluation target regret/action values are accessed.
    prediction_rows = []
    for agent in evaluations:
        action_distances = {
            ref: sum(left != right for left, right in zip(action_rows[agent], action_rows[ref])) / len(menus)
            for ref in library
        }
        novelty, action_ties = _nearest(action_distances)
        for readout in requested:
            if readout == "action_signature":
                nearest_distance, tied = novelty, action_ties
            elif readout == "library_mean":
                nearest_distance, tied = None, sorted(library)
            else:
                if readout == "score_nn_l1":
                    distances = {
                        ref: float(sum(abs(left - right) for left, right in zip(score_rows[agent], score_rows[ref])))
                        for ref in library
                    }
                else:
                    distances = {
                        ref: math.sqrt(sum((left - right) ** 2 for left, right in zip(score_rows[agent], score_rows[ref])))
                        for ref in library
                    }
                nearest_distance, tied = _nearest(distances)
            predicted = sum(reference_mean[ref] for ref in tied) / len(tied)
            prediction_rows.append({
                **dict((metadata_by_agent or {}).get(agent, {})),
                "agent_id": agent,
                "readout": readout,
                "selected_menu_count": len(menus),
                "library_count": len(library),
                "construction_target_bank": construction_targets.bank_id,
                "evaluation_target_bank": test_targets.bank_id,
                "predicted_regret": predicted,
                "novelty_score": novelty,
                "readout_nearest_distance": nearest_distance,
                "nearest_reference_agent_id": tied[0],
                "nearest_reference_tie_count": len(tied),
                "nearest_reference_tie_ids": "|".join(tied),
                "action_nearest_reference_tie_ids": "|".join(action_ties),
                "signature_free_baseline_prediction": null_prediction,
                "cutoff_rule": cutoff_rule.rule,
                "cutoff_source": cutoff_rule.source,
                "cutoff_threshold": cutoff_rule.threshold,
                "cutoff_status": "abstain_all" if cutoff_rule.threshold is None else "threshold_fixed",
                "decision": "accept" if cutoff_rule.accepts(novelty) else "abstain",
            })

    # Scoring phase: predictions are already fixed before actual targets enter.
    actual = _target_means(test_targets, evaluations)
    deployment_actions = None
    if test_targets.actions is not None:
        target_menus = _unique_ids(list(test_targets.regrets.columns), "evaluation target menus")
        deployment_actions = _action_rows(test_targets.actions, all_ids, target_menus, "evaluation deployment actions")
    for row in prediction_rows:
        agent = row["agent_id"]
        row["actual_regret"] = actual[agent]
        row["prediction_error"] = abs(row["predicted_regret"] - actual[agent])
        row["signature_free_baseline_error"] = abs(null_prediction - actual[agent])
        tied = row["nearest_reference_tie_ids"].split("|")
        if deployment_actions is None:
            row["mean_deployment_behavioral_distance"] = None
            row["deployment_behavioral_distance_status"] = "unavailable_no_deployment_actions"
        else:
            differences = [
                sum(left != right for left, right in zip(deployment_actions[agent], deployment_actions[ref]))
                / len(deployment_actions[agent])
                for ref in tied
            ]
            row["mean_deployment_behavioral_distance"] = sum(differences) / len(differences)
            row["deployment_behavioral_distance_status"] = "computed_from_actions"
    return pd.DataFrame(prediction_rows)


def evaluator_contract() -> dict:
    """Machine-readable protocol details for J0's frozen manifest."""
    return {
        "version": 1,
        "entry_point": "analysis.evaluator.evaluate_suite",
        "input_alignment": "DataFrame agent IDs and menu IDs; missing values raise, never imputed",
        "readouts": list(READOUTS),
        "action_distance": "Hamming mismatch count / selected menu count",
        "score_nn_l1_distance": "Python sum absolute normalized-regret differences; no renormalization",
        "score_nn_l2_distance": "sqrt Python sum squared normalized-regret differences",
        "nearest_ties": "exact distance equality; all tied IDs lexicographically sorted",
        "prediction": "unweighted Python sum tied construction-target np.rowmean regrets / tie count",
        "library_null": "unweighted library mean of construction-target rowmean regrets",
        "evaluation": "absolute prediction error against evaluation-target rowmean regret",
        "target_separation": "construction reference targets used to predict; evaluation targets read only after predictions fixed",
        "cutoff": "explicit fixed threshold on action novelty; <= accepts; threshold=None means abstain-all",
        "deployment_behavioral_distance": "evaluation-bank Hamming action distance averaged over readout ties, or unavailable",
        "production_action_reference": "rulereveal.novelty.compute_predictions",
        "production_score_reference": "rulereveal.content_freeze.predict_score_nearest_neighbour",
    }
