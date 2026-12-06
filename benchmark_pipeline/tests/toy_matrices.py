"""Small synthetic the matrix producer-style matrix fixtures for J2 tests.

Not a test module itself (no test_ prefix, not collected by pytest) and
not a research component: it fabricates arbitrary-but-contract-valid
labeled actions.csv/regret.csv directly (no utilities, no action
enumeration, no real agent evaluation) purely so J2's loader/validator/
math/runner can be exercised without depending on the matrix producer's real exported
matrices. Action cells are built with
rulereveal.action_canonicalization (subset selections canonicalized
order-invariantly, scheduling selections order-sensitively) using each
menu's own real item_id/job_id pool (read from that bank's items.csv /
jobs.csv) -- not an arbitrary fixed pool -- so the fixtures also exercise
J2's "does this selection reference a real item/job on this menu" check.
See docs/J2_DATA_CONTRACT.md for the real contract this mirrors.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rulereveal.action_canonicalization import canonicalize_scheduling_action, canonicalize_subset_action
from rulereveal.schemas import BANKS, DOMAINS

AGENT_FAMILIES = ["linear", "greedy", "learned_policy", "misweighted_objective"]

_CHOICE_ID_COLUMN_BY_DOMAIN = {"subset": ("items.csv", "item_id"), "scheduling": ("jobs.csv", "job_id")}


def _menu_choice_pools(menu_run_dir: Path, bank: str, domain: str) -> dict[str, list[str]]:
    filename, id_column = _CHOICE_ID_COLUMN_BY_DOMAIN[domain]
    rows_df = pd.read_csv(menu_run_dir / bank / domain / filename)
    return {menu_id: group[id_column].tolist() for menu_id, group in rows_df.groupby("menu_id")}


def _toy_action(rng: np.random.Generator, domain: str, choice_pool: list[str]) -> str:
    size = int(rng.integers(1, min(4, len(choice_pool) + 1)))
    chosen = rng.choice(choice_pool, size=size, replace=False).tolist()
    if domain == "subset":
        return canonicalize_subset_action(chosen)
    return canonicalize_scheduling_action(chosen)


def write_toy_matrices(
    menu_run_dir: Path,
    matrix_run_dir: Path,
    num_agents: int = 4,
    seed: int = 0,
    include_manifest: bool = True,
    manifest_overrides: dict | None = None,
) -> None:
    """Write a full toy matrices/<run_id>/ tree matching the J2 data contract.

    menu_run_dir must already contain a published menu-bank run (six banks'
    menus.csv/items.csv/jobs.csv, including candidate menu_embeddings.csv).
    For each bank, writes labeled actions.csv/regret.csv: first column
    agent_id, remaining columns the bank's own generated menu IDs. Each
    action cell selects a random (but real, menu-specific) item/job subset
    canonicalized via rulereveal.action_canonicalization; regret is
    uniform in [0, 1]. Both are deterministic given `seed`, but carry no
    research meaning.

    include_manifest=True (default) also writes a valid matrices/manifest.json
    (run_id + full_config_hash taken from menu_run_dir's own manifest.json,
    since matrix provenance is now mandatory -- see
    rulereveal.j2_data.REQUIRED_MATRIX_MANIFEST_KEYS). Pass
    include_manifest=False, or manifest_overrides with a deliberately wrong
    field, to exercise the negative/provenance-mismatch paths.
    """
    rng = np.random.default_rng(seed)

    families = [AGENT_FAMILIES[i % len(AGENT_FAMILIES)] for i in range(num_agents)]
    prior = 1.0 / num_agents
    agent_ids = [f"AGENT-{i:03d}" for i in range(num_agents)]
    reference_agents_df = pd.DataFrame(
        {
            "agent_index": list(range(num_agents)),
            "agent_id": agent_ids,
            "agent_family": families,
            "current_prior": [prior] * num_agents,
        }
    )
    matrix_run_dir.mkdir(parents=True, exist_ok=True)
    reference_agents_df.to_csv(matrix_run_dir / "reference_agents.csv", index=False)

    for domain in DOMAINS:
        for bank in BANKS:
            menus_df = pd.read_csv(menu_run_dir / bank / domain / "menus.csv")
            menu_ids = menus_df.sort_values("bank_menu_index", kind="mergesort")["menu_id"].tolist()
            choice_pools = _menu_choice_pools(menu_run_dir, bank, domain)

            actions = [
                [_toy_action(rng, domain, choice_pools[menu_id]) for menu_id in menu_ids]
                for _ in range(num_agents)
            ]
            regret = rng.uniform(0.0, 1.0, size=(num_agents, len(menu_ids))).round(6)

            actions_df = pd.DataFrame(actions, columns=menu_ids)
            actions_df.insert(0, "agent_id", agent_ids)
            regret_df = pd.DataFrame(regret, columns=menu_ids)
            regret_df.insert(0, "agent_id", agent_ids)

            out_dir = matrix_run_dir / domain / bank
            out_dir.mkdir(parents=True, exist_ok=True)
            actions_df.to_csv(out_dir / "actions.csv", index=False)
            regret_df.to_csv(out_dir / "regret.csv", index=False)

    if include_manifest:
        menu_manifest_path = menu_run_dir / "manifest.json"
        menu_manifest = json.loads(menu_manifest_path.read_text(encoding="utf-8")) if menu_manifest_path.exists() else {}
        matrix_manifest = {
            "run_id": matrix_run_dir.name,
            "full_config_hash": menu_manifest.get("full_config_hash"),
            "matrix_schema_version": 1,
            "generated_at": "2026-01-01T00:00:00+00:00",
        }
        if manifest_overrides:
            matrix_manifest.update(manifest_overrides)
        (matrix_run_dir / "manifest.json").write_text(json.dumps(matrix_manifest, indent=2, sort_keys=True), encoding="utf-8")


def write_toy_agent_registry(
    matrix_run_dir: Path,
    agent_ids: list[str],
    calibration_agent_ids: list[str] | None = None,
    test_agent_ids: list[str] | None = None,
) -> None:
    """Write an agent_registry.csv covering agent_ids (split="reference")
    plus calibration_agent_ids (split="calibration") and test_agent_ids
    (split="test"), for tests exercising the current three-way registry
    contract. Not written by write_toy_matrices itself (agent_registry.csv
    is optional), so existing fixtures/tests are unaffected unless a test
    calls this explicitly.
    """
    calibration_agent_ids = calibration_agent_ids or []
    test_agent_ids = test_agent_ids or []
    rows = []
    for domain in DOMAINS:
        for i, agent_id in enumerate(agent_ids):
            rows.append(
                {
                    "agent_id": agent_id, "domain": domain, "split": "reference",
                    "family": AGENT_FAMILIES[i % len(AGENT_FAMILIES)], "architecture": "mlp",
                    "objective_or_training_regime": "supervised", "seed": i, "represented_family": "true",
                    "artifact_version": "v1",
                }
            )
        for i, agent_id in enumerate(calibration_agent_ids):
            rows.append(
                {
                    "agent_id": agent_id, "domain": domain, "split": "calibration",
                    "family": "evaluation_family", "architecture": "transformer",
                    "objective_or_training_regime": "rl", "seed": 1000 + i, "represented_family": "false",
                    "artifact_version": "v1",
                }
            )
        for i, agent_id in enumerate(test_agent_ids):
            rows.append(
                {
                    "agent_id": agent_id, "domain": domain, "split": "test",
                    "family": "evaluation_family", "architecture": "transformer",
                    "objective_or_training_regime": "rl", "seed": 2000 + i, "represented_family": "false",
                    "artifact_version": "v1",
                }
            )
    pd.DataFrame(rows).to_csv(matrix_run_dir / "agent_registry.csv", index=False)


def write_toy_legacy_held_out_agent_registry(
    matrix_run_dir: Path, agent_ids: list[str], held_out_agent_ids: list[str],
) -> None:
    """Write an agent_registry.csv using the OLD split="held_out" contract
    (pre-calibration/test), for tests exercising legacy-registry detection
    and rejection (rulereveal.j2_data.detect_legacy_registry_split /
    validate_agent_registry's allow_legacy_held_out gate). Never used by
    current-format fixtures.
    """
    rows = []
    for domain in DOMAINS:
        for i, agent_id in enumerate(agent_ids):
            rows.append(
                {
                    "agent_id": agent_id, "domain": domain, "split": "reference",
                    "family": AGENT_FAMILIES[i % len(AGENT_FAMILIES)], "architecture": "mlp",
                    "objective_or_training_regime": "supervised", "seed": i, "represented_family": "true",
                    "artifact_version": "v1",
                }
            )
        for i, agent_id in enumerate(held_out_agent_ids):
            rows.append(
                {
                    "agent_id": agent_id, "domain": domain, "split": "held_out",
                    "family": "held_out_family", "architecture": "transformer",
                    "objective_or_training_regime": "rl", "seed": 1000 + i, "represented_family": "false",
                    "artifact_version": "v1",
                }
            )
    pd.DataFrame(rows).to_csv(matrix_run_dir / "agent_registry.csv", index=False)


def write_toy_evaluation_actions(
    matrix_run_dir: Path, domain: str, evaluation_agent_ids: list[str], seed: int = 0,
) -> None:
    """Write evaluation_actions.csv for one domain's candidate bank:
    calibration/test agents' action signatures over every candidate menu.
    Requires write_toy_matrices to have already written that domain's
    candidate/actions.csv (reused as the source of real, valid action
    strings so canonicalization/menu-choice checks pass automatically).
    """
    rng = np.random.default_rng(seed)
    candidate_actions = pd.read_csv(matrix_run_dir / domain / "candidate" / "actions.csv")
    menu_ids = [c for c in candidate_actions.columns if c != "agent_id"]
    reference_rows = candidate_actions.iloc[:, 1:].to_numpy()

    rows = []
    for agent_id in evaluation_agent_ids:
        # Pick one reference agent's action row as a base, then flip a
        # random subset of cells to a different reference agent's action
        # on that same menu -- produces a controlled, non-trivial mix of
        # agreement/disagreement (i.e. varied novelty) without requiring
        # real action enumeration in this lightweight fixture.
        base_idx = int(rng.integers(0, reference_rows.shape[0]))
        row = list(reference_rows[base_idx])
        num_flips = int(rng.integers(0, len(menu_ids) + 1))
        flip_cols = rng.choice(len(menu_ids), size=num_flips, replace=False) if num_flips else []
        for col in flip_cols:
            other_idx = int(rng.integers(0, reference_rows.shape[0]))
            row[col] = reference_rows[other_idx, col]
        rows.append({"agent_id": agent_id, **dict(zip(menu_ids, row))})

    out_path = matrix_run_dir / domain / "candidate" / "evaluation_actions.csv"
    pd.DataFrame(rows, columns=["agent_id"] + menu_ids).to_csv(out_path, index=False)


def write_toy_evaluation_deployment_regret(
    matrix_run_dir: Path, domain: str, bank: str, evaluation_agent_ids: list[str], seed: int = 0,
) -> None:
    """Write evaluation_deployment_regret.csv for one domain+deployment bank
    (matched_deployment or shifted_deployment): calibration/test agents' own
    normalized-regret row over every menu in that bank, uniform in [0, 1].
    """
    rng = np.random.default_rng(seed)
    regret_df = pd.read_csv(matrix_run_dir / domain / bank / "regret.csv")
    menu_ids = [c for c in regret_df.columns if c != "agent_id"]
    rows = []
    for agent_id in evaluation_agent_ids:
        values = rng.uniform(0.0, 1.0, size=len(menu_ids)).round(6)
        rows.append({"agent_id": agent_id, **dict(zip(menu_ids, values))})
    out_path = matrix_run_dir / domain / bank / "evaluation_deployment_regret.csv"
    pd.DataFrame(rows, columns=["agent_id"] + menu_ids).to_csv(out_path, index=False)


def write_toy_raw_regret(menu_run_dir: Path, matrix_run_dir: Path, num_agents: int, agent_ids: list[str]) -> None:
    """Write raw_regret.csv per bank, exactly consistent with each menu's
    menu_summary.csv best/worst_feasible_utility and the bank's existing
    regret.csv (normalized_regret * (best - worst) == raw_regret), for
    tests exercising the optional raw-regret cross-consistency check.
    Requires write_toy_matrices to have already been called (reads its
    regret.csv).
    """
    for domain in DOMAINS:
        for bank in BANKS:
            menu_dir = menu_run_dir / bank / domain
            summary_df = pd.read_csv(menu_dir / "menu_summary.csv", keep_default_na=False).set_index("menu_id")
            regret_df = pd.read_csv(matrix_run_dir / domain / bank / "regret.csv")
            menu_ids = [c for c in regret_df.columns if c != "agent_id"]

            raw_rows = []
            for _, row in regret_df.iterrows():
                raw_row = {"agent_id": row["agent_id"]}
                for menu_id in menu_ids:
                    denom = summary_df.loc[menu_id, "best_feasible_utility"] - summary_df.loc[menu_id, "worst_feasible_utility"]
                    raw_row[menu_id] = float(row[menu_id]) * float(denom)
                raw_rows.append(raw_row)
            pd.DataFrame(raw_rows, columns=["agent_id"] + menu_ids).to_csv(
                matrix_run_dir / domain / bank / "raw_regret.csv", index=False
            )
