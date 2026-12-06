"""Read-only J0 audit: exact ties in held-out agents' candidate actions.

The shipped tie structure covers only the 122 reference agents, so exact ties
in ``evaluation_actions.csv`` (calibration + test agents) are never recorded
and are not covered by the historical witness. Any platform that resolves such
a tie differently changes the Core payload without changing any regret. This
script enumerates them with the package's own exact-rational tooling:

- held-in linear agents (seed variants of library families): exact
  co-optimal sets via ``tie_audit.admissible_optimal_set``;
- every held-out row: byte-identical feature rows of the selected action,
  which tie for ANY deterministic scorer (covers learned and heuristic rows).

Rows are matched to agent objects by their complete 500-menu float-argmax
action vector, never by position. Run with agent_runner on sys.path only
(its ``rulereveal`` package differs from benchmark_pipeline's).
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
RUN_ID = "seed_2099_cfg_8f11d6007bac"
sys.path.insert(0, str(SOURCE / "agent_runner"))
sys.path.insert(0, str(SOURCE / "agent_runner" / "scripts"))

import run_n3  # noqa: E402
from rulereveal.agents import build_library  # noqa: E402
from tie_audit import admissible_optimal_set, duplicate_row_groups  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "j0" / "heldout_tie_audit.json")
    args = parser.parse_args()
    seed_dir = SOURCE / "benchmark_pipeline" / "data" / "generated" / "runs" / RUN_ID
    run_n3.ROOT = str(seed_dir)
    core = SOURCE / "reference_artifacts" / "Generated_Input" / RUN_ID / "01_core_matrices.zip"
    report = {"schema": "rulereveal-heldout-tie-audit/1", "run_id": RUN_ID, "read_only": True, "domains": {}}
    cells = []
    with zipfile.ZipFile(core) as zf:
        registry = pd.read_csv(io.BytesIO(zf.read("agent_registry.csv")))
        evaluation = {domain: pd.read_csv(io.BytesIO(zf.read(f"{domain}/candidate/evaluation_actions.csv")),
                                          dtype=str, keep_default_na=False) for domain in ("subset", "scheduling")}
    for domain, frame in evaluation.items():
        menus = run_n3.load_full("candidate", domain, 500)
        menu_ids = list(frame.columns[1:])
        if [menu["mid"] for menu in menus] != menu_ids:
            raise ValueError(f"{domain}: Seed menu order differs from evaluation_actions columns")
        base = seed_dir / "candidate" / domain
        table = pd.read_csv(base / ("items.csv" if domain == "subset" else "jobs.csv"))
        key, value = ("item_index", "item_id") if domain == "subset" else ("job_index", "job_id")
        lookup = {m: dict(zip(g[key].astype(int), g[value])) for m, g in table.groupby("menu_id")}
        prefix = "subset" if domain == "subset" else "schedule"

        def encode(menu, action):
            if not action:
                return f"{prefix}:EMPTY"
            ids = [lookup[menu["mid"]][i] for i in action]
            return f"{prefix}:" + "|".join(sorted(ids) if domain == "subset" else ids)

        _design, held_in, heuristics = build_library(np.array(menus[0]["w"]), domain)
        rows = {tuple(row[1:]): row[0] for row in frame.itertuples(index=False)}
        matched = {}
        for agent in list(held_in) + list(heuristics):
            vector = tuple(encode(menu, menu["acts"][agent.act(menu["F"], menu["aux"], menu["raw"], menu["index"])]) for menu in menus)
            if vector in rows:
                matched[rows[vector]] = agent
        split = registry.set_index("agent_id").split.to_dict()
        exact = duplicate = 0
        affected = set()
        for row in frame.itertuples(index=False):
            agent_id = row[0]
            agent = matched.get(agent_id)
            for m, menu in enumerate(menus):
                acts = [encode(menu, a) for a in menu["acts"]]
                index = {s: i for i, s in enumerate(acts)}
                chosen = index[row[1 + m]]
                if agent is not None and hasattr(agent, "w"):
                    optimal, _ = admissible_optimal_set(menu["F"], agent.w, agent.filter_rule, menu["aux"])
                    kind = "exact_linear_tie" if len(optimal) > 1 and chosen in optimal else None
                    alternatives = [acts[i] for i in optimal]
                else:
                    group = duplicate_row_groups(menu["F"])[chosen]
                    kind = "identical_feature_rows" if len(group) > 1 else None
                    alternatives = [acts[i] for i in group]
                if kind:
                    exact += kind == "exact_linear_tie"
                    duplicate += kind == "identical_feature_rows"
                    affected.add(agent_id)
                    cells.append({"domain": domain, "agent_id": agent_id, "split": split.get(agent_id),
                                  "menu_id": menu["mid"], "kind": kind, "selected_action": row[1 + m],
                                  "co_optimal_actions": sorted(alternatives)})
        report["domains"][domain] = {
            "evaluation_rows": len(frame), "rows_matched_to_linear_or_heuristic_agent": len(matched),
            "rows_checked_by_identical_feature_rows_only": len(frame) - sum(hasattr(a, "w") for a in matched.values()),
            "exact_linear_tie_cells": exact, "identical_feature_row_cells": duplicate,
            "agents_with_any_tie": len(affected),
            "tie_cells_by_split": pd.Series([c["split"] for c in cells if c["domain"] == domain]).value_counts().to_dict(),
        }
        print(domain, json.dumps(report["domains"][domain]), flush=True)
    report["cells"] = cells
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
