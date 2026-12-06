"""J0/J1 sensitivity to held-out agents' exact-tie resolutions (internal A).

Selection uses reference agents only and scalar readouts use tie-invariant
regrets, so held-out ties can move only the action-signature readout. Each
held-out tie cell from ``heldout_tie_audit.json`` is re-resolved by two
predeclared neutral rules (lexicographically first / last co-optimal action
string); every saved B8 J1 suite is then re-read with the identical evaluator.
Reference actions, regrets, suites, targets and test IDs are unchanged.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from evaluator import CutoffRule, evaluate_suite  # noqa: E402
from input_export import load_inputs  # noqa: E402
from run_work_packet import summarize, write_csv  # noqa: E402

RULES = {"native_x86": None, "lex_first": 0, "lex_last": -1}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    parser.add_argument("--audit", type=Path, default=ROOT / "results" / "j0" / "heldout_tie_audit.json")
    args = parser.parse_args()
    output = args.output_dir / "heldout_tie_sensitivity"
    output.mkdir(parents=True, exist_ok=True)
    cells = pd.DataFrame(json.loads(args.audit.read_text())["cells"])
    inputs = load_inputs(SOURCE, ROOT / "cache" / "export")
    suites = pd.read_csv(args.output_dir / "suites.csv", float_precision="round_trip")
    suites = suites[suites.budget == 8]
    summaries, changed = [], []
    for rule, position in RULES.items():
        for domain, data in inputs.items():
            actions = data.candidate_actions.copy()
            moved = 0
            if position is not None:
                for cell in cells[cells.domain == domain].itertuples():
                    replacement = sorted(cell.co_optimal_actions)[position]
                    moved += replacement != actions.at[cell.agent_id, cell.menu_id]
                    actions.at[cell.agent_id, cell.menu_id] = replacement
            changed.append({"rule": rule, "domain": domain, "tie_cells": int((cells.domain == domain).sum()), "cells_changed": int(moved)})
            predictions = []
            for suite in suites[suites.domain == domain].itertuples():
                print(f"{rule} {suite.suite_id}", flush=True) if suite.draw == 0 else None
                result = evaluate_suite(library_ids=data.reference_ids, selected_menu_ids=json.loads(suite.selected_menu_ids),
                    candidate_actions=actions, candidate_regrets=data.candidate_regrets,
                    construction_targets=data.targets[suite.target], test_targets=data.targets[suite.target],
                    evaluation_ids=data.test_ids, cutoff_rule=CutoffRule("unconditional", 1.0),
                    metadata_by_agent=data.metadata_by_agent, readouts=("action_signature",))
                for key in ("domain", "target", "budget", "method", "draw", "suite_id"):
                    result[key] = getattr(suite, key)
                result["absolute_error"] = result.prediction_error
                predictions.append(result)
            summary = summarize(pd.concat(predictions, ignore_index=True))
            summary.insert(0, "rule", rule)
            summaries.append(summary)
    summary = pd.concat(summaries, ignore_index=True)
    keys = ["domain", "target", "budget", "method", "readout", "population"]
    wide = summary.pivot_table(index=keys, columns="rule", values="mae").reset_index()
    for rule in ("lex_first", "lex_last"):
        wide[f"{rule}_abs_change"] = (wide[rule] - wide.native_x86).abs()
    flips = []
    for key, cell in wide.groupby(["domain", "target", "population"]):
        cell = cell.set_index("method")
        for competitor in cell.index.drop("rulereveal"):
            base = np.sign(cell.loc["rulereveal", "native_x86"] - cell.loc[competitor, "native_x86"])
            for rule in ("lex_first", "lex_last"):
                if np.sign(cell.loc["rulereveal", rule] - cell.loc[competitor, rule]) != base:
                    flips.append({"domain": key[0], "target": key[1], "population": key[2], "competitor": competitor, "rule": rule})
    write_csv(wide, output / "heldout_tie_summary.csv")
    status = {"schema": "rulereveal-heldout-tie-sensitivity/1", "budget": 8, "readout": "action_signature",
              "cells": changed, "max_abs_mae_change": float(wide[["lex_first_abs_change", "lex_last_abs_change"]].max().max()),
              "ordering_comparisons": int(len(wide.groupby(["domain", "target", "population"])) * (wide.method.nunique() - 1) * 2),
              "ordering_flips": flips, "evidence_class": "A_internal_pending_policy"}
    (output / "heldout_tie_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
