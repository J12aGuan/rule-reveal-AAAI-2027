"""J1 B8 sensitivity to a consistent alternative exact-tie realization (A).

One predeclared neutral rule (lexicographically first / last co-optimal action
string) is applied to EVERY exact-tie cell at once: the 122 reference agents'
cells from the shipped tie structure (candidate and both deployment banks) and
the held-out agents' candidate cells from ``heldout_tie_audit.json``. Library
and evaluated agents therefore break identical ties the same way, as any single
deterministic implementation would. Suites are reselected (pair weights and
signatures can change) and read out with the unchanged evaluator. Regrets,
priors, IDs, seeds and targets are unchanged; the store is never modified.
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
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from evaluator import CutoffRule, evaluate_suite  # noqa: E402
from input_export import RUN_ID, load_inputs  # noqa: E402
from run_work_packet import summarize, write_csv  # noqa: E402
from selection import select_suites  # noqa: E402

RULES = {"native_x86": None, "lex_first": 0, "lex_last": -1}


def realize(data, reference_cells, heldout_cells, position):
    candidate = data.candidate_actions.copy()
    deployment = {bank: frame.copy() for bank, frame in data.reference_deployment_actions.items()}
    changed = 0
    for cell in reference_cells + heldout_cells:
        frame = candidate if cell["bank"] == "candidate" else deployment[cell["bank"]]
        choice = sorted(cell["co_optimal_actions"])[position]
        changed += frame.at[cell["agent_id"], cell["menu_id"]] != choice
        frame.at[cell["agent_id"], cell["menu_id"]] = choice
    return candidate, deployment, changed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027" / "consistent_tie_sensitivity")
    parser.add_argument("--audit", type=Path, default=ROOT / "results" / "j0" / "heldout_tie_audit.json")
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    tie_zip = SOURCE / "reference_artifacts" / "Generated_Input" / RUN_ID / "01_core_tie_structure.zip"
    with zipfile.ZipFile(tie_zip) as archive:
        structure = json.loads(archive.read("tie_structure.json"))
    heldout = json.loads(args.audit.read_text())["cells"]
    inputs = load_inputs(SOURCE, ROOT / "cache" / "export")
    summaries, counts, suites = [], [], []
    for rule, position in RULES.items():
        for domain, data in inputs.items():
            reference_cells = structure["domains"][domain]["exact_ties"]
            heldout_cells = [{**cell, "bank": "candidate"} for cell in heldout if cell["domain"] == domain]
            if position is None:
                candidate, deployment, changed = data.candidate_actions, data.reference_deployment_actions, 0
            else:
                candidate, deployment, changed = realize(data, reference_cells, heldout_cells, position)
            counts.append({"rule": rule, "domain": domain, "reference_tie_cells": len(reference_cells),
                           "heldout_tie_cells": len(heldout_cells), "cells_changed": int(changed)})
            predictions = []
            for target_name, target in data.targets.items():
                print(f"{rule} {domain}/{target_name}/B8", flush=True)
                references = candidate.loc[data.reference_ids]
                for selected in select_suites(candidate_actions=references,
                        candidate_regrets=data.candidate_regrets.loc[data.reference_ids],
                        deployment_actions=deployment[target_name].loc[data.reference_ids],
                        deployment_regrets=target.regrets.loc[data.reference_ids], priors=data.priors,
                        embeddings=data.candidate_embeddings, budget=8, task="J1", domain=domain,
                        bank="candidate", exact_budget=True):
                    result = evaluate_suite(library_ids=data.reference_ids, selected_menu_ids=selected.selected_menu_ids,
                        candidate_actions=candidate, candidate_regrets=data.candidate_regrets,
                        construction_targets=target, test_targets=target, evaluation_ids=data.test_ids,
                        cutoff_rule=CutoffRule("unconditional", 1.0), metadata_by_agent=data.metadata_by_agent)
                    common = {"domain": domain, "target": target_name, "budget": 8, "method": selected.method,
                              "draw": selected.draw, "suite_id": f"{rule}_{domain}_{target_name}_{selected.method}_{selected.draw}"}
                    for key, value in common.items():
                        result[key] = value
                    result["absolute_error"] = result.prediction_error
                    predictions.append(result)
                    if selected.method != "random":
                        suites.append({"rule": rule, **common, "selected_menu_ids": json.dumps(selected.selected_menu_ids)})
            summary = summarize(pd.concat(predictions, ignore_index=True))
            summary.insert(0, "rule", rule)
            summaries.append(summary)
    summary = pd.concat(summaries, ignore_index=True)
    keys = ["domain", "target", "budget", "method", "readout", "population"]
    wide = summary.pivot_table(index=keys, columns="rule", values="mae").reset_index()
    for rule in ("lex_first", "lex_last"):
        wide[f"{rule}_abs_change"] = (wide[rule] - wide.native_x86).abs()
    flips, comparisons = [], 0
    for key, cell in wide[wide.method != "library_mean"].groupby(["domain", "target", "readout", "population"]):
        cell = cell.set_index("method")
        for competitor in cell.index.drop("rulereveal"):
            base = np.sign(cell.loc["rulereveal", "native_x86"] - cell.loc[competitor, "native_x86"])
            for rule in ("lex_first", "lex_last"):
                comparisons += 1
                if np.sign(cell.loc["rulereveal", rule] - cell.loc[competitor, rule]) != base:
                    flips.append(dict(zip(["domain", "target", "readout", "population"], key), competitor=competitor, rule=rule,
                                      native_rulereveal=cell.loc["rulereveal", "native_x86"], native_competitor=cell.loc[competitor, "native_x86"],
                                      rule_rulereveal=cell.loc["rulereveal", rule], rule_competitor=cell.loc[competitor, rule]))
    suite_frame = pd.DataFrame(suites)
    identity = suite_frame.pivot_table(index=["domain", "target", "method"], columns="rule", values="selected_menu_ids", aggfunc="first").reset_index()
    for rule in ("lex_first", "lex_last"):
        identity[f"{rule}_identical_suite"] = identity[rule] == identity.native_x86
    write_csv(wide, output / "consistent_tie_summary.csv")
    write_csv(pd.DataFrame(flips), output / "consistent_tie_ordering_flips.csv")
    write_csv(identity, output / "consistent_tie_suite_identity.csv")
    status = {"schema": "rulereveal-consistent-tie-sensitivity/1", "budget": 8, "cells": counts,
              "max_abs_mae_change": {rule: float(wide[f"{rule}_abs_change"].max()) for rule in ("lex_first", "lex_last")},
              "identical_deterministic_suites": {rule: int(identity[f"{rule}_identical_suite"].sum()) for rule in ("lex_first", "lex_last")},
              "deterministic_suites": int(len(identity)), "ordering_comparisons": comparisons, "ordering_flips": len(flips),
              "evidence_class": "A_internal_pending_policy"}
    (output / "consistent_tie_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
