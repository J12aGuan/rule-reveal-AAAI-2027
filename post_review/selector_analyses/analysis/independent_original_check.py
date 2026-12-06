"""Independent production-function B8 matched reproduction check.

Reads Core ZIP matrices independently of the grid runner and evaluator. Uses
unchanged j2/j3 selection, novelty prediction, and content_freeze scalar readout.
Held-out candidate regrets come from the validated observation-derived export
cache, whose checksum and action-input checksum are independently verified.
"""
from __future__ import annotations
import argparse
import csv
from dataclasses import asdict
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
RUN = "seed_2099_cfg_8f11d6007bac"
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from rulereveal.j2 import build_menu_coverage, build_pair_index, build_pair_weights, compute_action_distance
from rulereveal.j3 import rulereveal_greedy
from rulereveal.novelty import compute_predictions, mean_deployment_regret_by_agent, select_abstention_threshold_by_max_mae
from rulereveal.content_freeze import predict_score_nearest_neighbour


def sha(data):
    return hashlib.sha256(data).hexdigest()


def matrix(archive, member, numeric=False):
    rows = list(csv.reader(io.StringIO(archive.read(member).decode("utf-8-sig"))))
    frame = pd.DataFrame([r[1:] for r in rows[1:]], index=[r[0] for r in rows[1:]], columns=rows[0][1:])
    frame.index.name = "agent_id"
    if not frame.index.is_unique or not frame.columns.is_unique:
        raise ValueError(f"duplicate labels in {member}")
    return frame.astype(float) if numeric else frame


def candidate_cache(domain, actions, evaluation_ids):
    action_sha = sha(actions.to_csv(index=True, lineterminator="\n").encode())
    matches = []
    for path in (ROOT / "cache" / "export").glob(f"candidate_scores_{domain}_*.json"):
        record = json.loads(path.read_text(encoding="utf8"))
        if record["inputs"]["actions"] == action_sha:
            matches.append((path, record))
    if len(matches) != 1:
        raise ValueError(f"expected one checksum-bound candidate cache for {domain}; found {len(matches)}")
    path, record = matches[0]
    score_path = path.with_suffix(".csv")
    if sha(score_path.read_bytes()) != record["csv_sha256"]:
        raise ValueError("candidate cache bytes failed checksum")
    frame = pd.read_csv(score_path, index_col="agent_id", float_precision="round_trip")
    if not set(evaluation_ids).issubset(frame.index) or list(frame.columns) != list(actions.columns):
        raise ValueError("candidate cache labels differ")
    return frame.loc[evaluation_ids], {"path": score_path.resolve().relative_to(ROOT).as_posix(), "sha256": record["csv_sha256"], "action_input_sha256": action_sha}


def mean_error(records):
    return sum(r["prediction_error"] for r in records) / len(records) if records else None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "j0" / "original_independent_check.json")
    args = parser.parse_args()
    core = SOURCE / "reference_artifacts" / "Generated_Input" / RUN / "01_core_matrices.zip"
    result = {"schema": "rulereveal-independent-original-check/1", "updated_utc": datetime.now(timezone.utc).isoformat(),
              "core_path": core.resolve().relative_to(ROOT).as_posix(), "core_sha256": sha(core.read_bytes()), "budget": 8, "target": "matched_deployment",
              "realization": "local_current_default_windows", "production_source_modified": False,
              "provenance_caveat": "Raw official Seed and Core expected fingerprints/payload checksums do not match. Seed mismatch exactly explained by CRLF/config-key separators; Core mismatch remains unresolved. These are observed unchanged-recipe local reproduction cells, not certified submitted-data matches.",
              "domains": {}}
    all_observations = []
    expected = {"subset": {"action_mae": .0025, "score_mae": .0027, "cutoff": .375}, "scheduling": {"action_mae": .0012, "score_mae": .0011, "cutoff": .25}}
    with zipfile.ZipFile(core) as archive:
        references = pd.read_csv(io.BytesIO(archive.read("reference_agents.csv")), float_precision="round_trip").sort_values("agent_index", kind="stable")
        registry = pd.read_csv(io.BytesIO(archive.read("agent_registry.csv")), keep_default_na=False)
        ref_ids = references.agent_id.tolist()
        prior = references.current_prior.to_numpy(dtype=float)
        pairs = build_pair_index(len(ref_ids))
        for domain in ("subset", "scheduling"):
            rows = registry[registry.domain == domain].copy()
            eval_ids = rows.loc[rows.split == "calibration", "agent_id"].tolist() + rows.loc[rows.split == "test", "agent_id"].tolist()
            by_agent = rows.set_index("agent_id").to_dict("index")
            represented = {a: str(by_agent[a]["represented_family"]).lower() == "true" for a in eval_ids}
            split = {a: by_agent[a]["split"] for a in eval_ids}
            cand = matrix(archive, f"{domain}/candidate/actions.csv").loc[ref_ids]
            eval_cand = matrix(archive, f"{domain}/candidate/evaluation_actions.csv").loc[eval_ids]
            if list(cand.columns) != list(eval_cand.columns):
                raise ValueError("candidate columns mismatch")
            deployment_actions = matrix(archive, f"{domain}/matched_deployment/actions.csv").loc[ref_ids]
            distance = compute_action_distance(deployment_actions.to_numpy(), np.full(deployment_actions.shape[1], 1 / deployment_actions.shape[1]))
            weight_matrix = build_pair_weights(distance, prior, "graded")
            weights = [float(weight_matrix[i, j]) for i, j in pairs]
            coverage = build_menu_coverage(cand.to_numpy())
            selection = rulereveal_greedy(coverage, weights, 8, pairs, menu_ids=list(cand.columns))
            selected = selection.selected_menu_ids
            ref_regret = matrix(archive, f"{domain}/matched_deployment/regret.csv", numeric=True).loc[ref_ids]
            eval_regret = matrix(archive, f"{domain}/matched_deployment/evaluation_deployment_regret.csv", numeric=True).loc[eval_ids]
            reference_mean = mean_deployment_regret_by_agent(ref_ids, ref_regret.to_numpy())
            evaluation_mean = mean_deployment_regret_by_agent(eval_ids, eval_regret.to_numpy())
            reference_signatures = {a: cand.loc[a, selected].tolist() for a in ref_ids}
            evaluation_signatures = {a: eval_cand.loc[a, selected].tolist() for a in eval_ids}
            action = [asdict(r) for r in compute_predictions(evaluation_signatures, reference_signatures, reference_mean, evaluation_mean, domain, split, represented)]
            full_actions = pd.concat([cand, eval_cand])
            candidate_scores, cache = candidate_cache(domain, full_actions, eval_ids)
            reference_scores = matrix(archive, f"{domain}/candidate/regret.csv", numeric=True).loc[ref_ids]
            reference_vectors = {a: reference_scores.loc[a, selected].tolist() for a in ref_ids}
            scalar = []
            for a in eval_ids:
                prediction, ties = predict_score_nearest_neighbour(candidate_scores.loc[a, selected].tolist(), reference_vectors, reference_mean, norm="l1")
                scalar.append({"agent_id": a, "domain": domain, "split": split[a], "represented_family": represented[a], "predicted_regret": prediction,
                               "actual_regret": evaluation_mean[a], "prediction_error": abs(prediction-evaluation_mean[a]), "nearest_reference_tie_ids": ties})
            calibration = [r for r in action if r["split"] == "calibration"]
            cutoff = select_abstention_threshold_by_max_mae({r["agent_id"]:r["novelty_score"] for r in calibration},
                        {r["agent_id"]:r["actual_regret"] for r in calibration}, {r["agent_id"]:r["predicted_regret"] for r in calibration},
                        maximum_calibration_mae=.05, min_accepted_count=10)
            summaries = {}
            for readout, observations in (("action_signature", action), ("score_nn_l1", scalar)):
                for population, subset in (("represented_family_test", [r for r in observations if r["split"]=="test" and r["represented_family"]]),
                                           ("outside_family_test", [r for r in observations if r["split"]=="test" and not r["represented_family"]]),
                                           ("all_original_test", [r for r in observations if r["split"]=="test"])):
                    summaries[f"{readout}/{population}"] = {"n":len(subset), "mae":mean_error(subset)}
                for record in observations:
                    all_observations.append({**record, "readout":readout, "selected_menu_ids":selected})
            observed = {"action_mae": summaries["action_signature/represented_family_test"]["mae"], "score_mae": summaries["score_nn_l1/represented_family_test"]["mae"], "cutoff":cutoff["threshold"]}
            matches = {key: (value is not None and (abs(value-expected[domain][key]) <= 1e-12 if key=="cutoff" else expected[domain][key]-.00005 <= value < expected[domain][key]+.00005)) for key,value in observed.items()}
            result["domains"][domain] = {"selected_menu_ids": selected, "stopping_reason":selection.stopping_reason, "selected_menu_count":len(selected), "summaries":summaries,
                  "default_cutoff":cutoff, "candidate_regret_cache":cache, "paper_expected":expected[domain], "observed":observed, "rounding_matches":matches}
            print(json.dumps({"domain":domain, "observed":observed, "rounding_matches":matches}), flush=True)
    result["observations"] = all_observations
    result["checks"] = [
        {"check_id":f"original.{domain}.matched.b8.{key}", "actual":value,
         "evidence_path":args.output.resolve().relative_to(ROOT).as_posix(), "row_key":f"domains/{domain}/observed/{key}"}
        for domain, data in result["domains"].items() for key, value in data["observed"].items()
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    print(str(args.output), flush=True)


if __name__ == "__main__":
    main()
