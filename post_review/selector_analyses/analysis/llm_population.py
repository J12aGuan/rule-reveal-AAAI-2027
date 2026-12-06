"""LLM secondary population: J4 cutoff audit and J1 frozen-suite readouts.

The 19 retained subset LLM configurations are evaluated exactly like external
algorithms: they never construct suites, define pair weights, or calibrate
cutoffs. Cutoffs come from the 56 core calibration agents only (as in
external_population_j4). Candidate actions and per-menu normalized regrets are
read from the offline-replayed ``04_llm_derived.zip`` (no API calls); its
member checksums and Seed binding are verified first. LLM deployment regrets
cover the archived sampled deployment menus only, so the LLM target mean is
over those menus, while reference construction targets keep all 1,000 menus.
All outputs are internal class A; the LLM population stays separate from core
and external-algorithm groups.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pandas as pd

from input_export import RUN_ID, load_inputs
from evaluator import CutoffRule, TargetBank, evaluate_suite, read_labeled_csv
from cutoff_audit import audit_predictions
from run_work_packet import write_csv

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
DOMAIN = "subset"
PAPER = {"retained": 19, "accepted": 3, "accepted_mae": .019, "rejected_mae": .338}


def _matrix(archive, member):
    data = archive.read(member)
    path = io.StringIO(data.decode("utf-8-sig"))
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame = frame.set_index(frame.columns[0])
    frame.index.name = "agent_id"
    return frame


def load_llm(source_root, core):
    source = Path(source_root)
    archive_path = source / "reference_artifacts" / "Generated_Input" / RUN_ID / "04_llm_derived.zip"
    seed_zip = source / "reference_artifacts" / "Seed" / RUN_ID / "seed_package.zip"
    seed_manifest = json.loads((source / "benchmark_pipeline" / "data" / "generated" / "runs" / RUN_ID / "manifest.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["run_id"] != RUN_ID or manifest["full_config_hash"] != seed_manifest["full_config_hash"]:
            raise ValueError("LLM archive and Seed have different scientific run identities")
        if hashlib.sha256(seed_zip.read_bytes()).hexdigest() != manifest["seed_package_sha256"]:
            raise ValueError("LLM archive is not bound to the current Seed package bytes")
        for member, expected in manifest["files"].items():
            if hashlib.sha256(archive.read(member)).hexdigest() != expected:
                raise ValueError(f"LLM manifest checksum mismatch: {member}")
        registry = pd.read_csv(io.BytesIO(archive.read("matrices/registry_llm_subset.csv")), dtype=str, keep_default_na=False)
        summary = pd.read_csv(io.BytesIO(archive.read("matrices/llm_agent_summary.csv")))
        base = f"matrices/llm/{DOMAIN}"
        actions = _matrix(archive, f"{base}/candidate/actions.csv")
        candidate_regrets = _matrix(archive, f"{base}/candidate/regret.csv").astype(float)
        targets = {bank: _matrix(archive, f"{base}/{bank}/regret.csv").astype(float)
                   for bank in ("matched_deployment", "shifted_deployment")}
    ids = registry.agent_id.tolist()
    if len(ids) != PAPER["retained"] or set(actions.index) != set(ids):
        raise ValueError(f"LLM population has {len(ids)} configurations; investigate without editing IDs")
    if list(actions.columns) != list(core.candidate_actions.columns):
        raise ValueError("LLM candidate actions do not cover the frozen candidate bank in order")
    if (actions == "").any().any():
        raise ValueError("missing LLM candidate response; it cannot be fabricated")
    for bank, frame in targets.items():
        extra = set(frame.columns) - set(core.targets[bank].regrets.columns)
        if extra or set(frame.index) != set(ids):
            raise ValueError(f"{bank}: LLM targets are not a subset of frozen deployment menus")
    metadata = {row["agent_id"]: {**row, "split": "test", "represented_family": False, "population": "llm",
                                  "llm_registry_split": row.get("track_a_split", "")}
                for row in registry.to_dict("records")}
    candidate_actions = pd.concat([core.candidate_actions.loc[core.reference_ids], actions.loc[ids]])
    candidate_regret_frame = pd.concat([core.candidate_regrets.loc[core.reference_ids], candidate_regrets.loc[ids]])
    target_banks = {bank: TargetBank(f"{RUN_ID}/{DOMAIN}/{bank}/llm", frame.loc[ids], None) for bank, frame in targets.items()}
    info = {"archive_path": archive_path.resolve().relative_to(ROOT).as_posix(), "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
            "member_checksums_verified": True, "agent_count": len(ids),
            "target_menu_counts": {bank: frame.shape[1] for bank, frame in targets.items()},
            "registry_split_counts": registry.get("track_a_split", pd.Series(dtype=str)).value_counts().to_dict()}
    return ids, candidate_actions, candidate_regret_frame, target_banks, metadata, summary, info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    args = parser.parse_args()
    output = args.output_dir
    core = load_inputs(SOURCE, ROOT / "cache" / "export")[DOMAIN]
    ids, candidate_actions, candidate_regrets, targets, metadata, summary, info = load_llm(SOURCE, core)

    # regret.csv is the archive's as-converted matrix (fallback actions scored);
    # its means must equal the summary's asconv column. The summary's primary
    # column additionally scores fallback/unparseable menus as invalid (1.0);
    # it is available only as a 4-dp agent mean and is reported alongside.
    check = summary.set_index("agent_id").loc[ids]
    for bank, column in (("matched_deployment", "matc_regret_asconv"), ("shifted_deployment", "shif_regret_asconv")):
        delta = float((targets[bank].regrets.mean(axis=1).round(4) - check[column]).abs().max())
        if delta > 1e-9:
            raise ValueError(f"{bank}: LLM regret.csv means disagree with archive as-converted summary by {delta}")

    suites = pd.read_csv(output / "suites.csv", float_precision="round_trip")
    suites = suites[suites.domain == DOMAIN]
    original = pd.read_csv(output / "original_predictions.csv", float_precision="round_trip")
    primary = suites[(suites.target == "matched_deployment") & (suites.budget == 8) & (suites.method == "rulereveal")].iloc[0]
    menus = json.loads(primary.selected_menu_ids)
    if int(primary.padding_count):
        menus = menus[:-int(primary.padding_count)]
    calibration = original[(original.domain == DOMAIN) & (original.readout == "action_signature") & (original.split == "calibration")]
    if len(calibration) != 56:
        raise ValueError("saved core calibration population is incomplete")
    llm = evaluate_suite(library_ids=core.reference_ids, selected_menu_ids=menus, candidate_actions=candidate_actions,
        candidate_regrets=candidate_regrets, construction_targets=core.targets["matched_deployment"],
        test_targets=targets["matched_deployment"], evaluation_ids=ids,
        cutoff_rule=CutoffRule("before_core_calibrated_cutoff_application", 1.0), metadata_by_agent=metadata,
        readouts=("action_signature",))
    llm["domain"], llm["target"], llm["evidence_class"] = DOMAIN, "matched_deployment", "A"
    audit_dir = output / "llm_population_j4"
    audit_predictions(calibration.to_dict("records") + llm.to_dict("records"), audit_dir, source_root=SOURCE, group_fields=("domain",))
    for path in audit_dir.glob("*.csv"):
        frame = pd.read_csv(path, float_precision="round_trip")
        frame["evidence_class"] = "A"
        frame["threshold_population"] = "original_core_calibration_only"
        write_csv(frame, path)
    llm["absolute_error"] = llm.prediction_error
    write_csv(llm, output / "llm_population_original_predictions.csv")

    llm["actual_regret_primary_4dp"] = llm.agent_id.map(check.matc_regret_primary)
    llm["prediction_error_primary_4dp"] = (llm.predicted_regret - llm.actual_regret_primary_4dp).abs()
    accepted = llm[llm.novelty_score <= .375]
    rejected = llm[llm.novelty_score > .375]
    paper_check = {"suite_menu_ids": menus, "cutoff": .375, "accepted_count": len(accepted),
        "median_novelty_mismatches_of_8": float(llm.novelty_score.median() * len(menus)),
        "accepted_mae_as_converted": float(accepted.prediction_error.mean()) if len(accepted) else None,
        "rejected_mae_as_converted": float(rejected.prediction_error.mean()) if len(rejected) else None,
        "accepted_mae_primary_4dp": float(accepted.prediction_error_primary_4dp.mean()) if len(accepted) else None,
        "rejected_mae_primary_4dp": float(rejected.prediction_error_primary_4dp.mean()) if len(rejected) else None,
        "accepted_ids": sorted(accepted.agent_id), "paper": PAPER}

    # Secondary J1: frozen subset suites read out for the LLM population.
    predictions = []
    for suite in suites.itertuples():
        records = evaluate_suite(library_ids=core.reference_ids, selected_menu_ids=json.loads(suite.selected_menu_ids),
            candidate_actions=candidate_actions, candidate_regrets=candidate_regrets,
            construction_targets=core.targets[suite.target], test_targets=targets[suite.target],
            evaluation_ids=ids, cutoff_rule=CutoffRule("unconditional", 1.0), metadata_by_agent=metadata)
        for key, value in {"domain": DOMAIN, "target": suite.target, "budget": suite.budget, "method": suite.method,
                           "draw": suite.draw, "suite_id": suite.suite_id, "evidence_class": "A", "population": "llm"}.items():
            records[key] = value
        records["absolute_error"] = records.prediction_error
        predictions.append(records)
    combined = pd.concat(predictions, ignore_index=True)
    write_csv(combined, output / "llm_population_predictions_long.csv")
    keys = ["domain", "target", "budget", "method", "readout"]
    rows = []
    for key, group in combined.groupby(keys, sort=False):
        errors = group.groupby("agent_id").absolute_error.mean()
        rows.append({**dict(zip(keys, key)), "population": "llm", "evidence_class": "A", "agent_count": len(errors),
                     "suite_count": group.suite_id.nunique(), "mae": float(errors.mean()), "median_agent_error": float(errors.median())})
    write_csv(pd.DataFrame(rows), output / "llm_population_summary.csv")
    status = {"llm_J4": "complete_original_action_B8_core_calibration_only", "llm_J1": "complete_frozen_subset_suites_secondary",
              "evidence_class": "A", "policy": "internal_pending_Park_verification", "inputs": info,
              "paper_reproduction_check": paper_check, "api_calls": 0, "independent_coauthor_signoff": "pending"}
    (output / "llm_population_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    print(json.dumps(status, indent=2))


if __name__ == "__main__":
    main()
