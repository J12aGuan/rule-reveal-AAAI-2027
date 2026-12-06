"""External-algorithm J1/J4 extension using frozen suites and core calibration.

External agents never construct suites, define pair weights, or calibrate
cutoffs. Every observed candidate/deployment response is checked against the
same Seed and scored through the submitted canonical scorer. New results are
internal class A and the external population remains separate from core tests.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd

from input_export import RUN_ID, BANKS, load_inputs, _cached_candidate_scores
from evaluator import CutoffRule, TargetBank, evaluate_suite
from cutoff_audit import audit_predictions
from run_work_packet import write_csv
from rulereveal.action_canonicalization import validate_canonical_action
from rulereveal.deployed_algorithm_ingestion import validate_deployed_algorithm_registry, population_count_report


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"


@dataclass
class ExternalDomain:
    domain: str
    agent_ids: list[str]
    candidate_actions: pd.DataFrame
    candidate_regrets: pd.DataFrame
    targets: dict[str, TargetBank]
    metadata_by_agent: dict[str, dict]
    registry: pd.DataFrame
    manifest: dict


def read_external_action_matrix(data: bytes, *, domain: str) -> pd.DataFrame:
    # The Windows producer can write CRCRLF; CSV blank records are transport
    # whitespace, while a missing action cell is always a substantive error.
    rows = [row for row in csv.reader(io.StringIO(data.decode("utf-8-sig"), newline="")) if row]
    if not rows or rows[0][0] != "algorithm_agent_id" or len(rows[0]) < 2:
        raise ValueError("external actions require algorithm_agent_id plus menu columns")
    header, records = rows[0], rows[1:]
    if len(set(header)) != len(header) or any(len(row) != len(header) for row in records):
        raise ValueError("external actions contain duplicate columns or malformed rows")
    agents = [row[0] for row in records]
    if not agents or len(set(agents)) != len(agents) or any(not value.strip() for value in agents):
        raise ValueError("external actions contain missing/duplicate agent IDs")
    if any(not value.strip() for row in records for value in row[1:]):
        raise ValueError("missing external response; it cannot be fabricated as an invalid action")
    frame = pd.DataFrame([row[1:] for row in records], index=agents, columns=header[1:])
    frame.index.name = "agent_id"
    for action in set(frame.to_numpy().ravel()):
        validate_canonical_action(action, domain)
    return frame


def load_external_inputs(source_root, cache_dir, core_inputs, *, progress=print):
    source = Path(source_root)
    archive_path = source / "reference_artifacts" / "Generated_Input" / RUN_ID / "03_deployed_algorithm.zip"
    seed_dir = source / "benchmark_pipeline" / "data" / "generated" / "runs" / RUN_ID
    seed_manifest = json.loads((seed_dir / "manifest.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(archive_path) as archive:
        manifest = json.loads(archive.read("manifest.json"))
        if manifest["run_id"] != RUN_ID or manifest["full_config_hash"] != seed_manifest["full_config_hash"]:
            raise ValueError("external archive and Seed have different scientific run identities")
        seed_zip = source / "reference_artifacts" / "Seed" / RUN_ID / "seed_package.zip"
        if hashlib.sha256(seed_zip.read_bytes()).hexdigest() != manifest["seed_package_sha256"]:
            raise ValueError("external archive is not bound to the current Seed package bytes")
        for member, expected in manifest["files"].items():
            if hashlib.sha256(archive.read(member)).hexdigest() != expected:
                raise ValueError(f"external manifest checksum mismatch: {member}")
        registry = pd.read_csv(io.BytesIO(archive.read("deployed_algorithm_registry.csv")), dtype=str, keep_default_na=False)
        other = {split: set().union(*(set(getattr(data, split)) for data in core_inputs.values()))
                 for split in ("reference_ids", "calibration_ids", "test_ids")}
        errors = validate_deployed_algorithm_registry(registry,
            reference_agent_ids=other["reference_ids"], calibration_agent_ids=other["calibration_ids"], test_agent_ids=other["test_ids"])
        if errors:
            raise ValueError("External registry failed submitted contract: " + "; ".join(errors))
        count_report = population_count_report(registry)
        exported = {}
        for domain, core in core_inputs.items():
            domain_registry = registry[registry.domain == domain].copy()
            ids = domain_registry.algorithm_agent_id.tolist()
            expected = 24 if domain == "subset" else 14
            if len(ids) != expected:
                raise ValueError(f"{domain}: external population has {len(ids)} rather than {expected}; investigate without editing IDs")
            metadata = {}
            for row in domain_registry.to_dict("records"):
                agent = row["algorithm_agent_id"]
                metadata[agent] = {**row, "agent_id": agent, "family": row["algorithm_family"],
                    "split": "test", "represented_family": False, "population": "external_algorithms"}
            observed_actions, scores, scoring_records = {}, {}, {}
            for bank in BANKS:
                actions = read_external_action_matrix(archive.read(f"{domain}/{bank}_actions.csv"), domain=domain)
                reference_menus = list(core.candidate_actions.columns if bank == "candidate" else core.targets[bank].regrets.columns)
                if set(actions.index) != set(ids) or set(actions.columns) != set(reference_menus):
                    raise ValueError(f"{domain}/{bank}: incomplete external population or frozen menu bank")
                actions = actions.loc[ids, reference_menus]
                progress(f"external {domain}/{bank}: score {actions.shape[0]} agents x {actions.shape[1]} observed responses")
                score, record = _cached_candidate_scores(domain, seed_dir / bank / domain, actions, Path(cache_dir), progress)
                observed_actions[bank], scores[bank], scoring_records[bank] = actions, score, record
            candidate_actions = pd.concat([core.candidate_actions.loc[core.reference_ids], observed_actions["candidate"]])
            candidate_regrets = pd.concat([core.candidate_regrets.loc[core.reference_ids], scores["candidate"]])
            targets = {}
            for bank in ("matched_deployment", "shifted_deployment"):
                regrets = pd.concat([core.targets[bank].regrets.loc[core.reference_ids], scores[bank]])
                deployment_actions = pd.concat([core.reference_deployment_actions[bank].loc[core.reference_ids], observed_actions[bank]])
                targets[bank] = TargetBank(f"{RUN_ID}/{domain}/{bank}/external_algorithms", regrets, deployment_actions)
            exported[domain] = ExternalDomain(domain, ids, candidate_actions, candidate_regrets, targets, metadata,
                domain_registry, {"run_id": RUN_ID, "domain": domain, "population": "external_algorithms",
                    "archive_path": archive_path.resolve().relative_to(ROOT).as_posix(), "archive_sha256": hashlib.sha256(archive_path.read_bytes()).hexdigest(),
                    "source_member_checksums_verified": True, "count_report": count_report[domain],
                    "candidate_response_count": int(observed_actions["candidate"].size),
                    "common_agent_ids_all_banks": ids, "exclusions": [], "score_exports": scoring_records,
                    "behavioral_distance": "available_from_observed_external_and_reference_deployment_actions"})
        return exported


def external_summary(predictions):
    keys = ["domain", "target", "budget", "method", "readout"]
    records = []
    for key, group in predictions.groupby(keys, sort=False):
        errors = group.groupby("agent_id").absolute_error.mean()
        distances = group.groupby("agent_id").mean_deployment_behavioral_distance.mean()
        records.append({**dict(zip(keys, key)), "population": "external_algorithms", "evidence_class": "A",
            "agent_count": len(errors), "suite_count": group.suite_id.nunique(),
            "mae": float(errors.mean()), "median_agent_error": float(errors.median()),
            "mean_deployment_behavioral_distance": float(distances.mean())})
    return pd.DataFrame(records)


def external_paired(predictions):
    keys = ["domain", "target", "budget", "readout", "agent_id"]
    averaged = predictions.groupby(keys + ["method"], sort=False).absolute_error.mean().reset_index()
    contrasts = []
    for competitor in ("unweighted_disagreement", "score_profile_coreset"):
        baseline = averaged[averaged.method == competitor].drop(columns="method").rename(columns={"absolute_error": "competitor_absolute_error"})
        merged = averaged.merge(baseline, on=keys, how="inner", validate="many_to_one")
        merged["paired_error_difference"] = merged.absolute_error - merged.competitor_absolute_error
        merged["competitor"] = competitor
        merged["population"], merged["evidence_class"] = "external_algorithms", "A"
        contrasts.append(merged)
    long = pd.concat(contrasts, ignore_index=True)
    summaries = []
    group_keys = ["domain", "target", "budget", "readout", "method", "competitor"]
    for key, group in long.groupby(group_keys, sort=False):
        summaries.append({**dict(zip(group_keys, key)), "population": "external_algorithms", "evidence_class": "A",
            "agent_count": len(group), "mean_paired_error_difference": float(group.paired_error_difference.mean()),
            "median_paired_error_difference": float(group.paired_error_difference.median()),
            "difference_sign": "method_minus_competitor;negative_favors_method"})
    return long, pd.DataFrame(summaries)


def external_cutoff_audit(core_inputs, external_inputs, suites, output_dir):
    output = Path(output_dir)
    original_path = output / "original_predictions.csv"
    original = pd.read_csv(original_path, float_precision="round_trip")
    all_records, verification = [], []
    for domain, external in external_inputs.items():
        core = core_inputs[domain]
        primary = suites[(suites.domain == domain) & (suites.target == "matched_deployment")
                         & (suites.budget == 8) & (suites.method == "rulereveal")]
        if len(primary) != 1:
            raise ValueError("No unique frozen original primary suite")
        row = primary.iloc[0]
        menu_ids = json.loads(row.selected_menu_ids)
        padding = int(row.padding_count)
        if padding:
            menu_ids = menu_ids[:-padding]
        saved = original[(original.domain == domain) & (original.target == "matched_deployment")
                         & (original.readout == "action_signature") & (original.split == "calibration")].copy()
        if len(saved) != 56 or set(saved.agent_id) != set(core.calibration_ids) or saved.agent_id.duplicated().any():
            raise ValueError(f"{domain}: saved core calibration population is incomplete")
        reproduced = evaluate_suite(library_ids=core.reference_ids, selected_menu_ids=menu_ids,
            candidate_actions=core.candidate_actions, candidate_regrets=core.candidate_regrets,
            construction_targets=core.targets["matched_deployment"], test_targets=core.targets["matched_deployment"],
            evaluation_ids=core.calibration_ids, cutoff_rule=CutoffRule("verify_saved_core_calibration", 1.0),
            metadata_by_agent=core.metadata_by_agent, readouts=("action_signature",)).set_index("agent_id")
        saved = saved.set_index("agent_id").loc[core.calibration_ids]
        delta = max(float(np.max(np.abs(saved[field] - reproduced.loc[saved.index, field])))
                    for field in ("novelty_score", "predicted_regret", "actual_regret"))
        if delta > 1e-15:
            raise ValueError(f"{domain}: saved calibration is incompatible with the frozen original suite: {delta}")
        verification.append({"domain": domain, "core_calibration_count": len(saved), "maximum_reproduction_difference": delta,
            "original_menu_ids": menu_ids, "padding_removed": padding, "source": original_path.resolve().relative_to(ROOT).as_posix()})
        records = saved.reset_index().to_dict("records")
        external_predictions = evaluate_suite(library_ids=core.reference_ids, selected_menu_ids=menu_ids,
            candidate_actions=external.candidate_actions, candidate_regrets=external.candidate_regrets,
            construction_targets=core.targets["matched_deployment"], test_targets=external.targets["matched_deployment"],
            evaluation_ids=external.agent_ids, cutoff_rule=CutoffRule("before_core_calibrated_cutoff_application", 1.0),
            metadata_by_agent=external.metadata_by_agent, readouts=("action_signature",))
        external_predictions["domain"], external_predictions["target"] = domain, "matched_deployment"
        external_predictions["evidence_class"] = "A"
        all_records.extend(records + external_predictions.to_dict("records"))
    audit_dir = output / "external_population_j4"
    audit_predictions(all_records, audit_dir, source_root=SOURCE, group_fields=("domain",))
    # All external-population additions remain A. The frozen core calibration
    # source is tracked separately, without representing the new tables as old.
    for path in audit_dir.glob("*.csv"):
        frame = pd.read_csv(path, float_precision="round_trip")
        frame["evidence_class"] = "A"
        frame["threshold_population"] = "original_core_calibration_only"
        write_csv(frame, path)
    external_original = pd.DataFrame([record for record in all_records if record["split"] == "test"])
    external_original["absolute_error"] = external_original.prediction_error
    write_csv(external_original, output / "external_population_original_predictions.csv")
    (audit_dir / "calibration_source_verification.json").write_text(json.dumps(verification, indent=2), encoding="utf-8")
    return verification


def run_external(core_inputs, external_inputs, output_dir, *, progress=print):
    output = Path(output_dir)
    suites = pd.read_csv(output / "suites.csv", float_precision="round_trip")
    if set(suites.budget) != {4, 8, 16}:
        raise ValueError("External extension requires completed frozen B4/B8/B16 suites")
    predictions = []
    for domain, external in external_inputs.items():
        core = core_inputs[domain]
        for target_name, target in external.targets.items():
            progress(f"external J1 {domain}/{target_name}: evaluate frozen B4/B8/B16 suites")
            selected = suites[(suites.domain == domain) & (suites.target == target_name)]
            for suite in selected.itertuples():
                menus = json.loads(suite.selected_menu_ids)
                records = evaluate_suite(library_ids=core.reference_ids, selected_menu_ids=menus,
                    candidate_actions=external.candidate_actions, candidate_regrets=external.candidate_regrets,
                    construction_targets=core.targets[target_name], test_targets=target,
                    evaluation_ids=external.agent_ids, cutoff_rule=CutoffRule("unconditional", 1.0),
                    metadata_by_agent=external.metadata_by_agent)
                for key, value in {"domain": domain, "target": target_name, "budget": suite.budget,
                    "method": suite.method, "draw": suite.draw, "suite_id": suite.suite_id,
                    "evidence_class": "A", "population": "external_algorithms"}.items():
                    records[key] = value
                records["absolute_error"] = records.prediction_error
                predictions.append(records)
            null = evaluate_suite(library_ids=core.reference_ids, selected_menu_ids=[external.candidate_actions.columns[0]],
                candidate_actions=external.candidate_actions, candidate_regrets=external.candidate_regrets,
                construction_targets=core.targets[target_name], test_targets=target, evaluation_ids=external.agent_ids,
                cutoff_rule=CutoffRule("unconditional", 1.0), metadata_by_agent=external.metadata_by_agent, readouts=("library_mean",))
            for key, value in {"domain": domain, "target": target_name, "budget": 0, "method": "library_mean",
                "draw": 0, "suite_id": f"external_null_{domain}_{target_name}", "evidence_class": "A", "population": "external_algorithms"}.items():
                null[key] = value
            null["absolute_error"] = null.prediction_error
            predictions.append(null)
            combined = pd.concat(predictions, ignore_index=True)
            write_csv(combined, output / "external_population_predictions_long.csv")
            write_csv(external_summary(combined), output / "external_population_summary.csv")
    combined = pd.concat(predictions, ignore_index=True)
    paired_long, paired = external_paired(combined[combined.method != "library_mean"])
    write_csv(paired_long, output / "external_population_paired_differences_long.csv")
    write_csv(paired, output / "external_population_paired_differences.csv")
    draws = combined[combined.method == "random"].groupby(["domain", "target", "budget", "draw", "readout"]).absolute_error.agg(["count", "mean"]).reset_index()
    draws = draws.rename(columns={"count": "agent_count", "mean": "mae"})
    draws["population"], draws["evidence_class"] = "external_algorithms", "A"
    write_csv(draws, output / "external_population_random_draw_distribution.csv")
    calibration_verification = external_cutoff_audit(core_inputs, external_inputs, suites, output)
    status = {"external_algorithm_J1": "complete_frozen_B4_B8_B16_suites_two_readouts",
        "external_algorithm_J4": "complete_original_action_B8_core_calibration_only",
        "evidence_class": "A", "policy": "internal_pending_Park_verification", "prediction_rows": len(combined),
        "external_population_counts": {domain: len(data.agent_ids) for domain, data in external_inputs.items()},
        "exclusions": [], "independent_coauthor_signoff": "pending",
        "calibration_source_verification": calibration_verification,
        "suite_source_sha256": hashlib.sha256((output / "suites.csv").read_bytes()).hexdigest()}
    (output / "external_population_status.json").write_text(json.dumps(status, indent=2), encoding="utf-8")
    progress(json.dumps(status))
    return combined


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, default=SOURCE)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "cache" / "external")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results" / "rebuttal_20261027")
    args = parser.parse_args()
    core = load_inputs(args.source_root, ROOT / "cache" / "export")
    external = load_external_inputs(args.source_root, args.cache_dir, core, progress=lambda line: print(line, flush=True))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "external_population_input_manifest.json").write_text(json.dumps({domain: data.manifest for domain, data in external.items()}, indent=2), encoding="utf-8")
    run_external(core, external, args.output_dir, progress=lambda line: print(line, flush=True))


if __name__ == "__main__":
    main()
