"""J0 regeneration summary: this build versus the archive's expectations.

Read-only. Recomputes, from the regenerated store under supplementary/:
the Seed / split / tie / combined scientific fingerprints (production
rulereveal.scientific_fingerprint), payload hashes of the payload-identical
Generated_Input archives, tie-structure counts, the witness-binding verdict
(recorded, never bypassed), and the official bundle 05 claim ledger and
bundle 02 Figure 2 summaries. The official-run record (study id, bundle 07
response) is written by reproduce.py's official stage.

Output: results/j0/regeneration_summary.json
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import io
import json
import platform
from pathlib import Path
import sys
import zipfile

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
RUN_ID = "seed_2099_cfg_8f11d6007bac"
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from rulereveal.scientific_fingerprint import compute_fingerprint, load_binding, verify_binding  # noqa: E402
from freeze_inputs import archive_info  # noqa: E402

OUTPUT = ROOT / "results" / "j0"
TIE_SENSITIVE = ("wrong_regime_penalty_scheduling_action_b16", "residual_ratio_scheduling_random", "baseline_ratio_range_scheduling")


def compare(local, expected):
    return {"local": local, "expected": expected, "match": local == expected}


def main():
    expected = json.loads((SOURCE / "EXPECTED_RESULTS.json").read_text(encoding="utf-8"))
    store = SOURCE / "reference_artifacts"
    seed = store / "Seed" / RUN_ID / "seed_package.zip"
    tie = store / "Generated_Input" / RUN_ID / "01_core_tie_structure.zip"
    split = SOURCE / "agent_runner" / "data" / "frozen_split_seed2099.csv"
    sums = [line.split(None, 1) for line in (SOURCE / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if line.strip()]
    verified = sum(hashlib.sha256((SOURCE / name.lstrip("*")).read_bytes()).hexdigest() == digest
                   for digest, name in sums if (SOURCE / name.lstrip("*")).is_file())
    versions = [platform.python_version()] + [importlib.metadata.version(p) for p in ("numpy", "pandas", "scipy", "scikit-learn")]

    fingerprint = compute_fingerprint(seed, tie, split).as_dict()
    expected_fp = expected["scientific_input_fingerprint"]
    fingerprints = {field: compare(fingerprint.get(field), expected_fp[field])
                    for field in ("seed_scientific_fingerprint", "split_csv_sha256", "tie_structure_scientific_sha256", "combined")}
    payloads = {}
    for name in ("01_core_matrices", "03_deployed_algorithm", "04_llm_derived"):
        key = f"Generated_Input/{name}.zip"
        payloads[name] = compare(archive_info(store / "Generated_Input" / RUN_ID / f"{name}.zip").get("payload_sha256"),
                                 expected["expected_artifacts"][key]["payload_sha256"])
    with zipfile.ZipFile(tie) as archive:
        record = json.loads(archive.read("tie_structure.json"))
    tie_counts = {f"{domain}_{kind}": len(record["domains"][domain][field])
                  for domain in ("scheduling", "subset")
                  for kind, field in (("exact_tie_cells", "exact_ties"), ("float_preferred_near_ties", "float_preferred_near_ties"))}
    expected_ties = expected["tie_structure_expectations"]
    binding_path = SOURCE / "benchmark_pipeline" / "docs" / "provenance" / "historical_tie_witness.binding.json"
    try:
        verify_binding(load_binding(binding_path), run_id=RUN_ID, seed_zip=seed, tie_zip=tie,
                       witness_path=binding_path.with_name("historical_tie_witness.json.gz"), split_csv=split)
        binding = "verified"
    except Exception as exc:  # recorded as observed; the binding is never edited or bypassed
        binding = f"rejected ({type(exc).__name__}): {exc}"

    output_dir = store / "Output" / RUN_ID
    official = {}
    run_record = OUTPUT / "official_run.json"
    if run_record.is_file():
        official.update(json.loads(run_record.read_text(encoding="utf-8")))
    bundle05 = output_dir / "05_content_freeze_verification_seed2099.zip"
    if bundle05.is_file():
        with zipfile.ZipFile(bundle05) as archive:
            ledger = pd.read_csv(io.BytesIO(archive.read("result_manifest.csv")), dtype=str, keep_default_na=False)
        official["bundle_05_result_manifest_counts"] = ledger.verified_yes_no.value_counts().to_dict()
        official["archive_expectation_macos"] = expected["content_freeze_expectations"]["result_manifest_counts"]
        sensitive = ledger[ledger.claim_id.str.startswith(("wrong_regime_penalty", "residual_ratio", "baseline_ratio"))]
        official["tie_sensitive_rows"] = sensitive[["claim_id", "value", "verified_yes_no"]].to_dict("records")
        llm = ledger[ledger.claim_id == "table1_subset_llm_agents_abstained_mae"]
        official["table1_subset_llm_agents_abstained_mae"] = llm.value.iloc[0] if len(llm) else None
    bundle02 = output_dir / "02_main_results_seed2099.zip"
    if bundle02.is_file():
        with zipfile.ZipFile(bundle02) as archive:
            member = next(n for n in archive.namelist() if n.endswith("figure2_source_data.json"))
            figure = json.loads(archive.read(member))
        official["figure2_population_summaries"] = figure["population_summaries"]
    official["bundles_present"] = sorted(p.name for p in output_dir.glob("*.zip")) if output_dir.is_dir() else []

    summary = {"schema": "rulereveal-j0-regeneration/2", "run_id": RUN_ID,
               "platform": platform.platform(), "machine": platform.machine(),
               "environment_ready_line": " ".join(versions),
               "environment_expected_line": "3.14.0 2.3.5 2.3.3 1.16.3 1.9.0",
               "sha256sums_verified": f"{verified}/{len(sums)}",
               "scientific_fingerprints": fingerprints, "payload_sha256": payloads,
               "tie_structure_counts": {k: compare(v, expected_ties[k]) for k, v in tie_counts.items()},
               "witness_binding": binding, "witness_binding_modified_or_bypassed": False,
               "documented_tie_sensitive_values": {lane: {k: expected["tie_sensitive_values"][lane][k] for k in TIE_SENSITIVE}
                                                   for lane in ("current_default", "historical_witness")},
               "official_outputs": official}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    (OUTPUT / "regeneration_summary.json").write_text(json.dumps(summary, indent=1, default=str) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "official_outputs"}, indent=1, default=str))
    print(json.dumps({k: official.get(k) for k in ("bundle_05_result_manifest_counts", "bundle_07", "bundles_present")}, indent=1))


if __name__ == "__main__":
    main()
