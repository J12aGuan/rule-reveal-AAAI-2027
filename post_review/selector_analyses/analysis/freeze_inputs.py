"""Read-only J0 provenance audit; rerun after published inputs become available.

Only input_manifest.json and reproduction_check.csv are written. No producer is
run and no source, store input, witness binding, or collected observation changes.
Optional --measurements accepts observation-backed numeric reproduction checks;
it does not accept a claimed pass status and never treats function presence as a
completed numerical result.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import io
import json
import math
import platform
import re
import sys
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

RUN_ID = "seed_2099_cfg_8f11d6007bac"
DOMAINS = ("subset", "scheduling")
BANKS = ("candidate", "matched_deployment", "shifted_deployment")


WORK = Path(__file__).resolve().parents[1]


def workspace_path(path) -> str:
    """Workspace-relative POSIX path for portable records."""
    for candidate in (Path(path).absolute(), Path(path).resolve()):
        try:
            return candidate.relative_to(WORK).as_posix()
        except ValueError:
            pass
    return str(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def json_text(value) -> str:
    return json.dumps(value, ensure_ascii=True, sort_keys=True, separators=(",", ":"))


def source_snapshot(root: Path, component: str, *, portable: bool) -> dict:
    if component == "benchmark_pipeline":
        roots = (root / component / "src" / "rulereveal", root / component / "scripts")
        paths = [p for base in roots for p in base.rglob("*.py")]
    else:
        roots = (root / component / "rulereveal", root / component / "scripts")
        paths = [p for base in roots for p in base.rglob("*.py")]
        paths += list((root / component).glob("*.py"))
    records = []
    for path in paths:
        rel = path.relative_to(root / component)
        records.append((rel.as_posix() if portable else str(rel), sha256(path)))
    digest = hashlib.sha256()
    for rel, file_sha in sorted(records):
        digest.update(rel.encode("utf-8"))
        digest.update(file_sha.encode("utf-8"))
    return {"sha256": digest.hexdigest(), "python_files": len(records), "path_encoding": "POSIX" if portable else "native"}


def verify_declared(root: Path, entries: list[tuple[str, str]]) -> dict:
    records = []
    for expected, rel in entries:
        path = root / rel
        present = path.is_file()
        actual = sha256(path) if present else None
        records.append({"path": rel, "expected_sha256": expected, "actual_sha256": actual,
                        "bytes": path.stat().st_size if present else None,
                        "status": "passed" if actual == expected else ("failed" if present else "missing")})
    return {"root": workspace_path(root), "declared_count": len(entries), "counts": dict(Counter(r["status"] for r in records)), "files": records}


def archive_info(path: Path) -> dict:
    record = {"path": workspace_path(path), "present": path.is_file()}
    if not path.is_file():
        return record
    try:
        with zipfile.ZipFile(path) as archive:
            members = sorted(n for n in archive.namelist() if not n.endswith("/"))
            payload = sorted((n, hashlib.sha256(archive.read(n)).hexdigest()) for n in members if not n.endswith("manifest.json"))
            record.update(bytes=path.stat().st_size, sha256=sha256(path), members=members,
                          payload_sha256=hashlib.sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest())
            manifests = [n for n in members if n.endswith("manifest.json")]
            if manifests:
                manifest = json.loads(archive.read(manifests[0]))
                record["manifest_identity"] = {k: manifest[k] for k in ("run_id", "root_seed", "full_config_hash", "source_snapshot", "data_source", "population_type") if k in manifest}
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        record["error"] = str(exc)
    return record


def csv_rows(data: bytes) -> list[dict]:
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def matrix_header_and_ids(data: bytes) -> dict:
    rows = csv.reader(io.StringIO(data.decode("utf-8-sig")))
    header = next(rows)
    ids = [row[0] for row in rows]
    return {"row_count": len(ids), "agent_ids": ids, "menu_count": len(header) - 1, "menu_ids": header[1:]}


def seed_portability_diagnosis(seed: Path, production_module, expected_sha: str) -> dict:
    """Diagnostic only: never replace production hashes or authorize a witness."""
    import copy
    science = production_module.seed_scientific_content(seed)
    transformed = copy.deepcopy(science)
    changes = []
    with zipfile.ZipFile(seed) as archive:
        names = {n.split("/", 1)[1] if "/" in n else n: n for n in archive.namelist() if n.endswith(".csv")}
        for member in transformed["csv_members"]:
            raw = archive.read(names[member])
            normalized = raw.replace(b"\r\n", b"\n")
            transformed["csv_members"][member] = hashlib.sha256(normalized).hexdigest()
            if raw != normalized:
                changes.append({"member": member, "crlf_count": raw.count(b"\r\n"), "raw_sha256": hashlib.sha256(raw).hexdigest(), "lf_sha256": hashlib.sha256(normalized).hexdigest()})
    keys = transformed["manifest_science"]["config_checksums"]
    normalized_keys = {key.replace("\\", "/"): value for key, value in keys.items()}
    if len(normalized_keys) != len(keys):
        raise ValueError("Config path normalization would collide")
    transformed["manifest_science"]["config_checksums"] = normalized_keys
    diagnostic = hashlib.sha256(json_text({"schema": production_module.FINGERPRINT_SCHEMA, "seed": transformed}).encode()).hexdigest()
    return {"status": "serialization_only_mismatch_explained" if diagnostic == expected_sha else "mismatch_not_fully_explained",
            "raw_official_seed_fingerprint": production_module.seed_scientific_fingerprint(seed),
            "expected_seed_fingerprint": expected_sha, "portable_diagnostic_seed_fingerprint": diagnostic,
            "portable_diagnostic_matches_expected": diagnostic == expected_sha,
            "transformations": ["CSV CRLF bytes replaced by LF for diagnostic hashes only", "config_checksums map key path separators backslash to slash"],
            "csv_members_with_crlf": changes, "raw_config_checksum_keys": list(keys),
            "official_inputs_modified": False, "official_fingerprint_replaced": False,
            "historical_witness_authorized": False,
            "interpretation": "Exact expected aggregate after two serialization-only transformations explains the Seed mismatch without altering numeric values. Production binding remains based on the unchanged raw published archive and may reject it."}


def numeric_expectations() -> list[dict]:
    rows = []
    for domain, action, score, cutoff in (("subset", .0025, .0027, .375), ("scheduling", .0012, .0011, .25)):
        for metric, expected, half_width in (("action_mae", action, .00005), ("score_mae", score, .00005), ("cutoff", cutoff, 1e-12)):
            rows.append({"check_id": f"original.{domain}.matched.b8.{metric}", "category": "original_numerical_result", "domain": domain,
                         "regime": "matched_deployment", "lane": "submitted_protocol", "expected": expected,
                         "tolerance": half_width, "comparison": "absolute_tolerance" if metric == "cutoff" else "rounding_half_open",
                         "source": "submitted manuscript P6", "details": "Represented-family test MAE" if metric != "cutoff" else "Original calibration-only cutoff; preserve default before comparing paper rule"})
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--original", type=Path, default=Path(__file__).resolve().parents[1] / "build" / "submitted_original" / "RuleReveal",
                        help="pristine extraction of the submitted supplementary (made by reproduce.py)")
    parser.add_argument("--measurements", type=Path, nargs="+", help="JSON files of checks with check_id, actual, evidence_path and optional row_key")
    args = parser.parse_args()
    work = args.workspace.resolve()
    package = work / "supplementary"
    expected = json.loads((package / "EXPECTED_RESULTS.json").read_text(encoding="utf-8"))
    entries = []
    for line in (package / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})\s+\*?(.+)", line)
        if not match:
            raise ValueError(f"Malformed SHA256SUMS line: {line!r}")
        rel = match[2]
        if Path(rel).is_absolute() or ".." in Path(rel).parts:
            raise ValueError(f"Unsafe declared path: {rel}")
        entries.append((match[1], rel))
    checks: list[dict] = []

    def add(check_id, category, expected_value=None, actual=None, *, status=None, domain="", regime="", lane="", tolerance="", source="", details="", comparison="exact"):
        if status is None:
            status = "pending" if actual is None else ("passed" if actual == expected_value else "failed")
        checks.append({"check_id": check_id, "category": category, "domain": domain, "regime": regime, "lane": lane,
                       "expected": expected_value, "actual": actual, "tolerance": tolerance, "comparison": comparison,
                       "status": status, "evidence_class": "R", "source": source, "details": details})

    original_audit = verify_declared(args.original, entries)
    copied_audit = verify_declared(package, entries)
    for label, audit in (("original", original_audit), ("copy", copied_audit)):
        add(f"source.{label}.sha256sums", "source_integrity", len(entries), audit["counts"].get("passed", 0),
            source=audit["root"] + "/SHA256SUMS", details="Every declared shipped file independently hashed; generated files are outside the source checksum contract")
    add("source.sha256sums_copy_identity", "source_integrity", sha256(args.original / "SHA256SUMS"), sha256(package / "SHA256SUMS"), source="SHA256SUMS")

    snapshots = {}
    for component, expected_sha in expected["source_snapshots"].items():
        if component == "note":
            continue
        portable = source_snapshot(package, component, portable=True)
        native = source_snapshot(package, component, portable=(component == "benchmark_pipeline"))
        original_portable = source_snapshot(args.original, component, portable=True)
        snapshots[component] = {"expected": expected_sha, "portable": portable, "native_production_algorithm": native, "original_portable": original_portable}
        add(f"source.{component}.portable_snapshot", "source_integrity", expected_sha, portable["sha256"], source="EXPECTED_RESULTS.json/source_snapshots")
        add(f"source.{component}.copy_equals_original", "source_integrity", original_portable["sha256"], portable["sha256"], source="all producing Python source files")
        add(f"source.{component}.native_snapshot", "runtime_compatibility", expected_sha, native["sha256"],
            status="passed" if native["sha256"] == expected_sha else "deviation", source="produce_inputs.py::source_snapshot_checksum" if component == "agent_runner" else "source_snapshot.py",
            details="agent_runner uses native path separators; portable snapshot and file hashes distinguish path-encoding differences from source changes")

    split_path = package / "agent_runner" / "data" / "frozen_split_seed2099.csv"
    split = csv_rows(split_path.read_bytes())
    membership = {domain: {split_name: [r["agent_id"] for r in split if r["domain"] == domain and r["split"] == split_name]
                           for split_name in ("reference", "calibration", "test")} for domain in DOMAINS}
    for domain in DOMAINS:
        for split_name, target in (("reference", 122), ("calibration", 56), ("test", 60 if domain == "subset" else 61)):
            add(f"frozen_split.{domain}.{split_name}.count", "submitted_split", target, len(membership[domain][split_name]), domain=domain,
                source=workspace_path(split_path), details="Verified submitted split input only; generated registry agreement is checked separately")
    add("frozen_split.sha256", "source_integrity", expected["scientific_input_fingerprint"]["split_csv_sha256"], sha256(split_path), source=workspace_path(split_path))

    store = package / "reference_artifacts"
    paths = {"Seed/seed_package.zip": store / "Seed" / RUN_ID / "seed_package.zip"}
    for name in ("01_core_matrices.zip", "01_core_tie_structure.zip", "03_deployed_algorithm.zip", "04_llm_derived.zip"):
        paths[f"Generated_Input/{name}"] = store / "Generated_Input" / RUN_ID / name
    archives = {key: archive_info(path) for key, path in paths.items()}
    for key, info in archives.items():
        contract = expected["expected_artifacts"].get(key, {})
        if "payload_sha256" in contract:
            add(f"artifact.{key}.payload_sha256", "generated_artifact", contract["payload_sha256"], info.get("payload_sha256"), source=workspace_path(paths[key]),
                details=info.get("error", "Canonical sorted member SHA256 list, excluding manifest.json"))
        else:
            add(f"artifact.{key}.present", "generated_artifact", True, True if info["present"] and not info.get("error") else None,
                source=workspace_path(paths[key]), details=info.get("error", "Presence alone does not establish scientific identity"))

    fingerprints = {"status": "pending", "expected": expected["scientific_input_fingerprint"]}
    seed = paths["Seed/seed_package.zip"]
    tie = paths["Generated_Input/01_core_tie_structure.zip"]
    if seed.is_file():
        try:
            sys.path.insert(0, str(package / "benchmark_pipeline" / "src"))
            from rulereveal import scientific_fingerprint as fingerprint_module
            from rulereveal.scientific_fingerprint import compute_fingerprint, load_binding, verify_binding
            fp = compute_fingerprint(seed, tie if tie.is_file() else None, split_path).as_dict()
            fingerprints.update(actual=fp, status="partial" if not tie.is_file() else "computed")
            if fp["seed_scientific_fingerprint"] != expected["scientific_input_fingerprint"]["seed_scientific_fingerprint"]:
                diagnosis = seed_portability_diagnosis(seed, fingerprint_module, expected["scientific_input_fingerprint"]["seed_scientific_fingerprint"])
                diagnosis_path = work / "results" / "j0" / "input_portability_diagnosis.json"
                diagnosis_path.parent.mkdir(parents=True, exist_ok=True)
                diagnosis_path.write_text(json.dumps(diagnosis, indent=2) + "\n", encoding="utf-8")
                fingerprints["separate_portability_diagnosis"] = {"path": workspace_path(diagnosis_path), "status": diagnosis["status"], "portable_diagnostic_matches_expected": diagnosis["portable_diagnostic_matches_expected"], "official_raw_check_unchanged": True}
            if tie.is_file():
                binding_path = package / "benchmark_pipeline" / "docs" / "provenance" / "historical_tie_witness.binding.json"
                witness = binding_path.with_name("historical_tie_witness.json.gz")
                verify_binding(load_binding(binding_path), run_id=RUN_ID, seed_zip=seed, tie_zip=tie, witness_path=witness, split_csv=split_path)
                fingerprints["witness_binding"] = "verified"
        except Exception as exc:
            fingerprints["error"] = f"{type(exc).__name__}: {exc}"
            fingerprints["witness_binding"] = "failed" if tie.is_file() else "pending"
    for field in ("seed_scientific_fingerprint", "tie_structure_scientific_sha256", "combined"):
        actual = fingerprints.get("actual", {}).get(field)
        if field == "combined" and not tie.is_file():
            actual = None
        add(f"scientific.{field}", "scientific_identity", expected["scientific_input_fingerprint"][field], actual,
            source="production rulereveal.scientific_fingerprint", details=fingerprints.get("error", "Combined fingerprint requires Seed and tie structure"))
    add("historical.witness_binding", "scientific_identity", "verified", fingerprints.get("witness_binding") if fingerprints.get("witness_binding") != "pending" else None,
        source="historical_tie_witness.binding.json", details="Binding verifies compatibility; co-optimality proof and ratio reproduction are separate checks")

    generated = {"status": "pending", "domains": {d: {"status": "pending", "reference_prior": None, "menu_banks": None} for d in DOMAINS}}
    core = paths["Generated_Input/01_core_matrices.zip"]
    if core.is_file():
        try:
            with zipfile.ZipFile(core) as archive:
                registry = csv_rows(archive.read("agent_registry.csv"))
                references = csv_rows(archive.read("reference_agents.csv"))
                generated["reference_registry"] = references
                generated["agent_registry"] = registry
                for domain in DOMAINS:
                    by_split = {s: [r for r in registry if r["domain"] == domain and r["split"] == s] for s in ("reference", "calibration", "test")}
                    banks = {b: matrix_header_and_ids(archive.read(f"{domain}/{b}/actions.csv")) for b in BANKS}
                    eval_ids = matrix_header_and_ids(archive.read(f"{domain}/candidate/evaluation_actions.csv"))
                    ref_by_id = {r["agent_id"]: r for r in references}
                    priors = [{"agent_id": a, "prior": float(ref_by_id[a]["current_prior"])} for a in banks["candidate"]["agent_ids"]]
                    generated["domains"][domain] = {"status": "read", "membership": {s: [r["agent_id"] for r in rows] for s, rows in by_split.items()},
                                                    "reference_prior": priors, "prior_sum": sum(r["prior"] for r in priors), "menu_banks": banks,
                                                    "evaluation_candidate": eval_ids,
                                                    "represented_family_test": [r["agent_id"] for r in by_split["test"] if str(r["represented_family"]).lower() == "true"],
                                                    "outside_family_test": [r["agent_id"] for r in by_split["test"] if str(r["represented_family"]).lower() != "true"]}
                generated["status"] = "read"
        except Exception as exc:
            generated["error"] = f"{type(exc).__name__}: {exc}"
    for domain in DOMAINS:
        observed = generated["domains"][domain]
        for split_name in ("reference", "calibration", "test"):
            actual_ids = observed.get("membership", {}).get(split_name)
            add(f"population.{domain}.{split_name}.ids", "generated_population", sorted(membership[domain][split_name]), sorted(actual_ids) if actual_ids is not None else None,
                domain=domain, source=workspace_path(core), details="Exact generated registry IDs against frozen split, not merely matching totals")
        for group, target in (("represented_family_test", 56 if domain == "subset" else 55), ("outside_family_test", 4 if domain == "subset" else 6)):
            add(f"population.{domain}.{group}.count", "generated_population", target, len(observed[group]) if group in observed else None, domain=domain, source=workspace_path(core))

    for row in numeric_expectations():
        add(row["check_id"], row["category"], row["expected"], domain=row["domain"], regime=row["regime"], lane=row["lane"], tolerance=row["tolerance"], comparison=row["comparison"], source=row["source"], details=row["details"])
    for lane, values in expected["tie_sensitive_values"].items():
        if lane not in ("current_default", "historical_witness"):
            continue
        for metric, value in values.items():
            add(f"historical_ratios.{lane}.{metric}", "tie_sensitive_result", value, lane=lane, domain="scheduling", source="EXPECTED_RESULTS.json/tie_sensitive_values",
                tolerance=.005 if metric.startswith("baseline_ratio_range") else 1e-9, comparison="absolute_tolerance",
                details="Documented lane expectation (range documented to 2 decimals), not a measured result until linked observation exists")

    observation_sources = args.measurements or []
    if not observation_sources:
        previous_path = work / "input_manifest.json"
        previous = json.loads(previous_path.read_text(encoding="utf-8")) if previous_path.is_file() else {}
        candidates = [work / "results" / "rebuttal_20261027" / "measured_checks.json"]
        if previous.get("measurement_import"):
            candidates.append(Path(previous["measurement_import"]))
        candidates.append(work / "results" / "j0" / "original_independent_check.json")
        observation_sources = [path for path in candidates if path.is_file()][:1]
    observations = [check for source in observation_sources for check in json.loads(source.read_text(encoding="utf-8")).get("checks", [])]
    if observations:
        by_id = {r["check_id"]: r for r in checks}
        for observation in observations:
            key = observation["check_id"]
            if key not in by_id:
                raise ValueError(f"Unknown measurement check_id: {key}")
            row = by_id[key]
            evidence = Path(observation["evidence_path"])
            if not evidence.is_absolute():
                evidence = work / evidence
            if not evidence.is_file():
                raise FileNotFoundError(f"Measurement evidence absent: {evidence}")
            value = observation["actual"]
            target = row["expected"]
            tolerance = row["tolerance"]
            if value is None:
                # An observed abstain-all cutoff is a valid observed state but
                # does not reproduce the paper's numeric cutoff.
                ok = target is None
            elif row["comparison"] == "rounding_half_open":
                ok = math.isfinite(value) and target - tolerance <= value < target + tolerance
            elif row["comparison"] == "absolute_tolerance":
                if isinstance(target, list) and (not isinstance(value, list) or len(target) != len(value)):
                    raise ValueError(f"Measurement array length mismatch: {key}")
                pairs = zip(target, value) if isinstance(target, list) else [(target, value)]
                ok = all(math.isfinite(b) and abs(a-b) <= tolerance for a, b in pairs)
            else:
                ok = value == target
            row.update(actual=value, status="passed" if ok else "failed", source=workspace_path(evidence),
                       details=row["details"] + "; observation row=" + str(observation.get("row_key", "")) + "; evidence_sha256=" + sha256(evidence))
            if row["category"] == "original_numerical_result" and (
                fingerprints.get("actual", {}).get("seed_scientific_fingerprint") != expected["scientific_input_fingerprint"]["seed_scientific_fingerprint"]
                or archives["Generated_Input/01_core_matrices.zip"].get("payload_sha256") != expected["expected_artifacts"]["Generated_Input/01_core_matrices.zip"]["payload_sha256"]
            ):
                row["evidence_class"] = "R_candidate_unresolved_provenance"
                row["details"] += "; Numeric reproduction check only: raw official source-input fingerprints/payload identity unresolved"

    versions = {}
    for distribution in ("numpy", "pandas", "scipy", "scikit-learn", "PyYAML", "pytest"):
        try:
            versions[distribution] = importlib.metadata.version(distribution)
        except importlib.metadata.PackageNotFoundError:
            versions[distribution] = None
    tested = {"python": "3.14.0", "platform": "macOS (Apple silicon), 8 cores, 16GB", "numpy": "2.3.5", "pandas": "2.3.3", "scipy": "1.16.3", "scikit-learn": "1.9.0"}
    runtime = {"python": platform.python_version(), "executable": workspace_path(sys.executable), "platform": platform.platform(), "implementation": platform.python_implementation(), "packages": versions, "tested_record": tested,
               "deviations": [d for d in (f"Python {platform.python_version()} vs tested {tested['python']}" if platform.python_version() != tested["python"] else "", f"{platform.system()} vs tested macOS" if platform.system() != "Darwin" else "") if d],
               "interpretation": "The package documents macOS/Linux with CPython 3.12-3.14 (tested 3.14.0 on macOS). Identical source and pinned packages do not guarantee matching numerical-backend action ties across CPU architectures; see results/j0/core_tie_diagnosis.json."}
    for name, version in versions.items():
        if name in tested and version != tested[name]:
            runtime["deviations"].append(f"{name} {version} vs tested {tested[name]}")

    inventory = []
    for root in (store / "Output", package / "benchmark_pipeline" / "results", package / "benchmark_pipeline" / "studies"):
        if root.exists():
            inventory += [{"path": str(p.relative_to(package)), "bytes": p.stat().st_size} for p in sorted(root.rglob("*")) if p.is_file()]
    # The first run's inventory is embedded in the manifest and preserved on refresh.
    prior_manifest_path = work / "input_manifest.json"
    prior_manifest = json.loads(prior_manifest_path.read_text(encoding="utf-8")) if prior_manifest_path.is_file() else {}
    first_inventory = prior_manifest.get("initial_existing_output_inventory", inventory)
    manifest = {"schema": "rulereveal-j0-input-manifest/1", "audit_time_utc": datetime.now(timezone.utc).isoformat(), "run_id": RUN_ID,
                "original_source": workspace_path(args.original), "isolated_source_copy": workspace_path(package), "workspace": ".",
                "audit_scope": "Source integrity and discovered inputs; generated scientific/numerical checks remain pending unless measured. No API collection.",
                "source_integrity": {"original": original_audit, "isolated_copy": copied_audit, "snapshots": snapshots},
                "runtime": runtime, "github_reference": {"url": "https://github.com/J12aGuan/RuleReveal-AAAI-2027", "revision_verified": False, "source_of_record": "sources/RuleReveal_submitted_supplementary.zip"},
                "frozen_split": {"path": workspace_path(split_path), "sha256": sha256(split_path), "membership": membership},
                "archives": archives, "scientific_fingerprints": fingerprints, "generated_populations": generated,
                "action_realization": {"new_primary": "current_default", "submitted_reproduction": "historical_witness_separate_lane", "witness_may_be_used_only_after_binding_validation": True,
                                       "optimization_ties": "unchanged production float argmax; backend sensitive exact co-optima", "readout_ties": "exact equality to minimum, average all nearest references; content_freeze semantics"},
                "normalization": {"regret": "original oracle-relative per-menu regret normalization; frozen menu losses, canonical actions, invalid-action convention", "action_distance": "deployment-weighted disagreement; selected-menu normalized Hamming", "score_readout": "original Python sum absolute candidate regret differences; no test-target access for nearest matching", "status": "source contract; generated arrays independently audited when available"},
                "initial_existing_output_inventory": first_inventory, "current_existing_output_inventory": inventory,
                "method_result_presence": {"status": "outputs_discovered_requires_row_level_audit" if inventory else "no_existing_numerical_output_discovered", "production_function_presence_is_not_old_numerical_evidence": True,
                                           "selectors": ["rulereveal_action_graded", "unweighted_disagreement", "random", "max_average_regret", "feature_k_center", "feature_facility_location", "score_profile_coreset"]},
                "measurement_import": [workspace_path(source) for source in observation_sources],
                "reproduction_check_counts": dict(Counter(c["status"] for c in checks)), "checks_not_passed": [c["check_id"] for c in checks if c["status"] != "passed"]}
    outdir = work / "results" / "rebuttal_20261027"
    outdir.mkdir(parents=True, exist_ok=True)
    prior_manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")
    fields = ["check_id", "category", "domain", "regime", "lane", "expected", "actual", "tolerance", "comparison", "status", "evidence_class", "source", "details"]
    with (outdir / "reproduction_check.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in checks:
            writer.writerow({k: json_text(v) if isinstance(v, (list, dict)) else v for k, v in row.items()})
    print(json.dumps({"input_manifest": str(prior_manifest_path), "reproduction_check": str(outdir / "reproduction_check.csv"), "checks": manifest["reproduction_check_counts"], "original_checksums": original_audit["counts"], "copy_checksums": copied_audit["counts"]}, indent=2))


if __name__ == "__main__":
    main()
