"""Read-only forensic Core/tie hash diagnosis at preidentified witness cells.

No prediction outcomes are loaded. No source, store archive, matrix, witness,
or binding is changed. Alternative actions are considered only at the exact
26 cells marked historically different by the preserved witness, excluding
the witness action and restricted to the unchanged co-optimal action sets.
The expected scientific checksum is used as an integrity oracle to identify
the package's documented baseline content, not to select a result or tie rule.
Only diagnosis MD/JSON files are written, under results/j0/.
"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime, timezone
import gzip
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import time
import zipfile
import sys


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":")).encode()


def cell_key(cell):
    return (cell["bank"], cell["agent_id"], cell["menu_id"])


def decode_csv(data):
    return list(csv.reader(io.StringIO(data.decode("utf-8-sig"))))


def encode_csv(rows):
    stream = io.StringIO(newline="")
    csv.writer(stream, lineterminator="\n").writerows(rows)
    return stream.getvalue().encode()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    start = time.monotonic()
    root = args.workspace.resolve()
    source = root / "supplementary"
    expected = json.loads((source / "EXPECTED_RESULTS.json").read_text(encoding="utf8"))
    run_id = expected["run"]["run_id"]
    store = source / "reference_artifacts" / "Generated_Input" / run_id
    core_path = store / "01_core_matrices.zip"
    tie_path = store / "01_core_tie_structure.zip"
    witness_path = source / "benchmark_pipeline" / "docs" / "provenance" / "historical_tie_witness.json.gz"
    binding_path = witness_path.with_name("historical_tie_witness.binding.json")
    binding = json.loads(binding_path.read_text(encoding="utf8"))
    original_file_hashes = {str(path.relative_to(source)):digest(path.read_bytes()) for path in (core_path, tie_path, witness_path, binding_path)}
    if original_file_hashes[str(witness_path.relative_to(source))] != binding["witness_file_sha256"]:
        raise ValueError("Preserved witness does not match its own binding checksum")
    witness = json.loads(gzip.decompress(witness_path.read_bytes()))
    with zipfile.ZipFile(tie_path) as archive:
        tie_record = json.loads(archive.read("tie_structure.json"))
    science = dict(tie_record)
    science.pop("derived_from")
    raw_tie_sha = digest(canonical(science))
    schedule_cells = tie_record["domains"]["scheduling"]["exact_ties"]
    index = {cell_key(c):c for c in schedule_cells}
    if len(index) != len(schedule_cells):
        raise ValueError("Duplicate scheduling exact-tie keys")
    witness_keys = {cell_key(c) for c in witness["cells"]}
    if witness_keys != set(index):
        raise ValueError("Local exact-tie cell keys differ from preserved witness")
    unchanged_disagreements = []
    all_historical_disagreements = []
    choices = []
    for cell in witness["cells"]:
        actual = index[cell_key(cell)]
        if actual["selected_action"] != cell["historical_action"]:
            all_historical_disagreements.append(cell_key(cell))
            if not cell["differs_from_current_default"]:
                unchanged_disagreements.append(cell_key(cell))
        if cell["differs_from_current_default"]:
            if cell["historical_action"] not in actual["co_optimal_actions"]:
                raise ValueError("Historical action not locally co-optimal")
            alternatives = [action for action in actual["co_optimal_actions"] if action != cell["historical_action"]]
            if not alternatives:
                raise ValueError("No different co-optimal action at witness differing cell")
            choices.append({"key":cell_key(cell), "record":actual, "historical_action":cell["historical_action"],
                            "local_action":actual["selected_action"], "alternatives":alternatives})
    if len(choices) != 26:
        raise ValueError(f"Expected exactly 26 preidentified cells, got {len(choices)}")
    combinations = math.prod(len(c["alternatives"]) for c in choices)
    print(json.dumps({"scheduling_exact_cells":len(index), "local_differences_from_historical":len(all_historical_disagreements),
                      "preidentified_default_different_cells":len(choices), "admissible_diagnostic_combinations":combinations}), flush=True)

    # The only mutations below are to a decoded in-memory diagnosis object.
    # The published archive and all primary arrays remain unchanged.
    variables = []
    for number, choice in enumerate(choices):
        if len(choice["alternatives"]) == 1:
            choice["record"]["selected_action"] = choice["alternatives"][0]
        else:
            marker = f"__RR_FORENSIC_ONLY_{number:02d}__"
            choice["record"]["selected_action"] = marker
            variables.append((canonical(marker), choice))
    serialized = canonical(science)
    positions = []
    for token, choice in variables:
        if serialized.count(token) != 1:
            raise ValueError("Forensic marker is not unique")
        positions.append((serialized.index(token), token, choice))
    positions.sort(key=lambda item:item[0])
    pieces = []
    cursor = 0
    for position, token, choice in positions:
        pieces.append(serialized[cursor:position])
        cursor = position + len(token)
    pieces.append(serialized[cursor:])
    expected_tie_sha = expected["scientific_input_fingerprint"]["tie_structure_scientific_sha256"]
    matches = []
    visited = 0

    def search(depth, state, picks):
        nonlocal visited
        if depth == len(positions):
            visited += 1
            if state.hexdigest() == expected_tie_sha:
                matches.append(dict(picks))
            return
        choice = positions[depth][2]
        for action in choice["alternatives"]:
            branch = state.copy()
            branch.update(canonical(action))
            branch.update(pieces[depth+1])
            search(depth+1, branch, [*picks, (choice["key"], action)])

    initial = hashlib.sha256()
    initial.update(pieces[0])
    search(0, initial, [])
    if visited != combinations:
        raise AssertionError("Incomplete diagnostic enumeration")
    print(json.dumps({"combinations_checked":visited, "expected_tie_hash_matches":len(matches), "elapsed_seconds":time.monotonic()-start}), flush=True)
    recovered = []
    recovered_map = {}
    if len(matches) == 1:
        selected = matches[0]
        for choice in choices:
            action = choice["alternatives"][0] if len(choice["alternatives"])==1 else selected[choice["key"]]
            recovered_map[choice["key"]] = action
            recovered.append({"bank":choice["key"][0], "agent_id":choice["key"][1], "menu_id":choice["key"][2],
                              "local_native_action":choice["local_action"], "preserved_historical_action":choice["historical_action"],
                              "expected_package_default_action_forensic":action, "co_optimal_candidate_count":len(choice["alternatives"])+1})
            choice["record"]["selected_action"] = action
        reconstructed_tie_sha = digest(canonical(science))
        if reconstructed_tie_sha != expected_tie_sha:
            raise AssertionError("Recovered action list did not reconstruct expected scientific tie checksum")
    else:
        reconstructed_tie_sha = None

    # Re-evaluate precisely the same 26 diagnostic actions with the unchanged
    # production oracle scorer. This examines scientific menu utilities, not
    # held-out prediction outcomes. No other scientific cells are altered.
    oracle_scores = {}
    if recovered_map:
        sys.path.insert(0, str(source / "benchmark_pipeline" / "src"))
        from rulereveal.deployed_algorithm_analysis import load_bank_frames, score_actions_on_bank
        seed_dir = source / "benchmark_pipeline" / "data" / "generated" / "runs" / run_id
        for bank in ("candidate", "matched_deployment", "shifted_deployment"):
            menus, jobs, comps = load_bank_frames(seed_dir / bank / "scheduling", "scheduling")
            for key, action in recovered_map.items():
                if key[0] != bank:
                    continue
                scores = score_actions_on_bank("scheduling", menus[menus.menu_id==key[2]], jobs[jobs.menu_id==key[2]], comps, {key[2]:action})
                score = scores[key[2]]
                oracle_scores[key] = {"normalized_regret":score.normalized_regret, "raw_regret":score.raw_regret, "status":score.status}

    expected_payload = expected["expected_artifacts"]["Generated_Input/01_core_matrices.zip"]["payload_sha256"]
    raw_payload_rows, lf_payload_rows, diagnostic_payload_rows = [], [], []
    oracle_variant_rows = {"normalized_only":[], "raw_only":[], "normalized_and_raw":[]}
    oracle_changed_cells = []
    core_changed = []
    core_historical_comparison_count = 0
    core_historical_differences = []
    with zipfile.ZipFile(core_path) as archive:
        for name in sorted(archive.namelist()):
            if name.endswith("/") or name.endswith("manifest.json"):
                continue
            raw = archive.read(name)
            lf = raw.replace(b"\r\n", b"\n") if name.endswith(".csv") else raw
            proposed = lf
            if name in (f"scheduling/{bank}/actions.csv" for bank in ("candidate", "matched_deployment", "shifted_deployment")):
                bank = name.split("/")[1]
                rows = decode_csv(lf)
                if encode_csv(rows) != lf:
                    raise ValueError(f"CSV serialization is not an exact LF-only round trip: {name}")
                columns = {menu:j for j,menu in enumerate(rows[0])}
                agents = {row[0]:i for i,row in enumerate(rows[1:],1)}
                for cell in witness["cells"]:
                    if cell["bank"] != bank:
                        continue
                    action = rows[agents[cell["agent_id"]]][columns[cell["menu_id"]]]
                    core_historical_comparison_count += 1
                    if action != cell["historical_action"]:
                        core_historical_differences.append(cell_key(cell))
                if recovered_map:
                    for key, new_action in recovered_map.items():
                        if key[0] != bank:
                            continue
                        row_index, column_index = agents[key[1]], columns[key[2]]
                        old = rows[row_index][column_index]
                        if old == new_action:
                            raise ValueError("Forensic changed-cell action unexpectedly unchanged")
                        rows[row_index][column_index] = new_action
                        core_changed.append({"member":name, "agent_id":key[1], "menu_id":key[2], "local_action":old, "forensic_expected_action":new_action})
                    proposed = encode_csv(rows)
            raw_payload_rows.append((name,digest(raw)))
            lf_payload_rows.append((name,digest(lf)))
            diagnostic_payload_rows.append((name,digest(proposed)))
            modified = proposed
            score_kind = None
            if recovered_map and name.startswith("scheduling/") and name.endswith(("/regret.csv", "/raw_regret.csv")):
                bank = name.split("/")[1]
                score_kind = "raw" if name.endswith("/raw_regret.csv") else "normalized"
                rows = decode_csv(proposed)
                if encode_csv(rows) != proposed:
                    raise ValueError(f"Numeric CSV serialization is not an exact text round trip: {name}")
                columns = {menu:j for j,menu in enumerate(rows[0])}
                agents = {row[0]:i for i,row in enumerate(rows[1:],1)}
                for key, scores in oracle_scores.items():
                    if key[0] != bank:
                        continue
                    i,j = agents[key[1]],columns[key[2]]
                    new = str(float(scores[f"{score_kind}_regret"]))
                    if rows[i][j] != new:
                        oracle_changed_cells.append({"member":name,"agent_id":key[1],"menu_id":key[2],"local_text":rows[i][j],"canonical_new_action_score_text":new,"difference":float(new)-float(rows[i][j])})
                    rows[i][j] = new
                modified = encode_csv(rows)
            oracle_variant_rows["normalized_only"].append((name,digest(modified if score_kind=="normalized" else proposed)))
            oracle_variant_rows["raw_only"].append((name,digest(modified if score_kind=="raw" else proposed)))
            oracle_variant_rows["normalized_and_raw"].append((name,digest(modified)))
    payload_hash = lambda rows:digest(json.dumps(rows,separators=(",", ":")).encode())
    payloads = {"expected":expected_payload, "raw_local":payload_hash(raw_payload_rows),
                "lf_only":payload_hash(lf_payload_rows), "lf_plus_26_forensic_default_actions":payload_hash(diagnostic_payload_rows),
                "changed_action_cells":len(core_changed), "changed_members":dict((name,sum(c["member"]==name for c in core_changed)) for name in sorted(set(c["member"] for c in core_changed)))}
    payloads["exact_expected_match_after_diagnostic_changes"] = bool(recovered_map) and payloads["lf_plus_26_forensic_default_actions"]==expected_payload
    payloads["same_26_cells_production_oracle_variants"] = {kind:payload_hash(rows) for kind,rows in oracle_variant_rows.items()}
    payloads["production_oracle_variant_matches"] = [kind for kind,value in payloads["same_26_cells_production_oracle_variants"].items() if value==expected_payload]
    payloads["same_26_scoring_cells_text_changes"] = oracle_changed_cells
    final_file_hashes = {str(path.relative_to(source)):digest(path.read_bytes()) for path in (core_path, tie_path, witness_path, binding_path)}
    if final_file_hashes != original_file_hashes:
        raise AssertionError("A source input changed during read-only diagnosis")
    explained = len(matches)==1 and payloads["exact_expected_match_after_diagnostic_changes"] and not all_historical_disagreements and not core_historical_differences
    result = {"schema":"rulereveal-core-tie-forensic-diagnosis/1", "updated_utc":datetime.now(timezone.utc).isoformat(),
              "status":"exact_transport_and_realization_difference_explained" if explained else "partially_explained_or_unresolved",
              "run_id":run_id, "read_only":True, "source_store_witness_binding_modified":False,
              "input_hashes_before":original_file_hashes, "input_hashes_after":final_file_hashes,
              "prediction_outcomes_read":False, "actual_primary_matrices_changed":False, "binding_bypassed":False,
              "tie_scientific":{"raw_local":raw_tie_sha,"expected":expected_tie_sha,"forensic_reconstructed":reconstructed_tie_sha,
                                "matches_expected_after_only_selected_action_differences":len(matches)==1,
                                "candidate_cells_from_preserved_witness_flags":26,"candidate_combinations":combinations,
                                "combinations_checked":visited,"expected_checksum_matches":len(matches)},
              "historical_equivalence":{"witness_exact_cell_count":len(index),"tie_record_local_differences_from_historical":len(all_historical_disagreements),
                                        "core_matrix_cells_checked":core_historical_comparison_count,"core_local_differences_from_historical":len(core_historical_differences),
                                        "additional_disagreements_at_witness_unchanged_cells":len(unchanged_disagreements)},
              "core_payload":payloads,"forensic_expected_package_default_actions":recovered,
              "interpretation":("The unchanged recipe on this platform selected the preserved historical tie realization naturally; exactly 26 scheduling action choices explain the remaining Core and tie-record checksum differences. The forensic baseline list is a checksum-identified reference, not a newly regenerated default and not a production patch." if explained else
                                ("The local tie realization equals the preserved historical witness at every exact-tie cell, and exactly one co-optimal choice at the 26 witness-flagged cells reproduces the expected (macOS) tie checksum. The Core payload still differs from the macOS expectation after those 26 changes; per-member expected hashes are not shipped, so the residual is not localized (see heldout_tie_audit.json). Preserve unresolved provenance status for the Core payload." if len(matches)==1 else
                                 "The restricted checksum test did not fully identify the baseline; preserve unresolved provenance status.")),
              "limitations":["Raw production fingerprint/binding check still rejects the unmodified local archive; this audit does not rewrite or bypass it.",
                             "The expected baseline actions were recovered for diagnosis using a predeclared 26-cell witness mask and expected integrity checksum, not independently regenerated on the package's tested platform.",
                             "Existing primary results retain their original matrices and must be labeled local native default / historical-equivalent if the full diagnosis succeeds.",
                             "No numerical prediction result or paper ratio was used to select the diagnostic candidate."],
              "elapsed_seconds":time.monotonic()-start}
    output = root / "results" / "j0"
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "core_tie_diagnosis.json"
    json_path.write_text(json.dumps(result,indent=2)+"\n",encoding="utf8")
    lines = ["# Core/tie discrepancy diagnosis","",f"Status: **{result['status']}**.","",result["interpretation"],"",
             "This was read-only. Source, stored archives, witness, binding and all primary matrices were SHA256-checked before/after and remained unchanged. No prediction outcomes were read.","",
             "## Findings","",f"- Local scheduling exact-tie choices match all {len(index):,} preserved historical witness cells; differences: {len(all_historical_disagreements)}. The actual Core CSV matrices independently match the same {core_historical_comparison_count:,} cells; differences: {len(core_historical_differences)}.",
             f"- The preserved witness preidentifies exactly 26 cells where its historical action differs from the package's documented current-default realization. Restricting each to a different co-optimal action gives {combinations:,} combinations: 19 forced two-action ties and seven ambiguous cells.",
             f"- All {visited:,} combinations were checked against the expected scientific tie checksum without reading any outcome. Expected checksum matches: {len(matches)}. No other tie-record field was changed in memory.",
             f"- Core payload exact expected match after the same 26 diagnostic action replacements: {payloads['exact_expected_match_after_diagnostic_changes']}.","",
             "| Hash | Value |","|---|---|",f"| Raw local tie scientific | `{raw_tie_sha}` |",f"| Expected tie scientific | `{expected_tie_sha}` |",f"| Forensic tie reconstruction | `{reconstructed_tie_sha}` |",f"| Raw local Core payload | `{payloads['raw_local']}` |",f"| LF-only Core payload | `{payloads['lf_only']}` |",f"| Expected Core payload | `{expected_payload}` |",f"| LF + 26 forensic actions | `{payloads['lf_plus_26_forensic_default_actions']}` |","",
             "## Interpretation and limits","",*['- '+line for line in result['limitations']],"",
             "The original formal binding rejection remains an accurate report about raw serialized inputs. A separate exact forensic explanation can now distinguish transport/action-realization differences from unknown changes to objectives, learned policies, splits, regrets or other payload members if both expected checksums match. This does not authorize replacing primary data or silently relabeling a checksum-recovered action list as an independent regeneration.","",
             "The machine-readable companion records all 26 local/historical and checksum-identified baseline actions, candidate counts, source hashes and validation checks. Reproduce with `python analysis/diagnose_core_ties.py`."]
    (output/"core_tie_diagnosis.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    print(json.dumps({"status":result["status"],"json":str(json_path),"core_payload":payloads,"elapsed_seconds":result["elapsed_seconds"]},indent=2),flush=True)


if __name__ == "__main__":
    main()
