"""Independent checks of Nicholas's N0 registry, N1/N2 masks and N3 cache audit.

Reads only our regenerated store, the preserved Collected_Input archive and
Nicholas's shipped tables; none of his code. Checks:
  N0  registry vs our Core agent_registry (split, architecture, seed,
      represented flag, version; family labels listed where they differ),
      broad-family counts per split, test roster vs our test split;
  N1  every library mask regenerated from the declared PCG64 seeds;
  N2  every library-size mask regenerated (largest remainder, >= 1 per family);
  N3  screening pass/fail from parsed_actions_LONG, final roster, July repeat
      pass statistics, and fresh-lane facts not covered by verify_fresh_llm.py.

Usage: python analysis/n0_n3_independent.py <nicholas_packet>
Output: results/nicholas_verification/n0_n3_independent.json
"""
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "seed_2099_cfg_8f11d6007bac"
STORE = ROOT / "supplementary" / "reference_artifacts"
PACKET = Path(sys.argv[1])
OUT = ROOT / "results" / "nicholas_verification"
report = {}


def seed(task, domain, bank, replicate):
    key = f"20261027|{task}|{domain}|{bank}|{replicate}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big")


# N0 registry and roster
core = zipfile.ZipFile(STORE / "Generated_Input" / RUN_ID / "01_core_matrices.zip")
ours = pd.read_csv(io.BytesIO(core.read("agent_registry.csv")), dtype=str)
his = pd.read_csv(PACKET / "N0" / "family_registry.csv", dtype=str)
merged = ours.merge(his, on=["agent_id", "domain"], how="outer", indicator=True, suffixes=("_ours", "_his"))
both = merged[merged._merge == "both"]
fields = {"split": ("split_ours", "split_his"), "architecture": ("architecture_ours", "architecture_his"),
          "seed": ("seed", "seed_or_variant"), "represented_family": ("represented_family_ours", "represented_family_his"),
          "artifact_version": ("artifact_version_ours", "artifact_version_his"), "family": ("family", "original_family")}
label = both[both.family != both.original_family]
roster = pd.read_csv(PACKET / "N0" / "test_roster.csv", dtype=str)
test = ours[ours.split == "test"]
counts = his.groupby(["domain", "split", "broad_family"]).size().unstack("split", fill_value=0)
report["N0"] = {
    "core_agents": len(ours), "his_agents": len(his), "matched_on_id_and_domain": len(both),
    "his_only_by_domain": his[~his.agent_id.isin(ours.agent_id)].domain.value_counts().to_dict(),
    "field_mismatches": {name: int((both[a] != both[b]).sum()) for name, (a, b) in fields.items()},
    "family_label_mismatches": label[["agent_id", "domain", "split_ours", "family", "original_family"]].to_dict("records"),
    "broad_family_counts_by_split": {f"{d}/{f}": row.to_dict() for (d, f), row in counts.iterrows()},
    "test_roster_equals_our_test_split": set(zip(roster.domain, roster.agent_id)) == set(zip(test.domain, test.agent_id)),
    "test_roster_size": len(roster)}

# N1 masks
masks = pd.read_csv(PACKET / "N1" / "library_masks.csv")
issues = []
for domain in ("subset", "scheduling"):
    registry = his[his.domain == domain]
    refs = list(registry[registry.split == "reference"].agent_id)
    calibration = list(registry[registry.split == "calibration"].agent_id)
    for row in masks[masks.domain == domain].itertuples():
        fold_type, family = row.fold.split(":", 1)
        fam = dict(zip(registry.agent_id, registry["broad_family" if fold_type == "broad" else "original_family"]))
        library = row.library.split("|")
        kept_calibration = row.calibration.split("|") if isinstance(row.calibration, str) else []
        if kept_calibration != [a for a in calibration if fam[a] != family]:
            issues.append(("calibration", domain, row.fold, row.condition))
        if row.condition == "excluded" and library != [a for a in refs if fam[a] != family]:
            issues.append(("excluded", domain, row.fold))
        if row.condition == "intact" and library != refs:
            issues.append(("intact", domain, row.fold))
        if row.condition.startswith("sizematched"):
            size = len([a for a in refs if fam[a] != family])
            rng = np.random.Generator(np.random.PCG64(seed(f"n1_sizematched_{family}", domain, "library", int(row.condition.split("_")[1]))))
            while True:
                drawn = [refs[i] for i in sorted(rng.choice(len(refs), size, replace=False).tolist())]
                if any(fam[a] == family for a in drawn):
                    break
            if drawn != library:
                issues.append(("sizematched", domain, row.fold, row.condition))
report["N1_masks"] = {"masks": len(masks), "mismatches": issues}

# N2 masks
sizes = pd.read_csv(PACKET / "N2" / "library_size_masks.csv")
issues = []
for row in sizes.itertuples():
    registry = his[his.domain == row.domain]
    refs = list(registry[registry.split == "reference"].agent_id)
    fam = dict(zip(registry.agent_id, registry.broad_family))
    library = row.library.split("|")
    if row.L == len(refs):
        if library != refs:
            issues.append(("full", row.domain))
        continue
    families = {f: [a for a in refs if fam[a] == f] for f in sorted(set(fam[a] for a in refs))}
    quota = {f: row.L * len(v) / len(refs) for f, v in families.items()}
    take = {f: max(1, int(np.floor(q))) for f, q in quota.items()}
    for f in sorted(families, key=lambda f: -(quota[f] - np.floor(quota[f])))[:row.L - sum(take.values())]:
        take[f] += 1
    rng = np.random.Generator(np.random.PCG64(seed(f"n2_size{row.L}", row.domain, "library", row.replicate)))
    drawn = []
    for f in sorted(families):
        drawn += [families[f][i] for i in sorted(rng.choice(len(families[f]), min(take[f], len(families[f])), replace=False).tolist())]
    if sorted(drawn, key=refs.index) != library or len(set(library)) != row.L:
        issues.append((row.domain, int(row.L), int(row.replicate)))
report["N2_masks"] = {"masks": len(sizes), "mismatches": issues}

# N3 cache audit from the preserved collection
collection = zipfile.ZipFile(STORE / "Collected_Input" / RUN_ID / "04_llm_collection.zip")
registry = pd.read_csv(io.BytesIO(collection.read("model_prompt_registry.csv")), dtype=str)
parsed = pd.read_csv(io.BytesIO(collection.read("parsed_actions_LONG.csv")), dtype=str, keep_default_na=False)
screen = parsed[parsed.bank == "candidate"]
repeats = screen.groupby(["agent_id", "menu_id"]).repetition.nunique()
screen = screen.set_index(["agent_id", "menu_id"]).loc[repeats[repeats >= 2].index].reset_index()
disagree = screen.groupby(["agent_id", "menu_id"]).parsed_action.nunique().gt(1).groupby(level=0).agg(["sum", "size"])
disagree["passes"] = disagree["sum"] / disagree["size"] <= .15
attrition = pd.read_csv(PACKET / "N3" / "llm_attrition.csv").set_index("agent_id").join(disagree, how="outer")
final = set(registry[registry.status == "final"].agent_id)
passed = set(disagree[disagree.passes].index)
calls = pd.concat([pd.read_csv(io.BytesIO(collection.read(n)), dtype=str, keep_default_na=False)
                   for n in ("provenance_calls.csv", "provenance_calls_extra.csv")])
cells = calls.groupby(["agent_id", "menu_id"]).action
modal = cells.agg(lambda s: s.value_counts().iloc[0] / len(s))
attempts = 0
for transcript in calls.transcript:
    try:
        attempts += len(json.loads(transcript))
    except ValueError:
        attempts += 1
suites = pd.read_csv(ROOT / "results" / "rebuttal_20261027" / "suites.csv")
pick = lambda target, method: json.loads(suites[(suites.domain == "subset") & (suites.target == target) & (suites.budget == 8)
                                                & (suites.method == method)].iloc[0].selected_menu_ids)
case = pick("matched_deployment", "rulereveal")
main = zipfile.ZipFile(STORE / "Output" / RUN_ID / "02_main_results_seed2099.zip")
member = next(n for n in main.namelist() if "subset__shifted_deployment__regret" in n and n.endswith("selected_menus.csv"))
official = pd.read_csv(io.BytesIO(main.read(member)))
official = sorted(official[(official.method == "rulereveal_direct") & (official.step <= 8)].menu_id)
repeat_menus = sorted(calls.menu_id.unique())
report["N3_cache_audit"] = {
    "configurations": len(registry), "screening_menus_per_config": disagree["size"].value_counts().to_dict(),
    "passed_screening": len(passed), "failed_screening": int((~disagree.passes).sum()),
    "final": len(final), "final_all_passed": final <= passed, "passed_not_final": len(passed - final),
    "his_disagreement_counts_equal": bool((attrition["sum"] == attrition.screening_disagreements).all()),
    "his_pass_flags_equal": bool((attrition.passes == attrition.passes_15pct).all()),
    "his_stage_counts": attrition.stage.value_counts().to_dict(),
    "repeat_pass": {"decisions": len(calls), "configs": calls.agent_id.nunique(), "menus": len(repeat_menus),
                    "cell_identity": float(cells.nunique().eq(1).mean()), "mean_modal_share": float(modal.mean()),
                    "modal_at_least_5_of_7": float((modal >= 5 / 7).mean()), "api_attempts": attempts,
                    "configs_stable_on_all_menus": int(cells.nunique().eq(1).groupby(level=0).all().sum()),
                    "overlap_with_case_study_suite": sorted(set(repeat_menus) & set(case)),
                    "equals_official_subset_shifted_regret_B8_suite": official == repeat_menus}}

# Fresh lane facts not covered by verify_fresh_llm.py
fresh = pd.read_csv(PACKET / "N3" / "fresh_llm" / "provenance_calls_fresh.csv", dtype=str, keep_default_na=False,
                    usecols=["lane", "bank", "agent_id", "menu_id", "repetition", "action", "flags"])
fresh = fresh[(fresh.lane == "fresh_20261028") & (fresh.bank == "candidate")]
on_case = fresh[fresh.menu_id.isin(case)]
derived = zipfile.ZipFile(STORE / "Generated_Input" / RUN_ID / "04_llm_derived.zip")
finals = set(pd.read_csv(io.BytesIO(derived.read("matrices/registry_llm_subset.csv"))).agent_id)
identity = lambda frame: float(frame.groupby(["agent_id", "menu_id"]).action.nunique().eq(1).mean())
july = fresh[fresh.menu_id.isin(repeat_menus) & fresh.agent_id.isin([a for a in finals if "claude" in a])]
report["N3_fresh_extras"] = {
    "fallbacks_on_case_suite": [int(on_case["flags"].str.contains("fallback").sum()), len(on_case)],
    "cell_identity_shifted_action_suite": identity(fresh[fresh.menu_id.isin(pick("shifted_deployment", "rulereveal")) & fresh.agent_id.isin(finals)]),
    "cell_identity_unweighted_b8_suite": identity(fresh[fresh.menu_id.isin(pick("matched_deployment", "unweighted_disagreement")) & fresh.agent_id.isin(finals)]),
    "anthropic_finals_on_july_suite": {"configs": july.agent_id.nunique(), "menus": july.menu_id.nunique(), "cell_identity": identity(july)}}

OUT.mkdir(parents=True, exist_ok=True)
(OUT / "n0_n3_independent.json").write_text(json.dumps(report, indent=1, default=str) + "\n", encoding="utf-8")
print(json.dumps(report, indent=1, default=str))
