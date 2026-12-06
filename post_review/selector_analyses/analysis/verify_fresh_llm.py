"""Independent check of Nicholas's 28 Oct fresh LLM passes (N evidence).

Recomputes, from the raw provenance_calls_fresh.csv only: protocol fidelity
(returned vs pinned model, decoding settings, system-prompt checksums vs the
submitted registry), case-study suite stability over 7 repeats, agreement of
the original single observation (paper matrices) with the fresh modal action,
per-repeat novelty acceptance at the frozen cutoff (.375) with original
target means, and the completion / relaxed lanes. Uses the common evaluator.
"""
import io, json, sys, zipfile, hashlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "supplementary/benchmark_pipeline/src"))
from input_export import load_inputs
from llm_population import load_llm
from evaluator import evaluate_suite, CutoffRule, TargetBank

fresh = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False, usecols=lambda c: c not in ("raw_response_text", "transcript"))
out = {}
suites = pd.read_csv(ROOT / "results/rebuttal_20261027/suites.csv")
pick = lambda target, method: json.loads(suites[(suites.domain == "subset") & (suites.target == target) & (suites.budget == 8) & (suites.method == method)].iloc[0].selected_menu_ids)
SUITES = {"case_study_matched_action": pick("matched_deployment", "rulereveal"), "shifted_action": pick("shifted_deployment", "rulereveal"),
          "unweighted_b8": pick("matched_deployment", "unweighted_disagreement")}
case = SUITES["case_study_matched_action"]

# protocol fidelity
out["decisions_by_lane"] = fresh.lane.value_counts().to_dict()
out["returned_equals_pinned"] = float((fresh.returned_model_id == fresh.model_pinned).mean())
out["decoding_settings"] = fresh.groupby("backend").decoding_settings.unique().map(list).to_dict()
reg = pd.read_csv(io.BytesIO(zipfile.ZipFile(ROOT / "supplementary/reference_artifacts/Collected_Input/seed_2099_cfg_8f11d6007bac/04_llm_collection.zip").read("model_prompt_registry.csv")), dtype=str)
reg_sha = dict(zip(reg.agent_id, reg.prompt_template_checksum))
own = fresh.groupby("agent_id").system_sha256.unique()
out["system_sha_matches_registry"] = {a: bool(len(v) == 1 and v[0] == reg_sha.get(a)) for a, v in own.items()}
out["registry_checksum_note"] = "registry prompt_template_checksum compared with fresh system_sha256"

# core + original LLM data
core = load_inputs(ROOT / "supplementary", ROOT / "cache/export")["subset"]
ids, cand, cregret, targets, meta, summary, info = load_llm(ROOT / "supplementary", core)
orig = cand.loc[ids]

# case-study stability, 19 finals x 8 menus x 7 repeats (fresh lane)
f = fresh[(fresh.lane == "fresh_20261028") & (fresh.bank == "candidate") & fresh.agent_id.isin(ids) & fresh.menu_id.isin(case)]
cells = f.groupby(["agent_id", "menu_id"])
out["case_cells"] = int(cells.ngroups); out["case_decisions"] = int(len(f)); out["repeats_per_cell"] = cells.repetition.nunique().value_counts().to_dict()
modal_share = cells.action.agg(lambda s: s.value_counts().iloc[0] / len(s))
out["cell_identity"] = float(cells.action.nunique().eq(1).mean()); out["modal_ge_5of7"] = float((modal_share >= 5 / 7 - 1e-12).mean()); out["mean_modal_share"] = float(modal_share.mean())
modal = cells.action.agg(lambda s: s.value_counts().index[0])
out["original_equals_fresh_modal"] = float(np.mean([orig.at[a, m] == v for (a, m), v in modal.items()]))

TAU = {"case_study_matched_action": .375, "shifted_action": .25, "unweighted_b8": .25}  # core-calibrated per suite (paper rule)

def accept(actions, agent_ids, menus, target, tau=.375):
    c = pd.concat([core.candidate_actions.loc[core.reference_ids], actions.loc[agent_ids, menus]])
    r = evaluate_suite(library_ids=core.reference_ids, selected_menu_ids=menus, candidate_actions=c, candidate_regrets=None if False else pd.concat([core.candidate_regrets.loc[core.reference_ids], cregret.loc[agent_ids, menus]]),
                       construction_targets=core.targets[target], test_targets=TargetBank("t", targets[target].regrets.loc[agent_ids], None),
                       evaluation_ids=agent_ids, cutoff_rule=CutoffRule("frozen", tau), readouts=("action_signature",))
    acc = r[r.novelty_score <= tau]
    return sorted(acc.agent_id), (float(acc.prediction_error.mean()) if len(acc) else None)

per = {}
for name, menus in SUITES.items():
    tgt = "shifted_deployment" if name == "shifted_action" else "matched_deployment"
    g = fresh[(fresh.lane == "fresh_20261028") & (fresh.bank == "candidate") & fresh.agent_id.isin(ids) & fresh.menu_id.isin(menus)]
    reps = []
    for r, gr in g.groupby("repetition"):
        A = gr.pivot_table(index="agent_id", columns="menu_id", values="action", aggfunc="first")
        if A.shape != (19, 8): continue
        reps.append(accept(A, ids, menus, tgt, TAU[name]))
    per[name] = {"tau": TAU[name], "original": accept(orig, ids, menus, tgt, TAU[name]), "repeats": len(reps),
                 "accept_counts_by_agent": pd.Series([a for acc, _ in reps for a in acc]).value_counts().to_dict(),
                 "accepted_mae_by_repeat": [m for _, m in reps]}
out["acceptance"] = per

# overlap menu drift vs the July repeat pass (15 configurations)
col = zipfile.ZipFile(ROOT / "supplementary/reference_artifacts/Collected_Input/seed_2099_cfg_8f11d6007bac/04_llm_collection.zip")
july = pd.concat([pd.read_csv(io.BytesIO(col.read(n)), dtype=str, keep_default_na=False) for n in ("provenance_calls.csv", "provenance_calls_extra.csv")])
jm = july[july.menu_id == "SUB-CAND-000475"].groupby("agent_id").action.agg(lambda s: s.value_counts().index[0])
fm = fresh[(fresh.lane == "fresh_20261028") & (fresh.menu_id == "SUB-CAND-000475") & (fresh.bank == "candidate")].groupby("agent_id").action.agg(lambda s: s.value_counts().index[0])
common = sorted(set(jm.index) & set(fm.index))
out["overlap_menu_same_modal"] = f"{sum(jm[a] == fm[a] for a in common)} of {len(common)}"
modes = lambda s: set(s.value_counts()[s.value_counts() == s.value_counts().max()].index)
jmodes = july[july.menu_id == "SUB-CAND-000475"].groupby("agent_id").action.agg(modes)
fmodes = fresh[(fresh.lane == "fresh_20261028") & (fresh.menu_id == "SUB-CAND-000475") & (fresh.bank == "candidate")].groupby("agent_id").action.agg(modes)
out["overlap_menu_unique_modal_equal"] = sum(len(jmodes[a]) == 1 and jmodes[a] == fmodes[a] for a in common)
out["overlap_menu_tied_mode_configs"] = [a for a in common if len(jmodes[a]) > 1 or len(fmodes[a]) > 1]
out["overlap_menu_modal_sets_intersect"] = sum(bool(jmodes[a] & fmodes[a]) for a in common)

# completion lane: 11 configurations, one observation on all banks
comp = fresh[fresh.lane == "completion_20261028"]
out["completion_configs"] = int(comp.agent_id.nunique()); out["completion_decisions"] = int(len(comp))
out["completion_cells_by_bank"] = comp.groupby("bank").size().to_dict()
out["tokens"] = {"prompt": int(pd.to_numeric(fresh.prompt_tokens, errors="coerce").sum()), "completion": int(pd.to_numeric(fresh.completion_tokens, errors="coerce").sum())}
dest = ROOT / "results/nicholas_verification/fresh_llm_independent.json"
dest.write_text(json.dumps(out, indent=1, default=str)); print(json.dumps(out, indent=1, default=str)[:6000])
