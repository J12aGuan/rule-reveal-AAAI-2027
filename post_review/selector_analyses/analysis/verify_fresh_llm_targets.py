"""Score the fresh LLM deployment answers (completion and 4,000-token lanes)
with the submitted canonical scorer on exactly the observed menus, and
recompute novelty acceptance / errors for those lanes on the case-study suite."""
import sys, json
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis")); sys.path.insert(0, str(ROOT / "supplementary/benchmark_pipeline/src"))
from rulereveal.deployed_algorithm_analysis import load_bank_frames, score_actions_on_bank
from input_export import load_inputs
from evaluator import evaluate_suite, CutoffRule, TargetBank

fresh = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False, usecols=["lane", "bank", "agent_id", "menu_id", "repetition", "action"])
seed = ROOT / "supplementary/benchmark_pipeline/data/generated/runs/seed_2099_cfg_8f11d6007bac"
frames = {b: load_bank_frames(seed / f"{b}_deployment" / "subset", "subset") for b in ("matched", "shifted")}
def mean_regret(rows, bank):
    menus, choices, comps = frames[bank]
    out = {}
    for agent, g in rows.groupby("agent_id"):
        g = g.drop_duplicates("menu_id", keep="last")
        scores = score_actions_on_bank("subset", menus, choices, comps, dict(zip(g.menu_id, g.action)))
        out[agent] = sum(s.normalized_regret for s in scores.values()) / len(scores)
    return pd.Series(out)
core = load_inputs(ROOT / "supplementary", ROOT / "cache/export")["subset"]
suites = pd.read_csv(ROOT / "results/rebuttal_20261027/suites.csv")
case = json.loads(suites[(suites.domain == "subset") & (suites.target == "matched_deployment") & (suites.budget == 8) & (suites.method == "rulereveal")].iloc[0].selected_menu_ids)
result = {}
for lane in ("completion_20261028", "relaxed_tokens_4000"):
    L = fresh[fresh.lane == lane]
    target = mean_regret(L[L.bank == "matched"], "matched")
    cand = L[(L.bank == "candidate") & L.menu_id.isin(case)]
    sig = cand.groupby(["agent_id", "menu_id"]).action.agg(lambda s: s.value_counts().index[0]).unstack()
    ids = list(sig.index)
    actions = pd.concat([core.candidate_actions.loc[core.reference_ids, case], sig[case]])
    regrets = pd.DataFrame(0.0, index=actions.index, columns=case)  # score readout unused
    tb = TargetBank("lane", pd.DataFrame({"m": target.loc[ids]}), None)
    r = evaluate_suite(library_ids=core.reference_ids, selected_menu_ids=case, candidate_actions=actions, candidate_regrets=regrets,
                       construction_targets=core.targets["matched_deployment"], test_targets=tb, evaluation_ids=ids,
                       cutoff_rule=CutoffRule("frozen", .375), readouts=("action_signature",))
    acc = r[r.novelty_score <= .375]; rej = r[r.novelty_score > .375]
    result[lane] = {"agents": len(ids), "matched_target_mean_by_agent": target.round(6).to_dict(),
                    "novelty_mismatches": (r.set_index("agent_id").novelty_score * 8).round().astype(int).to_dict(),
                    "accepted": sorted(acc.agent_id), "accepted_mae": float(acc.prediction_error.mean()) if len(acc) else None,
                    "rejected_mae": float(rej.prediction_error.mean()) if len(rej) else None}
(ROOT / "results/nicholas_verification/fresh_llm_lanes_independent.json").write_text(json.dumps(result, indent=1))
print(json.dumps(result, indent=1))
