#!/usr/bin/env python3
"""N3 (cache audit, no new calls) and N4 (score-alias frequency), per the work packet.

N3: match the actual B=8 subset matched/action suite against every saved LLM observation;
count observations per (agent, menu) and per phase; overlap with the seven-repeat suite
(subset shifted/regret B=8); classify the 48 -> 30 -> 19 configuration flow from the registry
and the screening table. Nothing is stitched across menus; no consensus signature is built.
N4: on the fixed original test roster and the official B=8 suites, count pairs whose aggregate
benchmark regret differs by at most c, and among them the pairs whose deployment mean regret
differs by more than d, with denominators, by domain, regime and selector. Action disagreement
is reported on the candidate bank (deployment actions of held-outs are not shipped) and labeled.
Outputs: results/n3/llm_coverage_audit.csv, llm_attrition.csv, actual_suite_stability.csv (not-run note);
         results/n4/score_aliasing.csv, score_aliasing_examples.csv"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd, itertools
import nk

ROOT = Path(sys.argv[1]); LLM = ROOT / "llmzip/04_llm_collection"
O3 = ROOT / "results/n3"; O4 = ROOT / "results/n4"; O3.mkdir(parents=True, exist_ok=True); O4.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------------------------------- N3
D = nk.Data(ROOT, "subset")
S_case = nk.official_suite(D, "matched", "rulereveal_direct")             # the case-study suite (Figure 2)
S_rep = nk.official_suite(D, "shifted", "rulereveal_direct", "regret")      # the suite the seven-repeat pass used
parsed = pd.read_csv(LLM / "parsed_actions_LONG.csv")
pc = pd.concat([pd.read_csv(LLM / "provenance_calls.csv"), pd.read_csv(LLM / "provenance_calls_extra.csv")], ignore_index=True)
reg = pd.read_csv(LLM / "model_prompt_registry.csv")
print(f"case-study suite: {S_case}\nrepeat-pass suite: {S_rep}\noverlap: {sorted(set(S_case) & set(S_rep))}")
rep_menus = sorted(pc.menu_id.unique()); print(f"menus in the repeat records: {rep_menus}; equals repeat-pass suite: {set(rep_menus) == set(S_rep)}")
rows = []
for a in sorted(parsed.agent_id.unique()):
    pa = parsed[parsed.agent_id == a]; pr = pc[pc.agent_id == a]
    status = reg.loc[reg.agent_id == a, "status"].iloc[0] if (reg.agent_id == a).any() else "not_in_registry"
    for m in S_case:
        cand = pa[(pa.bank == "candidate") & (pa.menu_id == m)]
        reps = pr[pr.menu_id == m]
        rows.append(dict(agent_id=a, registry_status=status, menu_id=m, in_repeat_suite=m in S_rep,
                         primary_observations=int(cand.repetition.nunique()), primary_repetitions="|".join(str(x) for x in sorted(cand.repetition.unique())),
                         primary_outcome="|".join(sorted(cand.outcome_status.unique())),
                         repeat_pass_decisions=int(len(reps)), repeat_pass_repetitions="|".join(str(x) for x in sorted(reps.repetition.unique())),
                         total_distinct_observations=int(cand.repetition.nunique() + len(reps))))
cov = pd.DataFrame(rows); cov.to_csv(O3 / "llm_coverage_audit.csv", index=False)
fin = cov[cov.registry_status == "final"]
print(f"final configurations: {fin.agent_id.nunique()}; case-study cells with >=2 observations: {(fin.total_distinct_observations >= 2).sum()} of {len(fin)}; cells with >=7: {(fin.total_distinct_observations >= 7).sum()}")
print("  the only cell type with repeats on the case-study suite is the one overlapping menu; a complete 8-menu consensus signature exists for 0 configurations")
# attrition
screen = parsed[(parsed.bank == "candidate") & (parsed.repetition <= 1)]
att = []
for a in sorted(reg.agent_id):
    pa = screen[screen.agent_id == a]
    cells = pa.groupby("menu_id").agg(n=("repetition", "nunique"), actions=("parsed_action", lambda s: s.nunique()), invalid=("outcome_status", lambda s: (s == "fallback_invalid").any()))
    two = cells[cells.n >= 2]
    consistent = int((two.actions == 1).sum()); n_two = int(len(two))
    r = reg[reg.agent_id == a].iloc[0]
    n_menus = int(parsed[(parsed.agent_id == a) & (parsed.bank == "candidate")].menu_id.nunique())
    n_dep = int(parsed[(parsed.agent_id == a) & (parsed.bank != "candidate")].menu_id.nunique())
    invalid_rate = float((parsed[parsed.agent_id == a].outcome_status == "fallback_invalid").mean())
    att.append(dict(agent_id=a, provider=r.provider, model=r.requested_model_id, persona=r.prompt_config_id, registry_status=r.status,
                    screening_cells_with_2_obs=n_two, screening_consistent_cells=consistent,
                    screening_consistency=consistent / n_two if n_two else float("nan"),
                    candidate_menus_observed=n_menus, deployment_menus_observed=n_dep, invalid_action_rate=round(invalid_rate, 4),
                    full_pass_present=n_menus >= 500 and n_dep >= 2000))
att = pd.DataFrame(att); att.to_csv(O3 / "llm_attrition.csv", index=False)
print(att.groupby("registry_status").agg(n=("agent_id", "size"), full_pass=("full_pass_present", "sum"), mean_consistency=("screening_consistency", "mean"), mean_invalid=("invalid_action_rate", "mean")))
print(f"  configurations with a full 500+2000 pass: {int(att.full_pass_present.sum())}; of these registry status final: {int((att.full_pass_present & (att.registry_status=='final')).sum())}")
pd.DataFrame([dict(status="not_run", reason="fresh API calls are N-class evidence; not run from this environment (no credentials, no budget approval); cache holds no 7-repeat observations on 7 of the 8 case-study menus")]).to_csv(O3 / "actual_suite_stability.csv", index=False)

# ----------------------------------------------------------------------------- N4
C = (0.005, 0.01, 0.02); DGAP = (0.05, 0.10)
out, ex = [], []
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom); ids = D.test
    Ac = D.ev.loc[ids].to_numpy()                       # candidate-bank actions (500 menus) for held-outs
    iu = np.triu_indices(len(ids), 1)
    act_dis = (Ac[iu[0]] != Ac[iu[1]]).mean(1)          # candidate-bank action disagreement rate
    for regime in ("matched", "shifted"):
        _, _, evR = D.dep(regime); dep = evR.loc[ids].mean(1).to_numpy()
        dgap = np.abs(dep[iu[0]] - dep[iu[1]])
        for method in ("rulereveal_direct", "unweighted_disagreement"):
            S = nk.official_suite(D, regime, method)
            Rb = D.evRc.loc[ids, S].to_numpy(np.float64); score = Rb.mean(1)
            sgap = np.abs(score[iu[0]] - score[iu[1]]); vgap = np.abs(Rb[iu[0]] - Rb[iu[1]]).mean(1)
            for c in C:
                for kind, near in (("aggregate_score", sgap <= c), ("regret_vector_distance", vgap <= c)):
                    row = dict(domain=dom, regime=regime, selector=method, nearness=kind, c=c, all_pairs=len(sgap), eligible_pairs=int(near.sum()))
                    for d in DGAP:
                        row[f"deploy_gap_gt_{d}"] = int((near & (dgap > d)).sum())
                        row[f"frac_eligible_deploy_gap_gt_{d}"] = float((near & (dgap > d)).sum() / near.sum()) if near.sum() else float("nan")
                    row["candidate_action_disagreement_gt_0.10"] = int((near & (act_dis > 0.10)).sum())
                    row["frac_eligible_candidate_action_disagreement_gt_0.10"] = float((near & (act_dis > 0.10)).sum() / near.sum()) if near.sum() else float("nan")
                    out.append(row)
                    if kind == "aggregate_score" and c == 0.01 and near.any():
                        k = np.flatnonzero(near); best = k[np.lexsort((np.array(ids)[iu[1][k]], np.array(ids)[iu[0][k]], -dgap[k]))][0]
                        ex.append(dict(domain=dom, regime=regime, selector=method, c=c, agent_i=ids[iu[0][best]], agent_j=ids[iu[1][best]],
                                       score_i=score[iu[0][best]], score_j=score[iu[1][best]], deploy_i=dep[iu[0][best]], deploy_j=dep[iu[1][best]],
                                       deploy_gap=dgap[best], candidate_action_disagreement=act_dis[best]))
df = pd.DataFrame(out); df.to_csv(O4 / "score_aliasing.csv", index=False); pd.DataFrame(ex).to_csv(O4 / "score_aliasing_examples.csv", index=False)
print(df[(df.nearness == "aggregate_score") & (df.selector == "rulereveal_direct")].to_string(index=False))
print(pd.DataFrame(ex).to_string(index=False))
