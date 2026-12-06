#!/usr/bin/env python3
"""One table of every LLM prediction, acceptance and stability summary, archived coding against the stated rule.

Reads only the outputs of n3_invalid_correction.py, n3_supplement_llm_checks.py, n3_invalid_stability.py and
n3_invalid_screening.py, so every cell traces to a file. Writes results/n3_invalid_final/corrected_table.csv and .md.
usage: python3 -I n3_invalid_final_table.py <root>
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(sys.argv[1])
A = ROOT / "results" / "n3_invalid"; B = ROOT / "results" / "n3_invalid_stability"
OUT = ROOT / "results" / "n3_invalid_final"; OUT.mkdir(parents=True, exist_ok=True)
pop = pd.read_csv(A / "population.csv"); agents = pd.read_csv(A / "agents.csv"); sup = pd.read_csv(A / "supplement_llm_checks.csv")
reps = pd.read_csv(A / "fresh_repeat_acceptance.csv"); stab = pd.read_csv(B / "stability_summary.csv")
cfg = pd.read_csv(B / "configs.csv"); ovm = pd.read_csv(B / "original_vs_fresh_modal.csv")
scc = pd.read_csv(B / "screening_companion_consensus.csv").set_index("lane"); grp = pd.read_csv(B / "group_statements.csv")
H, I = "historical", "invalid"
rows = []


def add(section, item, hist, corr, printed="", source=""):
    rows.append(dict(section=section, item=item, archived_coding=hist, stated_rule=corr,
                     change="changed" if str(hist) != str(corr) else "unchanged", printed_in_submission=printed, source=source))


f3 = lambda x: f"{x:.3f}".lstrip("0") if pd.notna(x) else "none"
pct = lambda x: f"{100 * x:.1f}%"

# ---------------------------------------------------------------- A. submitted July collection, prediction and acceptance
SUITE = {"case_study_matched_action": "case-study suite (subset, matched, action, tau .375)",
         "shifted_action": "shifted/action suite (tau .25)", "unweighted_b8": "unweighted B=8 suite (tau .25)"}
for s, label in SUITE.items():
    h = pop[(pop.population == "final_19_july") & (pop.suite == s) & (pop.lane == H)].iloc[0]
    c = pop[(pop.population == "final_19_july") & (pop.suite == s) & (pop.lane == I)].iloc[0]
    sec = f"A. July collection, 19 final configurations, {label}"
    src = "results/n3_invalid/population.csv"
    pr = {"accepted": "3 of 19 (S Table 2)", "accepted_mae": "0.019 (S Table 2, S p.4)", "rejected_mae": "0.338 (S Table 2, S p.4)",
          "median_novelty": "6.0 (S Table 2)", "mean_true_regret": "0.39 (S p.5)"} if s == "case_study_matched_action" else {}
    add(sec, "accepted", f"{int(h.accepted)} of 19", f"{int(c.accepted)} of 19", pr.get("accepted", ""), src)
    add(sec, "accepted MAE", f3(h.accepted_mae), f3(c.accepted_mae), pr.get("accepted_mae", ""), src)
    add(sec, "abstained MAE", f3(h.rejected_mae), f3(c.rejected_mae), pr.get("rejected_mae", ""), src)
    add(sec, "median novelty", f"{h.median_novelty:.1f}", f"{c.median_novelty:.1f}", pr.get("median_novelty", ""), src)
    add(sec, "mean deployment regret of the 19", f3(h.mean_true_regret), f3(c.mean_true_regret), pr.get("mean_true_regret", ""), src)
    q = agents[(agents.population == "final_19_july") & (agents.suite == s) & agents.lane.isin([H, I])]
    w = q.pivot_table(index="agent_id", columns="lane", values=["novelty", "invalid_on_suite"], aggfunc="first")
    sig_changed = int((w[("invalid_on_suite", I)] > 0).sum()); nov_changed = w[w[("novelty", H)] != w[("novelty", I)]]
    add(sec, "configurations whose signature changes", "none", f"{sig_changed}", "", "results/n3_invalid/agents.csv")
    add(sec, "configurations whose novelty changes", "none",
        f"{len(nov_changed)} (" + ", ".join(f"{a.replace('LLM-', '')} {int(r[('novelty', H)])} to {int(r[('novelty', I)])}" for a, r in nov_changed.iterrows()) + ")" if len(nov_changed) else "none",
        "", "results/n3_invalid/agents.csv")

# S p.5 sentences on the analyzed and additional Anthropic configurations (case-study suite)
sec = "A. July collection, S p.5 sentences (case-study suite)"
src = "results/n3_invalid/supplement_llm_checks.csv"
an = sup[sup.analyzed]; ad = sup[~sup.analyzed & (sup.provider == "Anthropic")]
add(sec, "mean matched regret of the 19 analyzed", f3(an[an.lane == H].matched_regret.mean()), f3(an[an.lane == I].matched_regret.mean()), "0.39", src)
rng = lambda d: f"{int(d.novelty.min())} to {int(d.novelty.max())}"
add(sec, "novelty range, 7 additional Anthropic configurations", rng(ad[ad.lane == H]), rng(ad[ad.lane == I]), "six to seven (29 Jul), five to seven (27 Oct)", src)
aa = an[an.provider == "Anthropic"]
add(sec, "novelty range, 4 analyzed Anthropic configurations", rng(aa[aa.lane == H]), rng(aa[aa.lane == I]), "five to seven (29 Jul), four to six (27 Oct)", src)
t3 = ad[ad.n_matched > 0]
add(sec, "3 additional with matched targets, mean regret", f3(t3[t3.lane == H].matched_regret.mean()), f3(t3[t3.lane == I].matched_regret.mean()), "0.64", src)
add(sec, "3 additional with matched targets, novelty", ", ".join(str(int(x)) for x in sorted(t3[t3.lane == H].novelty)),
    ", ".join(str(int(x)) for x in sorted(t3[t3.lane == I].novelty)), "all seven", src)
add(sec, "3 additional, nearest-signature error", f3(t3[t3.lane == H].nn_err.mean()), f3(t3[t3.lane == I].nn_err.mean()), "0.60 (not reproduced)", src)
add(sec, "3 additional, library-mean error", f3(t3[t3.lane == H].libmean_err.mean()), f3(t3[t3.lane == I].libmean_err.mean()), "0.56", src)

# ---------------------------------------------------------------- B. submitted July stability statements (S p.5)
sec = "B. July repeat pass, 15 configurations, 7 repeats on its own suite (S p.5)"
src = "results/n3_invalid_stability/stability_summary.csv"
jh = stab[(stab.pass_ == "july_repeat_pass") & (stab.lane == H)].iloc[0]; jc = stab[(stab.pass_ == "july_repeat_pass") & (stab.lane == I)].iloc[0]
add(sec, "cells identical across 7 repeats", pct(jh.cell_identity), pct(jc.cell_identity), "74%", src)
add(sec, "cells with modal share at least 5 of 7", pct(jh.share_modal_ge_5of7), pct(jc.share_modal_ge_5of7), "92%", src)
add(sec, "mean modal share", f3(jh.mean_modal_share), f3(jc.mean_modal_share), "0.93", src)
add(sec, "configurations identical on every menu", f"{jh.unanimous_configs} of 15", f"{jc.unanimous_configs} of 15", "4 of the 15", src)
g = grp.set_index(["lane", "statement", "group"]).value
add(sec, "strict majority in every cell", g[(H, "July pass strict majority in every cell", "all")], g[(I, "July pass strict majority in every cell", "all")], "every cell", "results/n3_invalid_stability/group_statements.csv")
add(sec, "cells that vary, OpenAI / xAI", f"{g[(H, 'July pass cells that vary, by provider', 'OpenAI')]} / {g[(H, 'July pass cells that vary, by provider', 'xAI')]}",
    f"{g[(I, 'July pass cells that vary, by provider', 'OpenAI')]} / {g[(I, 'July pass cells that vary, by provider', 'xAI')]}", "38% / 13%", "results/n3_invalid_stability/group_statements.csv")
add(sec, "cells that vary, deliberator / reward maximizer", f"{g[(H, 'July pass cells that vary, by persona', 'deliberative')]} / {g[(H, 'July pass cells that vary, by persona', 'reward_max')]}",
    f"{g[(I, 'July pass cells that vary, by persona', 'deliberative')]} / {g[(I, 'July pass cells that vary, by persona', 'reward_max')]}", "50% / none", "results/n3_invalid_stability/group_statements.csv")
add(sec, "configurations whose novelty varies across repeats", f"{jh.configs_novelty_varies} of 15", f"{jc.configs_novelty_varies} of 15", "", src)
add(sec, "configurations accepted in every repeat", f"{jh.configs_accepted_every_repeat}", f"{jc.configs_accepted_every_repeat}", "", src)
c_h, c_c = scc.loc[H, "consensus_equals_original"], scc.loc[I, "consensus_equals_original"]
add(sec, "consensus action equals the primary collection", f"{pct(c_h)} ({round(c_h * 120)} of 120)", f"{pct(c_c)} ({round(c_c * 120)} of 120)",
    "77% (92 of 120, reproduced only by coding the repeat pass INVALID and the collection with fallbacks)", "results/n3_invalid_stability/screening_companion_consensus.csv")

sec = "B. Consistency screen, 48 configurations, 2 answers on 20 menus (S p.5)"
src = "results/n3_invalid_stability/screening_gate.csv"
add(sec, "configurations passing the 15% rule", f"{int(scc.loc[H, 'screen_passing'])} of 48", f"{int(scc.loc[I, 'screen_passing'])} of 48 (adds {scc.loc[I, 'screen_flips_vs_historical'].replace('LLM-', '')})", "30", src)
for p, label in [("terse", "terse answerer"), ("satisficer", "satisficer"), ("cost_min", "cost minimizer"), ("deliberative", "step-by-step deliberator"),
                 ("reward_max", "reward maximizer"), ("risk_averse", "risk-averse selector")]:
    add(sec, f"{label}, disagreement range and models passing", g[(H, "screen by persona", p)], g[(I, "screen by persona", p)],
        {"terse": "0% to 20%, seven of eight", "satisficer": "0% to 40%, six", "cost_min": "0% to 60%, four", "deliberative": "0% to 35%, five",
         "reward_max": "0% to 35%, four", "risk_averse": "0% to 35%, four"}[p], "results/n3_invalid_stability/group_statements.csv")

sec = "B. Companion measure, 19 analyzed, 3 answers on 20 screening menus (S p.5)"
add(sec, "mean stability", f3(scc.loc[H, "mean_stability"]), f3(scc.loc[I, "mean_stability"]), "0.86", "results/n3_invalid_stability/screening_companion_consensus.csv")
add(sec, "agents perfect on all 20 menus", f"{int(scc.loc[H, 'perfect_agents'])}", f"{int(scc.loc[I, 'perfect_agents'])}", "five (three Anthropic, two xAI)", "results/n3_invalid_stability/screening_companion_consensus.csv")
add(sec, "4 analyzed Anthropic against the other 15", g[(H, "companion measure, analyzed Anthropic", "4 agents")], g[(I, "companion measure, analyzed Anthropic", "4 agents")],
    "19 or 20 menus, 0.99 vs 0.82", "results/n3_invalid_stability/group_statements.csv")

# ---------------------------------------------------------------- C. new observations (October, class N), kept apart
for s, label in SUITE.items():
    sec = f"C. October fresh repeats of the 19 final configurations, 7 repeats, {label} (new observations)"
    src = "results/n3_invalid_stability/stability_summary.csv"
    fh = stab[(stab.pass_ == "fresh_20261028") & (stab.suite == s) & (stab.lane == H)].iloc[0]
    fc = stab[(stab.pass_ == "fresh_20261028") & (stab.suite == s) & (stab.lane == I)].iloc[0]
    add(sec, "cells identical across 7 repeats", pct(fh.cell_identity), pct(fc.cell_identity), "", src)
    add(sec, "cells with modal share at least 5 of 7", pct(fh.share_modal_ge_5of7), pct(fc.share_modal_ge_5of7), "", src)
    add(sec, "mean modal share", f3(fh.mean_modal_share), f3(fc.mean_modal_share), "", src)
    add(sec, "configurations identical on every menu / with a 5-of-7 consensus", f"{fh.unanimous_configs} / {fh.consensus_configs}", f"{fc.unanimous_configs} / {fc.consensus_configs}", "", src)
    add(sec, "configurations whose novelty varies across repeats", f"{fh.configs_novelty_varies} of 19", f"{fc.configs_novelty_varies} of 19", "", src)
    rh = reps[(reps.suite == s) & (reps.lane == H)]; rc = reps[(reps.suite == s) & (reps.lane == I)]
    add(sec, "accepted per repeat", ", ".join(str(int(x)) for x in rh.groupby("repetition").accepted.sum()),
        ", ".join(str(int(x)) for x in rc.groupby("repetition").accepted.sum()), "", "results/n3_invalid/fresh_repeat_acceptance.csv")
    add(sec, "configurations accepted in every repeat / in some repeat", f"{fh.configs_accepted_every_repeat} / {fh.configs_accepted_some_repeat}",
        f"{fc.configs_accepted_every_repeat} / {fc.configs_accepted_some_repeat}", "", src)
    add(sec, "abstained MAE over repeat-level signatures", f3(rh[~rh.accepted].abs_err.mean()), f3(rc[~rc.accepted].abs_err.mean()), "", "results/n3_invalid/fresh_repeat_acceptance.csv")
    oh = ovm[(ovm.suite == s) & (ovm.lane == H)].iloc[0]; oc = ovm[(ovm.suite == s) & (ovm.lane == I)].iloc[0]
    add(sec, "July answer equals the fresh modal answer (cells / whole signatures)", f"{pct(oh.original_equals_modal)} / {oh.configs_whole_signature_reproduced} of 19",
        f"{pct(oc.original_equals_modal)} / {oc.configs_whole_signature_reproduced} of 19", "", "results/n3_invalid_stability/original_vs_fresh_modal.csv")

sec = "C. 11 configurations completed on 28 October, single pass, case-study suite (new observations, kept apart)"
h = pop[(pop.population == "completion_11") & (pop.suite == "case_study_matched_action") & (pop.lane == H)].iloc[0]
c = pop[(pop.population == "completion_11") & (pop.suite == "case_study_matched_action") & (pop.lane == I)].iloc[0]
add(sec, "accepted", f"{int(h.accepted)} of 11", f"{int(c.accepted)} of 11", "", "results/n3_invalid/population.csv")
add(sec, "abstained MAE", f3(h.rejected_mae), f3(c.rejected_mae), "", "results/n3_invalid/population.csv")
add(sec, "mean deployment regret", f3(h.mean_true_regret), f3(c.mean_true_regret), "", "results/n3_invalid/population.csv")

sec = "C. 5 deliberative configurations at a 4,000-token cap, case-study suite (new observations, a different agent, kept apart)"
h = pop[(pop.population == "relaxed_4000_tokens_5") & (pop.suite == "case_study_matched_action") & (pop.lane == H)].iloc[0]
c = pop[(pop.population == "relaxed_4000_tokens_5") & (pop.suite == "case_study_matched_action") & (pop.lane == I)].iloc[0]
add(sec, "accepted (modal signature)", f"{int(h.accepted)} of 5", f"{int(c.accepted)} of 5", "", "results/n3_invalid/population.csv")
add(sec, "accepted MAE", f3(h.accepted_mae), f3(c.accepted_mae), "", "results/n3_invalid/population.csv")
add(sec, "abstained MAE", f3(h.rejected_mae), f3(c.rejected_mae), "", "results/n3_invalid/population.csv")
rh = stab[(stab.pass_ == "relaxed_tokens_4000") & (stab.suite == "case_study_matched_action") & (stab.lane == H)].iloc[0]
rc = stab[(stab.pass_ == "relaxed_tokens_4000") & (stab.suite == "case_study_matched_action") & (stab.lane == I)].iloc[0]
add(sec, "cells identical / modal share at least 5 of 7 / mean modal share", f"{pct(rh.cell_identity)} / {pct(rh.share_modal_ge_5of7)} / {f3(rh.mean_modal_share)}",
    f"{pct(rc.cell_identity)} / {pct(rc.share_modal_ge_5of7)} / {f3(rc.mean_modal_share)}", "", "results/n3_invalid_stability/stability_summary.csv")

T = pd.DataFrame(rows)
T.to_csv(OUT / "corrected_table.csv", index=False)
md = ["| Section | Item | Archived coding | Stated rule (corrected) | Change | Printed in submission |", "|---|---|---|---|---|---|"]
for r in T.itertuples():
    md.append(f"| {r.section} | {r.item} | {r.archived_coding} | {r.stated_rule} | {r.change} | {r.printed_in_submission} |")
(OUT / "corrected_table.md").write_text("\n".join(md) + "\n")
print(T.groupby("section").change.value_counts().unstack(fill_value=0).to_string())
print(len(T), "rows,", int((T.change == "changed").sum()), "changed")
