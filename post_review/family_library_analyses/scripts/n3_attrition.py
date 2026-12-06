#!/usr/bin/env python3
"""N3 attrition: reproduce the frozen 48-cell consistency gate (disagreement rate <= 15% over the 20
screening menus at two repetitions, last-write-wins table as shipped) and classify every configuration:
failed screening (18), passed screening but incomplete final pass (11), final (19); with provider,
persona, fallback (invalid-action) counts from flags_accounting.csv. Rewrites results/n3/llm_attrition.csv."""
import sys
from pathlib import Path
import pandas as pd, numpy as np

ROOT = Path(sys.argv[1]); LLM = ROOT / "llmzip/04_llm_collection"; RAW = ROOT / "llmzip/04_llm_raw_cache/llm_runs_2099_staged"
parsed = pd.read_csv(LLM / "parsed_actions_LONG.csv"); reg = pd.read_csv(LLM / "model_prompt_registry.csv")
flags = pd.read_csv(RAW / "flags_accounting.csv")
screen = parsed[(parsed.bank == "candidate") & (parsed.repetition <= 1)]
rows = []
for r in reg.itertuples():
    pa = screen[screen.agent_id == r.agent_id]
    cells = pa.groupby("menu_id").agg(n=("repetition", "nunique"), acts=("parsed_action", "nunique"))
    two = cells[cells.n >= 2]; n_dis = int((two.acts > 1).sum()); n_menus = int(len(two))
    rate = n_dis / n_menus if n_menus else np.nan; passes = (rate <= 0.15) if n_menus else False
    cand = int(parsed[(parsed.agent_id == r.agent_id) & (parsed.bank == "candidate")].menu_id.nunique())
    dep = int(parsed[(parsed.agent_id == r.agent_id) & (parsed.bank != "candidate")].menu_id.nunique())
    inv = float((parsed[parsed.agent_id == r.agent_id].outcome_status == "fallback_invalid").mean())
    stage = "final" if r.status == "final" else ("passed_screening_incomplete" if passes else "failed_screening")
    cell = r.agent_id.replace("LLM-", "")
    fl = flags[flags.cell.str.contains(r.prompt_config_id, regex=False) & flags.cell.str.contains(r.requested_model_id.split("/")[-1][:12], regex=False)]
    rows.append(dict(agent_id=r.agent_id, provider=r.provider, model=r.requested_model_id, persona=r.prompt_config_id, registry_status=r.status, stage=stage,
                     screening_menus_with_2_obs=n_menus, screening_disagreements=n_dis, disagreement_rate=round(rate, 4) if n_menus else np.nan, passes_15pct=passes,
                     candidate_menus_observed=cand, deployment_menus_observed=dep, invalid_action_rate=round(inv, 4),
                     recorded_reason=("inconsistent on screening (disagreement > 15%)" if (not passes and r.status != "final") else
                                      ("invalid-action fallback on most cells" if inv > 0.5 else
                                       ("complete 1,000-cell pass" if (cand >= 500 and dep >= 500) else
                                        ("candidate pass complete, deployment banks not collected (below the 1,000-cell completeness bar)" if cand >= 500 else
                                         "collection stopped after screening, no full pass"))))))
att = pd.DataFrame(rows); att.to_csv(ROOT / "results/n3/llm_attrition.csv", index=False)
print(att.stage.value_counts()); print(att.groupby(["stage", "provider"]).size())
print(f"passes_15pct: {int(att.passes_15pct.sum())} of 48 (frozen gate: 30)")
print(att[att.stage != "final"][["agent_id", "stage", "disagreement_rate", "invalid_action_rate", "candidate_menus_observed", "recorded_reason"]].to_string(index=False))
