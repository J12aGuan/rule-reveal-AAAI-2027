#!/usr/bin/env python3
"""Modal-action ties in the fresh LLM repeats (work packet N3: "Use the original primary action if it is tied
for the mode, otherwise frozen canonical action order; disclose ties"). Finds every cell of the repeated lanes
whose most frequent action is tied, applies that rule (canonical order = Python string order of the canonical
action IDs, the same ordering the submitted code uses to build them), and compares the result with the modal
action used in the analysis (results/n3_fresh/analysis/fresh_cells.csv).
Output: results/n3_fresh/analysis/modal_ties.csv"""
import glob
import json
import sys
from pathlib import Path
import pandas as pd

ROOT = Path(sys.argv[1]); FR = ROOT / "results/n3_fresh"
recs = []
for f in sorted(glob.glob(str(FR / "cache_tier*.jsonl"))):
    if "mock" in f:
        continue
    for line in open(f):
        r = json.loads(line)
        if r.get("mock"):
            continue
        recs.append({k: r.get(k) for k in ("cache_key", "lane", "model_pinned", "persona", "bank", "menu_id", "repetition", "action")})
p = pd.DataFrame(recs).drop_duplicates("cache_key", keep="last")
p = p[p.lane.isin(["fresh_20261028", "relaxed_tokens_4000"]) & (p.bank == "candidate")]
p["agent_id"] = "LLM-" + p.model_pinned + "-" + p.persona
cells = pd.read_csv(FR / "analysis/fresh_cells.csv")
rows, n_cells = [], 0
for (lane, a, m), g in p.groupby(["lane", "agent_id", "menu_id"]):
    n_cells += 1
    vc = g.action.value_counts()
    if len(vc) < 2 or vc.iloc[0] != vc.iloc[1]:
        continue
    tied = sorted(vc[vc == vc.iloc[0]].index.tolist())
    c = cells[(cells.lane == lane) & (cells.agent_id == a) & (cells.menu_id == m)].iloc[0]
    orig = c.original_action if isinstance(c.original_action, str) else None
    if orig in tied:
        choice, rule = orig, "original primary action is among the tied modes"
    else:
        choice, rule = tied[0], "canonical order (original action not among the tied modes)"
    rows.append(dict(lane=lane, agent_id=a, menu_id=m, suites=c.suites, repeats=len(g), counts=" ".join(f"{k} x{v}" for k, v in vc.items()),
                     tied_actions=" / ".join(tied), original_action=orig, protocol_choice=choice, rule=rule,
                     analysis_modal_action=c.modal_action, same_as_analysis=(choice == c.modal_action)))
t = pd.DataFrame(rows)
t.to_csv(FR / "analysis/modal_ties.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
print(f"repeated cells checked {n_cells}; tied modes {len(t)}; protocol choice differs from the analysis in {int((~t.same_as_analysis).sum()) if len(t) else 0}")
if len(t):
    print(t[["lane", "agent_id", "menu_id", "suites", "tied_actions", "original_action", "protocol_choice", "same_as_analysis"]].to_string(index=False))
