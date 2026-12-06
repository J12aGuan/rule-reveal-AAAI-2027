#!/usr/bin/env python3
"""Stability summaries of the LLM agents under the supplement's invalid-response rule, next to the archived coding.

S p.5 states the rule: an infeasible selection, or a reply still unparseable after one format reminder, is an
invalid action with regret one. Saved responses only, no API call. Codings of each decision:
  historical             the recorded action (cheapest feasible single item for an unparseable reply, most
                         expensive items dropped for an over-capacity selection), as in the archived tables
  invalid                INVALID for both kinds of decision (the stated rule)
  invalid_fallback_only  INVALID for unparseable replies only, over-capacity repairs kept (what the July repeat
                         pass statistic on S p.5 used, shown so that the paper's 74% / 92% / .93 can be traced)

Passes and populations are kept apart:
  july_repeat_pass   the submitted 7-repeat pass, 15 configurations, on its own 8-menu suite (subset, shifted, regret)
  fresh_20261028     the 7 fresh repeats of the 19 final configurations on the four suites (new observations)
  relaxed_tokens_4000  the 5 deliberative configurations re-run at a 4,000-token cap (new observations, a different agent)
The 11 configurations completed on 28 October have a single pass, so they have no stability rows (their prediction
and acceptance rows are in results/n3_invalid/population.csv).

usage: python3 -I n3_invalid_stability.py <root>    outputs in <root>/results/n3_invalid_stability/
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nk  # noqa: E402
import llm_repeat_runner as R  # noqa: E402

ROOT = Path(sys.argv[1])
OUT = ROOT / "results" / "n3_invalid_stability"
OUT.mkdir(parents=True, exist_ok=True)
INVALID = "INVALID"
LANES = ("historical", "invalid", "invalid_fallback_only")
SUITES = R.SUITES
COORD = {"case_study_matched_action": "matched", "shifted_action": "shifted", "unweighted_b8": "matched",
         "earlier_pass_shifted_regret": "shifted"}

D = nk.Data(ROOT, "subset")
tau_of = {s: nk.calibrate_paper(nk.predict(D, SUITES[s], D.cal, D.refs, COORD[s], "action"))[0] for s in SUITES}
print("tau*:", tau_of)


def novelty(sig: pd.Series, sname: str):
    S = SUITES[sname]
    ham = (D.A.loc[D.refs, S] != sig.reindex(S).values).sum(1)
    return int(ham.min())


def coded(df: pd.DataFrame, lane: str) -> pd.Series:
    if lane == "historical":
        return df.action.astype(object)
    mask = (df.fallback | df.cap_drop) if lane == "invalid" else df.fallback
    return df.action.astype(object).where(~mask.to_numpy(), INVALID)


def stability(df: pd.DataFrame, pass_name: str, population: str, suites: dict, n_rep: int):
    """df: one row per decision (agent_id, menu_id, repetition, action, fallback, cap_drop)."""
    cell_rows, cfg_rows = [], []
    for sname, S in suites.items():
        sub = df[df.menu_id.isin(S)]
        for lane in LANES:
            x = sub.assign(c=coded(sub, lane).fillna(INVALID))
            for a, g in x.groupby("agent_id"):
                if g.menu_id.nunique() < len(S) or g.groupby("menu_id").size().min() < n_rep:
                    continue
                per_menu = g.groupby("menu_id").c.agg(lambda s: s.value_counts().iloc[0] / len(s))
                ident = g.groupby("menu_id").c.nunique().eq(1)
                for m in S:
                    cell_rows.append(dict(pass_=pass_name, population=population, suite=sname, lane=lane, agent_id=a, menu_id=m,
                                          identical=bool(ident[m]), modal_share=float(per_menu[m])))
                novs = []
                for k, gk in g.groupby("repetition"):
                    sig = gk.drop_duplicates("menu_id", keep="last").set_index("menu_id").c
                    if len(sig.reindex(S).dropna()) == len(S):
                        novs.append(novelty(sig, sname))
                acc = [n / len(S) <= tau_of[sname] for n in novs] if tau_of[sname] is not None else [False] * len(novs)
                cfg_rows.append(dict(pass_=pass_name, population=population, suite=sname, lane=lane, agent_id=a,
                                     unanimous=bool(ident.all()), consensus=bool((per_menu >= 5 / 7 - 1e-12).all()),
                                     novelty_min=min(novs), novelty_max=max(novs), novelty_varies=min(novs) != max(novs),
                                     accepted_repeats=int(sum(acc)), repeats=len(novs),
                                     invalid_decisions=int((g.c == INVALID).sum())))
    return pd.DataFrame(cell_rows), pd.DataFrame(cfg_rows)


# ---------------------------------------------------------------- July repeat pass (submitted)
coll = ROOT / "llmzip" / "04_llm_collection"
jp = pd.concat([pd.read_csv(coll / f) for f in ("provenance_calls.csv", "provenance_calls_extra.csv")])
jp = jp.sort_values("attempt_number").groupby(["agent_id", "menu_id", "repetition"]).tail(1).copy()
fl = jp["flags"].fillna("").astype(str)
jp["fallback"] = fl.str.contains("unparseable") | jp.action.isna()
jp["cap_drop"] = fl.str.contains("cap_drop")
assert len(jp) == 840 and jp.agent_id.nunique() == 15
# the recorded historical action for an unparseable July reply is the harness fallback; the provenance rows leave it
# empty, so the historical lane takes the raw-cache fallback the archived tables used for that agent and menu
raw = []
for f in (ROOT / "llmzip" / "04_llm_raw_cache" / "llm_runs_2099_staged").glob("*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        if r["bank"] == "candidate":
            raw.append(dict(agent_id=f"LLM-{r['model_pinned']}-{r['persona']}", menu_id=r["menu_id"], action=r["action"],
                            fallback=any(x.startswith("fallback") for x in (r.get("flags") or [])),
                            cap_drop=any(x.startswith("cap_drop") for x in (r.get("flags") or []))))
raw = pd.DataFrame(raw).drop_duplicates(["agent_id", "menu_id"], keep="last")
fallback_action = {}
for f in (ROOT / "llmzip" / "04_llm_raw_cache" / "llm_runs_2099_staged").glob("*.jsonl"):
    pass
# the harness fallback is a deterministic function of the menu (cheapest feasible single item); read it off any
# raw-cache decision flagged fallback on that menu
fb = raw[raw.fallback].drop_duplicates("menu_id").set_index("menu_id").action.to_dict()
miss = sorted(set(jp[jp.fallback].menu_id) - set(fb))
jp["action"] = jp.action.where(~jp.fallback, jp.menu_id.map(fb))
july_cells, july_cfg = stability(jp, "july_repeat_pass", "15_analyzed", {"earlier_pass_shifted_regret": SUITES["earlier_pass_shifted_regret"]}, 7)
july_note = dict(fallback_menus_without_cached_fallback=len(miss))

# ---------------------------------------------------------------- fresh repeats and relaxed lane (new observations)
recs = []
for f in sorted((ROOT / "results" / "n3_fresh").glob("cache_tier*.jsonl")):
    if "mock" in f.name:
        continue
    for line in f.read_text().splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        if not r.get("mock"):
            recs.append(r)
fr = pd.DataFrame(recs).drop_duplicates(["cache_key"], keep="last")
fr["fallback"] = fr.outcome_status.eq("fallback_invalid")
fr["cap_drop"] = fr["flags"].fillna("").astype(str).str.contains("cap_drop")
reg = R.registry()
final_ids = sorted(reg[reg.status == "final"].agent_id)
fresh = fr[(fr.lane == "fresh_20261028") & (fr.bank == "candidate") & fr.agent_id.isin(final_ids)]
fresh = fresh.drop_duplicates(["agent_id", "menu_id", "repetition"], keep="last")
fresh_cells, fresh_cfg = stability(fresh, "fresh_20261028", "19_final", SUITES, 7)
relx = fr[(fr.lane == "relaxed_tokens_4000") & (fr.bank == "candidate")].drop_duplicates(["agent_id", "menu_id", "repetition"], keep="last")
nrep_relx = int(relx.groupby(["agent_id", "menu_id"]).size().min())
relx_cells, relx_cfg = stability(relx, "relaxed_tokens_4000", "5_deliberative_4000", SUITES, nrep_relx)

# original July single observation vs the fresh modal action, both coded in the lane (case-study suite and others)
orig_rows = []
for sname, S in SUITES.items():
    for lane in LANES:
        o = raw[raw.agent_id.isin(final_ids) & raw.menu_id.isin(S)]
        o = o.assign(c=coded(o, lane)).set_index(["agent_id", "menu_id"]).c
        x = fresh[fresh.menu_id.isin(S)]
        x = x.assign(c=coded(x, lane).fillna(INVALID))
        modal = x.groupby(["agent_id", "menu_id"]).c.agg(lambda s: s.value_counts().index[0])
        j = pd.concat([o.rename("orig"), modal.rename("modal")], axis=1).dropna()
        eq = j.orig == j.modal
        whole = eq.groupby(level=0).all()
        orig_rows.append(dict(suite=sname, lane=lane, cells=len(j), original_equals_modal=float(eq.mean()),
                              configs_whole_signature_reproduced=int(whole.sum()), configs=int(len(whole))))

cells = pd.concat([july_cells, fresh_cells, relx_cells]); cfg = pd.concat([july_cfg, fresh_cfg, relx_cfg])
cells.to_csv(OUT / "cells.csv", index=False); cfg.to_csv(OUT / "configs.csv", index=False)
pd.DataFrame(orig_rows).to_csv(OUT / "original_vs_fresh_modal.csv", index=False)
summ = []
for (p, pop, s, lane), q in cells.groupby(["pass_", "population", "suite", "lane"]):
    c = cfg[(cfg.pass_ == p) & (cfg.population == pop) & (cfg.suite == s) & (cfg.lane == lane)]
    summ.append(dict(pass_=p, population=pop, suite=s, lane=lane, configs=c.agent_id.nunique(), cells=len(q),
                     cell_identity=q.identical.mean(), share_modal_ge_5of7=(q.modal_share >= 5 / 7 - 1e-12).mean(),
                     mean_modal_share=q.modal_share.mean(), unanimous_configs=int(c.unanimous.sum()),
                     consensus_configs=int(c.consensus.sum()), configs_novelty_varies=int(c.novelty_varies.sum()),
                     configs_accepted_every_repeat=int((c.accepted_repeats == c.repeats).sum()),
                     configs_accepted_some_repeat=int((c.accepted_repeats > 0).sum()),
                     accepted_ids_every_repeat="|".join(a.replace("LLM-", "") for a in c[c.accepted_repeats == c.repeats].agent_id),
                     invalid_decisions=int(c.invalid_decisions.sum())))
summ = pd.DataFrame(summ)
summ.to_csv(OUT / "stability_summary.csv", index=False)
pd.set_option("display.width", 250)
print(july_note)
print(summ.drop(columns=["accepted_ids_every_repeat"]).to_string(index=False))
print(pd.DataFrame(orig_rows).to_string(index=False))
