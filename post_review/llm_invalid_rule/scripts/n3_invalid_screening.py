#!/usr/bin/env python3
"""The remaining July stability statements under the stated invalid-response rule (saved responses only).

  (a) the consistency screen (S p.5): two answers on 20 screening menus, a configuration passes if it disagrees with
      itself on at most 15% of them, and 30 of 48 pass
  (b) the companion measure (S p.5): screening answers twice plus the collection answer, three observations per menu,
      mean stability 0.86 over the 19 analyzed agents, five agents perfect on all twenty menus
  (c) the July repeat pass against the primary collection (S p.5): the consensus action reproduces the originally
      recorded action in 77% of cells

Codings as in n3_invalid_stability.py: historical (recorded repaired actions), invalid (INVALID for unparseable and
over-capacity decisions), invalid_fallback_only (INVALID for unparseable only).

usage: python3 -I n3_invalid_screening.py <root> <llm_repetitions.csv>   outputs in <root>/results/n3_invalid_stability/
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import llm_repeat_runner as R  # noqa: E402

ROOT = Path(sys.argv[1]); REP = Path(sys.argv[2])
OUT = ROOT / "results" / "n3_invalid_stability"; OUT.mkdir(parents=True, exist_ok=True)
INVALID = "INVALID"; LANES = ("historical", "invalid", "invalid_fallback_only")


def coded(df, lane):
    if lane == "historical":
        return df.action.astype(object)
    mask = (df.fallback | df.cap_drop) if lane == "invalid" else df.fallback
    return df.action.astype(object).where(~mask.to_numpy(), INVALID)


reg = R.registry()
final_ids = set(reg[reg.status == "final"].agent_id)

rep = pd.read_csv(REP)
fl = rep["flags"].fillna("").astype(str)
rep["fallback"] = rep.outcome_status.eq("fallback_invalid") | fl.str.contains("fallback")
rep["cap_drop"] = fl.str.contains("cap_drop")
assert len(rep) == 1920 and rep.agent_id.nunique() == 48

# (a) consistency screen
rows = []
for lane in LANES:
    x = rep.assign(c=coded(rep, lane))
    w = x.pivot_table(index=["agent_id", "menu_id"], columns="repetition", values="c", aggfunc="first")
    dis = (w[0] != w[1]).groupby(level=0).mean()
    for a, d in dis.items():
        rows.append(dict(lane=lane, agent_id=a, disagreement=float(d), passes=bool(d <= 0.15 + 1e-12)))
scr = pd.DataFrame(rows)
scr.to_csv(OUT / "screening_gate.csv", index=False)
gate = scr.groupby("lane").passes.sum()
hist_pass = set(scr[(scr.lane == "historical") & scr.passes].agent_id)
flips = {lane: sorted(set(scr[(scr.lane == lane) & scr.passes].agent_id) ^ hist_pass) for lane in LANES}

# collection answers (raw cache), candidate bank
raw = []
for f in (ROOT / "llmzip" / "04_llm_raw_cache" / "llm_runs_2099_staged").glob("*.jsonl"):
    for line in open(f):
        r = json.loads(line)
        if r["bank"] == "candidate":
            fls = r.get("flags") or []
            raw.append(dict(agent_id=f"LLM-{r['model_pinned']}-{r['persona']}", menu_id=r["menu_id"], action=r["action"],
                            fallback=any(x.startswith("fallback") for x in fls), cap_drop=any(x.startswith("cap_drop") for x in fls)))
raw = pd.DataFrame(raw).drop_duplicates(["agent_id", "menu_id"], keep="last")

# (b) companion measure over the 19 analyzed agents
comp = []
screen_menus = sorted(rep.menu_id.unique())
for lane in LANES:
    s = rep[rep.agent_id.isin(final_ids)].assign(c=lambda d: coded(d, lane))
    c3 = raw[raw.agent_id.isin(final_ids) & raw.menu_id.isin(screen_menus)].assign(c=lambda d: coded(d, lane), repetition=2)
    allobs = pd.concat([s[["agent_id", "menu_id", "repetition", "c"]], c3[["agent_id", "menu_id", "repetition", "c"]]])
    n = allobs.groupby(["agent_id", "menu_id"]).c.agg(["nunique", "size"])
    assert (n["size"] == 3).all(), n["size"].value_counts()
    stab = n["nunique"].eq(1).groupby(level=0).mean()
    comp.append(dict(lane=lane, agents=int(len(stab)), mean_stability=float(stab.mean()), perfect_agents=int((stab == 1).sum()),
                     perfect_ids="|".join(a.replace("LLM-", "") for a in stab[stab == 1].index)))
comp = pd.DataFrame(comp)

# (c) July repeat pass consensus against the primary collection
coll = ROOT / "llmzip" / "04_llm_collection"
jp = pd.concat([pd.read_csv(coll / f) for f in ("provenance_calls.csv", "provenance_calls_extra.csv")])
jp = jp.sort_values("attempt_number").groupby(["agent_id", "menu_id", "repetition"]).tail(1).copy()
jfl = jp["flags"].fillna("").astype(str)
jp["fallback"] = jfl.str.contains("unparseable") | jp.action.isna()
jp["cap_drop"] = jfl.str.contains("cap_drop")
fb = raw[raw.fallback].drop_duplicates("menu_id").set_index("menu_id").action.to_dict()
jp["action"] = jp.action.where(~jp.fallback, jp.menu_id.map(fb))
cons = []
for lane in LANES:
    j = jp.assign(c=coded(jp, lane))
    modal = j.groupby(["agent_id", "menu_id"]).c.agg(lambda s: s.value_counts().index[0])
    o = raw.set_index(["agent_id", "menu_id"]).pipe(lambda d: d.assign(c=coded(d.reset_index(), lane).to_numpy())).c
    k = pd.concat([modal.rename("modal"), o.rename("orig")], axis=1, join="inner")
    cons.append(dict(lane=lane, cells=len(k), consensus_equals_original=float((k.modal == k.orig).mean())))
cons = pd.DataFrame(cons)

summary = pd.DataFrame([dict(lane=l, screen_passing=int(gate[l]), screen_flips_vs_historical="|".join(flips[l]) or "none") for l in LANES])
summary = summary.merge(comp, on="lane").merge(cons, on="lane")
summary.to_csv(OUT / "screening_companion_consensus.csv", index=False)
pd.set_option("display.width", 250)
print(summary.drop(columns=["perfect_ids"]).to_string(index=False))
print(comp[["lane", "perfect_ids"]].to_string(index=False))

# ---------------------------------------------------------------- the per-group S p.5 statements in each coding
reg2 = reg.set_index("agent_id")
def persona(a): return a.split("-")[-1] if not a.endswith("non-reasoning") else a
def model(a): return a[len("LLM-"):a.rfind("-")]
def provider(a): return "OpenAI" if "gpt" in a else ("Anthropic" if "claude" in a else "xAI")
grp_rows = []
for lane in LANES:
    # screening ranges and passes by persona (48 configurations)
    s = scr[scr.lane == lane].assign(persona=lambda d: d.agent_id.map(persona), model=lambda d: d.agent_id.map(model))
    for p, q in s.groupby("persona"):
        grp_rows.append(dict(lane=lane, statement="screen by persona", group=p, value=f"disagreement {q.disagreement.min():.0%} to {q.disagreement.max():.0%}, passes on {int(q.passes.sum())} of {q.model.nunique()} models"))
    # July repeat pass cell variation by provider and persona, strict majority
    j = jp.assign(c=coded(jp, lane))
    cell = j.groupby(["agent_id", "menu_id"]).c.agg(lambda x: (x.nunique() > 1, x.value_counts().iloc[0] / len(x)))
    cv = pd.DataFrame(cell.tolist(), index=cell.index, columns=["varies", "modal"]).reset_index()
    cv["provider"] = cv.agent_id.map(provider); cv["persona"] = cv.agent_id.map(persona)
    for p, q in cv.groupby("provider"):
        grp_rows.append(dict(lane=lane, statement="July pass cells that vary, by provider", group=p, value=f"{q.varies.mean():.1%}"))
    for p, q in cv.groupby("persona"):
        grp_rows.append(dict(lane=lane, statement="July pass cells that vary, by persona", group=p, value=f"{q.varies.mean():.1%}"))
    grp_rows.append(dict(lane=lane, statement="July pass strict majority in every cell", group="all", value=str(bool((cv.modal > 0.5).all()))))
    # companion measure, four analyzed Anthropic agents against the other 15
    s3 = rep[rep.agent_id.isin(final_ids)].assign(c=lambda d: coded(d, lane))
    c3 = raw[raw.agent_id.isin(final_ids) & raw.menu_id.isin(screen_menus)].assign(c=lambda d: coded(d, lane), repetition=2)
    allobs = pd.concat([s3[["agent_id", "menu_id", "c"]], c3[["agent_id", "menu_id", "c"]]])
    stab = allobs.groupby(["agent_id", "menu_id"]).c.nunique().eq(1).groupby(level=0).agg(["mean", "sum"])
    anth = stab[stab.index.map(provider) == "Anthropic"]; oth = stab[stab.index.map(provider) != "Anthropic"]
    grp_rows.append(dict(lane=lane, statement="companion measure, analyzed Anthropic", group="4 agents",
                         value=f"menus stable {sorted(anth['sum'].astype(int).tolist())}, mean {anth['mean'].mean():.2f} vs {oth['mean'].mean():.2f} for the other {len(oth)}"))
grp = pd.DataFrame(grp_rows)
grp.to_csv(OUT / "group_statements.csv", index=False)
w = grp.pivot_table(index=["statement", "group"], columns="lane", values="value", aggfunc="first")
print(w.to_string())
