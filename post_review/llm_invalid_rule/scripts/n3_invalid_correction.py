#!/usr/bin/env python3
"""The LLM case study under the supplement's stated invalid-response rule, next to the historical lane.

S p.5 states the rule: "An infeasible selection, or a reply that remains unparseable after one format reminder, is
retained as an invalid action and receives regret one on the normalized scale." The archived analysis instead kept
the harness's repaired action. An unparseable reply was replaced by the cheapest feasible single item (flag
"fallback"), and an over-capacity selection was repaired by dropping its most expensive items (flag "cap_drop"). Both
the signature and the deployment regret used the repaired action.

Lanes, for every agent and suite:
  historical      repaired actions in the signature and in the deployment regret (the archived analysis)
  invalid         INVALID in the signature (it matches no reference action) and regret one in the deployment target,
                  for every decision flagged fallback or cap_drop (the stated rule)
  invalid_fallback_only  the same, but only for unparseable replies (fallback), so over-capacity repairs are kept
                  as repaired; shown for comparison with the earlier .375 figure, which changed the target only

Populations are kept apart: the 19 final configurations on the July collection (the submitted observations), the 11
configurations completed on 28 October (completion lane), the 5 deliberative configurations at a 4,000-token cap
(relaxed lane), and the 7 fresh repeats of the 19 (fresh lane). Only the first is submitted evidence; the other three
are new observations (class N). No API call is made.

The predictor, tau* per suite and the reference targets are those of the archived analysis (nearest-reference mean
deployment regret under the action readout), which reproduce the paper's LLM row in the historical lane.

usage: python3 -I n3_invalid_correction.py <root>   (root holds data/, llmzip/, results/n3_fresh/ and scripts/)
outputs in <root>/results/n3_invalid/: agents.csv, population.csv, invalid_counts.csv, fresh_repeat_acceptance.csv
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import nk  # noqa: E402
import llm_repeat_runner as R  # noqa: E402
from oracle_bank import SubsetOracle  # noqa: E402

ROOT = Path(sys.argv[1])
OUT = ROOT / "results" / "n3_invalid"
OUT.mkdir(parents=True, exist_ok=True)
BANKDIR = ROOT / "data" / R.RUN_ID / R.RUN_ID
SUITES = {k: v for k, v in R.SUITES.items() if k != "earlier_pass_shifted_regret"}
SUITE_COORD = {"case_study_matched_action": ("matched", "action"), "shifted_action": ("shifted", "action"),
               "unweighted_b8": ("matched", "action")}
INVALID = "INVALID"

reg = R.registry()
final_ids = sorted(reg[reg.status == "final"].agent_id)
assert len(final_ids) == 19, len(final_ids)

D = nk.Data(ROOT, "subset")
om = SubsetOracle(BANKDIR / "matched_deployment" / "subset")
osh = SubsetOracle(BANKDIR / "shifted_deployment" / "subset")
ORACLE = {"matched": om, "shifted": osh}

# tau* per suite, exactly as in the archived analysis (paper calibration rule on the 56 calibration agents)
tau_of = {}
for sname, (regime, _) in SUITE_COORD.items():
    c = nk.predict(D, SUITES[sname], D.cal, D.refs, regime, "action")
    tau_of[sname], _ = nk.calibrate_paper(c)
print("tau* per suite:", tau_of)

# ------------------------------------------------------------------ the July collection (submitted observations)
rows = []
for f in glob.glob(str(ROOT / "llmzip" / "04_llm_raw_cache" / "llm_runs_2099_staged" / "*.jsonl")):
    for line in open(f):
        r = json.loads(line)
        fl = r.get("flags") or []
        rows.append(dict(agent_id=f"LLM-{r['model_pinned']}-{r['persona']}", bank=r["bank"], menu_id=r["menu_id"],
                         action=r["action"], fallback=any(x.startswith("fallback") for x in fl),
                         cap_drop=any(x.startswith("cap_drop") for x in fl)))
july = pd.DataFrame(rows).drop_duplicates(["agent_id", "bank", "menu_id"], keep="last")
july["invalid"] = july.fallback | july.cap_drop


def fresh_records():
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
    fl = fr["flags"].fillna("").astype(str)
    fr["fallback"] = fr.outcome_status.eq("fallback_invalid")
    fr["cap_drop"] = fl.str.contains("cap_drop")
    fr["invalid"] = fr.fallback | fr.cap_drop
    return fr


fresh = fresh_records()


def deployment_targets(dep: pd.DataFrame):
    """dep: one agent's deployment decisions (bank, menu_id, action, fallback, invalid). Returns mean regret per lane."""
    out = {}
    for regime in ("matched", "shifted"):
        g = dep[dep.bank == regime]
        if len(g) < 250:
            continue
        r = np.array([ORACLE[regime].regret(m, a) for m, a in zip(g.menu_id, g.action)])
        out[(regime, "historical")] = float(r.mean())
        out[(regime, "invalid")] = float(np.where(g.invalid.to_numpy(), 1.0, r).mean())
        out[(regime, "invalid_fallback_only")] = float(np.where(g.fallback.to_numpy(), 1.0, r).mean())
        out[(regime, "n_fallback")] = int(g.fallback.sum())
        out[(regime, "n_cap_drop")] = int(g.cap_drop.sum())
    return out


def evaluate(sig: pd.Series, sname: str):
    """sig: menu_id -> action (INVALID allowed). Nearest-reference prediction with the action readout."""
    S = SUITES[sname]
    regime, _ = SUITE_COORD[sname]
    Rdep = D.Rm if regime == "matched" else D.Rs
    refm = Rdep.loc[D.refs].mean(1)
    vec = sig.reindex(S)
    ham = (D.A.loc[D.refs, S] != vec.values).sum(1)
    mn = int(ham.min())
    near = list(ham.index[ham == mn])
    return dict(novelty=mn, accepted=bool(mn / len(S) <= tau_of[sname]), pred=float(refm.loc[near].mean()), n_near=len(near))


def code(g: pd.DataFrame, lane: str) -> pd.Series:
    """Actions of decisions g coded for a lane: repaired action (historical) or INVALID where the lane says so."""
    if lane == "historical":
        return g.action
    mask = g.invalid if lane == "invalid" else g.fallback
    return g.action.where(~mask.astype(bool), INVALID)


def single_signature(cand: pd.DataFrame, S, lane):
    g = cand.drop_duplicates("menu_id", keep="last").set_index("menu_id").reindex(S)
    if g.action.isna().any():
        return None
    return code(g, lane)


def modal_signature(cand: pd.DataFrame, S, lane):
    g = cand[cand.menu_id.isin(S)]
    if g.menu_id.nunique() < len(S):
        return None
    coded = code(g, lane)
    return coded.groupby(g.menu_id).agg(lambda s: s.value_counts().index[0]).reindex(S)


LANES = ("historical", "invalid", "invalid_fallback_only")
agent_rows, count_rows = [], []


def add_population(pop, agents, cand_of, dep_of, sig_fn):
    for a in agents:
        cand, dep = cand_of(a), dep_of(a)
        tg = deployment_targets(dep) if dep is not None and len(dep) else {}
        for regime in ("matched", "shifted"):
            if (regime, "n_fallback") in tg:
                count_rows.append(dict(population=pop, agent_id=a, bank=regime, n=int((dep.bank == regime).sum()),
                                       n_fallback=tg[(regime, "n_fallback")], n_cap_drop=tg[(regime, "n_cap_drop")]))
        cg = cand.drop_duplicates("menu_id", keep="last") if sig_fn is single_signature else cand
        count_rows.append(dict(population=pop, agent_id=a, bank="candidate", n=int(len(cg)), n_fallback=int(cg.fallback.sum()),
                               n_cap_drop=int(cg.cap_drop.sum())))
        for sname, S in SUITES.items():
            regime, _ = SUITE_COORD[sname]
            for lane in LANES:
                sig = sig_fn(cand, S, lane)
                if sig is None:
                    continue
                e = evaluate(sig, sname)
                t = tg.get((regime, lane), np.nan)
                agent_rows.append(dict(population=pop, agent_id=a, suite=sname, lane=lane, tau=tau_of[sname],
                                       invalid_on_suite=int((sig == INVALID).sum()), **e, true_regret=t,
                                       abs_err=abs(e["pred"] - t) if not np.isnan(t) else np.nan))


# 1. the 19 final configurations, July collection
add_population("final_19_july", final_ids,
               lambda a: july[(july.agent_id == a) & (july.bank == "candidate")],
               lambda a: july[(july.agent_id == a) & july.bank.isin(["matched", "shifted"])], single_signature)
# 2. completion lane: candidate and deployment answers collected on 28 October for the 11 incomplete configurations
comp = fresh[fresh.lane == "completion_20261028"]
add_population("completion_11", sorted(set(comp.agent_id) - set(final_ids)),
               lambda a: comp[(comp.agent_id == a) & (comp.bank == "candidate")],
               lambda a: comp[(comp.agent_id == a) & comp.bank.isin(["matched", "shifted"])], single_signature)
# 3. relaxed 4,000-token lane: modal signature over the repeats, own deployment answers
relx = fresh[fresh.lane == "relaxed_tokens_4000"]
add_population("relaxed_4000_tokens_5", sorted(relx.agent_id.unique()),
               lambda a: relx[(relx.agent_id == a) & (relx.bank == "candidate")],
               lambda a: relx[(relx.agent_id == a) & relx.bank.isin(["matched", "shifted"])], modal_signature)

agents = pd.DataFrame(agent_rows)
agents.to_csv(OUT / "agents.csv", index=False)
pd.DataFrame(count_rows).to_csv(OUT / "invalid_counts.csv", index=False)

pop_rows = []
for (pop, sname, lane), q in agents.groupby(["population", "suite", "lane"]):
    acc, rej = q[q.accepted], q[~q.accepted]
    pop_rows.append(dict(population=pop, suite=sname, lane=lane, n=len(q), tau=q.tau.iloc[0], accepted=len(acc),
                         median_novelty=float(q.novelty.median()), accepted_mae=float(acc.abs_err.mean()) if len(acc) else np.nan,
                         rejected_mae=float(rej.abs_err.mean()) if len(rej) else np.nan, mean_true_regret=float(q.true_regret.mean()),
                         agents_with_invalid_on_suite=int((q.invalid_on_suite > 0).sum()),
                         accepted_ids="|".join(a.replace("LLM-", "") for a in acc.agent_id)))
pop = pd.DataFrame(pop_rows)
pop.to_csv(OUT / "population.csv", index=False)

# 4. fresh repeats of the 19 (seven per menu), acceptance per repeat in each lane, targets from the July collection
rep = fresh[(fresh.lane == "fresh_20261028") & (fresh.bank == "candidate") & fresh.agent_id.isin(final_ids)]
rep_rows = []
for a in final_ids:
    tg = deployment_targets(july[(july.agent_id == a) & july.bank.isin(["matched", "shifted"])])
    for sname, S in SUITES.items():
        regime, _ = SUITE_COORD[sname]
        for k, g in rep[(rep.agent_id == a) & rep.menu_id.isin(S)].groupby("repetition"):
            if g.menu_id.nunique() < len(S):
                continue
            for lane in LANES:
                sig = single_signature(g, S, lane)
                e = evaluate(sig, sname)
                t = tg.get((regime, lane), np.nan)
                rep_rows.append(dict(agent_id=a, suite=sname, lane=lane, repetition=int(k), **e, true_regret=t, abs_err=abs(e["pred"] - t)))
reps = pd.DataFrame(rep_rows)
reps.to_csv(OUT / "fresh_repeat_acceptance.csv", index=False)

print(pop.to_string(index=False))
for (sname, lane), q in reps.groupby(["suite", "lane"]):
    per = q.groupby("agent_id").accepted.sum()
    per_rep = q.groupby("repetition").accepted.sum()
    print(f"fresh repeats {sname} {lane}: accepted per repeat {per_rep.tolist()}; configs ever accepted",
          {k.replace("LLM-", ""): int(v) for k, v in per.items() if v > 0})
