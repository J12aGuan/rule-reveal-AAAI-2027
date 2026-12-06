"""Convert LLM harness caches into matrices matching the algorithmic layout,
plus a Track A ready file, so post-collection analysis is one command.

Reads  /mnt/user-data/outputs/llm_runs/<backend>_<model>_<persona>.jsonl
Writes /mnt/user-data/outputs/matrices_final/<run>/llm/subset/<bank>/...
       registry_llm_subset.csv      (cal/test stratified by model, seed 2029)
       trackA_llm_signatures.csv    (actions on both frozen budget-8 selections)

Regret is recomputed exactly: action string -> item indices via the menu's own
items table -> canonical index -> exact_regret_vector. Deployment regret covers
the 250-base-menu sample only; the mean over that sample is the estimate the
concentration analysis priced. These rows therefore do NOT satisfy the pipeline's
full-coverage requirement for evaluation_deployment_regret.csv and stay out of
his bundle unless he relaxes it; they feed our Track A/B/C analysis directly.
"""
import json, re
from pathlib import Path
import numpy as np, pandas as pd
import run_n3
from rulereveal.domains import exact_regret_vector

RUN="/mnt/user-data/outputs/menu_bank_2099_frozen/seed_2099_cfg_8f11d6007bac"
CACHE=Path("/mnt/user-data/outputs/llm_runs_2099_staged")
OUT=Path("/mnt/user-data/outputs/matrices_2099/seed_2099_cfg_8f11d6007bac/llm")
FIG=Path("/mnt/user-data/outputs/figures")

def action_to_index(act, b):
    """'subset:I01|I03' or 'subset:EMPTY' -> canonical index for menu bundle b."""
    body=act.split(":",1)[1]
    if body=="EMPTY": return b["index"][()]
    id2ix={iid:int(ix) for ix,iid in zip(b["raw"]["item_index"],b["raw"]["item_id"])}
    tup=tuple(sorted(id2ix[i] for i in body.split("|")))
    return b["index"][tup]

def main():
    run_n3.ROOT=RUN
    recs=[]; skipped=[]
    for f in sorted(CACHE.glob("*.jsonl")):
        if f.name.startswith("mock") or "_c1" in f.name or "_c2" in f.name: continue
        rs=[json.loads(l) for l in open(f)]
        # an agent enters the analysis only if every cell was collected; a
        # partial agent would carry an unreliable deployment mean
        if len(rs) < 1000:
            skipped.append((f.name, len(rs))); continue
        recs += rs
    for n,k in skipped:
        print(f"  excluded incomplete agent: {n} ({k}/1000)")
    if not recs:
        print("no real-API cache records found; nothing to convert"); return
    df=pd.DataFrame(recs)
    df["agent"]=("LLM-"+df.model_pinned.str.replace(r"[^A-Za-z0-9.]+","-",regex=True)
                 +"-"+df.persona)
    banks={"candidate":"candidate","matched":"matched_deployment",
           "shifted":"shifted_deployment"}
    loaded={}
    for short,bank in banks.items():
        mids=sorted(df[df.bank==short].menu_id.unique())
        if not mids: continue
        size=len(pd.read_csv(Path(RUN)/bank/"subset"/"menus.csv"))
        data={b["mid"]:b for b in run_n3.load_full(bank,"subset",size)
              if b["mid"] in set(mids)}
        loaded[short]=(mids,data)
    agents=sorted(df.agent.unique())
    for short,bank in banks.items():
        if short not in loaded: continue
        mids,data=loaded[short]
        A=pd.DataFrame(index=agents,columns=mids,dtype=object)
        Rn=pd.DataFrame(index=agents,columns=mids,dtype=float)
        Rw=pd.DataFrame(index=agents,columns=mids,dtype=float)
        for r in df[df.bank==short].itertuples():
            b=data[r.menu_id]; k=action_to_index(r.action,b)
            u=b["F"]@b["w"]
            A.loc[r.agent,r.menu_id]=r.action
            Rn.loc[r.agent,r.menu_id]=exact_regret_vector(b["F"],b["w"])[k]
            Rw.loc[r.agent,r.menu_id]=float(u.max())-u[k]
        d=OUT/"subset"/bank; d.mkdir(parents=True,exist_ok=True)
        for name,M in (("actions",A),("regret",Rn.round(6)),("raw_regret",Rw.round(6))):
            M2=M.reset_index().rename(columns={"index":"agent_id"})
            M2.to_csv(d/f"{name}.csv",index=False)
        miss=int(A.isna().sum().sum())
        print(f"{bank}: {len(agents)} agents x {len(mids)} menus, missing cells {miss}")
    # registry: cal/test stratified by model, frozen seed
    a2m=dict(zip(df.agent,df.model_pinned)); a2p=dict(zip(df.agent,df.persona))
    model=[a2m[a] for a in agents]
    rng=np.random.default_rng(2099); role=np.empty(len(agents),object)
    for mfam in sorted(set(model)):
        idx=np.flatnonzero(np.array(model)==mfam); perm=rng.permutation(idx)
        role[perm[:len(perm)//2]]="calibration"; role[perm[len(perm)//2:]]="test"
    pd.DataFrame({"agent_id":agents,"agent_family":model,"agent_class":"llm",
                  "kind":"LLMAgent","mechanism":[a2p[a] for a in agents],
                  "holdout_kind":"llm","track_a_split":role,
                  "track_b_split":"library"}
                 ).to_csv(OUT.parent/"registry_llm_subset.csv",index=False)
    # Track A ready: signatures on both frozen budget-8 selections
    selp=Path("/mnt/user-data/outputs/reference_outputs/seed_2099_cfg_8f11d6007bac/subset/selected_menus.csv")
    if not selp.exists():
        print("no 2099 selected_menus.csv yet; Track A signatures deferred (decoupled lookup later)"); return
    sel=pd.read_csv(selp)
    rows=[]
    mids,data=loaded.get("candidate",(None,None))
    if mids:
        Acand=pd.read_csv(OUT/"subset"/"candidate"/"actions.csv").set_index("agent_id")
        for dep in ("shifted_deployment","matched_deployment"):
            s8=sel[(sel.deployment==dep)&(sel.budget==8)].sort_values("rank").menu_id.tolist()
            for a in agents:
                rows.append(dict(agent_id=a,weighting=dep,
                                 **{f"m{k}":Acand.loc[a,m] for k,m in enumerate(s8)}))
        pd.DataFrame(rows).to_csv(FIG/"trackA_llm_signatures.csv",index=False)
        print(f"trackA_llm_signatures.csv: {len(rows)} rows (both weightings)")
    print("registry_llm_subset.csv written; append-safe, synthetic and "
          "algorithmic assignments untouched")

if __name__=="__main__":
    main()
