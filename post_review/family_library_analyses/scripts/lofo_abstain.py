#!/usr/bin/env python3
"""Check whether the reported abstention threshold tau* would flag the held-outs of a
family removed from the reference library (leave-one-family-out), per agent.

Uses the same loaders, selector and predictor as rebuttal_analyses.py."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import rebuttal_analyses as R

ROOT = Path(sys.argv[1])
for dom in ("subset", "scheduling"):
    D = R.load(dom)
    tau = R.REPORTED_TAU[dom]
    fam = D["family"]; refs_all = list(D["A"].index)
    S_full = R.official_suites(dom)["rulereveal_direct"]
    base = R.predict(D, S_full, D["test"])
    print(f"\n=== {dom}: LOFO abstention under reported tau*={tau} (abstain if novelty/B > tau*) ===")
    rows = []
    for f in sorted({fam[a] for a in refs_all}):
        refs = [a for a in refs_all if fam[a] != f]
        held = [a for a in D["test"] if fam[a] == f]
        if not held: continue
        P = R.pair_struct(D["A"], D["Am"], D["Rm"], "action", refs)
        S = R.greedy(P, R.B)
        t = R.predict(D, S, D["test"], refs=refs)
        tf = t[t.agent.isin(held)]
        abst = tf[tf.nov_norm > tau]; acc = tf[tf.nov_norm <= tau]
        bf = base[base.agent.isin(held)]
        rows.append(dict(family=f, n=len(held),
                         mae_full=R.mae(bf), mae_lofo=R.mae(tf),
                         abstained=f"{len(abst)}/{len(held)}",
                         mae_accepted_lofo=R.mae(acc), max_err_accepted_lofo=float(acc.err.max()) if len(acc) else float("nan"),
                         nov_values=sorted(tf.nov.tolist())))
    df = pd.DataFrame(rows)
    print(df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    # aggregate over all removed-family held-outs
    tot_n = df.n.sum()
    tot_ab = sum(int(s.split("/")[0]) for s in df.abstained)
    print(f"  removed-family held-outs abstained in total: {tot_ab}/{tot_n}")
