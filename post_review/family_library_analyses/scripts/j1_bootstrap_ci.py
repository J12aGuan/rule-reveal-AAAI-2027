#!/usr/bin/env python3
"""Agent-level bootstrap for the J1 headline cells: 95% percentile intervals for each selector's
represented-family MAE and for the paired difference against RuleReveal (same agents, same suite),
plus win/tie/loss counts per agent. 20,000 resamples over the represented-family test agents,
PCG64 seeded from the shared protocol key. Descriptive, not a test; agents are not independent
draws from any population. Output: results/j1/bootstrap_ci.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk

ROOT = Path(sys.argv[1])
d = pd.read_csv(ROOT / "results/j1/predictions_long.csv")
d = d[d.represented & (d.selector != "random (mean of 100)")]
rows = []
NB = 20000
for (dom, regime, B, ro), g in d.groupby(["domain", "regime", "B", "readout"]):
    piv = g.pivot_table(index="agent", columns="selector", values="err")
    piv = piv.dropna()
    rng = nk.rng_for("j1_bootstrap", dom, f"{regime}_B{B}_{ro}", 0)
    n = len(piv)
    idx = rng.integers(0, n, size=(NB, n))
    base = piv["rulereveal_direct"].to_numpy()
    for sel in piv.columns:
        e = piv[sel].to_numpy()
        means = e[idx].mean(1)
        diff = (e - base)[idx].mean(1)
        rows.append(dict(domain=dom, regime=regime, B=B, readout=ro, selector=sel, n_agents=n, mae=float(e.mean()),
                         mae_ci_lo=float(np.percentile(means, 2.5)), mae_ci_hi=float(np.percentile(means, 97.5)),
                         diff_vs_rulereveal=float((e - base).mean()), diff_ci_lo=float(np.percentile(diff, 2.5)), diff_ci_hi=float(np.percentile(diff, 97.5)),
                         frac_boot_diff_positive=float((diff > 0).mean()),
                         agents_rulereveal_better=int((base < e - 1e-12).sum()), agents_tied=int((np.abs(base - e) <= 1e-12).sum()), agents_rulereveal_worse=int((base > e + 1e-12).sum())))
out = pd.DataFrame(rows)
out.to_csv(ROOT / "results/j1/bootstrap_ci.csv", index=False)
pd.set_option("display.width", 250)
h = out[(out.B == 8) & (out.readout == "action") & out.selector.isin(["rulereveal_direct", "unweighted_disagreement", "score_profile_coreset"])]
print(h[["domain", "regime", "selector", "n_agents", "mae", "mae_ci_lo", "mae_ci_hi", "diff_vs_rulereveal", "diff_ci_lo", "diff_ci_hi", "frac_boot_diff_positive", "agents_rulereveal_better", "agents_tied", "agents_rulereveal_worse"]].round(5).to_string(index=False))
