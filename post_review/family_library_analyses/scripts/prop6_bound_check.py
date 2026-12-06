#!/usr/bin/env python3
"""Prop 6 check behind the response's Library sentence. For each domain and regime, epsilon is the
regret-distance radius of the official B=8 RuleReveal suite (largest deployment regret distance between two
references the suite does not separate). Each held-out agent's bound is epsilon + kappa, with kappa the
smallest deployment regret distance from the agent to a reference sharing its nearest signature
(results/n2/nearest_deployment_distance.csv). Prop 6 covers agents whose signature equals a reference's
(novelty 0); the check is reported for those and, as an empirical count, for every agent.
Usage: prop6_bound_check.py ROOT [JIAMING_VERIFICATION_DIR]
Outputs: results/n2/prop6_bound_check.csv (per agent), results/n2/prop6_bound_summary.csv"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pandas as pd
import nk

ROOT = Path(sys.argv[1]); OUT = ROOT / "results/n2"
prox = pd.read_csv(OUT / "nearest_deployment_distance.csv")
eps = {}
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    for regime in ("matched", "shifted"):
        P = nk.pair_struct(D, regime, D.refs, distance="regret")
        S = nk.official_suite(D, regime, "rulereveal_direct", "action")
        eps[(dom, regime)] = nk.diagnostics(P, S)["radius"]
prox["eps_regret_radius"] = [eps[(d, r)] for d, r in zip(prox.domain, prox.regime)]
prox["prop6_bound"] = prox.eps_regret_radius + prox.kappa_reg_min_over_tied
prox["within_bound"] = prox.err <= prox.prop6_bound + 1e-12
prox["exact_signature"] = prox.nov == 0
prox.to_csv(OUT / "prop6_bound_check.csv", index=False)
rows = []
for (dom, regime), g in prox.groupby(["domain", "regime"], sort=False):
    ex = g[g.exact_signature]
    miss = g[~g.within_bound]
    rows.append(dict(domain=dom, regime=regime, eps_regret_radius=eps[(dom, regime)], agents=len(g), within_bound=int(g.within_bound.sum()),
                     exact_signature_agents=len(ex), exact_signature_within_bound=int(ex.within_bound.sum()),
                     kappa_median=float(g.kappa_reg_min_over_tied.median()),
                     misses="|".join(f"{a} (novelty {int(n)})" for a, n in zip(miss.agent, miss.nov))))
summ = pd.DataFrame(rows)
summ.to_csv(OUT / "prop6_bound_summary.csv", index=False)
pd.set_option("display.width", 250)
print(summ.to_string(index=False))
print("exact-signature cases", int(summ.exact_signature_agents.sum()), "within bound", int(summ.exact_signature_within_bound.sum()))
if len(sys.argv) > 2:
    j = pd.read_csv(next(Path(sys.argv[2]).rglob("proximity_independent.csv")))
    m = prox.merge(j, left_on=["domain", "regime", "agent"], right_on=["domain", "regime", "agent_id"], suffixes=("", "_j"))
    print("joined", len(m), "within_bound flags equal", int((m.within_bound == m.within_bound_j).sum()),
          "max |eps diff|", float((m.eps_regret_radius - m.eps_regret_radius_j).abs().max()),
          "max |bound diff|", float((m.prop6_bound - m.prop6_bound_j).abs().max()))
