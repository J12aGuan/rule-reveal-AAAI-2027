#!/usr/bin/env python3
"""Exact-tie audit of every RuleReveal greedy run in N1 and N2 (and the official suites). For each library
mask and regime, the greedy is rerun in exact integer units (pair weight = number of deployment menus on
which the two references disagree; uniform priors make every weight that count times one common constant),
and every step where two or more menus share the maximal gain is recorded. Three tie rules are compared:
  exact      : smallest candidate menu index among exact ties (production's documented rule)
  numpy_mv   : this packet's float matrix-vector gain with argmax (the 27 Oct implementation)
  prod_float : an emulation of production's float path (renormalized priors, outer(prior) * distance with
               distance = sum_m (1/n) * 1[disagree], gain = np.dot(bits, weights) per menu, strict '>' scan)
The production emulation runs on this machine's BLAS; production's own run may round differently, which is
the point of the audit. Output: results/tie_audit/ties.csv and summary.csv."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
import nk

ROOT = Path(sys.argv[1]); OUT = ROOT / "results/tie_audit"; OUT.mkdir(parents=True, exist_ok=True)
B = 8
rows, runs = [], []

def run_all(D, regime, library, label):
    Adep, _, _ = D.dep(regime)
    L = len(library); iu = np.triu_indices(L, 1)
    A = D.A.loc[library].to_numpy(); sep = (A[iu[0]] != A[iu[1]]).T.copy()          # menus x pairs
    M = Adep.loc[library].to_numpy(); dis = (M[iu[0]] != M[iu[1]])                    # pairs x deployment menus
    cnt = dis.sum(1).astype(np.int64)
    n = M.shape[1]
    # this packet's float weights (27 Oct): d * p * p with d = mean
    w_np = dis.mean(1) * (1.0 / L) * (1.0 / L)
    # production emulation: renormalized submitted priors, distance = sum_m (1/n) * disagree, outer(prior) * distance
    prior = np.full(len(D.refs), 1.0 / len(D.refs))[[D.refs.index(a) for a in library]]
    prior = prior / prior.sum()
    dist_pairs = (dis * np.full(n, 1.0 / n)[None, :]).sum(1)
    w_prod = (prior[iu[0]] * prior[iu[1]]) * dist_pairs
    suites = {}
    for rule in ("exact", "numpy_mv", "prod_float"):
        cov = np.zeros(sep.shape[1], bool); S = []
        for step in range(1, B + 1):
            newbits = sep & ~cov
            gi = newbits.astype(np.int64) @ cnt
            gmax = gi.max()
            if gmax <= 0: break
            tied = np.flatnonzero(gi == gmax)
            if rule == "exact":
                k = int(tied[0])
            elif rule == "numpy_mv":
                k = int(np.argmax(newbits @ w_np))
            else:
                best, k = 0.0, None
                for m in range(sep.shape[0]):
                    g = float(np.dot(newbits[m], w_prod))
                    if g > best: best, k = g, m
            if len(tied) > 1 and rule == "exact":
                pats = {newbits[t].tobytes() for t in tied}
                rows.append(dict(run=label, regime=regime, step=step, gain_units=int(gmax), n_tied=len(tied), distinct_newly_covered_sets=len(pats),
                                 tied_menus="|".join(D.menus[t] for t in tied)))
            S.append(D.menus[k]); cov |= sep[k]
        suites[rule] = S
    runs.append(dict(run=label, regime=regime, L=L, exact="|".join(suites["exact"]), numpy_mv="|".join(suites["numpy_mv"]), prod_float="|".join(suites["prod_float"]),
                     exact_eq_numpy=suites["exact"] == suites["numpy_mv"], exact_eq_prod=suites["exact"] == suites["prod_float"], numpy_eq_prod=suites["numpy_mv"] == suites["prod_float"]))

masks2 = pd.read_csv(ROOT / "results/n2/library_size_masks.csv")
masks1 = pd.read_csv(ROOT / "results/n1/library_masks.csv")
for dom in ("subset", "scheduling"):
    D = nk.Data(ROOT, dom)
    for regime in ("matched", "shifted"):
        run_all(D, regime, D.refs, f"{dom}|official|full122")
        for r in masks2[masks2.domain == dom].itertuples():
            run_all(D, regime, r.library.split("|"), f"{dom}|N2|L{r.L}|rep{r.replicate}")
        for r in masks1[(masks1.domain == dom) & (masks1.regime == regime)].drop_duplicates("library").itertuples():
            run_all(D, regime, r.library.split("|"), f"{dom}|N1|{r.fold}|{r.condition}")
        print(dom, regime, "done", flush=True)
ties = pd.DataFrame(rows); rr = pd.DataFrame(runs)
ties.to_csv(OUT / "ties.csv", index=False); rr.to_csv(OUT / "runs.csv", index=False)
summ = dict(greedy_runs=len(rr), tie_steps_with_distinct_coverage=int((ties.distinct_newly_covered_sets > 1).sum()) if len(ties) else 0,
            runs_with_distinct_coverage_tie=int(ties[ties.distinct_newly_covered_sets > 1].run.add("|" + ties[ties.distinct_newly_covered_sets > 1].regime).nunique()) if len(ties) else 0, runs_with_an_exact_tie_at_some_step=int(ties.run.add("|" + ties.regime).nunique()) if len(ties) else 0,
            tie_steps=len(ties), runs_exact_ne_numpy=int((~rr.exact_eq_numpy).sum()), runs_exact_ne_prodfloat=int((~rr.exact_eq_prod).sum()),
            runs_numpy_ne_prodfloat=int((~rr.numpy_eq_prod).sum()))
pd.DataFrame([summ]).to_csv(OUT / "summary.csv", index=False)
print(summ)
print(rr[~(rr.exact_eq_numpy & rr.exact_eq_prod)][["run", "regime", "exact_eq_numpy", "exact_eq_prod", "numpy_eq_prod"]].to_string(index=False))
print(ties.to_string(index=False)[:4000])
