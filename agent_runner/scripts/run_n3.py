"""
N3 end to end: build the library, evaluate it on all six banks, export the
matrices for the benchmark pipeline, and produce the budget curve that decides whether
deployment weighting has a persistent advantage.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from rulereveal.domains import load_bank, exact_regret_vector
from rulereveal.exact import coverage_from_actions, n_pairs, pair_index
from rulereveal.agents import build_library
from rulereveal.schema import export_agent_matrices

ROOT = "/nonexistent/collection-sandbox/menu-banks/seed_2027_cfg_5ac45b3b7888"


def load_full(bank: str, domain: str, n_menus: int):
    """Feasible actions, features, weights, threshold statistic, raw tables,
    and the action index each heuristic needs to map its constructed action."""
    base = Path(ROOT) / bank / domain
    menus = pd.read_csv(base / "menus.csv").iloc[:n_menus]
    keep = set(menus["menu_id"])
    if domain == "subset":
        tab = pd.read_csv(base / "items.csv")
    else:
        tab = pd.read_csv(base / "jobs.csv")
        tab = tab.assign(family_code=pd.factorize(tab["setup_family"])[0])
    tab = tab[tab["menu_id"].isin(keep)]
    grp = dict(tuple(tab.groupby("menu_id")))
    mrow = {r["menu_id"]: r for _, r in menus.iterrows()}

    out = []
    for mid, acts, feats, wt in load_bank(ROOT, bank, domain, n_menus):
        g = grp[mid]; row = mrow[mid]
        raw = {c: g[c].to_numpy() for c in g.columns if g[c].dtype != object}
        raw.update({k: float(row[k]) for k in row.index
                    if isinstance(row[k], (int, float, np.integer, np.floating))})
        if domain == "subset":
            look = dict(zip(g["item_index"].astype(int), g["risk"].astype(float)))
            aux = np.array([max([look[i] for i in a], default=0.0) for a in acts])
        else:
            look = dict(zip(g["job_index"].astype(int), g["deadline"].astype(float)))
            aux = np.array([min([look[j] for j in a], default=np.inf) for a in acts])
        out.append({"mid": mid, "acts": acts, "F": feats, "w": wt, "aux": aux,
                    "raw": raw, "index": {a: k for k, a in enumerate(acts)}})
    return out


def evaluate(bank_data, agents):
    L, M = len(agents), len(bank_data)
    A = np.zeros((L, M), dtype=np.int32)
    R = np.zeros((L, M))
    for m, b in enumerate(bank_data):
        reg = exact_regret_vector(b["F"], b["w"])
        for i, ag in enumerate(agents):
            k = ag.act(b["F"], b["aux"], b["raw"], b["index"])
            A[i, m] = k
            R[i, m] = reg[k]
    return A, R


def sep_and_distance(Ac, Rdep):
    L = Ac.shape[0]
    P = n_pairs(L)
    cov = coverage_from_actions(Ac)
    sep = np.zeros(P)
    for m in range(len(cov)):
        c = cov[m]
        for q in range(P):
            sep[q] += ((c >> q) & 1)
    sep /= len(cov)
    D = np.zeros(P)
    for (i, j), q in pair_index(L).items():
        D[q] = float(np.abs(Rdep[i] - Rdep[j]).mean())
    return cov, sep, D


def select(cov, weights, budget, mode, seed=0):
    M, P = len(cov), len(weights)
    if mode == "random":
        return list(np.random.default_rng(seed).permutation(M)[:budget])
    w = weights if mode == "weighted" else np.ones(P)
    sel, covered = [], 0
    for _ in range(budget):
        best, bm = 1e-12, None
        for m in range(M):
            new = cov[m] & ~covered
            if not new:
                continue
            g, q, bits = 0.0, 0, new
            while bits:
                if bits & 1:
                    g += w[q]
                bits >>= 1; q += 1
            if g > best:
                best, bm = g, m
        if bm is None:
            break
        sel.append(bm); covered |= cov[bm]
    return sel


def residual(cov, weights, sel):
    covered = 0
    for m in sel:
        covered |= cov[m]
    return float(sum(weights[q] for q in range(len(weights))
                     if not ((covered >> q) & 1)))


def run(domain: str, n_menus: int, export_dir: str | None = None):
    t0 = time.time()
    cand = load_full("candidate", domain, n_menus)
    match = load_full("matched_deployment", domain, n_menus)
    shift = load_full("shifted_deployment", domain, n_menus)
    w_true = np.array(cand[0]["w"])
    design, heldout_in_family, heldout_out = build_library(w_true, domain)
    heldout = heldout_in_family + heldout_out
    Ac, Rc = evaluate(cand, design)
    Am, Rm = evaluate(match, design)
    As, Rs = evaluate(shift, design)
    Ahc, _ = evaluate(cand, heldout)
    Ahs, Rhs = evaluate(shift, heldout)

    cov, sep, D = sep_and_distance(Ac, Rs)
    L, P = len(design), n_pairs(len(design))
    print(f"\n===== {domain.upper()}  {L} design agents, {len(heldout)} held out, "
          f"{n_menus} candidate menus, {P} pairs  ({time.time()-t0:.0f}s)")
    fams = dict.fromkeys(a.family for a in design)
    top = sorted(((np.mean([Rs[i].mean() for i, a in enumerate(design) if a.family == f]), f)
                  for f in fams), reverse=True)[:5]
    print("  costliest families after the shift: "
          + ", ".join(f"{f}={v:.3f}" for v, f in top))
    print(f"  consequential pairs at eps=0.05: {int((D > 0.05).sum())}/{P}; "
          f"hard and costly (sep<0.10, D>0.05): {int(((sep < 0.10) & (D > 0.05)).sum())}; "
          f"never separable but costly: {int(((sep == 0) & (D > 0.05)).sum())}")

    print(f"  {'budget':>6} {'RuleReveal':>11} {'unweighted':>11} {'random':>10} {'ratio':>7}")
    curve = []
    for B in (2, 4, 8, 12, 16, 24, 32, 48, 64):
        rw = residual(cov, D, select(cov, D, B, "weighted"))
        ru = residual(cov, D, select(cov, D, B, "unweighted"))
        rr = np.mean([residual(cov, D, select(cov, D, B, "random", s)) for s in range(5)])
        ratio = ru / rw if rw > 1e-9 else float("inf")
        curve.append({"budget": B, "rulereveal": rw, "unweighted": ru,
                      "random": float(rr), "ratio": ratio})
        print(f"  {B:>6} {rw:>11.4f} {ru:>11.4f} {rr:>10.4f} {ratio:>7.2f}")

    if export_dir:
        agents_meta = [{"name": a.name, "family": a.family, "prior": 1.0,
                        "kind": type(a).__name__,
                        "weights": getattr(a, "w", np.zeros(0)).tolist(),
                        "filter": getattr(a, "filter_rule", None),
                        "seed": 2027, "held_out": False} for a in design]
        agents_meta += [{"name": a.name, "family": a.family, "prior": 1.0,
                         "kind": "HeuristicAgent", "rule": a.rule,
                         "seed": 2027, "held_out": True} for a in heldout]
        banks = {
            "candidate": {"actions": np.vstack([Ac, Ahc]),
                          "regret": np.vstack([Rc, np.zeros_like(Ahc, float)]),
                          "menu_ids": [b["mid"] for b in cand]},
            "deploy_matched": {"actions": Am, "regret": Rm,
                               "menu_ids": [b["mid"] for b in match]},
            "deploy_shifted": {"actions": np.vstack([As, Ahs]),
                               "regret": np.vstack([Rs, Rhs]),
                               "menu_ids": [b["mid"] for b in shift]},
        }
        rep = export_agent_matrices(
            {"candidate": {"actions": Ac, "regret": Rc,
                           "menu_ids": [b["mid"] for b in cand]},
             "deploy_matched": {"actions": Am, "regret": Rm,
                                "menu_ids": [b["mid"] for b in match]},
             "deploy_shifted": {"actions": As, "regret": Rs,
                                "menu_ids": [b["mid"] for b in shift]}},
            [a for a in agents_meta if not a["held_out"]], domain, export_dir,
            metadata={"run_id": "seed_2027_cfg_5ac45b3b7888",
                      "regret_normalization": "menu_range",
                      "completion_time": "sum of per-job completion times",
                      "first_job_setup_switch": False,
                      "budget_curve": curve})
        np.save(Path(export_dir) / domain / "heldout_candidate_actions.npy", Ahc)
        np.save(Path(export_dir) / domain / "heldout_shifted_actions.npy", Ahs)
        np.save(Path(export_dir) / domain / "heldout_shifted_regret.npy", Rhs)
        with open(Path(export_dir) / domain / "heldout_agents.jsonl", "w") as f:
            for a in agents_meta:
                if a["held_out"]:
                    f.write(json.dumps(a) + "\n")
        print("  export validation: " +
              "; ".join(f"{k}: {'ok' if v['ok'] else v['errors']}, "
                        f"dup rate {v['duplicate_policy_rate']:.2f}, "
                        f"dead menus {v['dead_menus']}" for k, v in rep.items()))
    return curve


if __name__ == "__main__":
    nm = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    out = sys.argv[2] if len(sys.argv) > 2 else None
    for d in ("subset", "scheduling"):
        run(d, nm, out)
