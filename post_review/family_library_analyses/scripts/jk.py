#!/usr/bin/env python3
"""Jiaming-side evaluator pieces run from Nicholas's side as the independent implementation:
ports of the submitted baseline selectors (j5.py: max_average_regret, kcenter_menu_diversity,
facility_location_coreset; j4.py: score_profile_coreset) and a predictor that accepts arbitrary
construction/target matrices (needed for split-half folds and mixture targets)."""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np, pandas as pd
import nk

def embeddings(D: nk.Data):
    bank = D.root / "data/seed_2099_cfg_8f11d6007bac/seed_2099_cfg_8f11d6007bac/candidate" / D.dom / "menu_embeddings.csv"
    e = pd.read_csv(bank)
    assert list(e.menu_id) == D.menus
    return e.drop(columns=["menu_index", "menu_id"]).to_numpy(float)

def standardize(E):
    mean = E.mean(0); std = E.std(0, ddof=0); Z = np.zeros_like(E, dtype=float); nz = std > 0
    Z[:, nz] = (E[:, nz] - mean[nz]) / std[nz]; return Z

def max_average_regret(D: nk.Data, budget, library=None):
    lib = D.refs if library is None else library
    Rc = D.Rc.loc[lib].to_numpy(float); w = np.full(len(lib), 1.0 / len(lib))
    scores = (w[:, None] * Rc).sum(0)
    order = sorted(range(len(D.menus)), key=lambda m: (-scores[m], m))[:budget]
    return [D.menus[i] for i in order]

def kcenter(D: nk.Data, budget):
    Z = standardize(embeddings(D)); n = Z.shape[0]
    c = Z.mean(0); d0 = np.sqrt(((Z - c) ** 2).sum(1)); first = int(np.argmin(d0))
    sel = [first]; md = np.sqrt(((Z - Z[first]) ** 2).sum(1)); md[first] = -1.0
    while len(sel) < min(budget, n):
        best, bd = None, -1.0
        for m in range(n):
            if md[m] < 0: continue
            if md[m] > bd: bd, best = md[m], m
        if best is None: break
        sel.append(best); nd = np.sqrt(((Z - Z[best]) ** 2).sum(1)); md = np.minimum(md, nd); md[best] = -1.0
    return [D.menus[i] for i in sel]

def facility_location(D: nk.Data, budget):
    Z = standardize(embeddings(D)); n = Z.shape[0]
    diff = Z[:, None, :] - Z[None, :, :]; dist = np.sqrt((diff ** 2).sum(2))
    pos = dist[np.triu_indices(n, 1)]; pos = pos[pos > 0]; sigma = float(np.median(pos)) if len(pos) else 1.0
    sim = np.exp(-(dist ** 2) / (2.0 * sigma ** 2))
    best_sim = np.zeros(n); sel = []
    for _ in range(min(budget, n)):
        bm, bg = None, -math.inf
        for m in range(n):
            if m in sel: continue
            gain = float((np.maximum(best_sim, sim[:, m]) - best_sim).sum())
            if gain > bg: bg, bm = gain, m
        sel.append(bm); best_sim = np.maximum(best_sim, sim[:, bm])
    return [D.menus[i] for i in sel]

def score_profile_coreset(D: nk.Data, budget, library=None):
    lib = D.refs if library is None else library
    P = D.Rc.loc[lib].to_numpy(float).T                      # menus x agents
    diffs = P[:, None, :] - P[None, :, :]; dist = np.sqrt((diffs ** 2).sum(-1))
    n = P.shape[0]; sel = []; rem = set(range(n)); nd = np.full(n, np.inf)
    for _ in range(min(budget, n)):
        bi, bc = None, None
        for c in sorted(rem):
            cost = np.minimum(nd, dist[c]).sum()
            if bc is None or cost < bc: bc, bi = cost, c
        sel.append(bi); rem.discard(bi); nd = np.minimum(nd, dist[bi])
    return [D.menus[i] for i in sel]

def predict_matrices(D: nk.Data, S, ids, library, Rlib_target: pd.DataFrame, evR_target: pd.DataFrame, readout="action"):
    """Nearest-signature prediction with explicit construction targets (reference mean regret from
    Rlib_target, references x menus) and evaluation targets (evR_target, held-outs x menus)."""
    refm = Rlib_target.loc[library].mean(1)
    sigA = D.A.loc[library, S]; sigR = D.Rc.loc[library, S].to_numpy(np.float64); sigR_rows = sigR.tolist()   # production L1, see nk.score_l1
    Rlib = Rlib_target.loc[library].to_numpy(np.float64)
    rows = []
    for a in ids:
        ham = (sigA != D.ev.loc[a, S]).sum(1)
        dist = ham.to_numpy(np.float64) if readout == "action" else nk.score_l1(D.evRc.loc[a, S].tolist(), sigR_rows)
        mn = dist.min(); idx = np.flatnonzero(dist == mn); near = [library[i] for i in idx]
        pred = float(refm.loc[near].mean()); tgt = float(evR_target.loc[a].mean())
        er = evR_target.loc[a].to_numpy(np.float64); dreg = np.abs(Rlib - er).mean(1)
        rows.append(dict(agent=a, nov=int(ham.min()), nov_norm=ham.min() / len(S), readout=readout, pred=pred, tgt=tgt, err=abs(pred - tgt),
                         n_tied=len(near), near="|".join(near), kappa_reg=float(dreg[idx].mean()), kappa_reg_min=float(dreg[idx].min()), dmin_reg=float(dreg.min())))
    return pd.DataFrame(rows)

def pair_struct_matrices(D: nk.Data, library, Adep: pd.DataFrame, Rdep: pd.DataFrame, distance="action"):
    A = D.A.loc[library]; L = len(library); iu = np.triu_indices(L, 1)
    Ac = A.to_numpy(); sep = (Ac[iu[0]] != Ac[iu[1]]).T.copy()
    if distance == "action":
        M = Adep.loc[library].to_numpy(); d = (M[iu[0]] != M[iu[1]]).mean(1)
    else:
        Rr = Rdep.loc[library].to_numpy(np.float64); d = np.abs(Rr[iu[0]] - Rr[iu[1]]).mean(1)
    w = d / (L * L)
    return dict(sep=sep, w=w, d=d, iu=iu, L=L, menus=D.menus, library=list(library))

def template_halves(D: nk.Data, task="J2", replicate=0):
    """Sort the 1,000 deployment template ids, permute once with the frozen task seed, split in halves;
    each matched/shifted pair shares a template so both land in the same half."""
    bank = D.root / "data/seed_2099_cfg_8f11d6007bac/seed_2099_cfg_8f11d6007bac"
    m = pd.read_csv(bank / "matched_deployment" / D.dom / "menus.csv"); s = pd.read_csv(bank / "shifted_deployment" / D.dom / "menus.csv")
    templates = sorted(m.base_menu_id.unique()); g = nk.rng_for(task, D.dom, "deployment", replicate)
    perm = g.permutation(len(templates)); half = len(templates) // 2
    A_t = {templates[i] for i in perm[:half]}; B_t = {templates[i] for i in perm[half:]}
    mA = list(m[m.base_menu_id.isin(A_t)].menu_id); mB = list(m[m.base_menu_id.isin(B_t)].menu_id)
    sA = list(s[s.base_menu_id.isin(A_t)].menu_id); sB = list(s[s.base_menu_id.isin(B_t)].menu_id)
    return dict(matched=(mA, mB), shifted=(sA, sB), templates=(sorted(A_t), sorted(B_t)))
