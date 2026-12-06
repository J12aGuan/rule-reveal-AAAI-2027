#!/usr/bin/env python3
"""Common evaluator for Nicholas's work packet (N0 to N5), built on the frozen submitted
matrices (01 bundle), the frozen candidate bank, and the official suites (02/03 bundles).

Contract (shared protocol section 5):
  priors uniform over the design library, renormalized when the library shrinks;
  unweighted disagreement = pair weights all one;
  action readout = nearest normalized Hamming over selected menus, tie set = exact minimum,
    prediction = mean over tied references of their mean target-regime deployment regret;
  score readout = nearest mean absolute per-menu candidate regret distance, same tie rule;
  abstention novelty = signature (action) novelty / B for both readouts;
  paper calibration rule = largest observed calibration novelty with >=10 accepted and
    accepted MAE <= tolerance, else abstain-all (tau None);
  random draws = PCG64 seeded from the first 8 bytes of SHA256('20261027|task|domain|bank|replicate').
Held-out candidate regret comes from results/eval_candidate_regret_{dom}.csv, produced by
oracle_port.py after the port reproduced every shipped reference cell exactly."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

B = 8
TOL = 0.05
MIN_ACCEPTED = 10
BROAD = {"linear_score": "linear_utility", "threshold_rule": "latent_threshold", "learned_scorer": "learned_mlp",
         "dispatch_heuristic": "dispatch_heuristic"}

HELD_OUT_SUBSET_FIX = {"HELD-OUT-001": "heuristic_reward", "HELD-OUT-002": "heuristic_ratio",
                       "HELD-OUT-003": "heuristic_risk_adjusted", "HELD-OUT-004": "heuristic_cheapest"}

def fix_registry(reg):
    """Apply the per-domain held-out label correction of the submitted package (core_bundle_2099.py)."""
    reg = reg.copy()
    for a, fam in HELD_OUT_SUBSET_FIX.items():
        m = (reg.domain == "subset") & (reg.agent_id == a)
        for col in ("family", "objective_or_training_regime"):
            if col in reg.columns:
                reg.loc[m, col] = fam
    return reg

SUBMITTED_REGISTRY_SHA256 = "40bcdda8197ca3a26faf329d98211d1d67f896a9120f065ccd7a8f03a8d3c90c"

def verify_registry(path: Path) -> pd.DataFrame:
    """Registry guard. Every run loads the registry through this function: the four
    subset labels are corrected and the result, serialized as CSV, must hash to the submitted package's
    registry. Any other difference (an export bug, a stale bundle, an edited row) stops the run."""
    import io
    full = fix_registry(pd.read_csv(path))
    buf = io.StringIO(); full.to_csv(buf, index=False)
    got = hashlib.sha256(buf.getvalue().encode()).hexdigest()
    if got != SUBMITTED_REGISTRY_SHA256:
        raise RuntimeError(f"agent registry {path} hashes to {got} after the label fix, expected the submitted {SUBMITTED_REGISTRY_SHA256}")
    return full

class Data:
    def __init__(self, root: Path, dom: str):
        core = root / "data/01_core_matrices_seed2099/core_matrices"
        self.root, self.dom = root, dom
        reg = verify_registry(core / "agent_registry.csv"); reg = reg[reg.domain == dom].copy()
        # Label correction (28 Oct, found by Jiaming): this 01 bundle carries the shared held-out registry
        # "overwritten by the last domain", so the four subset out-of-library agents had scheduling rule names.
        # The submitted package resolves them per domain (agent_runner/core_bundle_2099.py, _HELD_OUT_FAMILIES).
        # With these four labels corrected the registry file hashes to 40bcdda8..., the submitted package's.
        # All four stay dispatch_heuristic / not represented, so no number changes.
        reg["broad_family"] = reg.architecture.map(BROAD)
        self.reg = reg
        self.A = pd.read_csv(core / dom / "candidate/actions.csv", index_col=0)
        self.Rc = pd.read_csv(core / dom / "candidate/regret.csv", index_col=0)
        self.Am = pd.read_csv(core / dom / "matched_deployment/actions.csv", index_col=0)
        self.Rm = pd.read_csv(core / dom / "matched_deployment/regret.csv", index_col=0)
        self.As = pd.read_csv(core / dom / "shifted_deployment/actions.csv", index_col=0)
        self.Rs = pd.read_csv(core / dom / "shifted_deployment/regret.csv", index_col=0)
        self.ev = pd.read_csv(core / dom / "candidate/evaluation_actions.csv", index_col=0)
        self.evRc = pd.read_csv(root / "results" / f"eval_candidate_regret_{dom}.csv", index_col=0)
        self.evRm = pd.read_csv(core / dom / "matched_deployment/evaluation_deployment_regret.csv", index_col=0)
        self.evRs = pd.read_csv(core / dom / "shifted_deployment/evaluation_deployment_regret.csv", index_col=0)
        self.menus = list(self.A.columns)
        self.refs = list(self.A.index)
        self.cal = [a for a in reg[reg.split == "calibration"].agent_id if a in self.ev.index]
        self.test = [a for a in reg[reg.split == "test"].agent_id if a in self.ev.index]
        self.family = dict(zip(reg.agent_id, reg.family))
        self.broad = dict(zip(reg.agent_id, reg.broad_family))
        self.rep_flag = dict(zip(reg.agent_id, reg.represented_family.astype(bool)))
        self.test_rep = [a for a in self.test if self.rep_flag[a]]
        self.test_out = [a for a in self.test if not self.rep_flag[a]]
        bank = root / "data/seed_2099_cfg_8f11d6007bac/seed_2099_cfg_8f11d6007bac/candidate" / dom / "menus.csv"
        mb = pd.read_csv(bank); self.condition = dict(zip(mb.menu_id, mb.candidate_condition))
        self.MAIN = root / "data/02_main_results_seed2099"; self.ROB = root / "data/03_robustness_seed2099"

    def dep(self, regime):
        return (self.Am, self.Rm, self.evRm) if regime == "matched" else (self.As, self.Rs, self.evRs)

# ------------------------------------------------------------------ pair structures and selection
def pair_struct(D: Data, regime: str, library: list[str], distance: str = "action", priors: str = "uniform"):
    """Separation matrix (menus x pairs) and pair weights for a design library."""
    Adep, Rdep, _ = D.dep(regime)
    A = D.A.loc[library]; L = len(library); iu = np.triu_indices(L, 1)
    Ac = A.to_numpy(); sep = (Ac[iu[0]] != Ac[iu[1]]).T.copy()
    if distance == "action":
        M = Adep.loc[library].to_numpy(); d = (M[iu[0]] != M[iu[1]]).mean(1)
    else:
        Rr = Rdep.loc[library].to_numpy(np.float64); d = np.abs(Rr[iu[0]] - Rr[iu[1]]).mean(1)
    p = 1.0 / L
    w = d * p * p
    return dict(sep=sep, w=w, d=d, iu=iu, L=L, menus=D.menus, library=list(library))

TIE_RTOL = 1e-12   # gains equal up to float summation error are exact ties (pair weights are integer counts / L^2 / n_dep)

def greedy(P, budget=B, weights=None, allowed=None):
    """Weighted maximum coverage greedy. weights=None uses P['w']; 'unweighted' uses all-ones.
    Tie rule (28 Oct, matches the production j3.rulereveal_greedy): among menus whose marginal gain equals
    the maximum up to float summation error (relative 1e-12), choose the smallest candidate menu index.
    Before this rule, numpy's dot product could rank an exact tie by a 1e-19 rounding difference."""
    sep, menus = P["sep"], P["menus"]
    w = P["w"] if weights is None else (np.ones_like(P["w"]) if weights == "unweighted" else weights)
    cand = list(range(len(menus))) if allowed is None else sorted(menus.index(m) for m in allowed)
    cov = np.zeros(len(w), bool); S = []
    for _ in range(budget):
        g = (sep[cand] & ~cov) @ w
        gmax = float(g.max())
        if gmax <= 1e-18: break
        k = int(np.flatnonzero(g >= gmax * (1.0 - TIE_RTOL))[0])
        S.append(menus[cand[k]]); cov |= sep[cand[k]]
    return S

def greedy_padded(P, budget=B, weights=None, allowed=None):
    """Greedy to budget; if coverage saturates early, pad with zero-gain menus in frozen candidate
    order (shared protocol section 5). Returns (suite, selected_count, padding_count)."""
    S = greedy(P, budget, weights=weights, allowed=allowed)
    n_sel = len(S)
    pool = P["menus"] if allowed is None else list(allowed)
    for m in pool:
        if len(S) >= budget: break
        if m not in S: S.append(m)
    return S, n_sel, len(S) - n_sel

def coverage(P, S):
    cov = np.zeros(len(P["w"]), bool)
    for m in S: cov |= P["sep"][P["menus"].index(m)]
    return cov

def diagnostics(P, S):
    cov = coverage(P, S); w, d = P["w"], P["d"]
    A_S = float(w[~cov].sum()); A0 = float(w.sum())
    full = coverage(P, P["menus"]); A_full = float(w[~full].sum())
    radius = float(d[~cov].max()) if (~cov).any() else 0.0
    denom = A0 - A_full
    frac = (A_S - A_full) / denom if denom > 0 else float("nan")
    return dict(A_S=A_S, A_empty=A0, A_fullbank=A_full, F_S=A0 - A_S, radius=radius, coverable_residual_fraction=frac,
                selected_count=len(S))

# ------------------------------------------------------------------ prediction
def score_l1(agent_vals, ref_rows):
    """Production's score distance: float(sum(abs(left - right) ...)) per reference, Python's own sum."""
    return np.array([float(sum(abs(l - r) for l, r in zip(agent_vals, row))) for row in ref_rows])

def predict(D: Data, S: list[str], ids: list[str], library: list[str], regime: str, readout: str = "action"):
    """Per-agent predictions. Returns DataFrame with nov (action mismatches), nov_norm, pred, tgt, err,
    near (tied reference ids), kappa_reg (mean regret distance on the target deployment bank to the tied
    references, averaged over ties), dmin_reg (regret distance to the nearest library reference overall)."""
    _, Rdep, evRdep = D.dep(regime)
    refm = Rdep.loc[library].mean(1)
    sigA = D.A.loc[library, S]
    # score readout = production's L1 (rulereveal.content_freeze / evaluator.py): Python's built-in sum of
    # |agent - reference| over the suite in suite order (compensated summation since Python 3.12), ties by exact
    # float equality. Calling Python's sum the same way reproduces production's tie sets exactly (28 Oct; a
    # vectorized mean split a production tie on random draw 64 in scheduling, and integer arithmetic tied three
    # pairs that production keeps apart in N1).
    sigR = D.Rc.loc[library, S].to_numpy(np.float64)
    sigR_rows = sigR.tolist()
    Rlib = Rdep.loc[library].to_numpy(np.float64)
    rows = []
    for a in ids:
        ham = (sigA != D.ev.loc[a, S]).sum(1)
        if readout == "action":
            dist = ham.to_numpy(np.float64)
        else:
            dist = score_l1(D.evRc.loc[a, S].tolist(), sigR_rows)
        mn = dist.min(); near_idx = np.flatnonzero(dist == mn); near = [library[i] for i in near_idx]
        pred = float(refm.loc[near].mean()); tgt = float(evRdep.loc[a].mean())
        er = evRdep.loc[a].to_numpy(np.float64)
        dreg = np.abs(Rlib - er).mean(1)
        rows.append(dict(agent=a, nov=int(ham.min()), nov_norm=ham.min() / len(S), readout=readout,
                         pred=pred, tgt=tgt, err=abs(pred - tgt), n_tied=len(near), near="|".join(near),
                         kappa_reg=float(dreg[near_idx].mean()), dmin_reg=float(dreg.min()),
                         dmin_ref=library[int(np.argmin(dreg))]))
    return pd.DataFrame(rows)

def library_mean_null(D: Data, library, regime, ids):
    _, Rdep, evRdep = D.dep(regime)
    mu = float(Rdep.loc[library].mean(1).mean())
    return pd.DataFrame([dict(agent=a, pred=mu, tgt=float(evRdep.loc[a].mean()), err=abs(mu - float(evRdep.loc[a].mean()))) for a in ids])

# ------------------------------------------------------------------ calibration
def calibrate_paper(c: pd.DataFrame, tol=TOL, min_accepted=MIN_ACCEPTED):
    obs = sorted(c.nov_norm.unique())
    feas = [x for x in obs if (c.nov_norm <= x).sum() >= min_accepted and c[c.nov_norm <= x].err.mean() <= tol]
    return (max(feas) if feas else None), feas

def calibrate_code(c: pd.DataFrame, tol=TOL, min_accepted=MIN_ACCEPTED):
    grid = sorted(set(c.nov_norm.unique()) | {0.0, 1.0})
    rows = []
    for x in grid:
        acc = c[c.nov_norm <= x]
        risk = acc.err.mean() if len(acc) else None
        rows.append(dict(threshold=x, coverage=len(acc) / len(c), accepted=len(acc), risk=risk))
    feas = [r for r in rows if r["accepted"] >= min_accepted and r["risk"] is not None and r["risk"] <= tol]
    if not feas: return None, rows
    best = min(feas, key=lambda r: (-r["coverage"], r["risk"], r["threshold"]))
    return best["threshold"], rows

def selective(t: pd.DataFrame, tau):
    if tau is None:
        acc = t.iloc[0:0]; ab = t
    else:
        acc = t[t.nov_norm <= tau]; ab = t[t.nov_norm > tau]
    return dict(tau=tau, n=len(t), accepted=len(acc), coverage=len(acc) / len(t) if len(t) else float("nan"),
                accepted_mae=float(acc.err.mean()) if len(acc) else float("nan"),
                abstained_mae=float(ab.err.mean()) if len(ab) else float("nan"),
                accepted_err_gt_005=int((acc.err > 0.05).sum()) if len(acc) else 0)

# ------------------------------------------------------------------ official suites and random draws
def official_suite(D: Data, regime: str, method: str, distance: str = "action"):
    coord = f"{D.dom}__{regime}_deployment__{distance}__graded"
    sel = pd.read_csv(D.MAIN / coord / "selected_menus.csv")
    if method in ("rulereveal_direct", "unweighted_disagreement"):
        return list(sel[(sel.method == method) & (sel.step <= B)].sort_values("step").menu_id)
    rb = json.load(open(D.ROB / "remaining_baselines.json"))
    for b in rb["by_domain_regime"][f"{D.dom}/{regime}_deployment/{distance}"]["baselines"]:
        if b["method"] == method: return list(b["selected_menu_ids"])[:B]
    raise KeyError(method)

def seed_for(task: str, domain: str, bank: str, replicate: int) -> int:
    key = f"20261027|{task}|{domain}|{bank}|{replicate}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big", signed=False)

def rng_for(task, domain, bank, replicate):
    return np.random.Generator(np.random.PCG64(seed_for(task, domain, bank, replicate)))

def random_suite(D: Data, replicate: int, task="random_suite", bank="candidate"):
    g = rng_for(task, D.dom, bank, replicate)
    idx = sorted(g.choice(len(D.menus), B, replace=False).tolist())
    return [D.menus[i] for i in idx]

def stratified_mask(D: Data, L: int, replicate: int, task: str):
    """Library subset of size L, proportional to broad-family counts (largest remainder, >=1 per family)."""
    fam = {f: [a for a in D.refs if D.broad[a] == f] for f in sorted({D.broad[a] for a in D.refs})}
    n = len(D.refs); quotas = {f: L * len(m) / n for f, m in fam.items()}
    base = {f: max(1, int(np.floor(q))) for f, q in quotas.items()}
    if sum(base.values()) > L: raise ValueError(f"L={L} smaller than number of families")
    rem = L - sum(base.values())
    order = sorted(fam, key=lambda f: -(quotas[f] - np.floor(quotas[f])))
    for f in order[:rem]: base[f] += 1
    g = rng_for(task, D.dom, "library", replicate)
    chosen = []
    for f in sorted(fam):
        k = min(base[f], len(fam[f]))
        chosen += [fam[f][i] for i in sorted(g.choice(len(fam[f]), k, replace=False).tolist())]
    return sorted(chosen, key=D.refs.index)

def mae(df): return float(df.err.mean()) if len(df) else float("nan")
