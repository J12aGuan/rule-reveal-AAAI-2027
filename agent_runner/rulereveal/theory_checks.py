"""
Task N5: independent theory checks.

These are falsification attempts, not illustrations. Each function rebuilds a
claim from the paper directly from its statement and reports the first
counterexample it finds. Theorem statements are never edited here; if a check
fails, the failure is reported to the senior author.

Covered:
    1. prop:score-gap                (Proposition 2, equal score, different action)
    2. prop:pairwise-characterization (exhaustive on tiny libraries)
    3. cor:regret-prediction          (the corollary that makes it useful)
    4. thm:hardness                   (maximum-coverage reduction)
    5. thm:submodular                 (diminishing returns and the 1-1/e bound)
"""

from __future__ import annotations

from itertools import combinations, product

import numpy as np

from .exact import (coverage_from_actions, exact_rulereveal_bruteforce,
                    greedy_rulereveal, n_pairs, objective, pair_index)


# ---------------------------------------------------------------- check 1
def check_score_gap(B_values=(1, 2, 3, 5, 10), c: float = 0.4) -> dict:
    """
    Rebuild the Proposition 2 construction from the proof and verify every
    clause of the statement, including the tie behaviour the proof leaves
    implicit.

    Features: x(o)=(0,0), x(u)=(1,0), x(v)=(0,1). Agents maximise theta'x with
    theta1=(1,0), theta2=(0,1). Test menus: loss(o)=0, loss(u)=loss(v)=c.
    Deployment menu keeps u and v with loss(u)=0, loss(v)=1.
    """
    theta = np.array([[1.0, 0.0], [0.0, 1.0]])
    x_test = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])   # o, u, v
    loss_test = np.array([0.0, c, c])
    x_dep = np.array([[1.0, 0.0], [0.0, 1.0]])                # u, v
    loss_dep = np.array([0.0, 1.0])

    failures, records = [], []
    for B in B_values:
        scores_t = x_test @ theta.T                # (3 actions, 2 agents)
        a_test = scores_t.argmax(axis=0)           # per agent
        ties_t = [(scores_t[:, i] == scores_t[:, i].max()).sum() for i in range(2)]
        r_test = loss_test[a_test] - loss_test.min()

        scores_d = x_dep @ theta.T
        a_dep = scores_d.argmax(axis=0)
        ties_d = [(scores_d[:, i] == scores_d[:, i].max()).sum() for i in range(2)]
        r_dep = loss_dep[a_dep] - loss_dep.min()

        # clause 1: identical oracle-relative regret on every one of the B test menus
        if not np.isclose(r_test[0], r_test[1]):
            failures.append(f"B={B}: test regret differs {r_test}")
        # clause 2: distinct action signatures (all B menus are copies)
        if a_test[0] == a_test[1]:
            failures.append(f"B={B}: signatures coincide {a_test}")
        # clause 3: deployment regret differs by exactly one
        if not np.isclose(abs(r_dep[0] - r_dep[1]), 1.0):
            failures.append(f"B={B}: deployment gap {abs(r_dep[0]-r_dep[1])}")
        # clause 4: losses stay in [0,1] as the model requires
        if loss_test.max() > 1 or loss_dep.max() > 1:
            failures.append(f"B={B}: loss outside [0,1]")
        # extra probe the proof does not state: is the construction tie-free?
        if max(ties_t) > 1 or max(ties_d) > 1:
            failures.append(f"B={B}: construction relies on a tie rule "
                            f"(test {ties_t}, deploy {ties_d})")
        records.append({"B": B, "test_regret": r_test.tolist(),
                        "signature": a_test.tolist(),
                        "deploy_regret": r_dep.tolist(),
                        "argmax_ties": [ties_t, ties_d]})
    return {"name": "prop:score-gap", "passed": not failures,
            "failures": failures, "records": records}


# ---------------------------------------------------------------- check 2
def check_pairwise_characterization(L: int = 4, M: int = 3, K: int = 2) -> dict:
    """
    Exhaustive check of Proposition 1 on every action matrix in {0..K-1}^(L,M),
    every configuration of which pairs exceed the deployment threshold, and
    every subset of menus.

    Definition side : max_{j : sigma(j)=sigma(i)} D_ij <= eps for all i.
    Pairwise side   : every pair with D_ij > eps is separated by some m in S.

    The diagonal is held at zero, which is what makes a singleton signature
    class satisfy the definition. That edge case is the one an implementation
    is most likely to get wrong, so it is exercised explicitly below.
    """
    P = n_pairs(L)
    pidx = pair_index(L)
    eps = 0.5
    n_checked, failures = 0, []
    singleton_classes_seen = 0

    all_subsets = [s for k in range(M + 1) for s in combinations(range(M), k)]

    for flat in product(range(K), repeat=L * M):
        A = np.array(flat, dtype=int).reshape(L, M)
        for mask in range(1 << P):
            D = np.zeros((L, L))
            for (i, j), q in pidx.items():
                d = 1.0 if (mask >> q) & 1 else 0.0
                D[i, j] = D[j, i] = d
            for S in all_subsets:
                sig = [tuple(A[i, m] for m in S) for i in range(L)]
                # definition side
                def_ok = True
                for i in range(L):
                    same = [j for j in range(L) if sig[j] == sig[i]]
                    if len(same) == 1:
                        singleton_classes_seen += 1
                    if max(D[i, j] for j in same) > eps:
                        def_ok = False
                        break
                # pairwise side
                pair_ok = True
                for (i, j), q in pidx.items():
                    if D[i, j] > eps and not any(A[i, m] != A[j, m] for m in S):
                        pair_ok = False
                        break
                n_checked += 1
                if def_ok != pair_ok:
                    failures.append({"A": A.tolist(), "mask": mask, "S": S,
                                     "definition": def_ok, "pairwise": pair_ok})
                    if len(failures) > 3:
                        return {"name": "prop:pairwise-characterization",
                                "passed": False, "failures": failures,
                                "n_checked": n_checked}
    return {"name": "prop:pairwise-characterization", "passed": not failures,
            "failures": failures, "n_checked": n_checked,
            "singleton_signature_classes_exercised": singleton_classes_seen,
            "config": {"L": L, "M": M, "K": K, "eps": eps}}


# ---------------------------------------------------------------- check 3
def check_regret_corollary(n_trials: int = 2000, L: int = 5, M_test: int = 4,
                           M_dep: int = 6, K: int = 3, eps: float = 0.15,
                           seed: int = 2027) -> dict:
    """
    Corollary 1 under the regret distance rho = |r_i - r_j|: if S is
    eps-diagnostic and two agents share a signature, their mean deployment
    regret differs by at most eps. Also checks the Jensen step |E d| <= E|d|.
    """
    rng = np.random.default_rng(seed)
    failures, n_binding, n_diag = [], 0, 0
    for _ in range(n_trials):
        A = rng.integers(0, K, size=(L, M_test))
        R = rng.random((L, M_dep))
        w = rng.random(M_dep)
        w /= w.sum()
        D = np.zeros((L, L))
        for i in range(L):
            for j in range(i + 1, L):
                D[i, j] = D[j, i] = float(np.sum(w * np.abs(R[i] - R[j])))
        rbar = R @ w
        for k in range(M_test + 1):
            for S in combinations(range(M_test), k):
                sig = [tuple(A[i, m] for m in S) for i in range(L)]
                diag = all(
                    max(D[i, j] for j in range(L) if sig[j] == sig[i]) <= eps
                    for i in range(L)
                )
                if not diag:
                    continue
                n_diag += 1
                for i in range(L):
                    for j in range(i + 1, L):
                        if sig[i] == sig[j]:
                            n_binding += 1
                            if abs(rbar[i] - rbar[j]) > eps + 1e-12:
                                failures.append({"i": i, "j": j,
                                                 "gap": abs(rbar[i] - rbar[j]),
                                                 "eps": eps})
                        if abs(rbar[i] - rbar[j]) > D[i, j] + 1e-12:
                            failures.append({"jensen_violation": (i, j)})
    return {"name": "cor:regret-prediction", "passed": not failures,
            "failures": failures[:5], "n_diagnostic_sets": n_diag,
            "n_same_signature_pairs_tested": n_binding}


# ---------------------------------------------------------------- check 4
def maxcov_to_rulereveal(universe_weights: np.ndarray,
                         sets: list[set[int]]) -> tuple[np.ndarray, np.ndarray]:
    """
    The reduction in the hardness proof, built from the proof text:
    two agents (pi_e^0, pi_e^1) per element e; pi_e^0 always plays action 0;
    pi_e^1 plays action 1 on menu k exactly when e is in C_k. Pair
    (pi_e^0, pi_e^1) carries weight q_e and every other pair carries zero.

    Returns (actions (2n, M), pair_weights (P,)).
    """
    n, M = len(universe_weights), len(sets)
    A = np.zeros((2 * n, M), dtype=int)
    for e in range(n):
        for k, Ck in enumerate(sets):
            A[2 * e + 1, k] = 1 if e in Ck else 0
    P = n_pairs(2 * n)
    w = np.zeros(P)
    pidx = pair_index(2 * n)
    for e in range(n):
        w[pidx[(2 * e, 2 * e + 1)]] = float(universe_weights[e])
    return A, w


def check_hardness_reduction(n_trials: int = 60, n_elements: int = 5,
                             n_sets: int = 5, budget: int = 2,
                             seed: int = 2027) -> dict:
    """
    Verify that the reduction is objective-preserving: for every menu subset,
    F(S) equals the weight of the universe elements covered by the
    corresponding sets, and the two optima coincide. Also verify the set-cover
    direction on the minimum-cardinality problem.
    """
    rng = np.random.default_rng(seed)
    failures = []
    for _ in range(n_trials):
        q = rng.random(n_elements)
        sets = [set(np.flatnonzero(rng.random(n_elements) < 0.5).tolist())
                for _ in range(n_sets)]
        A, w = maxcov_to_rulereveal(q, sets)
        cov = coverage_from_actions(A)

        # objective identity on every subset
        for k in range(n_sets + 1):
            for S in combinations(range(n_sets), k):
                F = objective(S, cov, w)
                covered = set().union(*[sets[m] for m in S]) if S else set()
                mc = float(sum(q[e] for e in covered))
                if abs(F - mc) > 1e-9:
                    failures.append({"S": S, "F": F, "maxcov": mc})

        # optima coincide at the given budget
        rr = exact_rulereveal_bruteforce(cov, w, budget)
        best_mc = 0.0
        for S in combinations(range(n_sets), min(budget, n_sets)):
            covered = set().union(*[sets[m] for m in S])
            best_mc = max(best_mc, float(sum(q[e] for e in covered)))
        if abs(rr["objective"] - best_mc) > 1e-9:
            failures.append({"opt_mismatch": (rr["objective"], best_mc)})

        # set-cover direction: minimum menus separating all positive pairs
        universe = set().union(*sets)
        min_rr = None
        for k in range(n_sets + 1):
            for S in combinations(range(n_sets), k):
                if objective(S, cov, w) >= float(sum(q[e] for e in universe)) - 1e-9:
                    min_rr = k
                    break
            if min_rr is not None:
                break
        min_sc = None
        for k in range(n_sets + 1):
            for S in combinations(range(n_sets), k):
                if set().union(*[sets[m] for m in S]) >= universe if S else not universe:
                    min_sc = k
                    break
            if min_sc is not None:
                break
        if min_rr != min_sc:
            failures.append({"cover_size_mismatch": (min_rr, min_sc)})
        if failures:
            break
    return {"name": "thm:hardness", "passed": not failures,
            "failures": failures[:5], "n_trials": n_trials,
            "binary_action_menus": True}


# ---------------------------------------------------------------- check 5
def check_submodular_and_greedy(n_trials: int = 300, L: int = 6, M: int = 8,
                                K: int = 3, budget: int = 3,
                                seed: int = 2027) -> dict:
    """
    Numerically verify diminishing returns on random instances and record the
    empirical greedy-to-exact ratio. The ratio feeds the exact-optimum column
    of tab:exact-runtime; the (1-1/e) bound is the floor it must respect.
    """
    rng = np.random.default_rng(seed)
    violations, ratios = [], []
    for _ in range(n_trials):
        A = rng.integers(0, K, size=(L, M))
        cov = coverage_from_actions(A)
        w = rng.random(n_pairs(L))
        # diminishing returns on random nested pairs
        for _ in range(5):
            idx = rng.permutation(M)
            a = tuple(sorted(idx[:2].tolist()))
            b = tuple(sorted(idx[:4].tolist()))
            m = int(idx[5])
            ga = objective(a + (m,), cov, w) - objective(a, cov, w)
            gb = objective(b + (m,), cov, w) - objective(b, cov, w)
            if ga + 1e-12 < gb:
                violations.append({"A_sub": a, "B_sup": b, "m": m,
                                   "gain_small": ga, "gain_large": gb})
        ex = exact_rulereveal_bruteforce(cov, w, budget)
        gr = greedy_rulereveal(cov, w, budget)
        if ex["objective"] > 0:
            ratios.append(gr["objective"] / ex["objective"])
    ratios = np.array(ratios)
    return {"name": "thm:submodular", "passed": not violations,
            "failures": violations[:5],
            "greedy_ratio_min": float(ratios.min()),
            "greedy_ratio_mean": float(ratios.mean()),
            "greedy_exact_ties": float((ratios > 1 - 1e-9).mean()),
            "bound_respected": bool((ratios >= 1 - 1 / np.e - 1e-9).all()),
            "n_instances": len(ratios)}


# ---------------------------------------------------------------- check 6
def check_distance_concentration(n_trials=400, L=20, n=200, delta=0.1,
                                 seed=2029):
    """Prop distance-concentration: empirical coverage of the uniform bound.
    Bernoulli rho is the Hoeffding-worst case among [0,1] variables."""
    rng = np.random.default_rng(seed)
    P = n_pairs(L)
    eta = np.sqrt(np.log(2 * P / delta) / (2 * n))
    hits, maxdevs = 0, []
    for _ in range(n_trials):
        D = rng.random(P)
        samp = rng.random((n, P)) < D[None, :]
        Dh = samp.mean(0)
        dev = np.abs(Dh - D).max()
        maxdevs.append(dev)
        hits += dev <= eta
    cov = hits / n_trials
    return {"name": "prop:distance-concentration", "passed": cov >= 1 - delta,
            "empirical_coverage": cov, "required": 1 - delta,
            "eta_bound": float(eta),
            "typical_max_dev": float(np.median(maxdevs))}


# ---------------------------------------------------------------- check 7
def check_empirical_robustness(n_trials=300, L=8, M=12, B=3, eta=0.08,
                               seed=2029):
    """Cor empirical-robustness: greedy on perturbed weights never falls below
    (1-1/e) F(S*) - ((2-1/e)/2) eta, with uniform priors."""
    rng = np.random.default_rng(seed)
    alpha = 1 - 1 / np.e
    viol = []
    for t in range(n_trials):
        A = rng.integers(0, 3, size=(L, M))
        cov = coverage_from_actions(A)
        D = rng.random(n_pairs(L))
        p2 = (1.0 / L) ** 2
        w_true = p2 * D
        Dh = np.clip(D + rng.uniform(-eta, eta, size=D.shape), 0, 1)
        w_hat = p2 * Dh
        Sg = greedy_rulereveal(cov, w_hat, B)["selected"]
        Fg = objective(tuple(Sg), cov, w_true)
        Fstar = exact_rulereveal_bruteforce(cov, w_true, B)["objective"]
        bound = alpha * Fstar - ((2 - 1 / np.e) / 2) * eta
        if Fg < bound - 1e-12:
            viol.append({"trial": t, "F_greedy": Fg, "bound": bound})
    return {"name": "cor:empirical-robustness", "passed": not viol,
            "failures": viol[:3], "n_trials": n_trials, "eta": eta}


# ---------------------------------------------------------------- check 8
def check_conditional_open_set(n_trials=500, L=10, M_test=15, M_dep=40,
                               eps=0.10, kappa=0.08, seed=2029):
    """Prop conditional-open-set: a new agent sharing a signature with i and
    within kappa of i in deployment regret is within eps+kappa of every
    reference agent sharing that signature."""
    rng = np.random.default_rng(seed)
    fails, n_checked = [], 0
    for _ in range(n_trials):
        A = rng.integers(0, 3, size=(L, M_test))
        R = rng.random((L, M_dep))
        D = np.zeros((L, L))
        for i in range(L):
            for j in range(i + 1, L):
                D[i, j] = D[j, i] = float(np.abs(R[i] - R[j]).mean())
        cov = coverage_from_actions(A)
        pidx = pair_index(L)
        w = np.zeros(n_pairs(L))
        for (i, j), q in pidx.items():
            w[q] = 1.0 if D[i, j] > eps else 0.0
        need = float(w.sum())
        S = None
        for k in range(1, M_test + 1):
            g = greedy_rulereveal(cov, w, k)
            if g["objective"] >= need - 1e-9:
                S = g["selected"]
                break
        if S is None:
            continue
        i = int(rng.integers(L))
        noise = rng.uniform(-1, 1, size=M_dep)
        noise *= kappa / max(np.abs(noise).mean(), 1e-9)
        r_pi = np.clip(R[i] + noise, 0, 1)
        Dpi = float(np.abs(r_pi - R[i]).mean())
        if Dpi > kappa + 1e-9:
            continue
        sig = [tuple(A[j, m] for m in S) for j in range(L)]
        share = [j for j in range(L) if sig[j] == sig[i]]
        for j in share:
            n_checked += 1
            if abs(r_pi.mean() - R[j].mean()) > eps + kappa + 1e-9:
                fails.append({"i": i, "j": j,
                              "gap": abs(r_pi.mean() - R[j].mean())})
    return {"name": "prop:conditional-open-set", "passed": not fails,
            "failures": fails[:3], "n_bounds_checked": n_checked}


# ---------------------------------------------------------------- check 9
def check_threshold_stability(n_trials=1000, L=12, eps=0.3, eta=0.05,
                              seed=2029):
    """Appendix threshold-stability: when every distance clears the threshold
    by more than eta, perturbations within eta never change the pair set."""
    rng = np.random.default_rng(seed)
    P = n_pairs(L)
    fails = 0
    for _ in range(n_trials):
        D = rng.random(P)
        D = np.where(np.abs(D - eps) <= eta,
                     eps + np.sign(D - eps + 1e-12) * (eta + rng.random(P) * 0.1),
                     D)
        D = np.clip(D, 0, 1)
        Dh = np.clip(D + rng.uniform(-eta, eta, size=P), 0, 1)
        if not np.array_equal(D > eps, Dh > eps):
            fails += 1
    return {"name": "threshold-stability", "passed": fails == 0,
            "n_trials": n_trials, "violations": fails}
