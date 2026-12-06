"""
Task N4: exact small-instance benchmark for the RuleReveal objective.

Objective (paper eq. diagnostic-objective):
    F(S) = sum_{q} w_q * 1{ exists m in S : menu m separates pair q }

Inputs follow the pipeline's J2 contract:
    coverage      list[int], one bitset per candidate menu; bit q set iff menu
                  separates pair q. Pair index q enumerates i<j in row-major
                  order (see pair_index).
    pair_weights  np.ndarray, shape (P,), nonnegative.
    budget        int, maximum number of selected menus.

Tie rule (documented, deterministic, shared with the greedy implementation):
    prefer higher objective, then fewer menus, then lexicographically smaller
    tuple of menu indices.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np


def pair_index(L: int) -> dict[tuple[int, int], int]:
    """Canonical i<j pair enumeration, row-major. Shared by every module."""
    idx, q = {}, 0
    for i in range(L):
        for j in range(i + 1, L):
            idx[(i, j)] = q
            q += 1
    return idx


def n_pairs(L: int) -> int:
    return L * (L - 1) // 2


def coverage_from_actions(actions: np.ndarray) -> list[int]:
    """
    actions: (L, M) integer array of canonical action IDs.
    Returns one bitset per menu over the i<j pair enumeration.

    Reference implementation. the pipeline's build_menu_coverage must agree with
    this on every input; test_coverage_agreement checks that.
    """
    L, M = actions.shape
    out = []
    for m in range(M):
        bits, q = 0, 0
        col = actions[:, m]
        for i in range(L):
            for j in range(i + 1, L):
                if col[i] != col[j]:
                    bits |= 1 << q
                q += 1
        out.append(bits)
    return out


def objective(selected: tuple[int, ...], coverage: list[int],
              pair_weights: np.ndarray) -> float:
    covered = 0
    for m in selected:
        covered |= coverage[m]
    if covered == 0:
        return 0.0
    total = 0.0
    q = 0
    bits = covered
    while bits:
        if bits & 1:
            total += float(pair_weights[q])
        bits >>= 1
        q += 1
    return total


def exact_rulereveal_bruteforce(coverage: list[int], pair_weights: np.ndarray,
                                budget: int) -> dict:
    """Exhaustive search over all subsets of size at most `budget`."""
    M = len(coverage)
    budget = min(budget, M)
    best = {"selected": (), "objective": 0.0, "size": 0}
    n_eval = 1  # the empty set
    for k in range(1, budget + 1):
        for S in combinations(range(M), k):
            n_eval += 1
            val = objective(S, coverage, pair_weights)
            if val > best["objective"] + 1e-12:
                best = {"selected": S, "objective": val, "size": k}
            elif abs(val - best["objective"]) <= 1e-12:
                # tie rule: fewer menus, then lexicographically smaller
                if k < best["size"] or (k == best["size"] and S < best["selected"]):
                    best = {"selected": S, "objective": val, "size": k}
    covered = 0
    for m in best["selected"]:
        covered |= coverage[m]
    return {
        "selected": list(best["selected"]),
        "objective": best["objective"],
        "covered_bitset": covered,
        "n_subsets_evaluated": n_eval,
        "method": "bruteforce",
        "optimal": True,
    }


def exact_rulereveal_mip(coverage: list[int], pair_weights: np.ndarray,
                         budget: int) -> dict:
    """
    Integer program from the paper (eq. exact-ip), solved with HiGHS.

        max  sum_q w_q y_q
        s.t. y_q <= sum_m c_qm x_m   for all q
             sum_m x_m <= B
             x, y binary

    Pairs with zero weight are dropped: they cannot change the optimum and
    they dominate the constraint count on sparse instances.
    """
    # scipy is needed only by this MILP solver; imported lazily so the
    # deterministic evaluation/export paths run on machines without scipy.
    from scipy.optimize import milp, LinearConstraint, Bounds
    from scipy.sparse import lil_matrix

    M = len(coverage)
    P = len(pair_weights)
    active = [q for q in range(P) if pair_weights[q] > 0]
    if not active or M == 0 or budget <= 0:
        return {"selected": [], "objective": 0.0, "covered_bitset": 0,
                "method": "mip", "optimal": True, "status": "trivial"}

    nA = len(active)
    nvar = M + nA
    c = np.zeros(nvar)
    for k, q in enumerate(active):
        c[M + k] = -float(pair_weights[q])  # milp minimizes

    A = lil_matrix((nA + 1, nvar))
    lb = np.full(nA + 1, -np.inf)
    ub = np.zeros(nA + 1)
    for k, q in enumerate(active):
        A[k, M + k] = 1.0
        for m in range(M):
            if (coverage[m] >> q) & 1:
                A[k, m] = -1.0
    A[nA, :M] = 1.0
    lb[nA], ub[nA] = -np.inf, float(budget)

    res = milp(
        c=c,
        constraints=LinearConstraint(A.tocsr(), lb, ub),
        integrality=np.ones(nvar),
        bounds=Bounds(np.zeros(nvar), np.ones(nvar)),
    )
    if not res.success:
        raise RuntimeError(f"MIP failed: {res.message}")

    x = np.round(res.x[:M]).astype(int)
    selected = [m for m in range(M) if x[m] == 1]
    # Recompute the objective from the selection rather than trusting res.fun,
    # so that a solver bug cannot silently pass the agreement test.
    val = objective(tuple(selected), coverage, pair_weights)
    covered = 0
    for m in selected:
        covered |= coverage[m]
    return {
        "selected": selected,
        "objective": val,
        "covered_bitset": covered,
        "mip_bound": -float(res.fun),
        "method": "mip",
        "optimal": True,
        "status": res.message,
    }


def greedy_rulereveal(coverage: list[int], pair_weights: np.ndarray,
                      budget: int) -> dict:
    """
    Reference greedy, used only to measure the exact-optimum gap for
    tab:exact-runtime. the pipeline's rulereveal_greedy must match this.
    Tie rule: smaller menu index.
    """
    M = len(coverage)
    selected, covered = [], 0
    for _ in range(min(budget, M)):
        best_gain, best_m = 0.0, None
        for m in range(M):
            if m in selected:
                continue
            new = coverage[m] & ~covered
            if new == 0:
                continue
            gain, q, bits = 0.0, 0, new
            while bits:
                if bits & 1:
                    gain += float(pair_weights[q])
                bits >>= 1
                q += 1
            if gain > best_gain + 1e-12:
                best_gain, best_m = gain, m
        if best_m is None:
            break
        selected.append(best_m)
        covered |= coverage[best_m]
    return {
        "selected": selected,
        "objective": objective(tuple(selected), coverage, pair_weights),
        "covered_bitset": covered,
        "method": "greedy",
        "optimal": False,
    }
