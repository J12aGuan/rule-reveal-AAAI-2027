"""
Algorithmic agents for the dual-track study. Free, deterministic, and specified
by the brief. These serve three purposes at once: they close the outside-family
shortfall in Track A, they are the entire Track B library for scheduling, and
they sit outside the linear family the exact objective inhabits.

Mechanism diversity is the design constraint, not agent count. Sweeping one
coefficient thirty times yields thirty agents from one mechanism, and
near-duplicates sharing a mechanism are separated by a single menu, so the count
target would be met while the diagnostic content is not. The families below are
distinct in how they fail:

  greedy         myopic, never revisits, fails on complementarity and on
                 capacity interactions
  penalized      greedy on a risk-adjusted score, fails by misweighting rather
                 than by myopia
  knapsack DP    optimizes a discretized relaxation, so failures track the
                 discretization and ignore pairwise bonuses entirely
  budgeted search partial branch and bound, fails by running out of nodes on
                 exactly the menus where search matters
  satisficer     stops at the first acceptable option, fails by stopping early
                 rather than by choosing wrongly

Tie rules are documented at every choice point: candidate ordering ties break by
the smaller element index, and the returned action maps through the canonical
enumeration, so a tie in the action space resolves to the smallest canonical
index exactly as elsewhere in the pipeline.
"""

from __future__ import annotations

import numpy as np


class AlgorithmicAgent:
    """Constructive policy. Builds an action, then maps it to its canonical index.

    Canonicalization is guarded: a constructed action that is not in the
    enumerated feasible set is repaired by dropping its last element until it
    is, and the repair is counted, never silent. With integer costs and exact
    capacities on the frozen banks the counter should stay at zero; a nonzero
    count is a bug signal, not noise."""

    repair_count = 0

    def __init__(self, name, family, domain, rule, param=None):
        self.name, self.family = name, family
        self.domain, self.rule, self.param = domain, rule, param

    @classmethod
    def _canon(cls, tup, action_index, ordered=False):
        t = tuple(tup)
        while t and t not in action_index:
            cls.repair_count += 1
            t = t[:-1]
        return action_index.get(t, action_index[()] if () in action_index else 0)

    # ---------------------------------------------------------------- subset
    def _subset(self, raw, action_index):
        idx = raw["item_index"].astype(int)
        rew, cost, risk = raw["reward"], raw["cost"], raw["risk"]
        cap, kmax = float(raw["capacity"]), int(raw["max_selected"])
        lam = float(raw.get("risk_coefficient", 36.0))

        if self.rule == "greedy_reward":
            key = rew
        elif self.rule == "greedy_ratio":
            key = rew / np.maximum(cost, 1e-9)
        elif self.rule == "penalized":
            key = rew - self.param * risk
        elif self.rule == "penalized_ratio":
            key = (rew - self.param * risk) / np.maximum(cost, 1e-9)
        elif self.rule == "knapsack_dp":
            return self._knapsack(idx, rew - lam * risk, cost, cap, kmax,
                                  self.param, action_index)
        elif self.rule == "dp_riskmis":
            return self._knapsack(idx, rew - self.param * lam * risk, cost, cap,
                                  kmax, 5, action_index)
        elif self.rule == "budgeted_search":
            return self._search(idx, rew, cost, risk, lam, cap, kmax,
                                self.param, action_index)
        elif self.rule == "satisficer":
            # take items in listed order while each clears a value threshold
            chosen, spent = [], 0.0
            for p in range(len(idx)):
                if len(chosen) >= kmax:
                    break
                if rew[p] - lam * risk[p] >= self.param and spent + cost[p] <= cap + 1e-9:
                    chosen.append(int(idx[p])); spent += cost[p]
            return self._canon(sorted(chosen), action_index)
        else:
            raise ValueError(self.rule)

        order = np.argsort(-key, kind="stable")   # ties -> smaller index first
        chosen, spent = [], 0.0
        for p in order:
            if len(chosen) >= kmax:
                break
            if spent + cost[p] <= cap + 1e-9:
                chosen.append(int(idx[p])); spent += cost[p]
        return self._canon(sorted(chosen), action_index)

    def _knapsack(self, idx, value, cost, cap, kmax, precision, action_index):
        """DP on a discretized capacity axis. Ignores pairwise bonuses, which is
        the mechanism: it optimizes a relaxation of the true objective."""
        scale = precision
        W = int(np.floor(cap * scale))
        w = np.maximum(np.round(cost * scale).astype(int), 1)
        n = len(idx)
        best = {(0, 0): (0.0, ())}
        for i in range(n):
            nxt = dict(best)
            for (used, k), (val, sel) in best.items():
                if k >= kmax or used + w[i] > W:
                    continue
                key = (used + w[i], k + 1)
                cand = (val + value[i], sel + (i,))
                if key not in nxt or cand[0] > nxt[key][0] + 1e-12:
                    nxt[key] = cand
            best = nxt
        val, sel = max(best.values(), key=lambda t: (t[0], [-x for x in t[1]]))
        return self._canon(sorted(int(idx[i]) for i in sel), action_index)

    def _search(self, idx, rew, cost, risk, lam, cap, kmax, node_budget, action_index):
        """Depth-first branch and bound with a hard node budget. Fails by
        exhausting nodes on the menus where search actually matters."""
        n = len(idx)
        order = np.argsort(-(rew - lam * risk), kind="stable")
        best = (float("-inf"), ())
        nodes = [0]

        def rec(pos, chosen, spent, val):
            nonlocal best
            if nodes[0] >= node_budget:
                return
            nodes[0] += 1
            if val > best[0] + 1e-12:
                best = (val, tuple(chosen))
            if pos >= n or len(chosen) >= kmax:
                return
            for j in range(pos, n):
                p = order[j]
                if spent + cost[p] <= cap + 1e-9:
                    rec(j + 1, chosen + [int(idx[p])],
                        spent + cost[p], val + rew[p] - lam * risk[p])
                if nodes[0] >= node_budget:
                    return

        rec(0, [], 0.0, 0.0)
        return self._canon(sorted(best[1]), action_index)

    # ------------------------------------------------------------ scheduling
    def _sched(self, raw, action_index):
        idx = raw["job_index"].astype(int)
        rew, pt = raw["reward"], raw["processing_time"]
        fam, dl, pen = raw["family_code"], raw["deadline"], raw["lateness_penalty"]
        cap = float(raw["time_capacity"])
        kmax = int(raw["max_selected_jobs"])
        st = float(raw["setup_switch_time"])

        if self.rule == "spt":
            key = -pt
        elif self.rule == "edd":
            key = -dl
        elif self.rule == "wspt":
            key = rew / np.maximum(pt, 1e-9)
        elif self.rule == "atc":
            # apparent tardiness cost with lookahead k; slack measured from zero
            k = self.param
            pbar = float(np.mean(pt))
            slack = np.maximum(dl - pt, 0.0)
            key = (rew * pen / np.maximum(pt, 1e-9)) * np.exp(-slack / (k * pbar))
        elif self.rule == "family_batch":
            key = -(fam * 1000.0) - dl
        elif self.rule == "budgeted_search":
            return self._sched_search(idx, rew, pt, fam, dl, pen, cap, kmax, st,
                                      self.param, action_index)
        else:
            raise ValueError(self.rule)

        order = np.argsort(-key, kind="stable")
        seq, t, last = [], 0.0, None
        for p in order:
            if len(seq) >= kmax:
                break
            add = (st if (last is not None and fam[p] != last) else 0.0) + pt[p]
            if t + add <= cap + 1e-9:
                seq.append(int(idx[p])); t += add; last = fam[p]
        return self._canon(seq, action_index, ordered=True)

    def _sched_search(self, idx, rew, pt, fam, dl, pen, cap, kmax, st,
                      node_budget, action_index):
        n = len(idx)
        best = (float("-inf"), ())
        nodes = [0]

        def rec(seq, t, last, val):
            nonlocal best
            if nodes[0] >= node_budget:
                return
            nodes[0] += 1
            if val > best[0] + 1e-12:
                best = (val, tuple(seq))
            if len(seq) >= kmax:
                return
            for p in range(n):
                if int(idx[p]) in seq:
                    continue
                add = (st if (last is not None and fam[p] != last) else 0.0) + pt[p]
                if t + add > cap + 1e-9:
                    continue
                comp = t + add
                late = max(0.0, comp - dl[p]) * pen[p]
                rec(seq + [int(idx[p])], comp, fam[p], val + rew[p] - late)
                if nodes[0] >= node_budget:
                    return

        rec([], 0.0, None, 0.0)
        return self._canon(best[1], action_index, ordered=True)

    def act(self, feats, aux, raw, action_index):
        return (self._subset(raw, action_index) if self.domain == "subset"
                else self._sched(raw, action_index))


def build_algorithmic(domain: str):
    """Returns the algorithmic library for a domain, grouped by mechanism."""
    A = []
    if domain == "subset":
        A.append(AlgorithmicAgent("alg_greedy_reward", "alg_greedy", domain, "greedy_reward"))
        A.append(AlgorithmicAgent("alg_greedy_ratio", "alg_greedy", domain, "greedy_ratio"))
        for lam in (0.0, 9.0, 18.0, 36.0, 72.0):
            A.append(AlgorithmicAgent(f"alg_pen{lam:g}", "alg_penalized", domain,
                                      "penalized", lam))
            A.append(AlgorithmicAgent(f"alg_penratio{lam:g}", "alg_penalized_ratio",
                                      domain, "penalized_ratio", lam))
        for tag, prec in (("exact", 5), ("coarse", 1)):
            A.append(AlgorithmicAgent(f"alg_dp_{tag}", "alg_knapsack_dp", domain,
                                      "knapsack_dp", prec))
        for tag, mult in (("blind", 0.0), ("half", 0.5), ("double", 2.0)):
            A.append(AlgorithmicAgent(f"alg_dp_risk_{tag}", "alg_dp_riskmis", domain,
                                      "dp_riskmis", mult))
        for nb in (1, 2, 3, 6):
            A.append(AlgorithmicAgent(f"alg_search{nb}", "alg_budgeted_search",
                                      domain, "budgeted_search", nb))
        for thr in (0.0, 5.0, 10.0):
            A.append(AlgorithmicAgent(f"alg_satis{thr:g}", "alg_satisficer", domain,
                                      "satisficer", thr))
    else:
        for r in ("spt", "edd", "wspt", "family_batch"):
            A.append(AlgorithmicAgent(f"alg_{r}", f"alg_{r}", domain, r))
        for k in (0.5, 1.0, 2.0, 4.0, 8.0):
            A.append(AlgorithmicAgent(f"alg_atc{k:g}", "alg_atc", domain, "atc", k))
        for nb in (5, 15, 50, 200, 800):
            A.append(AlgorithmicAgent(f"alg_search{nb}", "alg_budgeted_search",
                                      domain, "budgeted_search", nb))
    return A
