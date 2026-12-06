"""
N3: the production agent library.

Design target. The RuleReveal advantage over unweighted disagreement persists
only while consequential pairs remain uncovered. In the first pilot the window
closed at budget 8 because every expensive pair shared one mechanism and fell
together on a single menu. Three structures widen it, in increasing order of
importance:

  1. Weight continuum. Agents whose weight on one component sweeps a range have
     adjacent decision boundaries. Separating agent k from agent k+1 requires a
     menu whose optimal choice flips exactly between those two weights, so each
     adjacent pair needs its own menu. A continuum of length n therefore costs
     roughly n menus rather than one, and the deployment shift amplifies the
     differences it produces.
  2. Distinct mechanisms. Blindness to different components is exposed by menus
     with different structure, so mechanisms cannot be covered in bulk.
  3. Constructive heuristics. Greedy and dispatch rules are not linear in the
     objective's features at all, which is the misspecification the paper's own
     framing requires ("the exact loss may be nonlinear even when an agent uses
     a simpler learned score"), and they are the natural held-out family.

Agent interface: every agent maps (features, aux, raw) -> action index.
"""

from __future__ import annotations

import numpy as np


# ------------------------------------------------------------------ agents
class LinearAgent:
    """Scores actions with a weight vector over the objective's features."""

    def __init__(self, name, family, w, filter_rule=None):
        self.name, self.family, self.w = name, family, np.asarray(w, float)
        self.filter_rule = filter_rule

    def act(self, feats, aux, raw, action_index):
        s = feats @ self.w
        if self.filter_rule is not None:
            kind, th = self.filter_rule
            ok = (aux <= th + 1e-12) if kind == "max_le" else (aux >= th - 1e-12)
            if ok.any():
                s = np.where(ok, s, -np.inf)
        return int(np.argmax(s))


class LearnedAgent:
    """
    Small learned policy. A shallow network scores each feasible action from its
    feature vector and the agent takes the argmax. It is trained by regression on
    the exact utility of actions drawn from training menus, so its errors come
    from limited data, label noise, and capacity rather than from a hand-set
    weight. This is the agent class the paper's experiments section calls for and
    the only one that is not linear in the objective's features by construction.
    """

    def __init__(self, name, family, net, feature_mask=None):
        self.name, self.family, self.net = name, family, net
        self.feature_mask = feature_mask

    def act(self, feats, aux, raw, action_index):
        x = feats if self.feature_mask is None else feats * self.feature_mask
        return int(np.argmax(self.net.predict(x)))


class HeuristicAgent:
    """
    Constructive policy. Builds an action item by item from a priority rule,
    then maps it to its canonical index. Not expressible as a linear score on
    the objective's features, which is the point.
    """

    def __init__(self, name, family, domain, rule):
        self.name, self.family, self.domain, self.rule = name, family, domain, rule

    def _subset(self, raw, cap, kmax):
        idx = raw["item_index"]; rew = raw["reward"]; cost = raw["cost"]; risk = raw["risk"]
        if self.rule == "reward":
            key = rew
        elif self.rule == "ratio":
            key = rew / np.maximum(cost, 1e-9)
        elif self.rule == "risk_adjusted":
            key = rew - 8.0 * risk
        elif self.rule == "cheapest":
            key = -cost
        elif self.rule == "lowrisk_fill":
            key = -risk
        elif self.rule == "risk_ratio":
            key = rew / np.maximum(risk, 1e-3)
        else:
            raise ValueError(self.rule)
        order = np.argsort(-key, kind="stable")
        chosen, spent = [], 0.0
        for p in order:
            if len(chosen) >= kmax:
                break
            if spent + cost[p] <= cap + 1e-9:
                chosen.append(int(idx[p])); spent += cost[p]
        return tuple(sorted(chosen))

    def _sched(self, raw, cap, kmax, st):
        idx = raw["job_index"]; rew = raw["reward"]; pt = raw["processing_time"]
        fam = raw["family_code"]; dl = raw["deadline"]; pen = raw["lateness_penalty"]
        if self.rule == "edd":
            key = -dl
        elif self.rule == "spt":
            key = -pt
        elif self.rule == "reward":
            key = rew
        elif self.rule == "reward_density":
            key = rew / np.maximum(pt, 1e-9)
        elif self.rule == "weighted_edd":
            key = -dl * 1.0 + pen * 0.5
        elif self.rule == "slack":
            key = -(dl - pt)
        elif self.rule == "wspt":
            key = (rew * pen) / np.maximum(pt, 1e-9)
        elif self.rule == "family_batch":
            key = -fam * 1000.0 - dl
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
        return tuple(seq)

    def act(self, feats, aux, raw, action_index):
        if self.domain == "subset":
            a = self._subset(raw, raw["capacity"], raw["max_selected"])
        else:
            a = self._sched(raw, raw["time_capacity"], raw["max_selected_jobs"],
                            raw["setup_switch_time"])
        return action_index.get(a, 0)   # empty action is index 0 by construction


# ------------------------------------------------------------------ library
def build_library(w_true: np.ndarray, domain: str, seed: int = 2027,
                  include_heldout: bool = True, heldout_seeds_per_family: int = 2):
    """
    Returns (design, heldout_in_family, heldout_out_of_library).

    Two held-out sets, because they answer different questions. Seeds withheld
    from families that also appear in the design library make family
    identification well posed, which it is not when every held-out agent belongs
    to a family the library has never seen. Heuristics withheld entirely test
    regret prediction for behaviour outside the linear family, where the paper
    claims no guarantee.
    """
    rng = np.random.default_rng(seed)
    A, HS = [], []

    def dupes(name, family, w, k, filt=None, sd=0.02):
        for i in range(k + heldout_seeds_per_family):
            wi = w.copy() if i == 0 else w * (1 + sd * rng.standard_normal(len(w)))
            ag = LinearAgent(f"{name}.s{i}", family, wi, filt)
            (A if i < k else HS).append(ag)

    # 1. weight continuum on each component: adjacent boundaries need distinct menus
    for c in range(4):
        for frac in (0.0, 0.15, 0.3, 0.45, 0.6, 0.75, 0.9, 1.15, 1.4, 1.8):
            if abs(frac - 1.0) < 1e-9:
                continue
            w = w_true.copy(); w[c] = w_true[c] * frac
            dupes(f"c{c}x{frac}", f"continuum_c{c}", w, 2)

    # 2. distinct mechanisms
    dupes("true", "true", w_true, 3)
    # Sign-error agents are deliberately excluded. An agent that maximises risk
    # or lateness is not a plausible trained policy, and its pairs are both the
    # costliest and the easiest to separate, which flatters any method.
    for c in range(4):
        w = w_true.copy(); w[c] = 0.0
        dupes(f"blind{c}", f"blind_c{c}", w, 3)
    w = w_true.copy(); w[1] = 0.0; w[3] = 0.0
    dupes("interaction_blind", "interaction_blind", w, 3)

    # 3. latent threshold agents: rare on candidate, active after the shift.
    #    The looser trigger is separated by no candidate menu at all and
    #    demonstrates the uncovered-pair certificate in Corollary 2.
    if domain == "subset":
        for th in (0.30, 0.32, 0.34, 0.355, 0.37, 0.38, 0.39, 0.395, 0.40):
            dupes(f"riskcap{th}", f"latent_cap_{th}", w_true, 2, filt=("max_le", th))
    else:
        for th in (4.5, 5.0, 5.5, 6.0, 6.5, 7.0, 7.5, 8.0, 9.0):
            dupes(f"dlfloor{th}", f"latent_floor_{th}", w_true, 2, filt=("min_ge", th))

    H = []
    if include_heldout:
        rules = (["reward", "ratio", "risk_adjusted", "cheapest"] if domain == "subset"
                 else ["edd", "spt", "reward", "reward_density", "weighted_edd"])
        for r in rules:
            H.append(HeuristicAgent(f"heur_{r}", f"heuristic_{r}", domain, r))
    return A, HS, H


def train_learned_agents(train_menus, w_true, n_per_regime=2, seed=2027):
    """
    Fits shallow networks under varied training regimes so that policies with
    similar average scores have different failure patterns, which is what
    sec:experiments asks the library to contain.
    """
    from sklearn.neural_network import MLPRegressor
    rng = np.random.default_rng(seed)
    X = np.vstack([b["F"] for b in train_menus])
    y = np.concatenate([b["F"] @ w_true for b in train_menus])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    agents = []
    regimes = [("full", 1.0, 0.0, (16,)), ("small_data", 0.15, 0.0, (16,)),
               ("noisy", 1.0, 0.35, (16,)), ("tiny_net", 1.0, 0.0, (4,))]
    for tag, frac, noise, hidden in regimes:
        for k in range(n_per_regime):
            idx = rng.choice(len(X), max(50, int(frac * len(X))), replace=False)
            yy = y[idx] + noise * y.std() * rng.standard_normal(len(idx))
            net = MLPRegressor(hidden_layer_sizes=hidden, max_iter=300,
                               random_state=int(rng.integers(1e6)))
            net.fit((X[idx] - mu) / sd, yy)

            class _Wrap:
                def __init__(self, net, mu, sd):
                    self.net, self.mu, self.sd = net, mu, sd

                def predict(self, F):
                    return self.net.predict((F - self.mu) / self.sd)

            agents.append(LearnedAgent(f"mlp_{tag}.s{k}", f"learned_{tag}",
                                       _Wrap(net, mu, sd)))
    return agents
