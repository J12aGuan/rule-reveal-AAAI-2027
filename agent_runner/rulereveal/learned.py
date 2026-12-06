"""
Learned-agent library v2, per the senior author's ruling: the principal library holds actual
learned policies varied along four axes, with one full architecture and one
full training regime withheld from benchmark construction.

Axes:
  objective      which utility the policy was trained to imitate: the true
                 weights, a component-blind variant, or a half-weighted variant.
                 This is where interpretable failure modes re-enter: a policy
                 trained toward a lateness-blind objective learns that blindness.
  architecture   ridge (linear), small MLP, wide MLP, and gradient-boosted
                 trees. HistGB is withheld entirely: no boosted-tree policy of
                 any objective or regime appears in the reference library.
  data regime    full data, 15 percent of the data, 35 percent label noise,
                 and train-time feature dropout (one input zeroed during
                 training). Feature dropout is withheld entirely.
  seed           controls data subsampling, noise, and initialization.

Policies score every feasible action of a menu from its feature vector and take
the argmax; ties resolve to the smallest action index, matching the rest of the
pipeline.
"""

from __future__ import annotations

import numpy as np

ARCHS_REFERENCE = ("ridge", "mlp_small", "mlp_wide")
ARCH_HELDOUT = "histgb"
REGIMES_REFERENCE = ("full", "tiny_data", "undertrained")
REGIME_HELDOUT = "feature_dropout"


class LearnedPolicy:
    def __init__(self, name, family, model, mu, sd, train_mask=None):
        self.name, self.family = name, family
        self.model, self.mu, self.sd = model, mu, sd
        self.train_mask = train_mask   # applied at train time only

    def act(self, feats, aux, raw, action_index):
        s = self.model.predict((feats - self.mu) / self.sd)
        return int(np.argmax(s))


def _objectives(w_true: np.ndarray) -> dict[str, np.ndarray]:
    """Objectives exclude reward-blindness: a policy trained to ignore reward
    entirely is the learned analogue of a sign-error agent, implausible and both
    catastrophic and trivially separable. Blindness to each penalty component
    and misweighted tradeoffs are the plausible failure modes."""
    out = {"true": w_true.copy()}
    for c in range(1, len(w_true)):
        w = w_true.copy(); w[c] = 0.0
        out[f"blind_c{c}"] = w
    for c, f, tag in ((2, 0.5, "half_c2"), (2, 2.0, "double_c2"), (3, 0.4, "half_c3")):
        w = w_true.copy(); w[c] *= f
        out[tag] = w
    return out


def _make_model(arch: str, seed: int, undertrained: bool = False):
    from sklearn.linear_model import Ridge
    from sklearn.neural_network import MLPRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor
    if arch == "ridge":
        return Ridge(alpha=500.0 if undertrained else 1.0)
    it = 25 if undertrained else 400
    if arch == "mlp_small":
        return MLPRegressor(hidden_layer_sizes=(8,), max_iter=it, random_state=seed)
    if arch == "mlp_wide":
        return MLPRegressor(hidden_layer_sizes=(32,), max_iter=it, random_state=seed)
    if arch == "histgb":
        return HistGradientBoostingRegressor(
            max_iter=15 if undertrained else 120, random_state=seed)
    raise ValueError(arch)


def _fit_one(X, mu, sd, y_obj, arch, regime, seed):
    rng = np.random.default_rng(seed)
    Xt, yt, mask = X, y_obj, None
    if regime == "tiny_data":
        idx = rng.choice(len(X), 30, replace=False)
        Xt, yt = X[idx], y_obj[idx]
    elif regime == "noisy":
        yt = y_obj + 1.0 * y_obj.std() * rng.standard_normal(len(y_obj))
    elif regime == "feature_dropout":
        mask = np.ones(X.shape[1]); mask[rng.integers(X.shape[1])] = 0.0
        Xt = X * mask
    m = _make_model(arch, int(rng.integers(1e6)),
                    undertrained=(regime == "undertrained"))
    m.fit((Xt - mu) / sd, yt)
    return m, mask


def build_learned_blocks(train_menus, w_true, seeds=(0, 1), base_seed=2027):
    """
    Returns four blocks:
      reference        objectives x ARCHS_REFERENCE x REGIMES_REFERENCE, seed 0
      heldout_seed     the same cells at seed 1 (in-family generalization)
      heldout_arch     HistGB across all objectives, full regime
      heldout_regime   feature dropout across reference architectures, two objectives
    """
    X = np.vstack([b["F"] for b in train_menus])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    objs = _objectives(np.asarray(w_true, float))

    def make(obj, arch, regime, seed, tag):
        y = X @ objs[obj]
        m, mask = _fit_one(X, mu, sd, y, arch, regime,
                           base_seed + 7919 * seed + hash((obj, arch, regime)) % 10007)
        fam = f"learned_{obj}_{arch}_{regime}"
        return LearnedPolicy(f"{fam}.s{seed}{tag}", fam, m, mu, sd, mask)

    reference, heldout_seed = [], []
    for obj in objs:
        for arch in ARCHS_REFERENCE:
            for regime in REGIMES_REFERENCE:
                reference.append(make(obj, arch, regime, seeds[0], ""))
    # in-family seed holdout: one extra seed for a representative sub-grid
    for obj in ("true", "blind_c1", "blind_c2"):
        for arch in ARCHS_REFERENCE:
            for regime in REGIMES_REFERENCE:
                heldout_seed.append(make(obj, arch, regime, seeds[1], ""))

    heldout_arch = [make(obj, ARCH_HELDOUT, "full", seeds[0], "")
                    for obj in objs]
    heldout_regime = [make(obj, arch, REGIME_HELDOUT, seeds[0], "")
                      for obj in ("true", "blind_c2")
                      for arch in ARCHS_REFERENCE]
    return {"reference": reference, "heldout_seed": heldout_seed,
            "heldout_arch": heldout_arch, "heldout_regime": heldout_regime}
