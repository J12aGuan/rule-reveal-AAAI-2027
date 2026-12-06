"""
Tasks N1 and N2: canonical evaluation and the export contract.

This module is the interface between the agent-evaluation side and the benchmark pipeline
(selection and experiments). Both sides import `validate_bank` so that a schema
violation fails in one place rather than two.

Naming note. The packet specifies four files (test_actions.npy,
deploy_actions.npy, test_regret.npy, deploy_regret.npy). The study has six
banks: two domains crossed with candidate, matched deployment, and shifted
deployment. Writing the four literal filenames therefore collides on the second
domain and cannot express the matched/shifted distinction that
fig:heldout requires. The layout below namespaces by domain and regime and
keeps the packet's array shapes unchanged.

    <output_dir>/<domain>/candidate/actions.npy         (L, M_test)
    <output_dir>/<domain>/candidate/regret.npy          (L, M_test)
    <output_dir>/<domain>/deploy_matched/actions.npy    (L, M_dep)
    <output_dir>/<domain>/deploy_matched/regret.npy     (L, M_dep)
    <output_dir>/<domain>/deploy_shifted/actions.npy    (L, M_dep)
    <output_dir>/<domain>/deploy_shifted/regret.npy     (L, M_dep)
    <output_dir>/<domain>/agents.jsonl
    <output_dir>/<domain>/metadata.json

Compatibility shim: `write_flat_aliases` also emits the four packet filenames
for the candidate and matched banks of a single domain, so any code already
written against the literal names keeps running.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Callable, Hashable, Sequence

import numpy as np


# ------------------------------------------------------------------ N1
class ActionCodec:
    """
    Canonical action IDs.

    Action identity is only ever compared within a menu (the objective asks
    whether a_i(m) != a_j(m)), so IDs are per-menu indices into a canonical
    ordering of the feasible set. Sorting makes the ID a deterministic function
    of the action content, independent of agent order, evaluation order, and
    dict iteration order.

    Actions are canonicalised as sorted tuples. A subset {3,1} and a schedule
    (3,1) are different objects: pass ordered=True for domains where order is
    part of the action, which is the batching case in the paper.
    """

    def __init__(self, feasible: Sequence[Hashable], ordered: bool = False):
        self.ordered = ordered
        canon = [self.canonical(a, ordered) for a in feasible]
        if len(set(canon)) != len(canon):
            raise ValueError("feasible action set contains duplicates after "
                             "canonicalisation")
        self._order = sorted(set(canon), key=lambda t: (len(t), t))
        self._id = {a: k for k, a in enumerate(self._order)}

    @staticmethod
    def canonical(action: Hashable, ordered: bool = False) -> tuple:
        if isinstance(action, (set, frozenset)):
            return tuple(sorted(action))
        if isinstance(action, (list, tuple, np.ndarray)):
            t = tuple(int(x) for x in action)
            return t if ordered else tuple(sorted(t))
        return (action,)

    def encode(self, action: Hashable) -> int:
        key = self.canonical(action, self.ordered)
        if key not in self._id:
            raise KeyError(f"action {key} is not in the feasible set")
        return self._id[key]

    def decode(self, action_id: int) -> tuple:
        return self._order[action_id]

    def fingerprint(self) -> str:
        """Stable hash of the codebook, stored in metadata for auditing."""
        return hashlib.sha256(repr(self._order).encode()).hexdigest()[:16]

    def __len__(self) -> int:
        return len(self._order)


def evaluate_agent(agent: Callable, menu: dict, codec: ActionCodec) -> int:
    """
    N1. Returns the canonical action ID chosen by `agent` on `menu`.

    The agent returns an action, never a score. Ties inside the agent are the
    agent's business; ties in the exact evaluator are resolved in
    compute_exact_regret by the documented rule.
    """
    return codec.encode(agent(menu))


def compute_exact_regret(menu: dict, action_id: int, codec: ActionCodec,
                         exact_utility: Callable[[dict, tuple], float],
                         normalize: str = "menu_range") -> float:
    """
    N1. Exact oracle-relative regret, computed from the task utility only. The
    agent's internal score never enters, which is what makes the score-gap
    proposition testable rather than assumed.

    normalize:
      "menu_range" divides by (best - worst) so regret lies in [0, 1] and eps
      is comparable across menus. Degenerate menus (best == worst) return 0.
      "none" returns the raw utility gap, which is only safe if the utility is
      already bounded in [0, 1].

    The choice is recorded in metadata: it changes the meaning of D_ij and of
    the eps threshold, so the two sides must use the same setting.
    """
    utils = np.array([exact_utility(menu, a) for a in codec._order], dtype=float)
    best, worst = float(utils.max()), float(utils.min())
    gap = best - float(utils[action_id])
    if normalize == "none":
        return float(gap)
    span = best - worst
    if span <= 1e-12:
        return 0.0
    return float(gap / span)


def oracle_action_id(menu: dict, codec: ActionCodec,
                     exact_utility: Callable[[dict, tuple], float]) -> int:
    """Deterministic oracle: highest utility, ties broken by smallest ID."""
    utils = np.array([exact_utility(menu, a) for a in codec._order], dtype=float)
    return int(np.flatnonzero(utils >= utils.max() - 1e-12)[0])


# ------------------------------------------------------------------ N2
def validate_bank(actions: np.ndarray, regret: np.ndarray, agent_prior: np.ndarray,
                  menu_weights: np.ndarray | None = None, name: str = "") -> dict:
    """
    Shared validator. the pipeline's validate_rule_reveal_data should call this so
    that both sides enforce identical rules.
    """
    errors = []
    if actions.shape != regret.shape:
        errors.append(f"{name}: shape mismatch {actions.shape} vs {regret.shape}")
    if actions.ndim != 2:
        errors.append(f"{name}: actions must be 2-D (L, M)")
    if not np.issubdtype(actions.dtype, np.integer):
        errors.append(f"{name}: action IDs must be integer, got {actions.dtype}")
    if actions.min(initial=0) < 0:
        errors.append(f"{name}: negative action ID")
    if regret.min(initial=0.0) < -1e-9 or regret.max(initial=0.0) > 1 + 1e-9:
        errors.append(f"{name}: regret outside [0,1] "
                      f"(min {regret.min():.4f}, max {regret.max():.4f})")
    if not np.isfinite(regret).all():
        errors.append(f"{name}: non-finite regret")
    L = actions.shape[0]
    if agent_prior.shape != (L,):
        errors.append(f"{name}: agent prior has shape {agent_prior.shape}, expected ({L},)")
    elif abs(agent_prior.sum() - 1.0) > 1e-9 or (agent_prior <= 0).any():
        errors.append(f"{name}: agent prior must be positive and sum to one")
    if menu_weights is not None:
        if menu_weights.shape != (actions.shape[1],):
            errors.append(f"{name}: menu weights have wrong length")
        elif abs(menu_weights.sum() - 1.0) > 1e-9:
            errors.append(f"{name}: menu weights must sum to one")

    # A menu on which every agent agrees carries no diagnostic value. Not an
    # error, but silent dead weight in the candidate bank, so report it.
    dead = int(sum(1 for m in range(actions.shape[1])
                   if len(set(actions[:, m].tolist())) == 1))
    # Duplicate agents are the reason a library can look large and diagnose
    # little; the paper's experiments section asks for this number.
    sigs = {}
    for i in range(L):
        sigs.setdefault(tuple(actions[i].tolist()), []).append(i)
    duplicates = {k: v for k, v in sigs.items() if len(v) > 1}

    return {"ok": not errors, "errors": errors,
            "n_agents": L, "n_menus": int(actions.shape[1]),
            "dead_menus": dead,
            "duplicate_policy_groups": len(duplicates),
            "duplicate_policy_rate": float(
                sum(len(v) for v in duplicates.values()) / max(L, 1))}


def export_agent_matrices(banks: dict, agents: list[dict], domain: str,
                          output_dir: str, metadata: dict | None = None) -> dict:
    """
    N2. `banks` maps regime name -> {"actions": (L,M) int, "regret": (L,M) float,
    "menu_ids": list, "menu_weights": optional}. Regimes are
    candidate / deploy_matched / deploy_shifted.
    """
    out = Path(output_dir) / domain
    out.mkdir(parents=True, exist_ok=True)
    prior = np.array([a["prior"] for a in agents], dtype=float)
    prior = prior / prior.sum()

    report = {}
    for regime, b in banks.items():
        d = out / regime
        d.mkdir(exist_ok=True)
        acts = np.asarray(b["actions"])
        reg = np.asarray(b["regret"], dtype=float)
        report[regime] = validate_bank(acts, reg, prior,
                                       b.get("menu_weights"), name=f"{domain}/{regime}")
        np.save(d / "actions.npy", acts)
        np.save(d / "regret.npy", reg)
        with open(d / "menu_ids.json", "w") as f:
            json.dump(list(b.get("menu_ids", range(acts.shape[1]))), f)

    with open(out / "agents.jsonl", "w") as f:
        for a in agents:
            f.write(json.dumps(a) + "\n")
    meta = {"domain": domain, "regimes": list(banks),
            "n_agents": len(agents), "agent_prior": prior.tolist(),
            "pair_enumeration": "i<j row-major",
            "regret_normalization": (metadata or {}).get("regret_normalization",
                                                         "menu_range"),
            "validation": report}
    meta.update(metadata or {})
    with open(out / "metadata.json", "w") as f:
        json.dump(meta, f, indent=2)
    return report


def write_flat_aliases(output_dir: str, domain: str,
                       deploy_regime: str = "deploy_matched") -> None:
    """Emit the four packet filenames for one domain, for backward compatibility."""
    src = Path(output_dir) / domain
    dst = Path(output_dir)
    np.save(dst / "test_actions.npy", np.load(src / "candidate" / "actions.npy"))
    np.save(dst / "test_regret.npy", np.load(src / "candidate" / "regret.npy"))
    np.save(dst / "deploy_actions.npy", np.load(src / deploy_regime / "actions.npy"))
    np.save(dst / "deploy_regret.npy", np.load(src / deploy_regime / "regret.npy"))


def export_from_config(config_path: str, output_dir: str) -> dict:
    """
    Packet-shaped entry point, N2. The config names the run root, the domains,
    and the menu depth; the heavy lifting stays in export_agent_matrices so both
    call paths produce identical files.
    """
    import json as _json
    from importlib import import_module
    cfg = _json.load(open(config_path))
    run = import_module("run_n3").run
    reports = {}
    for domain in cfg.get("domains", ["subset", "scheduling"]):
        run(domain, cfg.get("n_menus", 400), output_dir)
        reports[domain] = "exported"
    write_flat_aliases(output_dir, cfg.get("alias_domain", cfg.get("domains", ["subset"])[0]))
    return reports
