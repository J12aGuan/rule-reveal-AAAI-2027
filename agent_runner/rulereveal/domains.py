"""
N1 for the real menu banks. Enumerates the feasible action set of each menu,
computes a feature vector per action, and derives exact utility and normalized
regret from the objective in RuleReveal_Menu_Bank_Design.

Design decisions taken from the bank design document, not invented here:
  regret = (best - selected) / (best - worst), 0 when all feasible actions tie.
  Subset:     at most 3 items, total cost <= capacity, empty subset feasible.
  Scheduling: at most 4 jobs, ordered, processing + setup-switch time <= capacity,
              empty schedule feasible.

Two readings the document leaves open, flagged for the benchmark pipeline rather than assumed
silently:
  (a) "total_completion_time" is implemented as the sum of per-job completion
      times (flow time), not the makespan. Makespan would make every ordering of
      the same job set nearly equivalent and would collapse most of the action
      space.
  (b) The first scheduled job incurs no setup switch; switches count only
      transitions between consecutive jobs.

Feature order is fixed and shared by the exact objective and every linear agent:
  subset      (total_reward, total_bonus, total_risk, total_overlap)
  scheduling  (total_reward, total_lateness_cost, n_switches, total_completion)
True weights place the exact objective inside the same linear family, so an
agent differs from the objective only through its weights.
"""

from __future__ import annotations

from itertools import combinations, permutations
from pathlib import Path

import numpy as np
import pandas as pd

SUBSET_FEATURES = ("total_reward", "total_bonus", "total_risk", "total_overlap")
SCHED_FEATURES = ("total_reward", "total_lateness_cost", "n_switches",
                  "total_completion")


def subset_true_weights(menu_row) -> np.ndarray:
    return np.array([1.0, 1.0, -float(menu_row["risk_coefficient"]),
                     -float(menu_row["category_overlap_penalty"])])


def sched_true_weights(menu_row) -> np.ndarray:
    return np.array([1.0, -1.0, -float(menu_row["setup_switch_penalty"]),
                     -float(menu_row["completion_time_coefficient"])])


def enumerate_subset_menu(menu_row, items: pd.DataFrame,
                          comps: pd.DataFrame) -> tuple[list[tuple], np.ndarray]:
    """Returns (actions, features (A,4)). Actions are sorted item-index tuples."""
    idx = items["item_index"].to_numpy()
    reward = items["reward"].to_numpy(float)
    cost = items["cost"].to_numpy(float)
    risk = items["risk"].to_numpy(float)
    cat = pd.factorize(items["category"].to_numpy())[0]
    pos = {int(v): k for k, v in enumerate(idx)}

    bonus = {}
    if len(comps):
        id_to_index = dict(zip(items["item_id"], items["item_index"]))
        for _, r in comps.iterrows():
            a, b = int(id_to_index[r["item_id_1"]]), int(id_to_index[r["item_id_2"]])
            bonus[(min(a, b), max(a, b))] = float(r["bonus"])

    cap = float(menu_row["capacity"])
    kmax = int(menu_row["max_selected"])
    actions, feats = [], []
    n = len(idx)
    for k in range(0, kmax + 1):
        for combo in combinations(range(n), k):
            if cost[list(combo)].sum() > cap + 1e-9:
                continue
            sel = tuple(sorted(int(idx[c]) for c in combo))
            tr = float(reward[list(combo)].sum())
            tk = float(risk[list(combo)].sum())
            tb = 0.0
            for a, b in combinations(sel, 2):
                tb += bonus.get((min(a, b), max(a, b)), 0.0)
            counts = np.bincount(cat[list(combo)], minlength=cat.max() + 1) if combo else np.zeros(1)
            ov = float(np.maximum(counts - 1, 0).sum())
            actions.append(sel)
            feats.append((tr, tb, tk, ov))
    return actions, np.array(feats, dtype=float)


def enumerate_sched_menu(menu_row, jobs: pd.DataFrame) -> tuple[list[tuple], np.ndarray]:
    """Returns (actions, features (A,4)). Actions are ordered job-index tuples."""
    idx = jobs["job_index"].to_numpy()
    reward = jobs["reward"].to_numpy(float)
    ptime = jobs["processing_time"].to_numpy(float)
    fam = pd.factorize(jobs["setup_family"].to_numpy())[0]
    dead = jobs["deadline"].to_numpy(float)
    pen = jobs["lateness_penalty"].to_numpy(float)

    cap = float(menu_row["time_capacity"])
    kmax = int(menu_row["max_selected_jobs"])
    st = float(menu_row["setup_switch_time"])
    n = len(idx)

    actions, feats = [], []
    for k in range(0, kmax + 1):
        for perm in permutations(range(n), k):
            t = 0.0
            switches = 0
            total_completion = 0.0
            lateness_cost = 0.0
            total_reward = 0.0
            feasible = True
            for pos, j in enumerate(perm):
                if pos > 0 and fam[j] != fam[perm[pos - 1]]:
                    t += st
                    switches += 1
                t += ptime[j]
                if t > cap + 1e-9:
                    feasible = False
                    break
                total_completion += t
                total_reward += reward[j]
                lateness_cost += max(0.0, t - dead[j]) * pen[j]
            if not feasible:
                continue
            actions.append(tuple(int(idx[j]) for j in perm))
            feats.append((total_reward, lateness_cost, float(switches), total_completion))
    return actions, np.array(feats, dtype=float)


def load_bank(root: str, bank: str, domain: str, n_menus: int | None = None):
    """Yields (menu_id, actions, features, true_weights) for each menu."""
    base = Path(root) / bank / domain
    menus = pd.read_csv(base / "menus.csv")
    if n_menus:
        menus = menus.iloc[:n_menus]
    keep = set(menus["menu_id"])
    if domain == "subset":
        items = pd.read_csv(base / "items.csv")
        comps = pd.read_csv(base / "complementarities.csv")
        items = items[items["menu_id"].isin(keep)]
        comps = comps[comps["menu_id"].isin(keep)]
        gi = dict(tuple(items.groupby("menu_id")))
        gc = dict(tuple(comps.groupby("menu_id")))
        for _, row in menus.iterrows():
            mid = row["menu_id"]
            a, f = enumerate_subset_menu(row, gi[mid],
                                         gc.get(mid, comps.iloc[:0]))
            yield mid, a, f, subset_true_weights(row)
    else:
        jobs = pd.read_csv(base / "jobs.csv")
        jobs = jobs[jobs["menu_id"].isin(keep)]
        gj = dict(tuple(jobs.groupby("menu_id")))
        for _, row in menus.iterrows():
            mid = row["menu_id"]
            a, f = enumerate_sched_menu(row, gj[mid])
            yield mid, a, f, sched_true_weights(row)


def exact_regret_vector(features: np.ndarray, w_true: np.ndarray) -> np.ndarray:
    """Normalized regret of every feasible action, per the bank design rule."""
    u = features @ w_true
    best, worst = float(u.max()), float(u.min())
    span = best - worst
    if span <= 1e-12:
        return np.zeros(len(u))
    return (best - u) / span
