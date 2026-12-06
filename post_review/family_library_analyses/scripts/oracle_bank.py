"""Subset-selection oracle (port of the submitted oracle.py formulas, as verified in oracle_port.py
against all 122 x 500 shipped reference regret cells) for any bank folder of the frozen run:
candidate, matched_deployment or shifted_deployment."""
import itertools
from pathlib import Path

import pandas as pd


def norm_regret(chosen, best, worst):
    raw = best - chosen
    denom = best - worst
    normalized = 0.0 if abs(denom) < 1e-9 else raw / denom
    normalized = min(1.0, max(0.0, normalized))
    return round(float(normalized), 6)


class SubsetOracle:
    def __init__(self, bank_dir: Path):
        bank_dir = Path(bank_dir)
        self.menus = pd.read_csv(bank_dir / "menus.csv").set_index("menu_id")
        items = pd.read_csv(bank_dir / "items.csv")
        comps = pd.read_csv(bank_dir / "complementarities.csv")
        self.summ = pd.read_csv(bank_dir / "menu_summary.csv").set_index("menu_id")
        self.it = {m: g.set_index("item_id") for m, g in items.groupby("menu_id")}
        self.cp = {m: {(r.item_id_1, r.item_id_2): float(r.bonus) for r in g.itertuples()} for m, g in comps.groupby("menu_id")}

    def utility(self, menu_id, action):
        if action.endswith(":EMPTY"):
            return 0.0
        ids = action.split(":", 1)[1].split("|")
        g = self.it[menu_id]
        row = self.menus.loc[menu_id]
        reward = float(g.loc[ids, "reward"].sum())
        risk = float(g.loc[ids, "risk"].sum())
        bonus = sum(self.cp.get(menu_id, {}).get((a, b), 0.0) for a, b in itertools.combinations(sorted(ids), 2))
        cats = g.loc[ids, "category"].value_counts()
        overlap = int(sum(max(0, c - 1) for c in cats))
        return reward + bonus - float(row.risk_coefficient) * risk - float(row.category_overlap_penalty) * overlap

    def regret(self, menu_id, action):
        b = float(self.summ.best_feasible_utility[menu_id])
        w = float(self.summ.worst_feasible_utility[menu_id])
        return norm_regret(self.utility(menu_id, action), b, w)
