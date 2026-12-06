"""
Export the agent matrices in the layout the pipeline side specified.

    matrices/<run_id>/reference_agents.csv
    matrices/<run_id>/<domain>/<bank>/actions.csv
    matrices/<run_id>/<domain>/<bank>/regret.csv

Differences from the earlier .npy export, all of them his format winning:
  - CSV rather than .npy, with agent_id as the row key and the exact generated
    menu ids as column headers
  - actions are self-describing strings, "subset:I01|I03|I05" with item ids
    sorted because subset order carries no meaning, and
    "schedule:J03|J01|J02" with job order preserved because it does
  - one reference_agents.csv at run level, shared by both domains, so agent ids
    and family labels are domain neutral
  - bank directories named matched_deployment and shifted_deployment

Two encoding choices he should confirm in one line each, both flagged in
EXPORT_NOTES.md rather than assumed silently:
  1. element ids are the generated ones (I01, J01), matching his rule that menu
     ids must be the generated ones rather than template ids
  2. the empty action, which is feasible in both domains, encodes as
     "subset:none" and "schedule:none"
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from rulereveal.agents import build_library, train_learned_agents
from rulereveal.domains import exact_regret_vector
from run_n3 import load_full, evaluate

RUN_ID = "seed_2027_cfg_5ac45b3b7888"
BANKS = ["candidate", "matched_deployment", "shifted_deployment"]
DOMAINS = ["subset", "scheduling"]
EMPTY = "none"


def element_lookup(bank: str, domain: str):
    """menu_id -> {index: generated element id}."""
    base = Path("/nonexistent/collection-sandbox/menu-banks") / RUN_ID / bank / domain
    if domain == "subset":
        t = pd.read_csv(base / "items.csv"); k, v = "item_index", "item_id"
    else:
        t = pd.read_csv(base / "jobs.csv"); k, v = "job_index", "job_id"
    return {m: dict(zip(g[k].astype(int), g[v])) for m, g in t.groupby("menu_id")}


def encode(action: tuple, lookup: dict, domain: str) -> str:
    prefix = "subset" if domain == "subset" else "schedule"
    if not action:
        return f"{prefix}:{EMPTY}"
    ids = [lookup[i] for i in action]
    if domain == "subset":
        ids = sorted(ids)          # subset order carries no meaning
    return f"{prefix}:" + "|".join(ids)   # schedule order is preserved


def domain_neutral_family(name: str, family: str) -> str:
    """Both domains must share one reference_agents.csv, so latent-threshold
    families cannot be called risk_cap in one and deadline_floor in the other."""
    if family.startswith("latent_cap") or family.startswith("latent_floor"):
        return "latent_threshold"
    return family


def run(out_root: str, n_menus: int = 500):
    out = Path(out_root) / RUN_ID
    out.mkdir(parents=True, exist_ok=True)
    problems = []

    libs, learned_by_domain = {}, {}
    for domain in DOMAINS:
        cand = load_full("candidate", domain, n_menus)
        w_true = np.array(cand[0]["w"])
        design, held_in, held_out = build_library(w_true, domain)
        learned = train_learned_agents(cand[: n_menus // 2], w_true)
        design += learned[: len(learned) - 2]
        held_in += learned[len(learned) - 2:]
        libs[domain] = (design, held_in, held_out)
        learned_by_domain[domain] = cand

    # the two libraries must line up row for row, or a shared agent table is a lie
    a, b = libs["subset"][0], libs["scheduling"][0]
    if len(a) != len(b):
        problems.append(f"library sizes differ: {len(a)} vs {len(b)}")
    for i, (x, y) in enumerate(zip(a, b)):
        if domain_neutral_family(x.name, x.family) != domain_neutral_family(y.name, y.family):
            problems.append(f"row {i}: family mismatch {x.family} vs {y.family}")

    design = libs["subset"][0]
    L = len(design)
    ref = pd.DataFrame({
        "agent_index": range(L),
        "agent_id": [f"AGENT-{i+1:03d}" for i in range(L)],
        "agent_family": [domain_neutral_family(x.name, x.family) for x in design],
        "current_prior": [1.0 / L] * L,
    })
    ref.to_csv(out / "reference_agents.csv", index=False)
    agent_ids = ref.agent_id.tolist()

    counts = {}
    for domain in DOMAINS:
        design, held_in, held_out = libs[domain]
        for bank in BANKS:
            data = load_full(bank, domain, n_menus)
            look = element_lookup(bank, domain)
            menu_ids = [d["mid"] for d in data]

            A, R = evaluate(data, design)
            rows = []
            for i in range(L):
                rows.append([encode(data[m]["acts"][A[i, m]], look[menu_ids[m]], domain)
                             for m in range(len(data))])
            act = pd.DataFrame(rows, columns=menu_ids)
            act.insert(0, "agent_id", agent_ids)
            reg = pd.DataFrame(np.round(R, 6), columns=menu_ids)
            reg.insert(0, "agent_id", agent_ids)

            d = out / domain / bank
            d.mkdir(parents=True, exist_ok=True)
            act.to_csv(d / "actions.csv", index=False)
            reg.to_csv(d / "regret.csv", index=False)

            # held-out sets, kept in a parallel subtree so his loader is untouched
            for tag, ags in [("heldout_in_family", held_in),
                             ("heldout_out_of_library", held_out)]:
                Ah, Rh = evaluate(data, ags)
                hid = [f"HELD-{tag[8:11].upper()}-{k+1:03d}" for k in range(len(ags))]
                ha = pd.DataFrame(
                    [[encode(data[m]["acts"][Ah[k, m]], look[menu_ids[m]], domain)
                      for m in range(len(data))] for k in range(len(ags))],
                    columns=menu_ids)
                ha.insert(0, "agent_id", hid)
                hr = pd.DataFrame(np.round(Rh, 6), columns=menu_ids)
                hr.insert(0, "agent_id", hid)
                hd = out / "heldout" / tag / domain / bank
                hd.mkdir(parents=True, exist_ok=True)
                ha.to_csv(hd / "actions.csv", index=False)
                hr.to_csv(hd / "regret.csv", index=False)
                if bank == "candidate":
                    pd.DataFrame({"agent_index": range(len(ags)), "agent_id": hid,
                                  "agent_family": [domain_neutral_family(x.name, x.family)
                                                   for x in ags],
                                  "current_prior": [1.0 / len(ags)] * len(ags)}).to_csv(
                        out / "heldout" / tag / "reference_agents.csv", index=False)

            counts[f"{domain}/{bank}"] = (len(act), len(menu_ids))
    return counts, problems


def validate(out_root: str) -> list[str]:
    """Check every rule in the pipeline's note, from the written files."""
    out = Path(out_root) / RUN_ID
    ref = pd.read_csv(out / "reference_agents.csv")
    errs = []
    if abs(ref.current_prior.sum() - 1) > 1e-6:
        errs.append("priors do not sum to one")
    for domain in DOMAINS:
        for bank in BANKS:
            d = out / domain / bank
            a = pd.read_csv(d / "actions.csv")
            r = pd.read_csv(d / "regret.csv")
            src = pd.read_csv(Path("/nonexistent/collection-sandbox/menu-banks") / RUN_ID / bank / domain / "menus.csv")
            menus = src.menu_id.tolist()[: a.shape[1] - 1]

            if list(a.columns) != list(r.columns):
                errs.append(f"{domain}/{bank}: actions and regret columns differ")
            if list(a.agent_id) != list(r.agent_id):
                errs.append(f"{domain}/{bank}: actions and regret rows differ")
            if list(a.agent_id) != list(ref.agent_id):
                errs.append(f"{domain}/{bank}: row order does not match reference_agents")
            if list(a.columns)[1:] != menus:
                errs.append(f"{domain}/{bank}: headers are not the generated menu ids in order")

            vals = r.drop(columns="agent_id").to_numpy(float)
            if not np.isfinite(vals).all():
                errs.append(f"{domain}/{bank}: non-finite regret")
            if vals.min() < 0 or vals.max() > 1:
                errs.append(f"{domain}/{bank}: regret outside [0,1]")

            pre = "subset:" if domain == "subset" else "schedule:"
            flat = a.drop(columns="agent_id").to_numpy().ravel()
            if not all(str(x).startswith(pre) for x in flat):
                errs.append(f"{domain}/{bank}: wrong action prefix")
            if domain == "subset":
                bad = [x for x in flat if x != f"subset:{EMPTY}"
                       and list(x[7:].split("|")) != sorted(x[7:].split("|"))]
                if bad:
                    errs.append(f"{domain}/{bank}: {len(bad)} subset actions not sorted")
    return errs


if __name__ == "__main__":
    counts, problems = run("/mnt/user-data/outputs/matrices")
    print("written:")
    for k, (rows, cols) in counts.items():
        print(f"  {k:35s} {rows} agents x {cols} menus")
    print("library alignment problems:", problems or "none")
    errs = validate("/mnt/user-data/outputs/matrices")
    print("validation:", errs or "all checks pass")
