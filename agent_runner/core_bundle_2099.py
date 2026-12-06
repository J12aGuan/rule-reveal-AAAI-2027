"""Assemble the full 26-file official Core Input from a completed core export.

The scientific content -- reference library construction, learned-agent
training, and every evaluation on every bank -- is produced by the committed
producers (rulereveal.agents / core_export via run_n3), re-pointed at the
live Seed. This module performs only the deterministic bundle bookkeeping the
official contract adds on top of that export:

  * agent_registry.csv       (reference + calibration + test rows)
  * raw_regret.csv per bank  (reference rows; best_utility - selected_utility,
                              recomputed from the written actions and the
                              bank's own features/weights -- no new science)
  * evaluation_actions.csv / evaluation_deployment_regret.csv
                             (calibration+test rows of the held evaluations)

Split provenance. The calibration/test division is the study's FROZEN split
(recorded next to this module in data/frozen_split_seed2099.csv, taken from
the externally supplied, independently verified registry). The project's own
provenance records state the split was "divided once ... and frozen" -- it is
bookkeeping data with no committed generator, and systematic attempts to
re-derive it from seeded procedures did not reproduce it, so it is treated as
a frozen input rather than re-drawn (which would silently change every
calibration/test assignment). Everything this module writes besides those
labels is recomputed from the export.

Registry metadata (architecture / objective_or_training_regime /
represented_family) is derived from each agent's own family via the fixed
descriptor table below, matching the delivered bundle's documented
conventions. No names, commit hashes, or machine paths are written.
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
FROZEN_SPLIT_CSV = HERE / "data" / "frozen_split_seed2099.csv"

ARTIFACT_VERSION = "seed2099-v1"
LIBRARY_SEED = 2027
DOMAINS = ("subset", "scheduling")
BANKS = ("candidate", "matched_deployment", "shifted_deployment")

# family -> (architecture, objective_or_training_regime, represented_family)
# Families absent from the reference library (tiny-net learners, dispatch
# heuristics) are the unrepresented ones.
def family_descriptor(family: str) -> tuple[str, str, str]:
    if family.startswith("continuum_c"):
        return "linear_score", f"continuum_weighting_{family[len('continuum_'):]}", "True"
    if family.startswith("blind_c"):
        return "linear_score", f"omits_component_{family[len('blind_'):]}", "True"
    if family == "interaction_blind":
        return "linear_score", "omits_interactions", "True"
    if family == "true":
        return "linear_score", "oracle_weights", "True"
    if family == "latent_threshold":
        return "threshold_rule", "latent_threshold", "True"
    if family.startswith("learned_"):
        regime = family[len("learned_"):]
        objective = {"full": "full_data", "small_data": "small_data",
                     "noisy": "noisy_labels", "tiny_net": "tiny_network"}[regime]
        represented = "False" if regime == "tiny_net" else "True"
        return "learned_scorer", objective, represented
    if family.startswith("heuristic_"):
        return "dispatch_heuristic", family, "False"
    raise ValueError(f"unknown agent family {family!r}")


def load_frozen_split() -> dict[str, list[tuple[str, str]]]:
    """{domain: [(agent_id, split), ...]} in the frozen registry row order."""
    out: dict[str, list[tuple[str, str]]] = {d: [] for d in DOMAINS}
    with open(FROZEN_SPLIT_CSV, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            out[row["domain"]].append((row["agent_id"], row["split"]))
    return out


def _read_csv(path):
    import pandas as pd

    return pd.read_csv(path, dtype=str, keep_default_na=False)


# Held-out (out-of-library) heuristic rule order per domain, mirroring the
# committed literals in rulereveal.agents.build_library. Needed because the
# export writes ONE shared heldout reference_agents.csv per tag, overwritten
# by the last domain -- so out-of-library families must be domain-resolved
# here (HELD-OUT-00k = k-th rule). Verified against the per-domain matrices.
_HELD_OUT_FAMILIES = {
    "subset": ["heuristic_reward", "heuristic_ratio", "heuristic_risk_adjusted", "heuristic_cheapest"],
    "scheduling": ["heuristic_edd", "heuristic_spt", "heuristic_reward",
                   "heuristic_reward_density", "heuristic_weighted_edd"],
}


def _families_by_id(export_dir: Path, domain: str) -> dict[str, str]:
    """agent_id -> family for one domain. Reference and held-in families are
    domain-aligned by construction (the export asserts row-for-row family
    agreement), so the shared registries are correct for them; out-of-library
    heuristics differ per domain and come from the committed rule order."""
    families: dict[str, str] = {}
    for reg in (export_dir / "reference_agents.csv",
                export_dir / "heldout" / "heldout_in_family" / "reference_agents.csv"):
        table = _read_csv(reg)
        for agent_id, family in zip(table["agent_id"], table["agent_family"]):
            families[agent_id] = family
    for k, family in enumerate(_HELD_OUT_FAMILIES[domain]):
        families[f"HELD-OUT-{k+1:03d}"] = family
    return families


def _domain_universe(export_dir: Path, domain: str) -> set[str]:
    """The domain's actual agent universe, read from the per-domain matrices
    (never from the shared, last-domain-wins heldout registries)."""
    ids = set(_read_csv(export_dir / domain / "candidate" / "actions.csv")["agent_id"])
    for tag in ("heldout_in_family", "heldout_out_of_library"):
        ids |= set(_read_csv(export_dir / "heldout" / tag / domain / "candidate" / "actions.csv")["agent_id"])
    return ids


def _action_index(action: str, id_to_index: dict[str, int], domain: str, index_map) -> int:
    body = action.split(":", 1)[1]
    if body == "EMPTY":
        return index_map[()]
    parts = [id_to_index[p] for p in body.split("|")]
    key = tuple(sorted(parts)) if domain == "subset" else tuple(parts)
    return index_map[key]


def write_raw_regret(export_dir: Path, seed_run_dir: Path, load_full) -> None:
    """raw_regret.csv per domain/bank for the reference rows: recomputed as
    best_utility - selected_utility from the bank's own features/weights and
    the actions the export already wrote. Pure function; no rounding."""
    import numpy as np
    import pandas as pd

    for domain in DOMAINS:
        element_table = "items.csv" if domain == "subset" else "jobs.csv"
        key_col, id_col = ("item_index", "item_id") if domain == "subset" else ("job_index", "job_id")
        for bank in BANKS:
            n = 500 if bank == "candidate" else 1000
            data = load_full(bank, domain, n)
            elements = pd.read_csv(seed_run_dir / bank / domain / element_table)
            lookup = {mid: dict(zip(g[id_col], g[key_col].astype(int)))
                      for mid, g in elements.groupby("menu_id")}
            actions = _read_csv(export_dir / domain / bank / "actions.csv")
            menu_ids = list(actions.columns[1:])
            raw = np.zeros((len(actions), len(menu_ids)))
            for m, b in enumerate(data):
                utilities = b["F"] @ b["w"]
                best = utilities.max()
                id_to_index = lookup[b["mid"]]
                column = actions[menu_ids[m]]
                for i, action in enumerate(column):
                    k = _action_index(action, id_to_index, domain, b["index"])
                    raw[i, m] = best - utilities[k]
            frame = pd.DataFrame(raw, columns=menu_ids)
            frame.insert(0, "agent_id", actions["agent_id"])
            frame.to_csv(export_dir / domain / bank / "raw_regret.csv", index=False)


def write_registry_and_evaluations(export_dir: Path) -> None:
    import pandas as pd

    split = load_frozen_split()

    rows = []
    for domain in DOMAINS:
        families = _families_by_id(export_dir, domain)
        exported_ids = _domain_universe(export_dir, domain)
        frozen_ids = {agent_id for agent_id, _ in split[domain]}
        if frozen_ids != exported_ids:
            missing = sorted(frozen_ids - exported_ids)[:5]
            extra = sorted(exported_ids - frozen_ids)[:5]
            raise SystemExit(
                f"{domain}: frozen split does not match the export's agent universe "
                f"(missing e.g. {missing}, extra e.g. {extra}) -- the library "
                "construction no longer aligns with the frozen study"
            )
        for agent_id, role in split[domain]:
            family = families[agent_id]
            architecture, objective, represented = family_descriptor(family)
            rows.append({
                "agent_id": agent_id, "domain": domain, "split": role,
                "family": family, "architecture": architecture,
                "objective_or_training_regime": objective, "seed": LIBRARY_SEED,
                "represented_family": represented, "artifact_version": ARTIFACT_VERSION,
            })
    pd.DataFrame(rows)[[
        "agent_id", "domain", "split", "family", "architecture",
        "objective_or_training_regime", "seed", "represented_family", "artifact_version",
    ]].to_csv(export_dir / "agent_registry.csv", index=False)

    for domain in DOMAINS:
        held_order = [agent_id for agent_id, role in split[domain] if role in ("calibration", "test")]
        for bank in BANKS:
            frames = []
            for tag in ("heldout_in_family", "heldout_out_of_library"):
                name = "actions.csv" if bank == "candidate" else "regret.csv"
                frames.append(_read_csv(export_dir / "heldout" / tag / domain / bank / name))
            merged = pd.concat(frames, ignore_index=True).set_index("agent_id")
            ordered = merged.loc[held_order].reset_index()
            target = ("evaluation_actions.csv" if bank == "candidate"
                      else "evaluation_deployment_regret.csv")
            ordered.to_csv(export_dir / domain / bank / target, index=False)


def assemble(export_dir: Path, seed_run_dir: Path, load_full) -> None:
    """Post-process a completed core export in place into the 26-file payload
    (the packaging layer adds the anonymous manifest)."""
    import shutil

    write_raw_regret(export_dir, seed_run_dir, load_full)
    write_registry_and_evaluations(export_dir)
    heldout_dir = export_dir / "heldout"
    if heldout_dir.is_dir():
        shutil.rmtree(heldout_dir)  # working evaluations, not bundle members
