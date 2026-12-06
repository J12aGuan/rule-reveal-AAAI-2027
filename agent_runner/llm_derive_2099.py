"""Offline LLM processing: Collected_Input evidence -> Generated_Input data.

Deterministic re-derivation of the LLM-derived bundle members from the
externally collected evidence (parsed_actions_LONG.csv and
model_prompt_registry.csv, plus -- when preserved -- the original harness
cache part files) and the frozen Seed menu banks. No API calls, no
network: the parse happened once at collection time (the frozen parser's
output IS the evidence); this module only pivots, evaluates, and aggregates.

The scientific conventions are exactly the committed converter's
(scripts/convert_2099_core.py and scripts/verify_llm_matrices.py):

  * an agent enters the matrices only with complete evaluation coverage
    (all three banks at repetition 0);
  * regret is recomputed exactly: action string -> canonical index via the
    menu's own item table -> exact_regret_vector; raw regret is
    best-feasible minus achieved utility; both rounded to 6 decimals;
  * the calibration/test split is stratified by model family with
    numpy.random.default_rng(2099) (deterministic);
  * the per-agent summary reports as-converted regret means and the
    primary-rule means (fallback/unparseable cells set to regret 1.0),
    rounded to 4 decimals.

Members derived here (13):
    llm_repetitions.csv                     screening view (evidence subset)
    llm_repetition_stability.csv            screening disagreement per agent
    matrices/llm/subset/<bank>/{actions,regret,raw_regret}.csv   (9)
    matrices/registry_llm_subset.csv
    matrices/llm_agent_summary.csv

NOT derived here: PROVENANCE_SUMMARY_2099.json / PROVENANCE_SENSITIVITY_2099
.json are benchmark-side analysis snapshots (rulereveal.content_freeze
computes their figures from the same collected evidence); they travel with
the migrated bundle and are optional members of the derived package.
"""

from __future__ import annotations

import csv
import io
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

BANKS = {"candidate": "candidate", "matched": "matched_deployment", "shifted": "shifted_deployment"}
EXPECTED_BANK_COVERAGE = {"candidate": 500, "matched": 250, "shifted": 250}
SPLIT_RNG_SEED = 2099
# The historical converter's per-agent completeness bar: 500 candidate + 250
# matched + 250 shifted cache cells.
RAW_CACHE_COMPLETE_CELLS = 1000


class LlmDeriveError(RuntimeError):
    pass


def _agent_id(model_pinned: str, persona: str) -> str:
    """The committed converter's agent-id normalization (convert_2099_core)."""
    return "LLM-" + re.sub(r"[^A-Za-z0-9.]+", "-", model_pinned) + "-" + persona


def stage_raw_cache(raw_cache_dir: Path) -> dict[str, dict[tuple[str, str], dict]]:
    """Replay the committed staging rule (scripts/convert_2099.py) over the
    original harness part files: per cache cell (one agent), dedupe records on
    (bank, menu_id) last-write-wins in sorted part-filename order, then line
    order. Repetition indices were never recorded in the cache, so the winning
    record per key is the harness's final cache state for that matrix cell.

    Returns {cell_name: {(bank, menu_id): record}} for every cell, complete or
    not; eligibility filtering happens in derive()."""
    part_files = sorted(
        (p for p in Path(raw_cache_dir).rglob("*_full*.jsonl")),
        key=lambda p: p.name,
    )
    if not part_files:
        raise LlmDeriveError(f"raw cache holds no *_full*.jsonl part files under {raw_cache_dir}")
    cells: dict[str, dict[tuple[str, str], dict]] = defaultdict(dict)
    for path in part_files:
        cell = path.name.split("_full")[0]
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                cells[cell][(r["bank"], r["menu_id"])] = r
    return dict(cells)


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise LlmDeriveError(f"required collected evidence file is missing: {path}")
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=fieldnames, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    path.write_text(buf.getvalue(), encoding="utf-8")


def _fmt(value: float, digits: int) -> str:
    """pandas.to_csv-compatible float formatting: repr of the rounded value
    (shortest round-trip), so 0.5 stays '0.5' and 0.608921 stays
    '0.608921'."""
    return repr(round(float(value), digits))


def derive(collection_dir: Path, seed_run_dir: Path, out_dir: Path,
           raw_cache_dir: Path | None = None) -> dict:
    """Derive the 13 members into out_dir. Returns a summary dict.

    Without raw_cache_dir, matrix cells come from the exported
    parsed_actions_LONG.csv at repetition 0 -- the honest surviving-evidence
    convention when only the exported collection exists. With raw_cache_dir
    (the original harness cache part files), matrix cells and the per-agent
    flag counters come from the staged cache instead: the harness's final
    record per (bank, menu) cell, replayed through the committed staging rule.
    That is the historical converter's own source, so cells where a repetition
    was retried resolve to the action the study actually used rather than to
    the repetition-0 export row."""
    import numpy as np

    import run_n3
    from rulereveal.domains import exact_regret_vector

    parsed = _read_csv_rows(collection_dir / "parsed_actions_LONG.csv")
    registry = _read_csv_rows(collection_dir / "model_prompt_registry.csv")
    if not parsed:
        raise LlmDeriveError("parsed_actions_LONG.csv holds no rows")

    # --- eligibility: complete repetition-0 coverage of all three banks ----
    cover: dict[str, Counter] = defaultdict(Counter)
    for r in parsed:
        if r["repetition"] == "0":
            cover[r["agent_id"]][r["bank"]] += 1
    agents = sorted(
        a for a, c in cover.items()
        if all(c.get(bank, 0) == n for bank, n in EXPECTED_BANK_COVERAGE.items())
    )
    if not agents:
        raise LlmDeriveError(
            "no agent has complete evaluation coverage "
            f"(expected {EXPECTED_BANK_COVERAGE} repetition-0 rows per bank)"
        )
    agent_set = set(agents)

    # --- optional raw cache: the historical per-cell winning records --------
    # cache_records[(agent_id, bank_short, menu_id)] -> staged cache record
    cache_records: dict[tuple[str, str, str], dict] | None = None
    if raw_cache_dir is not None:
        staged = stage_raw_cache(raw_cache_dir)
        cache_records = {}
        cache_agents = set()
        for cell, recs in staged.items():
            if len(recs) < RAW_CACHE_COMPLETE_CELLS:
                continue  # the committed converter's completeness bar
            for (bank, menu_id), r in recs.items():
                agent = _agent_id(r["model_pinned"], r["persona"])
                cache_agents.add(agent)
                cache_records[(agent, bank, menu_id)] = r
        if cache_agents != agent_set:
            raise LlmDeriveError(
                "raw cache and exported collection disagree on eligible agents: "
                f"cache-only {sorted(cache_agents - agent_set)[:3]}, "
                f"collection-only {sorted(agent_set - cache_agents)[:3]}"
            )

    # --- screening view: every menu observed at >1 repetition --------------
    rep_menus = sorted({r["menu_id"] for r in parsed if r["repetition"] != "0"})
    rep_menu_set = set(rep_menus)
    screening = [
        r for r in parsed
        if r["bank"] == "candidate" and r["menu_id"] in rep_menu_set
    ]
    _write_csv(
        out_dir / "llm_repetitions.csv",
        ["agent_id", "domain", "menu_id", "repetition", "action", "flags", "outcome_status"],
        [
            {
                "agent_id": r["agent_id"], "domain": r["domain"], "menu_id": r["menu_id"],
                "repetition": r["repetition"], "action": r["parsed_action"],
                "flags": r["flags"], "outcome_status": r["outcome_status"],
            }
            for r in sorted(screening, key=lambda r: (r["agent_id"], r["menu_id"], int(r["repetition"])))
        ],
    )
    by_agent: dict[str, dict[str, dict[str, str]]] = defaultdict(dict)
    for r in screening:
        by_agent[r["agent_id"]].setdefault(r["menu_id"], {})[r["repetition"]] = r["parsed_action"]
    stability_rows = []
    for agent in sorted(by_agent):
        menus = by_agent[agent]
        n_disagree = sum(1 for acts in menus.values() if len(set(acts.values())) > 1)
        rate = n_disagree / len(menus)
        stability_rows.append({
            "agent_id": agent, "n_disagree": n_disagree, "n_menus": len(menus),
            "disagreement_rate": _fmt(rate, 10), "passes_15pct": str(rate <= 0.15),
        })
    _write_csv(
        out_dir / "llm_repetition_stability.csv",
        ["agent_id", "n_disagree", "n_menus", "disagreement_rate", "passes_15pct"],
        stability_rows,
    )

    # --- matrices: pivot rep-0 rows, recompute regret exactly ---------------
    run_n3.ROOT = str(seed_run_dir)
    matrices_dir = out_dir / "matrices"
    for short, bank in BANKS.items():
        rows = [r for r in parsed if r["bank"] == short and r["repetition"] == "0" and r["agent_id"] in agent_set]
        mids = sorted({r["menu_id"] for r in rows})
        with open(Path(seed_run_dir) / bank / "subset" / "menus.csv", newline="", encoding="utf-8") as f:
            size = sum(1 for _ in f) - 1
        data = {b["mid"]: b for b in run_n3.load_full(bank, "subset", size) if b["mid"] in set(mids)}
        # item_id -> item_index per menu, read from the bank's own item table
        # (load_full's "raw" carries only numeric columns).
        id2ix_by_menu: dict[str, dict[str, int]] = defaultdict(dict)
        for item in _read_csv_rows(Path(seed_run_dir) / bank / "subset" / "items.csv"):
            id2ix_by_menu[item["menu_id"]][item["item_id"]] = int(item["item_index"])
        missing_menus = [m for m in mids if m not in data]
        if missing_menus:
            raise LlmDeriveError(f"{bank}: {len(missing_menus)} evidence menus absent from Seed bank, e.g. {missing_menus[:3]}")
        actions: dict[str, dict[str, str]] = defaultdict(dict)
        regret: dict[str, dict[str, float]] = defaultdict(dict)
        raw: dict[str, dict[str, float]] = defaultdict(dict)
        for r in rows:
            b = data[r["menu_id"]]
            if cache_records is not None:
                cache_rec = cache_records.get((r["agent_id"], short, r["menu_id"]))
                if cache_rec is None:
                    raise LlmDeriveError(
                        f"{bank}/{r['menu_id']}: exported evidence names agent {r['agent_id']} "
                        "but the raw cache holds no record for this cell"
                    )
                act = cache_rec["action"]
            else:
                act = r["parsed_action"]
            body = act.split(":", 1)[1]
            if body == "EMPTY":
                k = b["index"][()]
            else:
                id2ix = id2ix_by_menu[r["menu_id"]]
                try:
                    k = b["index"][tuple(sorted(id2ix[i] for i in body.split("|")))]
                except KeyError as exc:
                    raise LlmDeriveError(
                        f"{bank}/{r['menu_id']}: recorded action {act!r} is not a feasible action of this menu ({exc})"
                    ) from None
            u = b["F"] @ b["w"]
            actions[r["agent_id"]][r["menu_id"]] = act
            regret[r["agent_id"]][r["menu_id"]] = exact_regret_vector(b["F"], b["w"])[k]
            raw[r["agent_id"]][r["menu_id"]] = float(u.max()) - u[k]
        incomplete = [a for a in agents if len(actions[a]) != len(mids)]
        if incomplete:
            raise LlmDeriveError(f"{bank}: agents with missing cells after pivot: {incomplete[:3]}")
        d = matrices_dir / "llm" / "subset" / bank
        _write_csv(d / "actions.csv", ["agent_id"] + mids,
                   [{"agent_id": a, **{m: actions[a][m] for m in mids}} for a in agents])
        _write_csv(d / "regret.csv", ["agent_id"] + mids,
                   [{"agent_id": a, **{m: _fmt(regret[a][m], 6) for m in mids}} for a in agents])
        _write_csv(d / "raw_regret.csv", ["agent_id"] + mids,
                   [{"agent_id": a, **{m: _fmt(raw[a][m], 6) for m in mids}} for a in agents])

    # --- registry: cal/test stratified by model family, frozen rng ----------
    family_by_agent: dict[str, str] = {}
    for row in registry:
        rid = row["agent_id"]
        model = row["requested_model_id"]
        if rid.startswith("LLM-") and model:
            family_by_agent[rid] = model
    missing_family = [a for a in agents if a not in family_by_agent]
    if missing_family:
        raise LlmDeriveError(f"model_prompt_registry.csv names no model for agents {missing_family[:3]}")
    model = [family_by_agent[a] for a in agents]
    rng = np.random.default_rng(SPLIT_RNG_SEED)
    role = np.empty(len(agents), object)
    for fam in sorted(set(model)):
        idx = np.flatnonzero(np.array(model) == fam)
        perm = rng.permutation(idx)
        role[perm[: len(perm) // 2]] = "calibration"
        role[perm[len(perm) // 2:]] = "test"
    def _mechanism(agent_id: str, family: str) -> str:
        prefix = f"LLM-{family}-"
        # family strings can contain characters normalized in the agent id;
        # fall back to the last hyphen-separated token (personas never
        # contain hyphens).
        if agent_id.startswith(prefix):
            return agent_id[len(prefix):]
        return agent_id.rsplit("-", 1)[1]
    _write_csv(
        matrices_dir / "registry_llm_subset.csv",
        ["agent_id", "agent_family", "agent_class", "kind", "mechanism", "holdout_kind", "track_a_split", "track_b_split"],
        [
            {
                "agent_id": a, "agent_family": family_by_agent[a], "agent_class": "llm",
                "kind": "LLMAgent", "mechanism": _mechanism(a, family_by_agent[a]),
                "holdout_kind": "llm", "track_a_split": role[i], "track_b_split": "library",
            }
            for i, a in enumerate(agents)
        ],
    )

    # --- per-agent summary: as-converted and primary-rule regret means ------
    # Counters follow the matrix source: the staged cache's winning records
    # when the raw cache is present, the repetition-0 export rows otherwise.
    flags_by_agent: dict[str, Counter] = defaultdict(Counter)
    flagged_menus: dict[tuple[str, str], set[str]] = defaultdict(set)
    nrec: Counter = Counter()
    if cache_records is not None:
        for (agent, bank_short, menu_id), rec in cache_records.items():
            nrec[agent] += 1
            row_flags = [x.split(":")[0] for x in (rec.get("flags") or [])]
            for x in row_flags:
                flags_by_agent[agent][x] += 1
            if any(x in ("fallback", "unparseable") for x in row_flags):
                flagged_menus[(agent, bank_short)].add(menu_id)
    else:
        for r in parsed:
            if r["repetition"] != "0" or r["agent_id"] not in agent_set:
                continue
            nrec[r["agent_id"]] += 1
            row_flags = [x.split(":")[0] for x in r["flags"].split("|") if x] if r["flags"] else []
            for x in row_flags:
                flags_by_agent[r["agent_id"]][x] += 1
            if any(x in ("fallback", "unparseable") for x in row_flags):
                flagged_menus[(r["agent_id"], r["bank"])].add(r["menu_id"])
    summary_rows = []
    for a in agents:
        fb = flags_by_agent[a].get("fallback", 0) + flags_by_agent[a].get("unparseable", 0)
        rep = flags_by_agent[a].get("cap_drop", 0) + flags_by_agent[a].get("dropped", 0)
        entry = {"agent_id": a, "n_records": nrec[a], "fallback_or_unparseable": fb, "repaired": rep}
        for short, bank in (("matched", "matched_deployment"), ("shifted", "shifted_deployment")):
            d = matrices_dir / "llm" / "subset" / bank
            with open(d / "regret.csv", newline="", encoding="utf-8") as f:
                table = {row["agent_id"]: row for row in csv.DictReader(f)}
            vals = {m: float(v) for m, v in table[a].items() if m != "agent_id"}
            entry[f"{bank[:4]}_regret_asconv"] = _fmt(sum(vals.values()) / len(vals), 4)
            for m in flagged_menus.get((a, short), set()):
                if m in vals:
                    vals[m] = 1.0
            entry[f"{bank[:4]}_regret_primary"] = _fmt(sum(vals.values()) / len(vals), 4)
        summary_rows.append(entry)
    _write_csv(
        matrices_dir / "llm_agent_summary.csv",
        ["agent_id", "n_records", "fallback_or_unparseable", "repaired",
         "matc_regret_asconv", "matc_regret_primary", "shif_regret_asconv", "shif_regret_primary"],
        summary_rows,
    )

    return {
        "agents_eligible": len(agents),
        "agents_observed": len(cover),
        "screening_menus": len(rep_menus),
        "parsed_rows": len(parsed),
        "matrix_source": "raw_cache" if cache_records is not None else "parsed_rep0",
    }
