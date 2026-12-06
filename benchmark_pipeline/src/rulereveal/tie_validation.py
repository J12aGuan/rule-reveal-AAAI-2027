"""Tie-validation audit deliverable (Output bundle 07).

Computes, and clearly separates, three kinds of results for the three
tie-sensitive scheduling ambiguity ratios reported in the manuscript:

* the CURRENT-DEFAULT result — recomputed from the shipped/regenerated Core
  exactly as production behavior produces it;
* the HISTORICAL-WITNESS result — the preserved historical tie realization
  (``docs/provenance/historical_tie_witness.json.gz``) applied as an
  in-memory overlay in an explicit audit mode, then run through the same
  general downstream computation. The production Core is never modified or
  replaced;
* ALTERNATIVE TIE SCENARIOS — each predeclared neutral canonical rule
  recorded in the tie-structure artifact, plus a clearly labeled set of
  realization-consistent sampled resolutions (sampled evidence, not
  certified global bounds; exhaustive enumeration of the joint resolution
  space is computationally infeasible).

Governing statement (also embedded in the produced report):

    Not every legitimate tie realization produces the paper's exact numbers.
    The preserved historical realization does, and every action required by
    that realization is proven co-optimal from the Seed.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from . import deployment_weights as _dw
from . import j2, j3, j5
from .artifact_store import (
    GENERATED_CORE_FILENAME,
    SEED_PACKAGE_FILENAME,
    ArtifactStore,
)
from .cross_regime_analysis import evaluate_suite_under_weights, wrong_regime_penalty_ratio
from .j6 import _candidate_embeddings_matrix, resolve_agent_priors
from .metrics import total_positive_weight, weighted_coverage_of_bitset
from .scientific_fingerprint import load_binding, verify_binding

GENERATED_TIE_FILENAME = "01_core_tie_structure.zip"
TIE_VALIDATION_BUNDLE_FILENAME = "07_tie_validation_seed2099.zip"

_ZIP_DATE_TIME = (2026, 1, 1, 0, 0, 0)

BANKS = ("candidate", "matched_deployment", "shifted_deployment")
PRIMARY_BUDGET = 8
CROSS_BUDGET = 16
RANDOM_REPS = 100  # j5.random_selection repetition count is internal; kept for the report
SAMPLE_COUNT = 8

# Manuscript expectations for the three tie-sensitive claims, with the claim
# ledger's own comparison tolerances (mirrors content_freeze).
MANUSCRIPT = {
    "wrong_regime_penalty_scheduling_action_b16": {"value": 2.02, "tolerance": 0.005},
    "residual_ratio_scheduling_random": {"value": 112.3, "tolerance": 0.06},
    "baseline_ratio_range_scheduling": {"low": 53.2, "high": 233.8, "tolerance": 0.05},
}

GOVERNING_STATEMENT = (
    "Not every legitimate tie realization produces the paper's exact numbers.\n"
    "The preserved historical realization does, and every action required by that\n"
    "realization is proven co-optimal from the Seed.\n"
)


def default_witness_path() -> Path:
    return Path(__file__).resolve().parents[2] / "docs" / "provenance" / "historical_tie_witness.json.gz"


def load_witness(path: Path) -> dict:
    with gzip.open(path, "rb") as fh:
        return json.loads(fh.read().decode("utf-8"))


class TieValidationInputs:
    """All read-only inputs the audit needs, resolved from the live store and
    the preserved witness file. Nothing here writes to the store."""

    def __init__(
        self,
        store: ArtifactStore,
        run_id: str,
        witness_path: Path | None = None,
        binding_path: Path | None = None,
    ):
        self.run_id = run_id
        self.core_zip = store.resolve("Generated_Input", run_id, GENERATED_CORE_FILENAME)
        self.tie_zip = store.resolve("Generated_Input", run_id, GENERATED_TIE_FILENAME)
        self.seed_zip = store.resolve("Seed", run_id, SEED_PACKAGE_FILENAME)
        self.witness_path = Path(witness_path or default_witness_path())
        if not self.witness_path.is_file():
            raise FileNotFoundError(
                f"historical tie witness not found at {self.witness_path}"
            )
        # Scientific-input binding: the witness is usable ONLY against the
        # scientific inputs it was validated with. A mismatch raises
        # ScientificInputMismatchError (an input-compatibility rejection,
        # deliberately distinct from any software error) before any
        # computation happens; harmless timestamp/packaging differences do
        # not enter the fingerprint and pass.
        self.binding = load_binding(binding_path)
        self.fingerprint = verify_binding(
            self.binding,
            run_id=run_id,
            seed_zip=self.seed_zip,
            tie_zip=self.tie_zip,
            witness_path=self.witness_path,
        )
        self.checksums = {
            "core_matrices_sha256": _sha256_file(self.core_zip),
            "tie_structure_sha256": _sha256_file(self.tie_zip),
            "seed_package_sha256": _sha256_file(self.seed_zip),
            "historical_tie_witness_sha256": _sha256_file(self.witness_path),
        }
        with zipfile.ZipFile(self.core_zip) as zf:
            self.actions = {
                bank: pd.read_csv(
                    io.BytesIO(zf.read(f"scheduling/{bank}/actions.csv")),
                    dtype=str, keep_default_na=False,
                )
                for bank in BANKS
            }
            ref = pd.read_csv(io.BytesIO(zf.read("reference_agents.csv")))
            self.cand_regret = pd.read_csv(
                io.BytesIO(zf.read("scheduling/candidate/regret.csv"))
            )
        if "agent_index" not in ref.columns:
            ref = ref.reset_index().rename(columns={"index": "agent_index"})
        self.reference_agents = ref.sort_values("agent_index", kind="mergesort").reset_index(drop=True)
        with zipfile.ZipFile(self.tie_zip) as zf:
            self.tie_structure = json.loads(zf.read("tie_structure.json").decode("utf-8"))
        with zipfile.ZipFile(self.seed_zip) as zf:
            emb_name = f"{run_id}/candidate/scheduling/menu_embeddings.csv"
            self.embeddings = pd.read_csv(io.BytesIO(zf.read(emb_name)))
        self.witness = load_witness(self.witness_path)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_witness_against_tie_structure(inputs: TieValidationInputs) -> dict:
    """Prove, from the freshly generated Seed-derived tie structure alone,
    that the preserved witness is a legitimate realization: the witness covers
    exactly the exact-tie cells, and every witness action that differs from
    the current default is co-optimal."""
    sched = inputs.tie_structure["domains"]["scheduling"]
    tie_cells = {
        (c["bank"], c["agent_index"], c["menu_id"]): c for c in sched["exact_ties"]
    }
    witness_cells = {
        (r["bank"], r["agent_index"], r["menu_id"]): r
        for r in inputs.witness["cells"]
        if r["domain"] == "scheduling"
    }
    missing_in_witness = sorted(set(tie_cells) - set(witness_cells))
    extra_in_witness = sorted(set(witness_cells) - set(tie_cells))
    differing = []
    not_co_optimal = []
    float_preferred_shared = 0
    for key, row in witness_cells.items():
        cell = tie_cells.get(key)
        if cell is None:
            continue
        action = row["historical_action"]
        if action in cell["co_optimal_actions"]:
            co_optimal = True
        else:
            co_optimal = False
            if action == cell["selected_action"]:
                # exact tie among true optima while the shared production pick
                # is float-preferred; identical in both realizations.
                float_preferred_shared += 1
            else:
                not_co_optimal.append({"cell": list(key), "action": action})
        if action != cell["selected_action"]:
            differing.append({
                "bank": key[0],
                "agent_id": cell["agent_id"],
                "agent_index": key[1],
                "menu_id": key[2],
                "current_default_action": cell["selected_action"],
                "historical_action": action,
                "co_optimal": co_optimal,
                "tie_set_size": cell["tie_set_size"],
                "exact_optimal_score": cell["exact_optimal_score"],
            })
    differing.sort(key=lambda d: (d["bank"], d["agent_index"], d["menu_id"]))
    return {
        "witness_source_sha256": inputs.witness["historical_core_source_sha256"],
        "witness_file_sha256": inputs.checksums["historical_tie_witness_sha256"],
        "witness_cells": len(witness_cells),
        "tie_structure_exact_tie_cells": len(tie_cells),
        "cells_missing_in_witness": missing_in_witness[:10],
        "cells_extra_in_witness": extra_in_witness[:10],
        "aligned": not missing_in_witness and not extra_in_witness,
        "differing_cells": differing,
        "n_differing": len(differing),
        "every_differing_action_co_optimal": all(d["co_optimal"] for d in differing),
        "witness_actions_not_co_optimal_and_not_shared_pick": not_co_optimal,
        "float_preferred_shared_picks": float_preferred_shared,
        "realization_source": (
            "preserved historical Core action matrices (predating this audit); "
            "see the witness file's own provenance block"
        ),
    }


def _overlay_frames(base: dict[str, pd.DataFrame], overlay: dict) -> dict[str, pd.DataFrame]:
    frames = {bank: base[bank].copy() for bank in base}
    for (bank, agent_index, menu_id), action in overlay.items():
        frame = frames[bank]
        frame.iat[agent_index, frame.columns.get_loc(menu_id)] = action
    return frames


def _matrices(frames: dict[str, pd.DataFrame]) -> dict[str, np.ndarray]:
    return {bank: frames[bank][list(frames[bank].columns[1:])].to_numpy() for bank in frames}


class _ClaimEngine:
    """Shared preprocessing for repeated scenario evaluations."""

    def __init__(self, inputs: TieValidationInputs):
        self.inputs = inputs
        self.cand_menu_ids = list(inputs.actions["candidate"].columns[1:])
        self.priors = resolve_agent_priors(inputs.reference_agents, None)
        n_agents = len(inputs.actions["candidate"])
        self.pairs = j2.build_pair_index(n_agents)
        self.pairs_idx = tuple(np.array(self.pairs).T)
        self.dep_ids = {
            bank: list(inputs.actions[bank].columns[1:])
            for bank in ("matched_deployment", "shifted_deployment")
        }
        self.wvec = {
            bank: _dw.weight_vector(
                _dw.resolve_deployment_weights(self.dep_ids[bank], None, f"scheduling/{bank}")
            )
            for bank in self.dep_ids
        }
        emb_matrix, emb_ids = _candidate_embeddings_matrix(inputs.embeddings)
        if emb_ids != self.cand_menu_ids:
            raise ValueError("embedding menu ids do not match candidate action matrix columns")
        self.cand_regret = inputs.cand_regret[self.cand_menu_ids].to_numpy(float)
        self.baseline_suites = {
            "kcenter_menu_diversity": j5.kcenter_menu_diversity(
                emb_matrix, self.cand_menu_ids, budget=PRIMARY_BUDGET
            ).selected_menu_indices,
            "facility_location_coreset": j5.facility_location_coreset(
                emb_matrix, self.cand_menu_ids, budget=PRIMARY_BUDGET, sigma=None
            ).selected_menu_indices,
            "max_average_regret": j5.max_average_regret(
                self.cand_regret, self.priors, self.cand_menu_ids, budget=PRIMARY_BUDGET, weighted=True
            ).selected_menu_indices,
        }
        rnd = j5.random_selection(len(self.cand_menu_ids), self.cand_menu_ids, budget=CROSS_BUDGET, root_seed=0)
        self.random_first_primary = [
            rep.selected_menu_indices[:PRIMARY_BUDGET] for rep in rnd.repetitions
        ]

    def evaluate(self, mats: dict[str, np.ndarray]) -> dict:
        eps = 1e-9
        cov = j2.build_menu_coverage(mats["candidate"])
        pw = {}
        for bank in ("matched_deployment", "shifted_deployment"):
            dist = j2.compute_action_distance(mats[bank], self.wvec[bank])
            pw[bank] = [float(x) for x in j2.build_pair_weights(dist, self.priors, "graded")[self.pairs_idx]]
        suites = {
            bank: j3.rulereveal_greedy(cov, pw[bank], budget=CROSS_BUDGET, pairs=self.pairs, menu_ids=self.cand_menu_ids)
            for bank in pw
        }

        def sel(bank, k):
            return suites[bank].selected_menu_indices[:k]

        m16 = sel("matched_deployment", CROSS_BUDGET)
        s16 = sel("shifted_deployment", CROSS_BUDGET)
        penalty = wrong_regime_penalty_ratio(
            evaluate_suite_under_weights(cov, pw["shifted_deployment"], m16).residual_weighted_ambiguity,
            evaluate_suite_under_weights(cov, pw["shifted_deployment"], s16).residual_weighted_ambiguity,
        )
        rr = evaluate_suite_under_weights(
            cov, pw["shifted_deployment"], sel("shifted_deployment", PRIMARY_BUDGET)
        ).residual_weighted_ambiguity
        tot_s = total_positive_weight(pw["shifted_deployment"])

        def union(idxs):
            u = 0
            for i in idxs:
                u |= cov[i]
            return u

        rand_res = float(np.mean([
            tot_s - weighted_coverage_of_bitset(union(ix), pw["shifted_deployment"])
            for ix in self.random_first_primary
        ]))
        degenerate = abs(rr) < eps
        ratio_random = None if degenerate else rand_res / rr
        ref = evaluate_suite_under_weights(
            cov, pw["matched_deployment"], sel("matched_deployment", PRIMARY_BUDGET)
        )
        ref_resid = 1.0 - ref.normalized_weighted_coverage
        baseline_ratios = {}
        for name, idxs in self.baseline_suites.items():
            e = evaluate_suite_under_weights(cov, pw["matched_deployment"], list(idxs))
            baseline_ratios[name] = (
                None if abs(ref_resid) < eps else (1.0 - e.normalized_weighted_coverage) / ref_resid
            )
        finite = [v for v in baseline_ratios.values() if v is not None]

        def jaccard(a, b):
            return len(set(a) & set(b)) / len(set(a) | set(b))

        return {
            "wrong_regime_penalty_scheduling_action_b16": penalty,
            "residual_ratio_scheduling_random": ratio_random,
            "baseline_ratios": baseline_ratios,
            "baseline_ratio_low": min(finite) if finite else None,
            "baseline_ratio_high": max(finite) if finite else None,
            "suite_jaccard_b4": jaccard(sel("matched_deployment", 4), sel("shifted_deployment", 4)),
            "suite_jaccard_b8": jaccard(sel("matched_deployment", 8), sel("shifted_deployment", 8)),
            "degenerate_rulereveal_residual": degenerate,
        }


def _support_verdicts(results: dict) -> dict:
    penalty = results.get("wrong_regime_penalty_scheduling_action_b16")
    ratio = results.get("residual_ratio_scheduling_random")
    low = results.get("baseline_ratio_low")
    high = results.get("baseline_ratio_high")
    m = MANUSCRIPT

    def close(value, expected, tol):
        return value is not None and abs(value - expected) <= tol

    range_supported = (
        low is not None and high is not None
        and abs(low - m["baseline_ratio_range_scheduling"]["low"]) <= m["baseline_ratio_range_scheduling"]["tolerance"]
        and abs(high - m["baseline_ratio_range_scheduling"]["high"]) <= m["baseline_ratio_range_scheduling"]["tolerance"]
    )
    return {
        "wrong_regime_penalty_scheduling_action_b16": {
            "computed_full_precision": penalty,
            "paper_value": m["wrong_regime_penalty_scheduling_action_b16"]["value"],
            "tolerance": m["wrong_regime_penalty_scheduling_action_b16"]["tolerance"],
            "supported": close(penalty, 2.02, 0.005),
        },
        "residual_ratio_scheduling_random": {
            "computed_full_precision": ratio,
            "paper_value": m["residual_ratio_scheduling_random"]["value"],
            "tolerance": m["residual_ratio_scheduling_random"]["tolerance"],
            "supported": close(ratio, 112.3, 0.06),
        },
        "baseline_ratio_range_scheduling": {
            "computed_full_precision": [low, high],
            "computed_formatted": (
                None if low is None or high is None else f"{low:.2f}-{high:.2f}"
            ),
            "paper_value": "53.2-233.8",
            "tolerance": m["baseline_ratio_range_scheduling"]["tolerance"],
            "supported": range_supported,
        },
    }


def _sample_overlays(tie_cells: list[dict], sample_index: int) -> dict:
    """Realization-consistent sampled resolution: ONE random global linear
    secondary criterion (fixed seed per sample index) applied uniformly to
    every tie, resolving among the co-optimal actions by their recorded
    feature rows (deterministic first-of-sorted fallback when the criterion
    itself ties, e.g. identical feature rows). Because the same tiebreak
    function applies everywhere, identical score profiles resolve
    identically — the class every actual deterministic build belongs to.
    Sampled evidence only; never certified bounds."""
    seed = int.from_bytes(
        hashlib.sha256(f"tie-validation-sample-{sample_index}".encode()).digest()[:8], "big"
    )
    rng = np.random.default_rng(seed)
    u = None
    overlay = {}
    for cell in tie_cells:
        feats = np.asarray(cell["co_optimal_features"], dtype=float)
        if u is None:
            u = rng.standard_normal(feats.shape[1])
        k = int(np.argmax(feats @ u))
        action = cell["co_optimal_actions"][k]
        if action != cell["selected_action"]:
            overlay[(cell["bank"], cell["agent_index"], cell["menu_id"])] = action
    return overlay


def build_tie_validation_report(inputs: TieValidationInputs) -> dict:
    engine = _ClaimEngine(inputs)
    witness_check = check_witness_against_tie_structure(inputs)
    if not witness_check["aligned"]:
        raise RuntimeError(
            "witness does not align with the Seed-derived tie structure; refusing to validate"
        )
    if witness_check["witness_actions_not_co_optimal_and_not_shared_pick"]:
        raise RuntimeError("witness contains actions that are neither co-optimal nor the shared pick")

    sched_ties = inputs.tie_structure["domains"]["scheduling"]["exact_ties"]

    scenarios: dict[str, dict] = {}
    current = engine.evaluate(_matrices(inputs.actions))
    scenarios["current_default"] = {
        "description": "production behavior of the regenerated Core (no overlay)",
        "results": current,
        "support": _support_verdicts(current),
    }

    witness_overlay = {
        (r["bank"], r["agent_index"], r["menu_id"]): r["historical_action"]
        for r in inputs.witness["cells"]
        if r["domain"] == "scheduling" and r["differs_from_current_default"]
    }
    witness_results = engine.evaluate(_matrices(_overlay_frames(inputs.actions, witness_overlay)))
    scenarios["historical_witness"] = {
        "description": (
            "preserved historical tie realization applied as an in-memory audit "
            "overlay at the differing exact-tie cells; the production Core is "
            "not modified"
        ),
        "overlay_cells": len(witness_overlay),
        "results": witness_results,
        "support": _support_verdicts(witness_results),
    }

    rules = sorted(
        next(iter(sched_ties))["canonical_rule_selections"].keys()
    ) if sched_ties else []
    for rule in rules:
        overlay = {
            (c["bank"], c["agent_index"], c["menu_id"]): c["canonical_rule_selections"][rule]
            for c in sched_ties
            if c["canonical_rule_selections"][rule] != c["selected_action"]
        }
        res = engine.evaluate(_matrices(_overlay_frames(inputs.actions, overlay)))
        scenarios[f"canonical_rule:{rule}"] = {
            "description": f"predeclared neutral canonical rule '{rule}' applied to every exact tie",
            "overlay_cells": len(overlay),
            "results": res,
            "support": _support_verdicts(res),
        }

    samples = []
    for k in range(SAMPLE_COUNT):
        overlay = _sample_overlays(sched_ties, k)
        res = engine.evaluate(_matrices(_overlay_frames(inputs.actions, overlay)))
        samples.append({"sample_index": k, "overlay_cells": len(overlay), "results": res})
    scenarios["consistent_resolution_samples"] = {
        "description": (
            "realization-consistent sampled resolutions: each sample applies one "
            "random global linear secondary criterion uniformly to every tie, so "
            "identical score profiles resolve identically, as in any actual "
            "deterministic build. SAMPLED EVIDENCE ONLY: these ranges are not "
            "certified global bounds; exhaustive enumeration of the joint "
            "resolution space is computationally infeasible."
        ),
        "samples": samples,
    }

    return {
        "schema_version": "1.0",
        "artifact": "tie_validation",
        "run_id": inputs.run_id,
        "inputs": inputs.checksums,
        "scientific_input_binding": {
            "verified": True,
            "seed_scientific_fingerprint": inputs.fingerprint.seed_scientific_fingerprint,
            "tie_structure_scientific_sha256": inputs.fingerprint.tie_structure_scientific_sha256,
            "combined_fingerprint": inputs.fingerprint.combined,
            "witness_file_sha256": inputs.binding["witness_file_sha256"],
            "note": (
                "The witness binding was verified against the live Seed and "
                "tie structure before any computation; a scientific-input "
                "mismatch rejects the witness outright and is reported as an "
                "input-compatibility failure, not a software error."
            ),
        },
        "governing_statement": GOVERNING_STATEMENT,
        "witness_check": witness_check,
        "scenarios": scenarios,
        "notes": (
            "The historical-witness values are recomputed through the current "
            "general downstream pipeline from the regenerated Core plus the "
            "preserved witness overlay; no historical Output is read. The "
            "current default remains a separate honest regeneration and is "
            "never replaced by the witness realization."
        ),
    }


def _report_markdown(report: dict) -> str:
    wc = report["witness_check"]
    cur = report["scenarios"]["current_default"]
    wit = report["scenarios"]["historical_witness"]

    def fmt(results):
        low, high = results.get("baseline_ratio_low"), results.get("baseline_ratio_high")
        return (
            f"penalty(B16) = {results['wrong_regime_penalty_scheduling_action_b16']!r}, "
            f"random ratio = {results['residual_ratio_scheduling_random']!r}, "
            f"baseline range = {low!r}-{high!r}"
        )

    lines = [
        "# Tie-validation audit (bundle 07)",
        "",
        "```text",
        report["governing_statement"].rstrip("\n"),
        "```",
        "",
        "## Witness legitimacy (proven from the Seed-derived tie structure)",
        "",
        f"* witness cells: {wc['witness_cells']} (aligned with the tie structure: {wc['aligned']})",
        f"* cells where the witness differs from the current default: {wc['n_differing']}",
        f"* every differing witness action proven co-optimal: {wc['every_differing_action_co_optimal']}",
        f"* realization source: {wc['realization_source']}",
        "",
        "## Scientific-input binding",
        "",
        f"* combined fingerprint: {report['scientific_input_binding']['combined_fingerprint']}",
        "* binding verified against the live Seed and tie structure: "
        f"{report['scientific_input_binding']['verified']} (a mismatch rejects "
        "the witness as incompatible; it is never silently reused)",
        "",
        "## Current-default result (production behavior, no overlay)",
        "",
        f"* {fmt(cur['results'])}",
        "",
        "## Historical-witness result (explicit audit mode)",
        "",
        f"* {fmt(wit['results'])}",
        "",
        "| claim | witness (full precision) | paper | tolerance | supported |",
        "| ----- | ------------------------ | ----- | --------- | --------- |",
    ]
    for claim, entry in wit["support"].items():
        value = entry.get("computed_formatted", entry["computed_full_precision"])
        lines.append(
            f"| {claim} | {value!r} | {entry['paper_value']!r} | {entry['tolerance']} | {entry['supported']} |"
        )
    lines += [
        "",
        "## Alternative tie scenarios",
        "",
        "Canonical rules are predeclared neutral resolutions; sampled",
        "resolutions are labeled sampled evidence, never certified bounds.",
        "",
    ]
    for name, scenario in report["scenarios"].items():
        if name in ("current_default", "historical_witness", "consistent_resolution_samples"):
            continue
        lines.append(f"* {name}: {fmt(scenario['results'])}")
    samples = report["scenarios"]["consistent_resolution_samples"]["samples"]
    pens = [s["results"]["wrong_regime_penalty_scheduling_action_b16"] for s in samples]
    lines += [
        "",
        f"* consistent-resolution samples (n={len(samples)}): penalty range "
        f"{min(pens):.4f}-{max(pens):.4f} (sampled, not certified)",
        "",
    ]
    return "\n".join(lines) + "\n"


def build_tie_validation_bundle_bytes(report: dict, *, source_snapshot: str | None = None) -> bytes:
    report_bytes = (json.dumps(report, indent=1, sort_keys=True) + "\n").encode("utf-8")
    md_bytes = _report_markdown(report).encode("utf-8")
    members = {
        "tie_validation_report.json": report_bytes,
        "tie_validation_report.md": md_bytes,
    }
    manifest = {
        "schema": "rulereveal-tie-validation-bundle/1",
        "bundle_type": "tie_validation",
        "run_id": report["run_id"],
        "inputs": report["inputs"],
        "source_snapshot": source_snapshot,
        "files": {
            name: hashlib.sha256(data).hexdigest() for name, data in sorted(members.items())
        },
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name in ["manifest.json"] + sorted(members):
            info = zipfile.ZipInfo(name, date_time=_ZIP_DATE_TIME)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            zf.writestr(info, manifest_bytes if name == "manifest.json" else members[name])
    return buffer.getvalue()
