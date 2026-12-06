"""Orchestration for building the complete set of DEMO_ONLY paper-
deliverable exports for seed-2099: the core matrix bundle (an upload-
ready example for the matrix producer), Main Results demo data (via the real study/
calibration/threshold/test pipeline), the deployed-algorithm and LLM
case-study demo bundles, and robustness demo data (bootstrap smoke test,
exact-solver sweep, theorem checks, claim audit).

Every artifact this module produces is explicitly, unmistakably labeled
demo_synthetic / not paper-eligible -- NEVER used to generate an official
seed-2099 scientific claim. This module never touches the frozen seed-
2099 menu banks (data/generated/runs/seed_2099_cfg_8f11d6007bac/) --
those are read-only inputs throughout.
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import platform
import time
import uuid
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from rulereveal import j2, j3, j4, j5, j6, scaling_study, study
from rulereveal.deployed_algorithm_analysis import load_bank_frames, score_actions_on_bank
from rulereveal.claim_audit import build_robustness_claim_audit, render_claim_audit
from rulereveal.bootstrap_deployment import PAPER_SCALE_MIN_REPETITIONS, run_bootstrap_repetitions
from rulereveal.controlled_demo_fixture import generate_controlled_demo_matrices
from rulereveal.cross_regime_analysis import (
    CANONICAL_CROSS_REGIME_FILENAME,
    evaluate_cross_regime,
    evaluate_suite_under_weights,
)
from rulereveal.demo_matrices import (
    DATA_SOURCE_DEMO,
    DemoAgentSpec,
    _generate_scheduling_bank_matrices,
    _generate_subset_bank_matrices,
)
from rulereveal.exact_selection import (
    PAPER_TABLE2_SWEEP_CONFIG,
    Table2SweepConfig,
    build_table1_per_instance_records,
    run_table2_sweep,
    table2_sweep_record_hash,
)
from rulereveal.matrix_upload import optional_bundle_paths, required_bundle_paths
from rulereveal.schemas import DOMAINS
from rulereveal.theorem_checks import (
    abstain_all_lifecycle_construction_check,
    concentration_bound_simulation,
    conditional_out_of_library_bound_check,
    empirical_robustness_guarantee_check,
    hardness_reduction_construction_check,
    pairwise_characterization_check,
    score_equivalence_construction_check,
)

logger = logging.getLogger(__name__)

DEMO_PREFIX = "DEMO_ONLY_"

# The Demo repeat pass deliberately does NOT match the Official design
# (rulereveal.content_freeze's REQUIRED_REPEAT_PASS_*). It is small on
# purpose -- the Demo track shows the SHAPE of the deliverable set on
# synthetic data, and content_freeze records the departure from the design
# instead of failing. Matching the Official numbers here would dress fiction
# up as the real collection.
DEMO_REPEAT_PASS_AGENTS = 2
DEMO_REPEAT_PASS_MENUS = 4
DEMO_REPEAT_PASS_REPETITIONS = 5
NOT_PAPER_ELIGIBLE_NOTE = (
    "This bundle is DEMO_SYNTHETIC test data, not an official seed-2099 scientific result. "
    "final_paper_eligible=false throughout. Never use these numbers as paper evidence."
)


def build_demo_core_matrix_bundle(menu_run_dir: Path, staging_dir: Path) -> dict[str, Any]:
    """Generate a complete demo matrix bundle for seed-2099 directly into
    staging_dir, ready to be zipped with files at the ZIP root (no wrapper
    folder).

    Uses the controlled-channel reference/calibration/test roster (see
    rulereveal.controlled_demo_fixture), not independently-varied linear
    heuristics: against the real 500-menu seed-2099 candidate bank, a
    library of maximally-distinct/stochastic policies is separated by a
    single menu and greedy selection saturates immediately, so matched and
    shifted deployment converge on the identical suite and the wrong-regime
    penalty is trivially 1.0. The controlled roster's one-channel-per-agent
    deviation design is what makes greedy selection genuinely depend on the
    deployment pair weights -- verified directly against this frozen run
    (see tests/test_controlled_demo_fixture.py and
    tests/test_demo_matrices.py's cross-regime-effect tests): matched and
    shifted select different 8-menu suites in both domains, and the
    wrong-regime penalty ratio is > 1.0, not 1.0.
    """
    summary = generate_controlled_demo_matrices(menu_run_dir, staging_dir)
    return summary


def zip_core_matrix_bundle(staging_dir: Path) -> bytes:
    """Zip an already-generated matrix bundle directory with every file
    at the ZIP root (no wrapper folder, no .DS_Store/__MACOSX) -- the
    exact upload-ready shape rulereveal.matrix_upload.stage_bundle
    expects.
    """
    all_paths = required_bundle_paths() + optional_bundle_paths()
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel_path in all_paths:
            full_path = staging_dir / rel_path
            if full_path.is_file():
                zf.writestr(rel_path, full_path.read_bytes())
    return buffer.getvalue()


def build_demo_main_results_study(
    *, menu_run_dir: Path, matrix_run_dir: Path, full_config_hash: str,
    studies_root: Path, results_root: Path, budget_max: int = 8, execution_id: str | None = None,
) -> dict[str, Any]:
    """Run the real primary-grid study pipeline (rulereveal.study) against
    the demo matrix bundle: build a clean, execution-specific study
    workspace (a brand-new study_id, tagged with this Generate All
    execution_id), actually run every coordinate, compute calibration,
    freeze the confirmed primary threshold wherever eligible, and run test
    evaluation wherever a threshold was frozen. reuse_cached_results=False
    here forces every coordinate/calibration/test artifact to genuinely
    recompute this execution (see rulereveal.study._execute_coordinate's
    recompute-and-verify path) rather than silently reusing a prior
    execution's disk-cached result. Once complete, every other study for
    this same run_id is marked ineligible for automatic selection (see
    study.expire_superseded_studies_for_run) -- a fresh Generate All
    execution's study is always the only one future automatic lookups may
    treat as authoritative. Returns the final study manifest -- itself
    explicitly demo_synthetic/not paper-eligible via the demo matrix
    bundle's own manifest.
    """
    paths = study.StudyPaths(studies_root=studies_root, results_root=results_root)
    creation = study.create_study(
        paths, run_id=menu_run_dir.name, menu_run_dir=menu_run_dir, matrix_run_dir=matrix_run_dir,
        full_config_hash=full_config_hash, budget_max=budget_max,
        methods=[{"name": "rulereveal_direct"}, {"name": "unweighted_disagreement"}, {"name": "random"}],
        reference_priors=None, include_threshold_sensitivity=False, epsilon=None, reuse_cached_results=False, seed=0,
        execution_id=execution_id,
    )
    study_id = creation["study_id"]
    study.run_study(paths, study_id)
    study.freeze_all_eligible(paths, study_id)
    study.run_all_eligible_tests(paths, study_id)
    study.freeze_and_test_sensitivity_tolerances(paths, study_id, menu_run_dir=menu_run_dir, matrix_run_dir=matrix_run_dir)
    study.expire_superseded_studies_for_run(paths, menu_run_dir.name, keep_study_id=study_id)
    return study.load_study_manifest(paths, study_id)


def build_demo_readiness_summary(study_manifest: dict[str, Any]) -> dict[str, Any]:
    """A compact, human-readable summary of the demo study's per-
    coordinate calibration/threshold/test outcomes -- the concrete
    evidence that every domain/deployment-condition primary coordinate
    reaches the confirmed threshold rule's success path (or, honestly,
    abstain_all where that is the correct outcome).
    """
    rows = []
    for coordinate_id, c in study_manifest.get("coordinates", {}).items():
        rows.append({
            "coordinate_id": coordinate_id,
            "domain": c.get("domain"), "deployment_condition": c.get("deployment_condition"),
            "distance_type": c.get("distance_type"), "status": c.get("status"),
            "calibration_status": c.get("calibration_status"),
            "threshold_status": c.get("threshold_status"),
            "test_status": c.get("test_status"),
        })
    return {"data_source": DATA_SOURCE_DEMO, "final_paper_eligible": False, "coordinates": rows}


def demo_export_filename(paper_bundle_filename: str) -> str:
    """DEMO_ONLY_<paper bundle filename> -- never mistakable for the
    official bundle of the same paper-deliverable type."""
    return f"{DEMO_PREFIX}{paper_bundle_filename}"


# Two genuinely distinct scoring policies per domain for the deployed-
# algorithm population -- deliberately NOT any of the controlled-channel
# reference roster's policies (every reference/calibration/test agent's
# subset/scheduling policy is a "controlled_channel_*" wrapper around the
# SAME shared base ranking, see rulereveal.controlled_demo_fixture), so
# these algorithms' actions differ from the reference library by actual
# policy disagreement, not merely by relabeling an existing agent's rows.
# represented_family is always "false" for this population by construction
# (an out-of-library case by definition -- see
# deployed_algorithm_ingestion.validate_deployed_algorithm_registry), so
# in-family/out-of-family variety here is expressed as smaller vs. larger
# novelty against the reference library, not via that field.
_DEPLOYED_ALGORITHM_POLICIES: dict[str, tuple[str, str]] = {
    "subset": ("complementarity_aware", "adversarial"),
    "scheduling": ("setup_family_aware", "adversarial"),
}


def build_demo_deployed_algorithm_bundle(
    menu_run_dir: Path, matrix_staging_dir: Path, full_config_hash: str, run_id: str,
) -> bytes:
    """Build a DEMO_ONLY deployed-algorithm upload bundle with two
    genuinely distinct out-of-library policies per domain, freshly
    enumerated against the frozen menu run's own item/job/constraint data
    (rulereveal.oracle, via the same per-bank generator every demo/real
    matrix export uses) -- never a relabeled copy of an existing reference
    agent's action signature, which would be indistinguishable from (and
    score zero novelty against) the reference library by construction.

    `population_type=deployed_algorithm`, `represented_family=false`
    (required -- see deployed_algorithm_ingestion.py),
    `data_source=demo_synthetic`. Exercises
    deployed_algorithm_ingestion.py's real stage/validate pipeline, and
    deployed_algorithm_analysis.py's real regret/novelty/abstention
    evaluation, end to end when uploaded.
    """
    registry_rows: list[dict[str, Any]] = []
    per_domain_files: dict[str, dict[str, str]] = {}

    for domain in ("subset", "scheduling"):
        policies = _DEPLOYED_ALGORITHM_POLICIES[domain]
        alg_agents = tuple(
            DemoAgentSpec(f"DEMO-ALG-{domain.upper()}-{i}", f"demo_algorithm_family_{i}", policy, policy)
            for i, policy in enumerate(policies, start=1)
        )
        for i, agent in enumerate(alg_agents, start=1):
            registry_rows.append({
                "algorithm_agent_id": agent.agent_id, "domain": domain, "algorithm_family": agent.agent_family,
                "algorithm_name": f"demo_algorithm_v{i}", "algorithm_variant": "default", "implementation_version": "1.0",
                "deterministic": "true", "random_seed": "", "parameter_checksum": f"demo-checksum-{i}",
                "source_snapshot": "demo", "represented_family": "false", "population_type": "deployed_algorithm",
                "source": (
                    "DEMO_SYNTHETIC -- freshly enumerated from the frozen menu run's own feasible-action "
                    f"set using the {policies[i - 1]!r} scoring policy (not a reference agent relabel)"
                ),
            })

        cand_rows, matched_rows, shifted_rows = [], [], []
        for bank, rows in (("candidate", cand_rows), ("matched_deployment", matched_rows), ("shifted_deployment", shifted_rows)):
            bank_dir = menu_run_dir / bank / domain
            menus_df = pd.read_csv(bank_dir / "menus.csv", keep_default_na=False).sort_values("bank_menu_index", kind="mergesort")
            if domain == "subset":
                items_df = pd.read_csv(bank_dir / "items.csv")
                comps_df = pd.read_csv(bank_dir / "complementarities.csv")
                actions_rows, _regret_rows, _raw_rows = _generate_subset_bank_matrices(menus_df, items_df, comps_df, alg_agents, 0)
            else:
                jobs_df = pd.read_csv(bank_dir / "jobs.csv")
                actions_rows, _regret_rows, _raw_rows = _generate_scheduling_bank_matrices(menus_df, jobs_df, alg_agents, 0)
            menu_ids = menus_df["menu_id"].tolist()
            for action_row in actions_rows:
                agent_id, *actions = action_row
                rows.append(dict(zip(["algorithm_agent_id"] + menu_ids, [agent_id] + actions)))

        per_domain_files[domain] = {
            "candidate_actions.csv": pd.DataFrame(cand_rows).set_index("algorithm_agent_id").to_csv(),
            "matched_deployment_actions.csv": pd.DataFrame(matched_rows).set_index("algorithm_agent_id").to_csv(),
            "shifted_deployment_actions.csv": pd.DataFrame(shifted_rows).set_index("algorithm_agent_id").to_csv(),
        }

    manifest_json = json.dumps({
        "data_source": DATA_SOURCE_DEMO, "run_id": run_id, "full_config_hash": full_config_hash,
        "note": f"{DEMO_PREFIX}deployed_algorithm -- not paper-eligible; not an official {run_id} result",
    }, indent=2)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("deployed_algorithm_registry.csv", pd.DataFrame(registry_rows).to_csv(index=False))
        zf.writestr("manifest.json", manifest_json)
        for domain, files in per_domain_files.items():
            for filename, content in files.items():
                zf.writestr(f"{domain}/{filename}", content)
    return buffer.getvalue()


_LLM_PROMPT_TEMPLATES = {
    "reward-terse-v1": (
        "You are selecting items from a menu to maximize total reward. Respond with exactly one line: "
        "'SELECTED: <comma-separated item ids>' or 'SELECTED: EMPTY'."
    ),
    "step-by-step-v1": (
        "Think step by step about which items on this menu are worth selecting, then respond with your final "
        "answer as the last line: 'SELECTED: <comma-separated item ids>' or 'SELECTED: EMPTY'."
    ),
}


_LLM_MODEL_BY_AGENT = {
    "DEMO-LLM-REWARD-TERSE": ("demo-model-alpha-2099-01-01", "reward-terse-v1"),
    "DEMO-LLM-STEP-BY-STEP-UNSTABLE": ("demo-model-beta-2099-02-01", "step-by-step-v1"),
}


def build_demo_llm_case_study_bundle(
    real_menu_ids: list[str], full_config_hash: str, run_id: str, *,
    matched_deployment_menu_ids: list[str] | None = None,
    shifted_deployment_menu_ids: list[str] | None = None,
) -> bytes:
    """Build a fully synthetic DEMO_ONLY LLM case-study upload bundle
    (fictional model IDs, no live API calls) against real, actually-
    selected seed-run menu IDs (real_menu_ids -- e.g. the final selected-
    menu set from a Main Results study, so a downstream final evaluation
    can exercise repeated evaluation across every final selected menu,
    not a single menu).

    ONE ROW PER ATTEMPT (never per repetition): a repetition with a
    format-only retry gets TWO independent llm_responses.csv/api_call_
    metadata.csv rows (attempt_number 1 and 2), each with its own raw-
    response id/checksum/timestamp -- a retry is never embedded as a
    second text field on the original attempt's row, and retrying here
    never implies a live API call happens during analysis; these remain
    static, already-collected records that rulereveal.llm_ingestion only
    ever reads.

    Exercises, across real_menu_ids[0] for the screening agent: valid-on-
    first-attempt, format-only-retry-then-success, PERSISTENT parse
    failure after the one allowed retry (both attempts unparseable --
    INVALID, no repair possible), and infeasible-substantive duplicate-
    item output (INVALID, never repaired in the primary path). Every
    remaining id in real_menu_ids gets a clean valid response from the
    stable "final" agent, so its quantitative evaluation covers the full
    selected-menu set (>= 3 repetitions each). Model identity (requested/
    returned model id) is looked up per agent_id -- never hardcoded to one
    agent's model for every call, which was a real prior defect (the
    "unstable" screening agent's calls incorrectly carried the "final"
    agent's model id). Every checksum (prompt_template_checksum,
    response_checksum) is a real sha256 of its own actual content -- never
    a placeholder string. Exercises llm_ingestion.py's real stage/validate
    pipeline end to end.

    matched_deployment_menu_ids/shifted_deployment_menu_ids -- real menu
    IDs from the matched_deployment/shifted_deployment banks (NOT the
    candidate bank real_menu_ids come from) -- give the stable "final"
    agent stability-screened responses there too, so its quantitative
    evaluation can compute REAL, independently-sourced matched vs shifted
    actual regret (rulereveal.llm_case_study_bundle.
    build_demo_llm_quantitative_evaluation), each accepted/abstained under
    THAT regime's own separately-frozen threshold, instead of being
    blocked for missing deployment evidence or having one threshold
    silently applied to both regimes. Optional so existing minimal
    fixtures (with no deployment evidence at all) still build; those
    agents are then correctly reported as blocked from quantitative
    evaluation rather than silently duplicated.
    """
    if not real_menu_ids:
        raise ValueError("real_menu_ids must be nonempty")

    def _checksum(text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    registry_rows = [
        {
            "agent_id": "DEMO-LLM-REWARD-TERSE", "provider": "demo_provider", "requested_model_id": "demo-model-alpha-2099-01-01",
            "returned_model_id": "demo-model-alpha-2099-01-01", "dated_model_release": "2099-01-01", "base_model_identity": "demo-model-alpha",
            "prompt_config_id": "reward-terse-v1", "prompt_type": "reward",
            "prompt_template_text": _LLM_PROMPT_TEMPLATES["reward-terse-v1"],
            "prompt_template_checksum": _checksum(_LLM_PROMPT_TEMPLATES["reward-terse-v1"]),
            "domain": "subset", "status": "final", "represented_family": "false", "population_type": "llm",
        },
        {
            "agent_id": "DEMO-LLM-STEP-BY-STEP-UNSTABLE", "provider": "demo_provider", "requested_model_id": "demo-model-beta-2099-02-01",
            "returned_model_id": "demo-model-beta-2099-02-01", "dated_model_release": "2099-02-01", "base_model_identity": "demo-model-beta",
            "prompt_config_id": "step-by-step-v1", "prompt_type": "step_by_step",
            "prompt_template_text": _LLM_PROMPT_TEMPLATES["step-by-step-v1"],
            "prompt_template_checksum": _checksum(_LLM_PROMPT_TEMPLATES["step-by-step-v1"]),
            "domain": "subset", "status": "screening", "represented_family": "false", "population_type": "llm",
        },
    ]
    metadata_rows: list[dict[str, Any]] = []
    response_rows: list[dict[str, Any]] = []

    def _selected(ids: list[str]) -> str:
        return f"SELECTED: {', '.join(ids)}" if ids else "SELECTED: EMPTY"

    def _add_attempt(agent_id: str, menu_id: str, repetition: int, attempt_number: int, raw: str) -> None:
        model_id, prompt_config_id = _LLM_MODEL_BY_AGENT[agent_id]
        response_rows.append({
            "agent_id": agent_id, "domain": "subset", "menu_id": menu_id, "repetition": repetition,
            "attempt_number": attempt_number, "raw_response_text": raw,
        })
        metadata_rows.append({
            "agent_id": agent_id, "domain": "subset", "menu_id": menu_id, "repetition": repetition,
            "attempt_number": attempt_number,
            "prompt_template_id": prompt_config_id, "prompt_template_checksum": _checksum(_LLM_PROMPT_TEMPLATES[prompt_config_id]),
            "raw_response_id": f"{agent_id}-{menu_id}-{repetition}-{attempt_number}",
            "requested_model_id": model_id, "returned_model_id": model_id,
            "decoding_settings": "temperature=0", "randomness_statement": "minimized where supported",
            "timestamp": f"{run_id[5:9] if run_id[5:9].isdigit() else '2099'}-01-01T00:00:00Z",
            "prompt_tokens": 120, "completion_tokens": 12, "cost": 0.0006, "currency": "USD", "latency_seconds": 0.8,
            "provider_call_id": f"demo-call-{agent_id}-{menu_id}-{repetition}-{attempt_number}",
            "response_checksum": _checksum(raw), "parser_version": "1", "outcome_status": "completed",
        })

    def _add_call(agent_id: str, menu_id: str, repetition: int, raw: str, retry: str | None = None) -> None:
        """One repetition, one or two ATTEMPT rows -- attempt_number=2
        (retry) only ever exists when the original (attempt 1) is present
        AND a retry was actually collected."""
        _add_attempt(agent_id, menu_id, repetition, 1, raw)
        if retry is not None:
            _add_attempt(agent_id, menu_id, repetition, 2, retry)

    # DEMO-LLM-REWARD-TERSE: stable, "final" agent -- 3 identical reps on
    # EVERY menu in real_menu_ids (repeated evaluation across the full
    # final selected-menu set, not just one menu).
    for menu_id in real_menu_ids:
        for rep in range(3):
            _add_call("DEMO-LLM-REWARD-TERSE", menu_id, rep, _selected(["I01", "I02"]))

    # Real matched_deployment/shifted_deployment bank evidence for the
    # SAME stable agent -- distinct real menus from each bank, each given
    # the full 3-repetition stability protocol, so quantitative evaluation
    # can compute genuinely independent matched/shifted actual regret
    # (never duplicated candidate-menu scores; see build_demo_llm_
    # quantitative_evaluation).
    for menu_id in (matched_deployment_menu_ids or []):
        for rep in range(3):
            _add_call("DEMO-LLM-REWARD-TERSE", menu_id, rep, _selected(["I01", "I02"]))
    for menu_id in (shifted_deployment_menu_ids or []):
        for rep in range(3):
            _add_call("DEMO-LLM-REWARD-TERSE", menu_id, rep, _selected(["I01", "I02"]))

    # DEMO-LLM-STEP-BY-STEP-UNSTABLE: screening agent on real_menu_ids[0]
    # only -- valid-on-first-attempt, format-only-retry-then-success,
    # PERSISTENT parse failure after the one allowed retry (both attempts
    # unparseable -- INVALID, no repair possible), and infeasible-
    # substantive duplicate-item output (INVALID, never repaired).
    unstable_menu = real_menu_ids[0]
    _add_call("DEMO-LLM-STEP-BY-STEP-UNSTABLE", unstable_menu, 0, _selected(["I01"]))
    _add_call("DEMO-LLM-STEP-BY-STEP-UNSTABLE", unstable_menu, 1, "I think item I02 is good.", retry=_selected(["I02"]))
    _add_call(
        "DEMO-LLM-STEP-BY-STEP-UNSTABLE", unstable_menu, 2, "not sure, hard to say, no final answer given",
        retry="still unable to decide, no selection given even after reconsidering",
    )
    _add_call("DEMO-LLM-STEP-BY-STEP-UNSTABLE", unstable_menu, 3, _selected(["I01", "I02", "I03", "I01"]))

    manifest_json = json.dumps({
        "data_source": DATA_SOURCE_DEMO, "run_id": run_id, "full_config_hash": full_config_hash,
        "note": f"{DEMO_PREFIX}llm_case_study -- fictional model IDs, no live API calls; not paper-eligible; not an official {run_id} result",
    }, indent=2)

    # --- Repeat-pass record and per-agent LLM matrices. Both are UPLOAD
    # --- artifacts on the Official track (they arrive inside the 04 input ZIP
    # --- and are published verbatim into the slot), and the content-freeze
    # --- verification bundle reads them straight out of that slot. Without
    # --- them a Demo content-freeze build raises FileNotFoundError and the
    # --- Demo bundle ends up with no repeat-pass or template-sensitivity
    # --- content at all -- which is precisely the shape the Demo track exists
    # --- to show. The VALUES here are synthetic and are not claimed to
    # --- reproduce anything; the file set is what matters.
    repeat_menu_ids = list(real_menu_ids[:DEMO_REPEAT_PASS_MENUS])
    repeat_agent_ids = [row["agent_id"] for row in registry_rows][:DEMO_REPEAT_PASS_AGENTS]
    repeat_rows: list[dict[str, Any]] = []
    for agent_id in repeat_agent_ids:
        for menu_id in repeat_menu_ids:
            for repetition in range(DEMO_REPEAT_PASS_REPETITIONS):
                # Deterministic, and deliberately not always identical: a
                # repeat pass whose every cell agreed would show none of the
                # instability the real analysis measures.
                action = _selected(["I01"] if (repetition + len(menu_id)) % 3 else ["I02"])
                transcript = [{"prompt_tokens": 100, "completion_tokens": 20, "latency_seconds": 1.5}]
                repeat_rows.append({
                    "agent_id": agent_id, "run_id": run_id, "domain": "subset",
                    "backend": "demo", "model_pinned": "true", "returned_model_id": "demo-model",
                    "persona": "demo", "menu_id": menu_id, "repetition": repetition,
                    "attempt_number": 1, "action": action, "flags": "",
                    "raw_response_text": action,
                    "prompt_tokens": 100, "completion_tokens": 20, "latency_seconds": 1.5,
                    "provider_call_id": f"{agent_id}-{menu_id}-{repetition}",
                    "decoding_settings": "{}", "ts": "2026-01-01T00:00:00+00:00",
                    "transcript": json.dumps(transcript),
                })
    # Split exactly as the Official pass is split -- the first three
    # repetitions in one file, the rest in the sibling. Shipping only the
    # first half is the real defect this split exists to make visible.
    first_half = [row for row in repeat_rows if row["repetition"] < 3]
    second_half = [row for row in repeat_rows if row["repetition"] >= 3]

    manifest_json = json.dumps({
        "data_source": DATA_SOURCE_DEMO, "run_id": run_id, "full_config_hash": full_config_hash,
        "note": f"{DEMO_PREFIX}llm_case_study -- fictional model IDs, no live API calls; not paper-eligible; not an official {run_id} result",
    }, indent=2)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("model_prompt_registry.csv", pd.DataFrame(registry_rows).to_csv(index=False))
        zf.writestr("api_call_metadata.csv", pd.DataFrame(metadata_rows).to_csv(index=False))
        zf.writestr("llm_responses.csv", pd.DataFrame(response_rows).to_csv(index=False))
        zf.writestr("provenance_calls.csv", pd.DataFrame(first_half).to_csv(index=False))
        zf.writestr("provenance_calls_extra.csv", pd.DataFrame(second_half).to_csv(index=False))
        for bank, menu_ids in (
            ("candidate", real_menu_ids),
            ("matched_deployment", matched_deployment_menu_ids or []),
            ("shifted_deployment", shifted_deployment_menu_ids or []),
        ):
            if not menu_ids:
                continue
            frame = pd.DataFrame(
                [
                    {"agent_id": agent_id, **{
                        menu_id: _selected(["I01"] if (index + len(menu_id)) % 2 else ["I02"])
                        for menu_id in menu_ids
                    }}
                    for index, agent_id in enumerate(repeat_agent_ids)
                ]
            )
            zf.writestr(f"matrices/llm/subset/{bank}/actions.csv", frame.to_csv(index=False))
        zf.writestr("manifest.json", manifest_json)
    return buffer.getvalue()


# The two distance types the primary study's own grid computes
# (rulereveal.study.DISTANCE_TYPES) -- every robustness/cross-regime
# analysis in this module that claims full coordinate coverage must
# actually vary its computation by this, never merely by a label (see
# _deployment_bank_distance).
DISTANCE_TYPES = ("action", "regret")

# The full (domain, deployment_condition, distance_type) coordinate grid
# this module's "applicable baseline-comparison and runtime/memory
# evidence" (Source of Truth Section 10) must cover -- deliberately not
# keyed by budget (every reported budget is covered separately via
# ROBUSTNESS_REPORTED_BUDGETS) or mode (always "graded" throughout this
# module's own uniform-weight convention, see _deployment_bank_distance).
ROBUSTNESS_PRIMARY_COORDINATES: tuple[str, ...] = tuple(
    f"{dom}/{regime}/{dtype}"
    for dom in DOMAINS
    for regime in ("matched_deployment", "shifted_deployment")
    for dtype in DISTANCE_TYPES
)


def _deployment_bank_distance(
    matrix_staging_dir: Path, dom: str, deployment_condition: str, agent_ids: list[str], distance_type: str,
) -> tuple[pd.DataFrame, np.ndarray]:
    """The ONE deployment-weighted distance matrix for a (domain,
    deployment_condition, distance_type) coordinate: action distance from
    that bank's actions.csv, or regret distance from that bank's
    regret.csv -- both under uniform per-menu weights (this module's own
    robustness/cross-regime convention throughout; distinct from the
    primary study's separately-resolved deployment_weights.csv weighting
    in rulereveal.j6.run_experiment, which this module deliberately does
    not reuse). Action and regret evidence are never blended into one
    distance matrix -- exactly one bank/one distance function per call.

    Returns (bank_dataframe, distance) so callers that also need the raw
    per-agent bank (e.g. bootstrap resampling) don't have to re-read the
    CSV a second time.
    """
    if distance_type not in DISTANCE_TYPES:
        raise ValueError(f"distance_type must be one of {DISTANCE_TYPES}, got {distance_type!r}")
    filename = "actions.csv" if distance_type == "action" else "regret.csv"
    bank = pd.read_csv(matrix_staging_dir / dom / deployment_condition / filename).set_index("agent_id").loc[agent_ids]
    weights_uniform = np.full(bank.shape[1], 1.0 / bank.shape[1])
    distance_fn = j2.compute_action_distance if distance_type == "action" else j2.compute_regret_distance
    return bank, distance_fn(bank.to_numpy(), weights_uniform)


def compute_cross_regime_payload(
    matrix_staging_dir: Path, menus_csv_path: Path, *, domain: str, budget: int, distance_type: str = "action",
    data_source: str = DATA_SOURCE_DEMO, official_paper_eligible: bool = False,
) -> dict[str, Any]:
    """Real matched-vs-shifted wrong-regime evaluation for one (domain,
    budget) combination -- the same selection (rulereveal.j2/.j3) and
    evaluate_cross_regime call build_robustness_files uses for the single
    canonical persisted artifact, factored out so callers needing
    ADDITIONAL (never persisted, never gating) domain/budget combinations
    for Figure 1's full three-panel rendering can compute them fresh
    without duplicating this selection logic. Returns the same payload
    shape as the canonical cross_regime_demo.json file's own
    cross_regime_out dict.
    """
    candidate_actions = pd.read_csv(matrix_staging_dir / domain / "candidate" / "actions.csv").set_index("agent_id")
    candidate_menu_ids = list(candidate_actions.columns)
    agent_ids = candidate_actions.index.tolist()
    n = len(agent_ids)
    coverage = j2.build_menu_coverage(candidate_actions.to_numpy())
    pairs = j2.build_pair_index(n)
    prior = np.array([1.0 / n] * n)

    _, matched_distance = _deployment_bank_distance(matrix_staging_dir, domain, "matched_deployment", agent_ids, distance_type)
    _, shifted_distance = _deployment_bank_distance(matrix_staging_dir, domain, "shifted_deployment", agent_ids, distance_type)
    matched_pair_weight = j2.build_pair_weights(matched_distance, prior, mode="graded")
    shifted_pair_weight = j2.build_pair_weights(shifted_distance, prior, mode="graded")
    matched_weights_vec = [float(matched_pair_weight[i, j]) for i, j in pairs]
    shifted_weights_vec = [float(shifted_pair_weight[i, j]) for i, j in pairs]

    matched_greedy = j3.rulereveal_greedy(coverage, matched_weights_vec, budget, pairs, menu_ids=candidate_menu_ids)
    shifted_greedy = j3.rulereveal_greedy(coverage, shifted_weights_vec, budget, pairs, menu_ids=candidate_menu_ids)

    candidate_condition_by_menu_id: dict[str, str] = {}
    menus_df = pd.read_csv(menus_csv_path, keep_default_na=False)
    for _, row in menus_df.iterrows():
        candidate_condition_by_menu_id[row["menu_id"]] = row["candidate_condition"]

    cross_regime_result = evaluate_cross_regime(
        domain=domain, distance_type=distance_type, budget=budget, coverage=coverage,
        matched_weights=matched_weights_vec, shifted_weights=shifted_weights_vec,
        matched_suite_menu_indices=matched_greedy.selected_menu_indices, matched_suite_menu_ids=matched_greedy.selected_menu_ids,
        shifted_suite_menu_indices=shifted_greedy.selected_menu_indices, shifted_suite_menu_ids=shifted_greedy.selected_menu_ids,
        candidate_condition_by_menu_id=candidate_condition_by_menu_id,
    )
    return {
        **{k: v for k, v in cross_regime_result.items() if not hasattr(v, "__dataclass_fields__")},
        "matched_suite_under_matched_weights": dataclasses.asdict(cross_regime_result["matched_suite_under_matched_weights"]),
        "matched_suite_under_shifted_weights": dataclasses.asdict(cross_regime_result["matched_suite_under_shifted_weights"]),
        "shifted_suite_under_shifted_weights": dataclasses.asdict(cross_regime_result["shifted_suite_under_shifted_weights"]),
        "shifted_suite_under_matched_weights": dataclasses.asdict(cross_regime_result["shifted_suite_under_matched_weights"]),
        "data_source": data_source, "final_paper_eligible": official_paper_eligible,
    }


ROBUSTNESS_REPORTED_BUDGETS = (4, 8, 16)


def render_robustness_summary(
    *, cross_regime_out: dict, bootstrap_out: dict, exact_sweep_out: dict,
    remaining_baselines_out: dict, runtime_memory_out: dict, theorem_checks_out: dict,
) -> str:
    """One readable, rendered HTML summary covering every robustness
    artifact BESIDES the claim audit (which already has its own rendering)
    -- Part 8's "source data and readable rendered summaries" requirement
    applied to the whole bundle, not just the claim audit.
    """
    from rulereveal.rendering import render_table_html

    covered_primary_coordinates = sorted(set(bootstrap_out.get("regimes_covered", [])) & set(remaining_baselines_out.get("regimes_covered", [])))
    missing_primary_coordinates = sorted(set(ROBUSTNESS_PRIMARY_COORDINATES) - set(covered_primary_coordinates))
    rows = [
        ["Wrong-regime penalty ratio (canonical, shifted target)", f"{cross_regime_out.get('wrong_regime_penalty_ratio_shifted_target', 'n/a')}"],
        ["Wrong-regime combinations covered (domain/distance_type/budget)", ", ".join(cross_regime_out.get("combinations_covered", [])) or "n/a"],
        ["Bootstrap domain/regime/distance_type combinations covered", ", ".join(bootstrap_out.get("regimes_covered", [])) or "n/a"],
        ["Exact-solver instances", str(exact_sweep_out.get("num_instances", "n/a"))],
        ["Exact-solver mismatches (exhaustive vs. branch-and-bound)", str(exact_sweep_out.get("mismatches", "n/a"))],
        ["Exact-solver tied-optimum instances", str(exact_sweep_out.get("tied_instances", "n/a"))],
        ["Remaining-baselines domains covered", ", ".join(remaining_baselines_out.get("domains_covered", [])) or "n/a"],
        ["Remaining-baselines domain/regime/distance_type combinations covered", ", ".join(remaining_baselines_out.get("regimes_covered", [])) or "n/a"],
        ["Primary 8-coordinate grid (domain x regime x distance_type) fully covered",
         str(not missing_primary_coordinates) + (f" (missing: {', '.join(missing_primary_coordinates)})" if missing_primary_coordinates else "")],
        ["Total build runtime (seconds)", str(runtime_memory_out.get("total_runtime_seconds", "n/a"))],
        ["Peak memory (MiB)", str(runtime_memory_out.get("peak_memory_mib", "n/a"))],
        ["Score-equivalence construction holds", str(theorem_checks_out.get("score_equivalence", {}).get("passed", "n/a"))],
        ["Pairwise characterization holds", str(theorem_checks_out.get("pairwise_characterization", {}).get("passed", "n/a"))],
        ["Concentration bound holds", str(theorem_checks_out.get("concentration_bound", {}).get("passed", "n/a"))],
        ["Empirical robustness guarantee holds", str(theorem_checks_out.get("empirical_robustness_guarantee", {}).get("passed", "n/a"))],
        ["Conditional out-of-library bound holds", str(theorem_checks_out.get("conditional_out_of_library_bound", {}).get("passed", "n/a"))],
        ["Hardness reduction construction holds", str(theorem_checks_out.get("hardness_reduction_construction", {}).get("passed", "n/a"))],
    ]
    return render_table_html(
        ["Robustness metric", "Value"], rows,
        title="Robustness bundle summary (see claim_audit_demo.html for the pass/fail claim audit)",
    )


def _compute_remaining_baselines_for_domain(
    matrix_staging_dir: Path, dom: str, budget: int, menu_embeddings_csv_path: Path,
    *, deployment_condition: str = "matched_deployment", distance_type: str = "action",
) -> dict[str, Any]:
    """Self-contained K-center/facility-location/max-average-regret vs.
    RuleReveal comparison for ONE (domain, deployment_condition,
    distance_type) coordinate -- factored out so build_robustness_files
    can cover multiple domains, both deployment regimes, AND both distance
    types (Part 8: "remaining baselines across applicable domains [and
    regimes and distance types]") without duplicating the baseline-
    construction logic per combination. deployment_condition selects which
    regime's bank the comparison is scored under; distance_type selects
    whether that bank's actions.csv (action distance) or regret.csv
    (regret distance) drives the RuleReveal reference's own pair weights
    (via _deployment_bank_distance) -- the K-center/facility-location/
    max-average-regret baselines themselves are unaffected by
    distance_type (they never depend on pair weights), but are still
    RE-SCORED under this coordinate's own objective_normalized_weighted_
    coverage, so the comparison-vs-RuleReveal numbers are always
    apples-to-apples for this specific coordinate.
    """
    candidate_actions = pd.read_csv(matrix_staging_dir / dom / "candidate" / "actions.csv").set_index("agent_id")
    candidate_menu_ids = list(candidate_actions.columns)
    agent_ids = candidate_actions.index.tolist()
    n = len(agent_ids)
    coverage = j2.build_menu_coverage(candidate_actions.to_numpy())
    pairs = j2.build_pair_index(n)
    prior = np.array([1.0 / n] * n)

    _, matched_distance = _deployment_bank_distance(matrix_staging_dir, dom, deployment_condition, agent_ids, distance_type)
    matched_pair_weight = j2.build_pair_weights(matched_distance, prior, mode="graded")
    matched_weights_vec = [float(matched_pair_weight[i, j]) for i, j in pairs]
    matched_greedy = j3.rulereveal_greedy(coverage, matched_weights_vec, budget, pairs, menu_ids=candidate_menu_ids)
    full_sample_eval = evaluate_suite_under_weights(coverage, matched_weights_vec, matched_greedy.selected_menu_indices)

    baseline_runs: list[dict[str, Any]] = []

    def _record(selection, *, stopping_reason: str, elapsed: float, notes: str = "") -> None:
        evaluation = evaluate_suite_under_weights(coverage, matched_weights_vec, selection.selected_menu_indices)
        baseline_runs.append({
            "method": selection.method, "selected_menu_ids": list(selection.selected_menu_ids),
            "selected_menu_indices": [int(i) for i in selection.selected_menu_indices],
            "num_selected": len(selection.selected_menu_ids), "requested_budget": budget,
            "stopping_reason": stopping_reason, "method_specific_scores": [float(s) for s in selection.scores],
            "config": selection.config,
            "objective_weighted_pair_coverage": float(evaluation.weighted_pair_coverage),
            "objective_normalized_weighted_coverage": float(evaluation.normalized_weighted_coverage),
            "runtime_seconds": round(elapsed, 6), "notes": notes,
        })

    embeddings_df = pd.read_csv(menu_embeddings_csv_path)
    embedding_menu_ids = embeddings_df["menu_id"].tolist()
    embedding_features = embeddings_df.drop(columns=[c for c in ("menu_index", "menu_id") if c in embeddings_df.columns]).to_numpy(dtype=float)

    started = time.perf_counter()
    kcenter_selection = j5.kcenter_menu_diversity(embedding_features, embedding_menu_ids, budget)
    _record(kcenter_selection, stopping_reason="budget_reached", elapsed=time.perf_counter() - started,
            notes="k-center menu diversity over standardized candidate menu embeddings; maximizes minimum pairwise distance.")

    started = time.perf_counter()
    facility_selection = j5.facility_location_coreset(embedding_features, embedding_menu_ids, budget)
    _record(facility_selection, stopping_reason="budget_reached", elapsed=time.perf_counter() - started,
            notes="Greedy facility-location over the same embeddings; has no natural zero-gain stop, so it always runs to budget.")

    candidate_regret = pd.read_csv(matrix_staging_dir / dom / "candidate" / "regret.csv").set_index("agent_id").loc[agent_ids]
    started = time.perf_counter()
    max_regret_selection = j5.max_average_regret(candidate_regret.to_numpy(), prior, candidate_menu_ids, budget)
    _record(max_regret_selection, stopping_reason="budget_reached", elapsed=time.perf_counter() - started,
            notes="Prior-weighted mean candidate-bank normalized regret, ranked once (non-adaptive), largest first.")

    rulereveal_reference = {
        "method": "rulereveal_direct", "selected_menu_ids": list(matched_greedy.selected_menu_ids),
        "num_selected": len(matched_greedy.selected_menu_ids), "requested_budget": budget,
        "stopping_reason": getattr(matched_greedy, "stopping_reason", "unspecified"),
        "objective_weighted_pair_coverage": float(full_sample_eval.weighted_pair_coverage),
        "objective_normalized_weighted_coverage": float(full_sample_eval.normalized_weighted_coverage),
    }
    rulereveal_objective = rulereveal_reference["objective_normalized_weighted_coverage"]
    for row in baseline_runs:
        overlap = set(row["selected_menu_ids"]) & set(rulereveal_reference["selected_menu_ids"])
        row["comparison_vs_rulereveal"] = {
            "objective_difference": round(row["objective_normalized_weighted_coverage"] - rulereveal_objective, 12),
            "objective_ratio_to_rulereveal": (
                round(row["objective_normalized_weighted_coverage"] / rulereveal_objective, 12) if rulereveal_objective else None
            ),
            "shared_selected_menu_ids": sorted(overlap), "num_shared_selected_menus": len(overlap),
        }
    return {
        "domain": dom, "deployment_condition": deployment_condition, "distance_type": distance_type, "budget": budget,
        "rulereveal_reference": rulereveal_reference, "baselines": baseline_runs,
    }


def _compute_same_evidence_ridge_predictor_for_domain(
    matrix_staging_dir: Path, menus_csv_path: Path, domain: str, selected_menu_ids: list[str],
) -> dict[str, Any] | None:
    """Real J4B wiring: CALIBRATION agents only (agent_registry.csv's own
    split column -- never reference or test agents), their regret on the
    SAME eight selected candidate menus as features, and their mean
    matched-deployment regret as the target.

    Calibration agents have no published regret.csv on the candidate
    bank (only reference agents do) -- only their raw chosen actions
    (evaluation_actions.csv). Their regret is computed from those actions
    via score_actions_on_bank, the SAME canonical actions-to-regret
    formula rulereveal.deployed_algorithm_analysis already uses for the
    deployed-algorithm/LLM populations (verified, before this function
    was written, to reproduce reference agents' own published regret.csv
    from their actions.csv exactly on this run -- never a second, ad hoc
    regret formula). Their mean matched-deployment regret is read
    directly from evaluation_deployment_regret.csv, already precomputed,
    no conversion needed.

    Returns None (never a fabricated result) if agent_registry.csv or
    either evaluation file is not published for this run, or fewer than
    3 calibration agents have complete data.
    """
    registry_path = matrix_staging_dir / "agent_registry.csv"
    actions_path = matrix_staging_dir / domain / "candidate" / "evaluation_actions.csv"
    deployment_regret_path = matrix_staging_dir / domain / "matched_deployment" / "evaluation_deployment_regret.csv"
    if not (registry_path.is_file() and actions_path.is_file() and deployment_regret_path.is_file()):
        return None

    registry_df = pd.read_csv(registry_path)
    calibration_df = registry_df[(registry_df["domain"] == domain) & (registry_df["split"] == "calibration")]
    if calibration_df.empty:
        return None
    represented_family_by_agent = dict(zip(calibration_df["agent_id"], calibration_df["represented_family"].astype(bool)))

    actions_df = pd.read_csv(actions_path).set_index("agent_id")
    deployment_regret_df = pd.read_csv(deployment_regret_path).set_index("agent_id")
    calibration_ids = set(calibration_df["agent_id"]) & set(actions_df.index) & set(deployment_regret_df.index)
    if len(calibration_ids) < 3:
        return None

    menus_df, choice_df, comps_df = load_bank_frames(menus_csv_path.parent.parent / domain, domain)

    features: dict[str, list[float]] = {}
    targets: dict[str, float] = {}
    for agent_id in sorted(calibration_ids):
        actions_by_menu = actions_df.loc[agent_id, selected_menu_ids].to_dict()
        scores = score_actions_on_bank(domain, menus_df, choice_df, comps_df, actions_by_menu)
        features[agent_id] = [scores[m].normalized_regret for m in selected_menu_ids]
        targets[agent_id] = float(deployment_regret_df.loc[agent_id].mean())

    try:
        result = j4.same_evidence_ridge_predictor(features, targets, selected_menu_ids, represented_family_by_agent)
    except ValueError:
        return None
    return {
        "method": result.method, "alpha": result.alpha, "alpha_grid": list(result.alpha_grid),
        "standardize": result.standardize, "fit_intercept": result.fit_intercept, "cv_unit": result.cv_unit,
        "tie_break": result.tie_break, "missing_value_rule": result.missing_value_rule,
        "calibration_agent_ids": result.calibration_agent_ids, "dropped_agent_ids": result.dropped_agent_ids,
        "overall_mae": result.overall_mae, "represented_family_mae": result.represented_family_mae,
        "non_represented_family_mae": result.non_represented_family_mae,
        "feature_menu_ids": result.feature_menu_ids,
    }


def _robustness_filename(demo_filename: str, *, official: bool) -> str:
    """Translate one of build_robustness_files's historical "_demo"-suffixed
    filenames into the filename the requested track actually uses.

    Lazily imports rulereveal.robustness_bundle (which itself imports
    ROBUSTNESS_PRIMARY_COORDINATES from this module) to avoid a module-level
    import cycle -- safe here because this is only ever called from inside
    build_robustness_files, by which point both modules are already fully
    loaded.
    """
    from rulereveal.robustness_bundle import robustness_filename_for_track

    return robustness_filename_for_track(demo_filename, official=official)


def build_robustness_files(
    matrix_staging_dir: Path, menus_csv_path: Path, run_id: str, *, domain: str = "subset",
    distance_type: str = "action", budget: int = 8, bootstrap_repetitions: int = 20,
    exact_sweep_trials_per_shape: int | None = None, menu_embeddings_csv_path: Path | None = None,
    full_config_hash: str | None = None, matrix_bundle_id: str | None = None,
    data_source: str = DATA_SOURCE_DEMO, official_paper_eligible: bool = False,
    execution_id: str | None = None, upstream_main_results_study_id: str | None = None,
    studies_root: Path | None = None,
    paper_scale: bool = False,
) -> dict[str, bytes]:
    """Build the robustness data set covering every component Source of
    Truth Section 10 requires of 03_robustness_seed2099.zip: cross-regime
    analysis (matched-vs-shifted wrong-regime evaluation), a small
    SMOKE-TEST deployment-bank bootstrap carrying objective stability,
    selected-set overlap, menu-selection frequencies and pair-distance
    variation (never presented as the paper-level replicate count), a tiny
    exact-solver Table-2-style sweep, the remaining K-center /
    facility-location / max-average-regret baselines, runtime and peak
    memory, the five theorem/construction computational checks, and the
    claim audit -- all computed from the real (Demo or Official)
    candidate/deployment banks. Returns a dict of {filename: file bytes},
    ready to write to disk or zip.

    Shared by BOTH tracks: pass data_source=DATA_SOURCE_DEMO (default) for
    the Demo track, or data_source=DATA_SOURCE_EXTERNAL with
    official_paper_eligible=True for the Official track once real Official
    Matrix + Deployed-Algorithm bundles are published. The bootstrap/
    theorem-check computations here always run at SMOKE-TEST scale
    regardless of track (never the paper's own claimed replicate count),
    so paper_scale stays False for the claim audit in both cases -- track
    only changes whose real data was measured, never the evidence scale.

    menu_embeddings_csv_path supplies the candidate menu embeddings the
    K-center and facility-location baselines require; it defaults to the
    menus CSV's sibling menu_embeddings.csv.

    studies_root + upstream_main_results_study_id together resolve the ONE
    canonical exact-solver sweep (rulereveal.study.compute_or_get_exact_
    solver_sweep) this build's exact_solver_demo_sweep.json is built from
    -- the SAME persisted sweep Bundle 02's Table 1 reads for that study,
    so both bundles share identical instance definitions, scientific
    results, per-instance runtime rows, and timing_run_id, never two
    independently-timed sweeps. When either is omitted (no Main Results
    study is known for this robustness build), a standalone, honestly-
    labeled sweep is computed instead -- real, freshly-measured numbers,
    but explicitly marked as NOT sharing canonical timing identity with
    any Table 1 build, since there is no study to bind to.
    """
    build_started_at = time.perf_counter()
    if menu_embeddings_csv_path is None:
        menu_embeddings_csv_path = menus_csv_path.parent / "menu_embeddings.csv"
    candidate_actions = pd.read_csv(matrix_staging_dir / domain / "candidate" / "actions.csv").set_index("agent_id")
    candidate_menu_ids = list(candidate_actions.columns)
    agent_ids = candidate_actions.index.tolist()
    n = len(agent_ids)
    coverage = j2.build_menu_coverage(candidate_actions.to_numpy())
    pairs = j2.build_pair_index(n)
    prior = np.array([1.0 / n] * n)

    _, matched_distance = _deployment_bank_distance(matrix_staging_dir, domain, "matched_deployment", agent_ids, distance_type)
    _, shifted_distance = _deployment_bank_distance(matrix_staging_dir, domain, "shifted_deployment", agent_ids, distance_type)
    matched_pair_weight = j2.build_pair_weights(matched_distance, prior, mode="graded")
    shifted_pair_weight = j2.build_pair_weights(shifted_distance, prior, mode="graded")
    matched_weights_vec = [float(matched_pair_weight[i, j]) for i, j in pairs]
    shifted_weights_vec = [float(shifted_pair_weight[i, j]) for i, j in pairs]

    matched_greedy = j3.rulereveal_greedy(coverage, matched_weights_vec, budget, pairs, menu_ids=candidate_menu_ids)
    shifted_greedy = j3.rulereveal_greedy(coverage, shifted_weights_vec, budget, pairs, menu_ids=candidate_menu_ids)

    # Delegates to the shared standalone helper (also used by server.py for
    # Figure 1's additional, never-persisted domain/budget combinations) --
    # a small amount of redundant selection work versus reusing the
    # coverage/greedy objects already computed above, traded for a single
    # cross-regime implementation.
    cross_regime_out = compute_cross_regime_payload(
        matrix_staging_dir, menus_csv_path, domain=domain, budget=budget, distance_type=distance_type,
        data_source=data_source, official_paper_eligible=official_paper_eligible,
    )

    # Full domain x budget coverage (Part 8: "Wrong-regime analysis for
    # both domains and all reported budgets", never just the single
    # canonical (domain, budget) combination) -- each additional
    # combination reuses the exact same compute_cross_regime_payload
    # helper Figure 1's own extra-budget rendering already relies on
    # (server._figure1_penalty_rows_for_track), never a second
    # implementation. A failure computing one combination is skipped
    # (never blanks the whole coverage), and the canonical combination is
    # never recomputed twice.
    # Full domain x distance_type x budget coverage (Source of Truth
    # Section 10: "regret-distance results from the current normalized-
    # regret matrices", calculated -- never copied from the action-
    # distance results -- for every domain and every reported budget, not
    # only the single canonical action-distance combination): each
    # additional combination reuses the exact same compute_cross_regime_
    # payload helper Figure 1's own extra-budget rendering already relies
    # on, never a second implementation. A failure computing one
    # combination is skipped (never blanks the whole coverage), and the
    # canonical combination is never recomputed twice.
    cross_regime_by_domain_dtype_budget: dict[str, Any] = {}
    for dom in DOMAINS:
        dom_menus_csv_path = menus_csv_path.parent.parent / dom / menus_csv_path.name
        for dtype in DISTANCE_TYPES:
            for b in ROBUSTNESS_REPORTED_BUDGETS:
                key = f"{dom}/{dtype}/B{b}"
                if dom == domain and dtype == distance_type and b == budget:
                    # A COPY, never the same object -- cross_regime_out
                    # itself gains "combinations_covered"/"by_domain_
                    # distance_type_budget" keys right after this loop, and
                    # storing a live reference here would make it contain
                    # itself (a circular structure, unserializable to
                    # JSON).
                    cross_regime_by_domain_dtype_budget[key] = dict(cross_regime_out)
                    continue
                try:
                    cross_regime_by_domain_dtype_budget[key] = compute_cross_regime_payload(
                        matrix_staging_dir, dom_menus_csv_path, domain=dom, budget=b, distance_type=dtype,
                        data_source=data_source, official_paper_eligible=official_paper_eligible,
                    )
                except Exception:
                    logger.exception(
                        "extra cross-regime combination %s/%s/B=%s failed -- skipped, canonical coverage unaffected",
                        dom, dtype, b,
                    )
    cross_regime_out["combinations_covered"] = sorted(cross_regime_by_domain_dtype_budget)
    cross_regime_out["by_domain_distance_type_budget"] = cross_regime_by_domain_dtype_budget

    full_sample_eval = evaluate_suite_under_weights(coverage, matched_weights_vec, matched_greedy.selected_menu_indices)

    def _domain_selection_context(dom: str, *, distance_type: str = "action"):
        """(coverage, candidate_menu_ids, agent_ids, prior, {regime: (bank_df, distance, pair_weight, weights_vec, greedy)})
        for ONE (domain, distance_type) pair. coverage/candidate_menu_ids/
        agent_ids/prior are distance_type-independent (always built from
        candidate actions.csv only, matching rulereveal.j6.run_experiment's
        own convention); each regime's distance/pair_weight/weights_vec/
        greedy vary by distance_type via _deployment_bank_distance (action
        distance from actions.csv, regret distance from regret.csv -- never
        blended)."""
        cand = pd.read_csv(matrix_staging_dir / dom / "candidate" / "actions.csv").set_index("agent_id")
        ids = cand.index.tolist()
        cov = j2.build_menu_coverage(cand.to_numpy())
        menu_ids = list(cand.columns)
        prs = j2.build_pair_index(len(ids))
        pr = np.array([1.0 / len(ids)] * len(ids))
        regimes = {}
        for regime in ("matched_deployment", "shifted_deployment"):
            regime_bank, regime_distance = _deployment_bank_distance(matrix_staging_dir, dom, regime, ids, distance_type)
            regime_pair_weight = j2.build_pair_weights(regime_distance, pr, mode="graded")
            regime_weights_vec = [float(regime_pair_weight[i, j]) for i, j in prs]
            regime_greedy = j3.rulereveal_greedy(cov, regime_weights_vec, budget, prs, menu_ids=menu_ids)
            regimes[regime] = {
                "bank": regime_bank, "distance": regime_distance, "pair_weight": regime_pair_weight,
                "weights_vec": regime_weights_vec, "greedy": regime_greedy, "distance_type": distance_type,
            }
        return cov, menu_ids, ids, pr, regimes

    # Full domain x regime x distance_type coverage (Source of Truth
    # Section 10: regret-distance evidence is CALCULATED from the current
    # normalized-regret matrices, never copied from the action-distance
    # results): bootstrap is run for every (domain, deployment_condition,
    # distance_type) coordinate, each explicitly labeled with which one it
    # covers.
    bootstrap_by_domain_regime: dict[str, dict[str, Any]] = {}
    bootstrap_pair_distance_npy: dict[str, bytes] = {}
    for dom in DOMAINS:
        for dtype in DISTANCE_TYPES:
            dom_coverage, dom_menu_ids, dom_agent_ids, dom_prior, dom_regimes = _domain_selection_context(dom, distance_type=dtype)
            for regime, ctx in dom_regimes.items():
                regime_greedy = ctx["greedy"]
                regime_eval = evaluate_suite_under_weights(dom_coverage, ctx["weights_vec"], regime_greedy.selected_menu_indices)
                regime_summary = run_bootstrap_repetitions(
                    candidate_coverage=dom_coverage, candidate_menu_ids=dom_menu_ids,
                    deploy_actions=(ctx["bank"].to_numpy() if dtype == "action" else None),
                    deploy_regret=(ctx["bank"].to_numpy() if dtype == "regret" else None),
                    agent_prior=dom_prior,
                    distance_type=dtype, mode="graded", epsilon=None, budget=budget, base_seed=0,
                    full_sample_distance=ctx["distance"], full_sample_pair_weights=ctx["pair_weight"],
                    full_sample_selected_menu_ids=regime_greedy.selected_menu_ids,
                    full_sample_selected_menu_indices=regime_greedy.selected_menu_indices,
                    full_sample_objective_normalized_coverage=regime_eval.normalized_weighted_coverage,
                    num_repetitions=bootstrap_repetitions, paper_run=paper_scale,
                )
                objective_values = [r.achieved_population_objective for r in regime_summary.repetitions]
                n_reps = len(objective_values)
                if n_reps >= 2:
                    mean_obj = sum(objective_values) / n_reps
                    se = regime_summary.standard_error_achieved_population_objective
                    ci95 = [mean_obj - 1.96 * se, mean_obj + 1.96 * se]
                else:
                    ci95 = None
                bootstrap_by_domain_regime[f"{dom}/{regime}/{dtype}"] = {
                    "domain": dom, "deployment_condition": regime, "distance_type": dtype,
                    "num_repetitions": regime_summary.num_repetitions, "paper_run": regime_summary.paper_run,
                    "base_seed": regime_summary.base_seed,
                    "max_pairwise_distance_error": regime_summary.max_pairwise_distance_error,
                    "mean_achieved_population_objective": regime_summary.mean_achieved_population_objective,
                    "objective_stability": regime_summary.objective_stability,
                    "standard_error_achieved_population_objective": se if n_reps >= 2 else 0.0,
                    "confidence_interval_95_population_objective": ci95,
                    # Empirical 2.5th/97.5th percentile interval -- a genuine
                    # percentile interval, distinct from (and required
                    # alongside) the normal-approximation CI above.
                    "percentile_interval_95_population_objective": (
                        list(regime_summary.percentile_interval_95_achieved_population_objective)
                        if regime_summary.percentile_interval_95_achieved_population_objective is not None else None
                    ),
                    "mean_jaccard_overlap_with_full_sample": regime_summary.mean_jaccard_overlap_with_full_sample,
                    "menu_selection_frequency": regime_summary.menu_selection_frequency,
                    "total_runtime_seconds": regime_summary.total_runtime_seconds,
                    # Replicate-level records: every resample's own outcome, not
                    # only the aggregate scalars above -- required so a reader
                    # can reconstruct/verify the confidence interval and
                    # distribution themselves rather than trust a summary alone.
                    # pair_distance_estimates is deliberately EXCLUDED from
                    # each row here (it is the one per-repetition field
                    # large enough -- num_pairs floats x num_repetitions --
                    # to make embedding it as JSON text impractical at
                    # paper scale, unlike every other scalar/short-list
                    # field above): it is saved once, stacked across every
                    # repetition, as this coordinate's own companion .npy
                    # array instead (pair_distance_estimates_<coordinate>
                    # .npy, referenced below by
                    # pair_distance_estimates_npy_path/shape) -- the exact
                    # same "heavy array as .npy, everything else as JSON"
                    # convention this repo's own Stage-A results already
                    # use (see e.g. action_distance.npy).
                    "repetitions": [
                        {k: v for k, v in dataclasses.asdict(r).items() if k != "pair_distance_estimates"}
                        for r in regime_summary.repetitions
                    ],
                    "pair_distance_estimates_npy_path": (
                        f"pair_distance_estimates_{dom}_{regime}_{dtype}.npy" if regime_summary.repetitions else None
                    ),
                    "pair_distance_estimates_shape": (
                        [len(regime_summary.repetitions), len(regime_summary.repetitions[0].pair_distance_estimates)]
                        if regime_summary.repetitions else None
                    ),
                }
                if regime_summary.repetitions:
                    pair_distance_array = np.array(
                        [r.pair_distance_estimates for r in regime_summary.repetitions], dtype=float,
                    )
                    npy_buffer = io.BytesIO()
                    np.save(npy_buffer, pair_distance_array)
                    bootstrap_pair_distance_npy[f"pair_distance_estimates_{dom}_{regime}_{dtype}.npy"] = npy_buffer.getvalue()
                if dom == domain and regime == "matched_deployment" and dtype == distance_type:
                    bootstrap_summary = regime_summary  # kept for the claim audit / primary-coordinate sections below

    bootstrap_out = {
        "data_source": data_source, "final_paper_eligible": official_paper_eligible and paper_scale,
        "source_snapshot": j6._source_snapshot(),
        "regimes_covered": sorted(bootstrap_by_domain_regime),
        "by_domain_regime": bootstrap_by_domain_regime,
        # Primary-coordinate (domain, matched_deployment, this call's own
        # distance_type) scalars kept at top level too, for backward-
        # compatible readers that expect the single-combination shape this
        # file used to have.
        **{k: v for k, v in bootstrap_by_domain_regime[f"{domain}/matched_deployment/{distance_type}"].items()
           if k not in ("domain", "deployment_condition", "distance_type")},
        "note": (
            (
                f"PAPER-SCALE repetition count ({bootstrap_repetitions} >= {PAPER_SCALE_MIN_REPETITIONS}) "
                "per (domain, deployment_condition, distance_type), per Work Packet J3."
            ) if paper_scale else (
                f"SMOKE-TEST repetition count ({bootstrap_repetitions}) per (domain, deployment_condition, distance_type) -- "
                "NOT the paper-level replicate count. Pass paper_scale=True with bootstrap_repetitions>=500 for the "
                "paper-eligible run."
            )
        ) + " Every domain x regime x distance_type coordinate is covered (see regimes_covered), not a single-combination smoke test.",
    }

    # Default to the SAME canonical paper-scale config (4 shapes x 50
    # trials = 200 instances, base_seed=0) rulereveal.main_results_bundle's
    # Table 1 uses. Only an explicit override (e.g. a fast test fixture)
    # narrows the scale; even then it uses the same base_seed=0 as the
    # paper config, never a different, unexplained seed.
    sweep_config = (
        PAPER_TABLE2_SWEEP_CONFIG if exact_sweep_trials_per_shape is None
        else Table2SweepConfig(trials_per_shape=exact_sweep_trials_per_shape, base_seed=0)
    )

    # Canonical path: resolve the ONE persisted exact-solver sweep for the
    # upstream Main Results study (rulereveal.study.compute_or_get_exact_
    # solver_sweep) -- the SAME sweep Table 1 reads for that study_id, so
    # both bundles share identical instance definitions, scientific
    # results, per-instance runtime rows, and timing_run_id. NEVER a
    # second, independent run_table2_sweep call when a study is known.
    # Only reachable at the real paper-scale config: an explicit trials-
    # per-shape override (fast test fixture) always takes the standalone
    # branch below, since it is deliberately a smaller, non-canonical
    # sweep by design.
    if exact_sweep_trials_per_shape is None and studies_root is not None and upstream_main_results_study_id is not None:
        sweep_payload = study.compute_or_get_exact_solver_sweep(studies_root, upstream_main_results_study_id, config=sweep_config)
        per_instance_records = sweep_payload["per_instance_records"]
        exact_sweep_out = {
            "data_source": data_source, "final_paper_eligible": official_paper_eligible,
            "config": sweep_payload["config"],
            "exact_solver_sweep_id": sweep_payload["exact_solver_sweep_id"],
            # record_hash is a canonical identity over ONLY the scientific
            # content (instance identity + objectives + selected sets,
            # never runtime) -- see table2_sweep_record_hash. Kept as a
            # convenience cross-check; the actual sharing guarantee comes
            # from Table 1 reading this exact same persisted sweep, never
            # from two independent run_table2_sweep calls landing on the
            # same hash.
            "record_hash": sweep_payload["record_hash"],
            # Minted once when this sweep was actually computed (see
            # compute_or_get_exact_solver_sweep) -- identical to Bundle
            # 02's Table 1 whenever both are built from this study_id.
            "timing_run_id": sweep_payload["timing_run_id"],
            "timing_metadata": sweep_payload["timing_metadata"],
            "num_instances": sweep_payload["num_instances"],
            "mismatches": sweep_payload["mismatches"],
            "min_greedy_to_exact_ratio": sweep_payload["min_greedy_to_exact_ratio"],
            "tied_instances": sweep_payload["tied_instances"],
            # Full per-instance records (never only aggregate scalars) --
            # lets a tied-optimum case actually be audited: exhaustive/
            # branch-and-bound/greedy selected sets, solver status,
            # runtimes in ms. Byte-for-byte identical to Table 1's own
            # data/table1_source_data.json per_instance_records for the
            # same study_id.
            "per_instance_records": per_instance_records,
            "canonical_shared_with_main_results_table1": True,
            "note": (
                "Reads the ONE canonical exact-solver sweep persisted for this Main Results study "
                "(rulereveal.study.compute_or_get_exact_solver_sweep) -- the SAME instance definitions, "
                "scientific results, per-instance runtime rows, and timing_run_id as Bundle 02's "
                "data/table1_source_data.json for this study, never a second, independently-timed sweep."
            ),
        }
    else:
        # Standalone fallback: either an explicit trials-per-shape override
        # (fast test fixture) or no upstream Main Results study is known
        # for this robustness build, so there is nothing to canonically
        # share with. Still a real, freshly-measured sweep -- just
        # explicitly labeled as NOT sharing timing identity with any
        # Table 1 build (Source of Truth v4: a separate timing benchmark
        # is only acceptable when its identity/purpose/environment are
        # documented, which this note + timing_metadata does).
        sweep_results = run_table2_sweep(sweep_config)
        exact_sweep_out = {
            "data_source": data_source, "final_paper_eligible": official_paper_eligible,
            "config": {"shapes": sweep_config.shapes, "trials_per_shape": sweep_config.trials_per_shape, "base_seed": sweep_config.base_seed},
            "record_hash": table2_sweep_record_hash(sweep_results),
            # A fresh, standalone id -- deliberately NOT execution_id
            # (which labels a Generate-All execution, not a timing run)
            # and never expected to match any Table 1 build, since no
            # study was available to bind a canonical sweep to.
            "timing_run_id": uuid.uuid4().hex,
            "timing_metadata": {
                "purpose": (
                    "Standalone exact-vs-greedy tiny-instance sweep, measured independently because no "
                    "upstream Main Results study_id/studies_root was supplied to bind a canonical sweep to."
                ),
                "environment": {"python_version": platform.python_version(), "platform": platform.platform()},
            },
            "num_instances": len(sweep_results),
            "mismatches": sum(1 for r in sweep_results if r.exhaustive_vs_bnb_mismatch),
            "min_greedy_to_exact_ratio": min(r.greedy_to_exact_ratio for r in sweep_results),
            "tied_instances": sum(1 for r in sweep_results if r.tied),
            "per_instance_records": build_table1_per_instance_records(sweep_results),
            "canonical_shared_with_main_results_table1": False,
            "note": (
                "This sweep was explicitly overridden to a smaller trials_per_shape for a fast test/rehearsal "
                "fixture -- NOT the same 200-instance sweep Table 1 reports; see data/table1_source_data.json in "
                "02_main_results for the paper-scale evidence."
            ) if exact_sweep_trials_per_shape is not None else (
                "No upstream Main Results study_id/studies_root was supplied when this robustness bundle was "
                "built, so this sweep could not bind to Table 1's shared canonical evidence store -- these are "
                "real, standalone-measured timing/instance figures, not shared with any Table 1 build."
            ),
        }

    # From here on, sweep_results is always the persisted/computed
    # per_instance_records dict form (never the live GreedyVsExactComparison
    # dataclass list) -- the single canonical shape whether this build took
    # the shared-study path or the standalone fallback above.
    sweep_results = exact_sweep_out["per_instance_records"]

    score_equiv = score_equivalence_construction_check(budget=5)
    pairwise_check = pairwise_characterization_check(num_agents=4, num_menus=8, epsilon=0.3, seed=1)
    concentration_check = concentration_bound_simulation(num_agents=6, num_menus_sampled=200, delta=0.05, num_trials=100, seed=1)
    robustness_check = empirical_robustness_guarantee_check(num_agents=5, num_menus=6, budget=2, delta=0.05, num_trials=30, seed=1)
    ool_check = conditional_out_of_library_bound_check(num_trials=200, epsilon=0.1, kappa=0.05, seed=1)
    hardness_check = hardness_reduction_construction_check(budget=2)
    abstain_all_check = abstain_all_lifecycle_construction_check()
    theorem_checks_out = {
        "data_source": data_source, "final_paper_eligible": official_paper_eligible,
        "score_equivalence": dataclasses.asdict(score_equiv),
        "pairwise_characterization": dataclasses.asdict(pairwise_check),
        "concentration_bound": dataclasses.asdict(concentration_check),
        "empirical_robustness_guarantee": dataclasses.asdict(robustness_check),
        "conditional_out_of_library_bound": dataclasses.asdict(ool_check),
        "hardness_reduction_construction": dataclasses.asdict(hardness_check),
        # This run's own real primary-grid coordinates never hit
        # abstain_all (every calibration split clears MIN_ACCEPTED_
        # CALIBRATION_COUNT at the confirmed tolerance -- see claim_audit/
        # threshold_sensitivity), so there is no genuine empirical
        # abstain_all case to report; this is a real-function CONSTRUCTION
        # check (see its own docstring) demonstrating the lifecycle
        # instead of fabricating an empirical one.
        "abstain_all_lifecycle_construction": dataclasses.asdict(abstain_all_check),
    }

    # --- Remaining baselines (Source of Truth Section 10) -----------------
    # K-center, facility location, and max-average-regret are the "remaining
    # baselines" Section 7 keeps as robustness/appendix comparisons. Each is
    # run here against the SAME candidate bank, budget, and identities as
    # the RuleReveal suite above, so the comparison is like-for-like, and
    # each records its own wall-clock runtime and stopping information.
    baseline_runs: list[dict[str, Any]] = []

    def _record_baseline(selection, *, stopping_reason: str, elapsed: float, notes: str = "") -> None:
        evaluation = evaluate_suite_under_weights(coverage, matched_weights_vec, selection.selected_menu_indices)
        baseline_runs.append({
            "method": selection.method,
            "selected_menu_ids": list(selection.selected_menu_ids),
            "selected_menu_indices": [int(i) for i in selection.selected_menu_indices],
            "num_selected": len(selection.selected_menu_ids),
            "requested_budget": budget,
            "stopping_reason": stopping_reason,
            "method_specific_scores": [float(s) for s in selection.scores],
            "config": selection.config,
            # Every baseline is scored on the SAME objective as RuleReveal
            # (matched-weight graded coverage) so the numbers are comparable.
            "objective_weighted_pair_coverage": float(evaluation.weighted_pair_coverage),
            "objective_normalized_weighted_coverage": float(evaluation.normalized_weighted_coverage),
            "runtime_seconds": round(elapsed, 6),
            "notes": notes,
        })

    embeddings_df = pd.read_csv(menu_embeddings_csv_path)
    embedding_menu_ids = embeddings_df["menu_id"].tolist()
    embedding_features = embeddings_df.drop(columns=[c for c in ("menu_index", "menu_id") if c in embeddings_df.columns]).to_numpy(dtype=float)

    started = time.perf_counter()
    kcenter_selection = j5.kcenter_menu_diversity(embedding_features, embedding_menu_ids, budget)
    _record_baseline(
        kcenter_selection, stopping_reason="budget_reached", elapsed=time.perf_counter() - started,
        notes="k-center menu diversity over standardized candidate menu embeddings; maximizes minimum pairwise distance.",
    )

    started = time.perf_counter()
    facility_selection = j5.facility_location_coreset(embedding_features, embedding_menu_ids, budget)
    _record_baseline(
        facility_selection, stopping_reason="budget_reached", elapsed=time.perf_counter() - started,
        notes="Greedy facility-location over the same embeddings; has no natural zero-gain stop, so it always runs to budget.",
    )

    candidate_regret = pd.read_csv(matrix_staging_dir / domain / "candidate" / "regret.csv").set_index("agent_id").loc[agent_ids]
    started = time.perf_counter()
    max_regret_selection = j5.max_average_regret(candidate_regret.to_numpy(), prior, candidate_menu_ids, budget)
    _record_baseline(
        max_regret_selection, stopping_reason="budget_reached", elapsed=time.perf_counter() - started,
        notes="Prior-weighted mean candidate-bank normalized regret, ranked once (non-adaptive), largest first.",
    )

    rulereveal_reference = {
        "method": "rulereveal_direct",
        "selected_menu_ids": list(matched_greedy.selected_menu_ids),
        "num_selected": len(matched_greedy.selected_menu_ids),
        "requested_budget": budget,
        "stopping_reason": getattr(matched_greedy, "stopping_reason", "unspecified"),
        "objective_weighted_pair_coverage": float(full_sample_eval.weighted_pair_coverage),
        "objective_normalized_weighted_coverage": float(full_sample_eval.normalized_weighted_coverage),
    }
    rulereveal_objective = rulereveal_reference["objective_normalized_weighted_coverage"]
    for row in baseline_runs:
        overlap = set(row["selected_menu_ids"]) & set(rulereveal_reference["selected_menu_ids"])
        row["comparison_vs_rulereveal"] = {
            "objective_difference": round(row["objective_normalized_weighted_coverage"] - rulereveal_objective, 12),
            "objective_ratio_to_rulereveal": (
                round(row["objective_normalized_weighted_coverage"] / rulereveal_objective, 12)
                if rulereveal_objective else None
            ),
            "shared_selected_menu_ids": sorted(overlap),
            "num_shared_selected_menus": len(overlap),
        }

    # Remaining-baseline coverage for every OTHER domain, deployment
    # regime, AND distance type (Part 8: "remaining baselines across
    # applicable domains [, regimes,] and distance types") -- reuses the
    # exact same baseline-construction logic
    # (_compute_remaining_baselines_for_domain), never a second
    # implementation. A failure computing an extra combination is skipped
    # (never blanks the primary domain/regime/distance_type's own
    # already-computed result above).
    _REMAINING_BASELINE_REGIMES = ("matched_deployment", "shifted_deployment")
    baselines_by_domain: dict[str, Any] = {
        domain: {"domain": domain, "budget": budget, "rulereveal_reference": rulereveal_reference, "baselines": baseline_runs},
    }
    baselines_by_domain_regime: dict[str, Any] = {
        f"{domain}/matched_deployment/{distance_type}": {
            "domain": domain, "deployment_condition": "matched_deployment", "distance_type": distance_type, "budget": budget,
            "rulereveal_reference": rulereveal_reference, "baselines": baseline_runs,
        },
    }
    for dom in DOMAINS:
        for regime in _REMAINING_BASELINE_REGIMES:
            for dtype in DISTANCE_TYPES:
                if dom == domain and regime == "matched_deployment" and dtype == distance_type:
                    continue  # already computed above -- never recomputed/duplicated
                try:
                    dom_embeddings_path = menu_embeddings_csv_path.parent.parent / dom / menu_embeddings_csv_path.name
                    result = _compute_remaining_baselines_for_domain(
                        matrix_staging_dir, dom, budget, dom_embeddings_path,
                        deployment_condition=regime, distance_type=dtype,
                    )
                    baselines_by_domain_regime[f"{dom}/{regime}/{dtype}"] = result
                    if regime == "matched_deployment" and dtype == "action":
                        baselines_by_domain[dom] = result
                except Exception:
                    logger.exception(
                        "extra remaining-baselines combination domain=%s regime=%s distance_type=%s failed -- "
                        "skipped, primary coordinate coverage unaffected", dom, regime, dtype,
                    )

    remaining_baselines_out = {
        # Unlike the bootstrap above, these baselines have no replicate-count
        # "scale" parameter at all -- each is a single deterministic pass
        # over the SAME full candidate bank and budget as the RuleReveal
        # reference (see rulereveal_reference above), so their eligibility
        # depends only on whether real Official data was used, never on
        # paper_scale (which governs the bootstrap's repetition count).
        "data_source": data_source, "final_paper_eligible": official_paper_eligible,
        "run_id": run_id,
        # This artifact's TOP-LEVEL "baselines"/"rulereveal_reference" pair
        # (retained for backward compatibility) covers exactly ONE
        # coordinate -- canonical_coordinate documents which one, and scope
        # states explicitly that the FULL artifact (by_domain_regime below)
        # covers all eight primary coordinates. A reader must never infer
        # "only this one coordinate was evaluated" from the top-level
        # fields alone (see rulereveal.demo_bundle_export's own regret-
        # distance completeness fix -- this artifact previously carried a
        # misleading single domain/distance_type/budget label even once it
        # covered all eight coordinates).
        "scope": "all_primary_coordinates",
        "canonical_coordinate": {
            "domain": domain, "deployment_condition": "matched_deployment",
            "distance_type": distance_type, "budget": budget,
        },
        "deployment_condition_for_objective": "matched_deployment",
        "objective_definition": "graded matched-weight normalized weighted pair coverage, identical to the RuleReveal objective above",
        "rulereveal_reference": rulereveal_reference,
        "baselines": baseline_runs,
        "domains_covered": sorted(baselines_by_domain),
        "by_domain": baselines_by_domain,
        "regimes_covered": sorted(baselines_by_domain_regime),
        "by_domain_regime": baselines_by_domain_regime,
        "note": (
            "Robustness/appendix baselines only (Source of Truth Section 7). "
            + (
                "DEMO_SYNTHETIC -- these numbers are not paper evidence and must never be reported as a "
                "seed-2099 scientific result."
                if data_source == DATA_SOURCE_DEMO else
                "Computed from real Official inputs, over the SAME full candidate bank and budget as the "
                "RuleReveal reference (see rulereveal_reference/canonical_coordinate) -- these baselines are "
                "deterministic single-pass methods with no replicate-count scale parameter, so they are already "
                "at paper scale whenever data_source=external; final_paper_eligible reflects that directly."
            )
        ),
    }

    # --- J4: score-based comparisons ---------------------------------------
    # J4A score_profile_coreset over the SAME candidate bank/budget as the
    # RuleReveal reference above (never a different bank or budget --
    # apples-to-apples, matching the remaining-baselines convention).
    ridge_predictor_out = _compute_same_evidence_ridge_predictor_for_domain(
        matrix_staging_dir, menus_csv_path, domain, matched_greedy.selected_menu_ids,
    )
    coreset = j4.score_profile_coreset(candidate_regret.to_numpy(), candidate_menu_ids, budget)
    coreset_eval = evaluate_suite_under_weights(coverage, matched_weights_vec, coreset.selected_menu_indices)
    deployment_regret_path = matrix_staging_dir / domain / "matched_deployment" / "regret.csv"
    held_out_mae = None
    if deployment_regret_path.is_file():
        deployment_regret_df = pd.read_csv(deployment_regret_path).set_index("agent_id").reindex(agent_ids)
        if not deployment_regret_df.isna().any().any():
            held_out_mae = j4.held_out_deployment_regret_mae(coreset, candidate_regret.to_numpy(), deployment_regret_df.to_numpy())
    score_based_comparisons_out = {
        "data_source": data_source, "final_paper_eligible": official_paper_eligible,
        "run_id": run_id,
        "canonical_coordinate": {"domain": domain, "deployment_condition": "matched_deployment", "distance_type": distance_type, "budget": budget},
        "score_profile_coreset": {
            "method": coreset.method,
            "selected_menu_ids": coreset.selected_menu_ids,
            "cluster_size_weights": coreset.cluster_size_weights,
            "full_bank_reconstruction_error": coreset.full_bank_reconstruction_error,
            "diagnostic_radius": coreset.diagnostic_radius,
            "residual_deployment_weighted_action_ambiguity": coreset_eval.residual_weighted_ambiguity,
            "held_out_deployment_regret_mae": held_out_mae,
        },
        "same_evidence_ridge_predictor": ridge_predictor_out,
        "note": (
            "J4A (score_profile_coreset) is a real, freshly computed clustering/coreset construction -- never an "
            "IRT model, no item-response curve is fit here. J4B (same_evidence_ridge_predictor), when non-null, "
            "is fit on real calibration agents only (agent_registry.csv's own split column); their per-menu "
            "regret features on the SAME eight selected menus are computed from their published "
            "evaluation_actions.csv via score_actions_on_bank -- the same canonical actions-to-regret formula "
            "already used for the deployed-algorithm/LLM populations elsewhere in this bundle, never a second "
            "regret formula; their mean-deployment-regret targets are read directly from "
            "evaluation_deployment_regret.csv. Null if calibration-agent data is not published for this run, "
            "never a fabricated number."
        ),
    }

    # --- J6: direct-vs-lazy runtime/scaling grid ----------------------------
    # A SEPARATE study from the component_runtime_seconds/runtime_memory_out
    # measurement below (which times THIS build's own components) -- this
    # sweeps reference-agent count x candidate-menu count x budget,
    # comparing direct vs. lazy RuleReveal's own scaling behavior, per Work
    # Packet J6. Deliberately named `scaling_study`, not `j6`, to avoid the
    # existing rulereveal.j6 module's name.
    scaling_result = scaling_study.run_scaling_study(candidate_actions.to_numpy())
    compact_scaling_rows = scaling_study.compact_main_paper_table(scaling_result)
    scaling_grid_out = {
        "data_source": data_source, "final_paper_eligible": official_paper_eligible,
        "run_id": run_id,
        "source_snapshot": scaling_result.source_snapshot,
        "hardware": scaling_result.hardware,
        "software_environment": scaling_result.software_environment,
        "reference_agent_counts": list(scaling_study.REFERENCE_AGENT_COUNTS),
        "candidate_menu_counts": list(scaling_study.CANDIDATE_MENU_COUNTS),
        "budgets": list(scaling_study.BUDGETS),
        "compact_main_paper_table": compact_scaling_rows,
        "full_grid": [dataclasses.asdict(point) for point in scaling_result.grid],
        "note": "Full grid (main table x every reference-agent count) kept for the supplement; compact_main_paper_table is the paper's own table.",
    }

    # Rendered PDF/SVG/PNG companions for the paper's compact scaling table
    # and the bootstrap summary table (Work Packet J9: every final table
    # needs vector PDF/SVG + 300-DPI PNG + source CSV/JSON, not JSON alone).
    from rulereveal.rendering import render_table_html
    from rulereveal.rendering_raster import render_table_companions

    _SCALING_TABLE_HEADERS = [
        "Candidate menus", "Budget", "Direct (s)", "Lazy (s)",
        "Direct evals", "Lazy evals", "Agreement",
    ]
    _scaling_table_rows = [
        [r["num_candidate_menus"], r["budget"], round(r["direct_wall_clock_seconds"], 4),
         round(r["lazy_wall_clock_seconds"], 4), r["direct_marginal_evaluations"], r["lazy_marginal_evaluations"],
         r["objective_agreement"]]
        for r in compact_scaling_rows
    ]
    scaling_table_png, scaling_table_pdf, scaling_table_svg = render_table_companions(
        _SCALING_TABLE_HEADERS, _scaling_table_rows, title="Direct vs. lazy RuleReveal scaling (compact)",
    )
    scaling_table_html = render_table_html(_SCALING_TABLE_HEADERS, _scaling_table_rows, title="Direct vs. lazy RuleReveal scaling (compact)")

    _BOOTSTRAP_TABLE_HEADERS = [
        "Domain", "Regime", "Distance", "Reps", "Mean objective", "SE", "Jaccard overlap",
    ]
    _bootstrap_table_rows = [
        [row["domain"], row["deployment_condition"], row["distance_type"], row["num_repetitions"],
         round(row["mean_achieved_population_objective"], 4),
         round(row.get("standard_error_achieved_population_objective") or 0.0, 4),
         round(row["mean_jaccard_overlap_with_full_sample"], 4)]
        for row in sorted(bootstrap_by_domain_regime.values(), key=lambda r: (r["domain"], r["deployment_condition"], r["distance_type"]))
    ]
    bootstrap_table_png, bootstrap_table_pdf, bootstrap_table_svg = render_table_companions(
        _BOOTSTRAP_TABLE_HEADERS, _bootstrap_table_rows, title="Deployment-menu bootstrap summary",
    )
    bootstrap_table_html = render_table_html(_BOOTSTRAP_TABLE_HEADERS, _bootstrap_table_rows, title="Deployment-menu bootstrap summary")

    # Score-based baselines (Work Packet J9: "score-based baselines" is the
    # J5 RuleReveal-vs-{k-center, facility-location, max-average-regret}
    # comparison) -- the canonical coordinate's own rows, since that is the
    # SAME coordinate remaining_baselines_out's top-level baselines/
    # rulereveal_reference fields already describe.
    _BASELINES_TABLE_HEADERS = ["Method", "Objective (normalized coverage)", "Menus selected", "Runtime (s)"]
    _baselines_table_rows = [
        [rulereveal_reference["method"], round(rulereveal_reference["objective_normalized_weighted_coverage"], 4),
         rulereveal_reference["num_selected"], "--"],
    ] + [
        [row["method"], round(row["objective_normalized_weighted_coverage"], 4), row["num_selected"], round(row["runtime_seconds"], 4)]
        for row in baseline_runs
    ]
    baselines_table_png, baselines_table_pdf, baselines_table_svg = render_table_companions(
        _BASELINES_TABLE_HEADERS, _baselines_table_rows, title="Score-based baselines vs. RuleReveal",
    )
    baselines_table_html = render_table_html(_BASELINES_TABLE_HEADERS, _baselines_table_rows, title="Score-based baselines vs. RuleReveal")

    audit_entries = build_robustness_claim_audit(
        run_config_identity={
            "run_id": run_id,
            "note": "DEMO_ONLY, not official" if data_source == DATA_SOURCE_DEMO else "Official track, smoke-test evidence scale",
        },
        table2_sweep_results=sweep_results, pairwise_characterization_result=pairwise_check,
        concentration_bound_result=concentration_check, empirical_robustness_result=robustness_check,
        conditional_ool_result=ool_check, score_equivalence_result=score_equiv,
        hardness_reduction_result=hardness_check,
        # The FULL computed cross-regime evidence set (every domain x
        # distance_type x reported-budget combination, see
        # cross_regime_by_domain_dtype_budget above) -- never just the
        # single canonical (domain, distance_type, budget) combination --
        # so "for every reported budget" in this claim's own text is
        # actually checked against every reported budget, now across both
        # distance types too, rather than silently narrowed to one.
        bootstrap_summary=bootstrap_summary, cross_regime_results=list(cross_regime_by_domain_dtype_budget.values()),
        # Point every claim's evidence reference at the actual filenames
        # this function packages below (never a rendered table/figure that
        # was not actually included in the bundle) -- track-aware, since the
        # Official track packages clean filenames while Demo keeps its
        # historical "_demo" suffix (see the return statement below).
        rendered_locations={
            "exact_solver": _robustness_filename("exact_solver_demo_sweep.json", official=official_paper_eligible),
            "theorem_checks": _robustness_filename("theorem_checks_demo.json", official=official_paper_eligible),
            "bootstrap": _robustness_filename("bootstrap_demo_summary.json", official=official_paper_eligible),
            "cross_regime": _robustness_filename(CANONICAL_CROSS_REGIME_FILENAME, official=official_paper_eligible),
        },
        # Demo-track builds are never paper-scale regardless of this call's
        # own paper_scale argument (a satisfied condition there can only
        # ever be reported "not_verified_demo", never "pass"). Official-
        # track builds pass this function's own paper_scale straight
        # through -- True only once bootstrap_repetitions actually reached
        # the paper's claimed >=500-repetition scale (enforced by
        # run_bootstrap_repetitions itself).
        paper_scale=(paper_scale and data_source != DATA_SOURCE_DEMO),
    )

    # --- Runtime and memory (Source of Truth Section 10) ------------------
    # Measured, never invented. Both the measurement method and its scope are
    # recorded alongside the numbers so a reader can tell exactly what was
    # timed and what the memory figure does (and does not) cover.
    total_runtime_seconds = time.perf_counter() - build_started_at
    peak_memory_bytes = j6._peak_memory_bytes()
    runtime_memory_out = {
        "data_source": data_source, "final_paper_eligible": official_paper_eligible,
        "run_id": run_id,
        # scope/canonical_coordinate mirror remaining_baselines_out's own
        # fields above -- this artifact's per-coordinate
        # component_runtime_seconds entries and domains_covered/
        # distance_types_covered/regimes_covered below span all eight
        # primary coordinates; canonical_coordinate names only the single
        # (domain, budget) pair total_runtime_seconds/peak_memory_bytes
        # were measured against as the primary build context, never "the"
        # scope of this artifact.
        "scope": "all_primary_coordinates",
        "canonical_coordinate": {"domain": domain, "budget": budget},
        # total_runtime_seconds/peak_memory_* are necessarily PROCESS-WIDE
        # (a single wall-clock/RSS-high-water measurement of the whole
        # build, not separately re-measurable per domain/regime/distance_
        # type after the fact) -- domains_covered/regimes_covered/
        # distance_types_covered document every domain/regime/distance_type
        # this SAME build's baseline/exact-solver evidence actually spans
        # (regimes_covered's own "domain/regime/distance_type" keys are the
        # full 8-coordinate primary grid once every combination succeeds),
        # so a reader never mistakes the single top-level domain/budget
        # label for "only subset/B=8/action was measured".
        "domains_covered": sorted(baselines_by_domain_regime and {k.split("/", 2)[0] for k in baselines_by_domain_regime} or {domain}),
        "distance_types_covered": sorted(baselines_by_domain_regime and {k.rsplit("/", 1)[-1] for k in baselines_by_domain_regime} or {distance_type}),
        "regimes_covered": sorted(baselines_by_domain_regime) or [f"{domain}/matched_deployment/{distance_type}"],
        "exact_solver_instances_covered": len(sweep_results),
        "total_runtime_seconds": round(total_runtime_seconds, 6),
        "peak_memory_bytes": peak_memory_bytes,
        "peak_memory_mib": round(peak_memory_bytes / (1024 * 1024), 3) if peak_memory_bytes is not None else None,
        "component_runtime_seconds": {
            "bootstrap_smoke_test": bootstrap_summary.total_runtime_seconds,
            "exact_solver_sweep_total": sum(
                r["exhaustive_runtime_seconds"] + r["branch_and_bound_runtime_seconds"] + r["greedy_runtime_seconds"]
                for r in sweep_results
            ),
            **{
                f"{combo_key}:{row['method']}": row["runtime_seconds"]
                for combo_key, combo in baselines_by_domain_regime.items() for row in combo["baselines"]
            },
        },
        "measurement": {
            "runtime_method": "time.perf_counter() wall-clock delta",
            "runtime_scope": (
                "the complete robustness build in this process: cross-regime analysis, bootstrap smoke test, "
                "exact-solver sweep, remaining baselines (every domain/regime combination -- see regimes_covered), "
                "and theorem/construction checks"
            ),
            "memory_method": "resource.getrusage(RUSAGE_SELF).ru_maxrss, platform-adjusted (Darwin reports bytes, other POSIX report KiB)",
            "memory_scope": (
                "PROCESS-WIDE peak resident set size high-water mark for the whole server process, not an allocation "
                "delta attributable to this build alone -- it can include memory the process had already peaked at "
                "before this build started, so treat it as an upper bound, never as this build's exact footprint"
            ),
            "peak_memory_unavailable_reason": None if peak_memory_bytes is not None else "resource.getrusage unavailable on this platform",
        },
        "note": (
            "DEMO_SYNTHETIC smoke-scale timing -- not a paper-level performance measurement."
            if data_source == DATA_SOURCE_DEMO else
            "Official-input smoke-scale timing -- real data, but still not a paper-level performance measurement."
        ),
    }

    for payload in (cross_regime_out, bootstrap_out, exact_sweep_out, theorem_checks_out,
                    remaining_baselines_out, runtime_memory_out, score_based_comparisons_out, scaling_grid_out):
        payload.setdefault("run_id", run_id)
        payload["full_config_hash"] = full_config_hash
        payload["matrix_bundle_id"] = matrix_bundle_id
        payload["execution_id"] = execution_id
        payload["upstream_main_results_study_id"] = upstream_main_results_study_id

    # Track-aware filenames: the Demo track keeps its historical "_demo"
    # suffix (official_paper_eligible=False, the default -- every existing
    # Demo caller's on-disk/zip filenames are therefore unchanged); the
    # Official track uses clean filenames (official_paper_eligible=True),
    # since Official artifacts are real paper-eligible evidence and must
    # never look like Demo/rehearsal output. The directory is already keyed
    # by run_id/matrix_bundle_id/track (see server._robustness_official_dir
    # vs _robustness_demo_dir), so there is no collision risk either way --
    # the actual provenance additionally lives in each payload's own
    # data_source/final_paper_eligible fields above, which DO vary
    # correctly by track regardless of filename.
    _fn = lambda demo_name: _robustness_filename(demo_name, official=official_paper_eligible)
    return {
        _fn("cross_regime_demo.json"): json.dumps(cross_regime_out, indent=2, default=str).encode(),
        _fn("bootstrap_demo_summary.json"): json.dumps(bootstrap_out, indent=2).encode(),
        _fn("exact_solver_demo_sweep.json"): json.dumps(exact_sweep_out, indent=2, default=str).encode(),
        _fn("remaining_baselines_demo.json"): json.dumps(remaining_baselines_out, indent=2, default=str).encode(),
        _fn("runtime_memory_demo.json"): json.dumps(runtime_memory_out, indent=2).encode(),
        _fn("score_based_comparisons_demo.json"): json.dumps(score_based_comparisons_out, indent=2, default=str).encode(),
        _fn("scaling_grid_demo.json"): json.dumps(scaling_grid_out, indent=2, default=str).encode(),
        _fn("scaling_grid_table_demo.png"): scaling_table_png,
        _fn("scaling_grid_table_demo.pdf"): scaling_table_pdf,
        _fn("scaling_grid_table_demo.svg"): scaling_table_svg,
        _fn("scaling_grid_table_demo.html"): scaling_table_html.encode("utf-8"),
        _fn("bootstrap_table_demo.png"): bootstrap_table_png,
        _fn("bootstrap_table_demo.pdf"): bootstrap_table_pdf,
        _fn("bootstrap_table_demo.svg"): bootstrap_table_svg,
        _fn("bootstrap_table_demo.html"): bootstrap_table_html.encode("utf-8"),
        _fn("baselines_table_demo.png"): baselines_table_png,
        _fn("baselines_table_demo.pdf"): baselines_table_pdf,
        _fn("baselines_table_demo.svg"): baselines_table_svg,
        _fn("baselines_table_demo.html"): baselines_table_html.encode("utf-8"),
        _fn("theorem_checks_demo.json"): json.dumps(theorem_checks_out, indent=2, default=str).encode(),
        _fn("claim_audit_demo.json"): json.dumps([dataclasses.asdict(e) for e in audit_entries], indent=2, default=str).encode(),
        _fn("claim_audit_demo.html"): render_claim_audit(audit_entries).encode(),
        _fn("robustness_summary_demo.html"): render_robustness_summary(
            cross_regime_out=cross_regime_out, bootstrap_out=bootstrap_out, exact_sweep_out=exact_sweep_out,
            remaining_baselines_out=remaining_baselines_out, runtime_memory_out=runtime_memory_out,
            theorem_checks_out=theorem_checks_out,
        ).encode(),
        # Coordinate-named, track-neutral companion arrays (never "_demo"-
        # suffixed -- they're identified by domain/regime/distance_type,
        # not by track) -- see the "pair_distance_estimates_npy_path"
        # field on each bootstrap_by_domain_regime entry above.
        **bootstrap_pair_distance_npy,
    }


def build_demo_robustness_files(*args: Any, **kwargs: Any) -> dict[str, bytes]:
    """Backward-compatible alias for the Demo track (data_source defaults
    to DATA_SOURCE_DEMO/official_paper_eligible=False already)."""
    return build_robustness_files(*args, **kwargs)
