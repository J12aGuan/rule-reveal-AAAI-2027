"""Ingestion/validation for the deployed-algorithm out-of-library case
study (Table 1 / Figure 2a's "Deployed algorithms" row) -- a sibling
workflow to the LLM case study (rulereveal.llm_ingestion), but simpler:
deterministic/randomized optimization algorithms rather than natural-
language model output, so there is no parsing/retry protocol here.

Scientific isolation (identical guarantee to the LLM case study):
deployed algorithms never enter the reference library, never affect pair
weights or menu selection, never enter calibration or threshold
selection, and are evaluated only against the already-frozen primary
threshold, after the primary selected menus are frozen. Validators here
only check STRUCTURE/IDENTITY (unique IDs, no leakage into other agent
pools, well-formed canonical actions); rulereveal.deployed_algorithm_
analysis is what actually computes novelty/regret/abstention, reusing
rulereveal.oracle's authoritative utility/regret formula -- never a
second implementation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from rulereveal.action_canonicalization import validate_canonical_action
from rulereveal.external_population import POPULATION_TYPE_DEPLOYED_ALGORITHM
from rulereveal.schemas import DOMAINS
from rulereveal.zip_staging import stage_zip_bundle

# Bundle layout uploaded via the shared stage -> validate -> publish flow
# (rulereveal.zip_staging): a top-level registry + manifest, plus one
# actions file per domain per bank -- rows=algorithm_agent_id, columns=
# menu_id, cells=canonical action IDs. candidate_actions.csv need only
# cover the frozen selected menus (signature/novelty); the two deployment
# actions files must cover the FULL bank (regret requires every menu).
DEPLOYED_ALGORITHM_BUNDLE_MANIFEST_FILE = "manifest.json"
DEPLOYED_ALGORITHM_BUNDLE_REGISTRY_FILE = "deployed_algorithm_registry.csv"


def deployed_algorithm_bundle_paths() -> set[str]:
    paths = {DEPLOYED_ALGORITHM_BUNDLE_REGISTRY_FILE, DEPLOYED_ALGORITHM_BUNDLE_MANIFEST_FILE}
    for domain in DOMAINS:
        paths.add(f"{domain}/candidate_actions.csv")
        paths.add(f"{domain}/matched_deployment_actions.csv")
        paths.add(f"{domain}/shifted_deployment_actions.csv")
    return paths


def stage_deployed_algorithm_bundle(zip_path: str | Path, staging_dir: str | Path) -> Path:
    """Stage an uploaded deployed-algorithm bundle ZIP, reusing the same
    ZIP-safety infrastructure every bundle-upload flow shares (see
    rulereveal.zip_staging) -- never a second implementation of the
    traversal/symlink/size/executable-content checks.
    """
    return stage_zip_bundle(zip_path, staging_dir, deployed_algorithm_bundle_paths())

DEPLOYED_ALGORITHM_REGISTRY_COLUMNS = [
    "algorithm_agent_id",
    "domain",
    "algorithm_family",
    "algorithm_name",
    "algorithm_variant",
    "implementation_version",
    "deterministic",
    "random_seed",
    "parameter_checksum",
    "source_snapshot",
    "represented_family",
    "population_type",  # always "deployed_algorithm" -- required, never inferred from agent_id/filename/family
    "source",
]

# Informational only (never enforced as generated evidence -- see
# validate_deployed_algorithm_registry's docstring): the paper's own
# screening-pool sizes for this population.
PAPER_REPORTED_POPULATION_COUNTS = {"subset": 24, "scheduling": 14}


def validate_deployed_algorithm_registry(
    registry_df: pd.DataFrame,
    *,
    reference_agent_ids: set[str],
    calibration_agent_ids: set[str],
    test_agent_ids: set[str],
    llm_agent_ids: set[str] = frozenset(),
) -> list[str]:
    """Structural/identity validation of deployed_algorithm_registry.csv.
    Returns a list of error strings (empty if valid) -- never raises, so a
    caller can accumulate every problem before reporting.

    Checks: required columns present; algorithm_agent_id unique;
    represented_family is always "false" (this is an out-of-library
    population by construction -- a "true" here would be a contradiction,
    not a legitimate case); population_type is always exactly
    "deployed_algorithm" (an explicit, required field -- population is
    never inferred from agent_id, filename, or family); no
    algorithm_agent_id collides with any reference/calibration/test/LLM
    agent id (leakage guard); deterministic algorithms record no
    random_seed requirement, but a non-deterministic (randomized)
    algorithm MUST record one, so repeated evaluation is ever reproducible
    or explicitly flagged as not.
    """
    errors: list[str] = []
    missing_columns = [c for c in DEPLOYED_ALGORITHM_REGISTRY_COLUMNS if c not in registry_df.columns]
    if missing_columns:
        return [f"deployed_algorithm_registry.csv missing required column(s): {missing_columns}"]

    ids = registry_df["algorithm_agent_id"].tolist()
    duplicates = sorted({a for a in ids if ids.count(a) > 1})
    if duplicates:
        errors.append(f"duplicate algorithm_agent_id value(s): {duplicates}")

    wrong_population_type = registry_df.loc[
        registry_df["population_type"] != POPULATION_TYPE_DEPLOYED_ALGORITHM, "algorithm_agent_id"
    ].tolist()
    if wrong_population_type:
        errors.append(
            f"population_type must be {POPULATION_TYPE_DEPLOYED_ALGORITHM!r} for every deployed-algorithm agent; "
            f"found otherwise for: {wrong_population_type}"
        )

    non_false_represented = registry_df.loc[
        registry_df["represented_family"].astype(str).str.lower() != "false", "algorithm_agent_id"
    ].tolist()
    if non_false_represented:
        errors.append(
            f"represented_family must be 'false' for every deployed-algorithm agent (out-of-library by "
            f"construction); found otherwise for: {non_false_represented}"
        )

    other_pool_ids = set(reference_agent_ids) | set(calibration_agent_ids) | set(test_agent_ids) | set(llm_agent_ids)
    overlap = sorted(set(ids) & other_pool_ids)
    if overlap:
        errors.append(f"algorithm_agent_id(s) collide with reference/calibration/test/LLM agent ids: {overlap}")

    for _, row in registry_df.iterrows():
        deterministic = str(row["deterministic"]).strip().lower() in ("true", "1")
        if not deterministic and (pd.isna(row["random_seed"]) or str(row["random_seed"]).strip() == ""):
            errors.append(f"agent {row['algorithm_agent_id']!r} is marked non-deterministic but records no random_seed")

    return errors


def population_count_report(registry_df: pd.DataFrame) -> dict[str, dict[str, int | None]]:
    """Informational (never enforcing) comparison of the ingested
    population's per-domain counts against the paper's own reported
    screening-pool sizes. A mismatch is reported, never treated as
    invalid -- per the requirement to never hardcode a claimed paper
    number as generated evidence.
    """
    report: dict[str, dict[str, int | None]] = {}
    for domain, expected in PAPER_REPORTED_POPULATION_COUNTS.items():
        actual = int((registry_df["domain"] == domain).sum()) if "domain" in registry_df.columns else 0
        report[domain] = {"ingested_count": actual, "paper_reported_count": expected, "matches_paper_reported_count": actual == expected}
    return report


def validate_canonical_actions(
    actions_by_menu: dict[str, str], domain: str, valid_choice_ids_by_menu: dict[str, set[str]],
) -> list[str]:
    """Format + item/job-reference validation for one agent's actions
    (menu_id -> canonical action ID), reusing rulereveal.
    action_canonicalization.validate_canonical_action unchanged. Does NOT
    check full feasibility (capacity/max-selected constraints) -- that
    requires re-enumerating that menu's actual feasible-action set, done
    separately by rulereveal.deployed_algorithm_analysis.
    """
    errors: list[str] = []
    for menu_id, action_id in actions_by_menu.items():
        valid_ids = valid_choice_ids_by_menu.get(menu_id)
        try:
            validate_canonical_action(action_id, domain, valid_choice_ids=valid_ids)
        except ValueError as exc:
            errors.append(f"menu {menu_id}: {exc}")
    return errors


def validate_deterministic_repeatability(
    algorithm_agent_id: str, deterministic: bool, repeated_actions: list[dict[str, str]],
) -> list[str]:
    """If an agent is registered deterministic and multiple repetitions of
    its actions were supplied, every repetition must be byte-identical --
    a deterministic algorithm that disagrees with itself indicates a data
    or implementation problem, never silently accepted.
    """
    if not deterministic or len(repeated_actions) < 2:
        return []
    first = repeated_actions[0]
    mismatches = [i for i, rep in enumerate(repeated_actions[1:], start=1) if rep != first]
    if mismatches:
        return [
            f"agent {algorithm_agent_id!r} is registered deterministic but repetition(s) {mismatches} "
            "disagree with repetition 0 -- a deterministic algorithm must reproduce identical actions"
        ]
    return []


def validate_staged_deployed_algorithm_bundle(
    staged_dir: str | Path,
    *,
    reference_agent_ids: set[str],
    calibration_agent_ids: set[str],
    test_agent_ids: set[str],
    llm_agent_ids: set[str] = frozenset(),
    valid_choice_ids_by_domain_and_menu: dict[str, dict[str, set[str]]] | None = None,
) -> dict[str, Any]:
    """Full validation of a staged deployed-algorithm bundle: registry
    structure/identity (validate_deployed_algorithm_registry) plus every
    action file's canonical-ID format and, when the caller supplies each
    menu's real item/job set (valid_choice_ids_by_domain_and_menu), its
    reference validity. Returns a checklist dict mirroring rulereveal.
    matrix_upload.validate_staged_bundle's shape (valid/data_source/
    final_paper_eligible/bundle_errors), never a second, incompatible
    checklist format.
    """
    staged_dir = Path(staged_dir)
    bundle_errors: list[str] = []

    registry_path = staged_dir / DEPLOYED_ALGORITHM_BUNDLE_REGISTRY_FILE
    if not registry_path.is_file():
        return {
            "valid": False, "data_source": None, "final_paper_eligible": False,
            "bundle_errors": [f"missing required file: {DEPLOYED_ALGORITHM_BUNDLE_REGISTRY_FILE}"],
            "population_count_report": None,
        }
    registry_df = pd.read_csv(registry_path)
    bundle_errors.extend(validate_deployed_algorithm_registry(
        registry_df, reference_agent_ids=reference_agent_ids, calibration_agent_ids=calibration_agent_ids,
        test_agent_ids=test_agent_ids, llm_agent_ids=llm_agent_ids,
    ))

    for domain in DOMAINS:
        for filename in (f"{domain}/candidate_actions.csv", f"{domain}/matched_deployment_actions.csv", f"{domain}/shifted_deployment_actions.csv"):
            path = staged_dir / filename
            if not path.is_file():
                bundle_errors.append(f"missing required file: {filename}")
                continue
            actions_df = pd.read_csv(path, index_col=0)
            for menu_id in actions_df.columns:
                valid_ids = (valid_choice_ids_by_domain_and_menu or {}).get(domain, {}).get(menu_id)
                for agent_id, action_id in actions_df[menu_id].items():
                    errs = validate_canonical_actions({menu_id: action_id}, domain, {menu_id: valid_ids} if valid_ids is not None else {})
                    bundle_errors.extend(f"{filename} agent {agent_id!r}: {e}" for e in errs)

    manifest_path = staged_dir / DEPLOYED_ALGORITHM_BUNDLE_MANIFEST_FILE
    data_source = None
    if manifest_path.is_file():
        try:
            data_source = json.loads(manifest_path.read_text(encoding="utf-8")).get("data_source")
        except json.JSONDecodeError:
            bundle_errors.append("manifest.json is not valid JSON")
    else:
        bundle_errors.append(f"missing required file: {DEPLOYED_ALGORITHM_BUNDLE_MANIFEST_FILE}")

    valid = not bundle_errors
    return {
        "valid": valid,
        "data_source": data_source,
        "final_paper_eligible": valid and data_source == "external",
        "bundle_errors": bundle_errors,
        "population_count_report": population_count_report(registry_df) if valid else None,
    }
