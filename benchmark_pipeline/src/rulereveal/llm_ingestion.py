"""LLM response ingestion: the exact parse -> one format-only retry ->
INVALID protocol, and repeated-decision stability screening. Ingests
already-supplied fixture/CSV/JSON records only -- NEVER calls a provider
API.

Response-format contract: a valid reply's final non-blank line is
"SELECTED: <comma-separated item/job ids>" or "SELECTED: EMPTY" for the
explicitly-permitted empty selection (case-insensitive prefix match, so a
model's capitalization does not itself count as a format failure).

Protocol (exact, per the paper-deliverable spec):
  1. Parse the original response.
  2. If parsing fails because of formatting only, allow ONE format-only
     retry (a second response, already supplied by the caller -- this
     module never generates a retry prompt or calls anything).
  3. A substantive failure (infeasible action, wrong-domain reference,
     unknown item/job) is never repaired by a format-only retry.
  4. After the allowed retry, an infeasible or still-unparseable
     substantive output is marked INVALID in the primary analysis.
  5. A deterministic repair is computed SEPARATELY and only ever surfaces
     in a sensitivity analysis -- never substituted into the primary
     result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from rulereveal.action_canonicalization import (
    RESERVED_EMPTY_ACTION_IDS,
    canonicalize_scheduling_action,
    canonicalize_subset_action,
    validate_canonical_action,
)
from rulereveal.deployed_algorithm_ingestion import validate_canonical_actions
from rulereveal.llm_schemas import (
    response_checksum_for,
    validate_api_call_metadata_row,
    validate_model_prompt_registry_row,
    validate_no_secrets,
)
from rulereveal.schemas import BANKS, DOMAINS
from rulereveal.zip_staging import stage_zip_bundle

_SELECTED_PREFIX = "selected:"


def parse_response(text: str | None) -> list[str] | None:
    """Parse a raw response's final non-blank line for the SELECTED:
    contract. Returns the listed ids (empty list for an explicit EMPTY
    selection), or None if unparseable (including a None/missing input).
    """
    if text is None:
        return None
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    if not lines:
        return None
    last = lines[-1]
    if not last.lower().startswith(_SELECTED_PREFIX):
        return None
    rest = last[len(_SELECTED_PREFIX):].strip()
    if rest.upper() == "EMPTY":
        return []
    ids = [x.strip() for x in rest.split(",") if x.strip()]
    return ids if ids else None


def _canonicalize(ids: list[str], domain: str) -> str:
    if not ids:
        return RESERVED_EMPTY_ACTION_IDS[domain]
    if domain == "subset":
        return canonicalize_subset_action(ids)
    return canonicalize_scheduling_action(ids)


def attempt_deterministic_repair(
    ids: list[str] | None, domain: str, valid_choice_ids: set[str] | None, max_selected: int | None,
) -> str | None:
    """A fixed, deterministic repair rule for SENSITIVITY ANALYSIS ONLY:
    drop unknown items/jobs, remove duplicates (keeping first occurrence,
    preserving order for scheduling), and truncate to max_selected.
    Returns None if nothing usable remains (e.g., no ids at all, or every
    id is unknown). Never called anywhere in the primary-analysis path.
    """
    if not ids:
        return None
    deduped = list(dict.fromkeys(ids))
    if valid_choice_ids is not None:
        deduped = [x for x in deduped if x in valid_choice_ids]
    if max_selected is not None:
        deduped = deduped[:max_selected]
    if not deduped:
        return None
    try:
        return _canonicalize(deduped, domain)
    except ValueError:
        return None


@dataclass(frozen=True)
class ProcessedCall:
    agent_id: str
    domain: str
    menu_id: str
    status: str  # "valid" | "INVALID"
    canonical_action_id: str | None
    parse_failed_original: bool
    format_only_retry_attempted: bool
    format_only_retry_succeeded: bool | None
    infeasible_substantive: bool
    repaired_action_id: str | None  # sensitivity-only; None if no repair was possible/needed
    notes: str = ""
    # Explicit invalid-action penalty fields, derived (never hand-supplied)
    # from `status` -- every ProcessedCall is the FINAL, primary-analysis
    # decision for one (agent, menu) call (see actions_by_menu_for_scoring/
    # rulereveal.llm_analysis.INVALID_ACTION_SENTINEL, the mechanism that
    # actually applies this penalty via score_actions_on_bank), so
    # penalty_applicable is always True here; penalty_applied/penalty_value
    # make explicit and auditable exactly when and how much of that penalty
    # actually took effect, rather than leaving it implicit in whether
    # status happens to equal "INVALID".
    penalty_applicable: bool = field(init=False, default=True)
    penalty_applied: bool = field(init=False, default=False)
    penalty_value: float | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        applied = self.status == "INVALID"
        object.__setattr__(self, "penalty_applied", applied)
        object.__setattr__(self, "penalty_value", 1.0 if applied else None)


def process_llm_call(
    *,
    agent_id: str,
    domain: str,
    menu_id: str,
    raw_response_text: str | None,
    retry_response_text: str | None = None,
    valid_choice_ids: set[str] | None = None,
    max_selected: int | None = None,
) -> ProcessedCall:
    """Run the full protocol for one (agent, menu) call: parse, one
    format-only retry if the original fails to parse, then feasibility/
    domain-reference validation via rulereveal.action_canonicalization
    (the same validator used everywhere else in this codebase -- never a
    second implementation). A parseable-but-substantively-invalid
    response (duplicate/oversized selection, wrong-domain ids, unknown
    item/job reference) is marked INVALID directly -- a retry is only
    ever attempted when the ORIGINAL response fails to parse at all.
    """
    parse_failed_original = False
    format_only_retry_attempted = False
    format_only_retry_succeeded: bool | None = None

    ids = parse_response(raw_response_text)
    if ids is None:
        parse_failed_original = True
        if retry_response_text is not None:
            format_only_retry_attempted = True
            ids = parse_response(retry_response_text)
            format_only_retry_succeeded = ids is not None
        if ids is None:
            repaired = attempt_deterministic_repair(
                parse_response(retry_response_text) if retry_response_text else None, domain, valid_choice_ids, max_selected,
            )
            return ProcessedCall(
                agent_id=agent_id, domain=domain, menu_id=menu_id, status="INVALID", canonical_action_id=None,
                parse_failed_original=True, format_only_retry_attempted=format_only_retry_attempted,
                format_only_retry_succeeded=format_only_retry_succeeded, infeasible_substantive=False,
                repaired_action_id=repaired,
                notes="unparseable after the one allowed format-only retry" if format_only_retry_attempted else "unparseable, no retry available",
            )

    try:
        canonical = _canonicalize(ids, domain)
    except ValueError as exc:
        return ProcessedCall(
            agent_id=agent_id, domain=domain, menu_id=menu_id, status="INVALID", canonical_action_id=None,
            parse_failed_original=parse_failed_original, format_only_retry_attempted=format_only_retry_attempted,
            format_only_retry_succeeded=format_only_retry_succeeded, infeasible_substantive=True,
            repaired_action_id=attempt_deterministic_repair(ids, domain, valid_choice_ids, max_selected),
            notes=f"malformed/infeasible action: {exc}",
        )

    if valid_choice_ids is not None:
        try:
            validate_canonical_action(canonical, domain, valid_choice_ids=valid_choice_ids)
        except ValueError as exc:
            return ProcessedCall(
                agent_id=agent_id, domain=domain, menu_id=menu_id, status="INVALID", canonical_action_id=None,
                parse_failed_original=parse_failed_original, format_only_retry_attempted=format_only_retry_attempted,
                format_only_retry_succeeded=format_only_retry_succeeded, infeasible_substantive=True,
                repaired_action_id=attempt_deterministic_repair(ids, domain, valid_choice_ids, max_selected),
                notes=f"references unknown item/job or wrong domain: {exc}",
            )

    return ProcessedCall(
        agent_id=agent_id, domain=domain, menu_id=menu_id, status="valid", canonical_action_id=canonical,
        parse_failed_original=parse_failed_original, format_only_retry_attempted=format_only_retry_attempted,
        format_only_retry_succeeded=format_only_retry_succeeded, infeasible_substantive=False, repaired_action_id=None,
    )


@dataclass(frozen=True)
class AttemptRecord:
    """One row per ATTEMPT (never per repetition) -- the derived analysis
    of exactly one uploaded raw_response_text, computed the same way every
    time by process_llm_call_attempts (never hand-authored/uploaded as a
    label, so it can never drift from what the parser/validator actually
    decides).
    """

    agent_id: str
    domain: str
    menu_id: str
    repetition: int
    attempt_number: int
    parse_status: str  # "parsed" | "unparseable"
    parsed_ids: list[str] | None
    canonical_action_id: str | None
    feasibility_status: str  # "feasible" | "infeasible_substantive" | "not_applicable" (unparseable)
    failure_reason: str | None
    retry_reason: str | None  # only ever set for attempt_number > 1
    final_outcome: str  # "VALID" | "INVALID" | "superseded" (an original attempt a later retry replaced)
    repaired_action_id: str | None  # sensitivity-only fallback; never used by the primary decision
    analysis_scope: str  # "primary" (this attempt determines the (agent,menu,repetition) decision) | "sensitivity_only"
    # Explicit invalid-action penalty fields, derived from analysis_scope/
    # final_outcome (never hand-supplied): a "sensitivity_only" attempt
    # (an original attempt a successful retry superseded) never enters the
    # primary regret computation, so penalty_applicable is False for it --
    # only the "primary" attempt's own outcome can ever trigger the
    # penalty. See ProcessedCall's identical fields for the aggregate-level
    # counterpart these are consistent with.
    penalty_applicable: bool = field(init=False, default=False)
    penalty_applied: bool = field(init=False, default=False)
    penalty_value: float | None = field(init=False, default=None)

    def __post_init__(self) -> None:
        applicable = self.analysis_scope == "primary"
        applied = applicable and self.final_outcome == "INVALID"
        object.__setattr__(self, "penalty_applicable", applicable)
        object.__setattr__(self, "penalty_applied", applied)
        object.__setattr__(self, "penalty_value", 1.0 if applied else None)


def process_llm_call_attempts(
    *,
    agent_id: str,
    domain: str,
    menu_id: str,
    repetition: int,
    attempts: list[str | None],
    valid_choice_ids: set[str] | None = None,
    max_selected: int | None = None,
) -> tuple[ProcessedCall, list[AttemptRecord]]:
    """Run the full protocol over an explicit, ordered list of per-attempt
    raw response texts (attempts[0] = original, attempts[1] = the one
    allowed format-only retry, if present) and return both the aggregate
    ProcessedCall (identical shape/semantics to process_llm_call, used
    everywhere downstream unchanged) AND one AttemptRecord per attempt, so
    a retry's own independent parse/feasibility outcome is never collapsed
    into the aggregate alone.
    """
    if not 1 <= len(attempts) <= 2:
        raise ValueError(f"expected 1 or 2 attempts (original, optional one retry), got {len(attempts)}")

    raw_response_text = attempts[0]
    retry_response_text = attempts[1] if len(attempts) > 1 else None
    aggregate = process_llm_call(
        agent_id=agent_id, domain=domain, menu_id=menu_id, raw_response_text=raw_response_text,
        retry_response_text=retry_response_text, valid_choice_ids=valid_choice_ids, max_selected=max_selected,
    )

    def _attempt_record(attempt_number: int, text: str | None, *, retry_reason: str | None, is_primary: bool) -> AttemptRecord:
        ids = parse_response(text)
        if ids is None:
            return AttemptRecord(
                agent_id=agent_id, domain=domain, menu_id=menu_id, repetition=repetition, attempt_number=attempt_number,
                parse_status="unparseable", parsed_ids=None, canonical_action_id=None, feasibility_status="not_applicable",
                failure_reason="no 'SELECTED: ...' line found", retry_reason=retry_reason,
                final_outcome="INVALID" if is_primary else "superseded",
                repaired_action_id=attempt_deterministic_repair(None, domain, valid_choice_ids, max_selected),
                analysis_scope="primary" if is_primary else "sensitivity_only",
            )
        try:
            canonical = _canonicalize(ids, domain)
            if valid_choice_ids is not None:
                validate_canonical_action(canonical, domain, valid_choice_ids=valid_choice_ids)
        except ValueError as exc:
            return AttemptRecord(
                agent_id=agent_id, domain=domain, menu_id=menu_id, repetition=repetition, attempt_number=attempt_number,
                parse_status="parsed", parsed_ids=ids, canonical_action_id=None, feasibility_status="infeasible_substantive",
                failure_reason=str(exc), retry_reason=retry_reason,
                final_outcome="INVALID" if is_primary else "superseded",
                repaired_action_id=attempt_deterministic_repair(ids, domain, valid_choice_ids, max_selected),
                analysis_scope="primary" if is_primary else "sensitivity_only",
            )
        return AttemptRecord(
            agent_id=agent_id, domain=domain, menu_id=menu_id, repetition=repetition, attempt_number=attempt_number,
            parse_status="parsed", parsed_ids=ids, canonical_action_id=canonical, feasibility_status="feasible",
            failure_reason=None, retry_reason=retry_reason,
            final_outcome="VALID" if is_primary else "superseded",
            repaired_action_id=None, analysis_scope="primary" if is_primary else "sensitivity_only",
        )

    if len(attempts) == 1:
        return aggregate, [_attempt_record(1, attempts[0], retry_reason=None, is_primary=True)]

    original_parseable = parse_response(attempts[0]) is not None
    records = [
        _attempt_record(1, attempts[0], retry_reason=None, is_primary=original_parseable),
        _attempt_record(
            2, attempts[1],
            retry_reason="original response failed to parse: no 'SELECTED: ...' line found",
            is_primary=not original_parseable,
        ),
    ]
    return aggregate, records


@dataclass(frozen=True)
class StabilityResult:
    agent_id: str
    menu_id: str
    num_repetitions: int
    distinct_signatures: int
    is_stable: bool  # True iff every repetition's canonical action agrees
    canonical_actions: list[str | None] = None  # noqa: RUF012 -- one per repetition, in order


MIN_STABILITY_REPETITIONS = 3


def compute_repetition_stability(agent_id: str, menu_id: str, canonical_actions: list[str | None]) -> StabilityResult:
    """Per-menu, per-agent stability across repeated calls -- each
    repetition is an independent OBSERVATION (never conflated with API-
    call count or token count as the statistical sample size). Raises
    ValueError if fewer than MIN_STABILITY_REPETITIONS (3) repetitions are
    supplied, since the paper-deliverable spec requires at least 3
    evaluations per (agent, menu) before stability can be assessed at all.
    """
    if len(canonical_actions) < MIN_STABILITY_REPETITIONS:
        raise ValueError(
            f"at least {MIN_STABILITY_REPETITIONS} repetitions are required to assess stability, got {len(canonical_actions)}"
        )
    distinct = len(set(canonical_actions))
    return StabilityResult(
        agent_id=agent_id, menu_id=menu_id, num_repetitions=len(canonical_actions),
        distinct_signatures=distinct, is_stable=(distinct == 1), canonical_actions=list(canonical_actions),
    )


@dataclass(frozen=True)
class ValidityProtocolCounts:
    """Separately-counted outcomes for a whole batch of processed calls --
    never a single conflated "error count"."""

    total_calls: int
    original_parse_failures: int
    format_only_retries_attempted: int
    format_only_retry_successes: int
    format_only_retry_failures: int
    infeasible_substantive_outputs: int
    invalid_outputs: int
    sensitivity_only_repairs_available: int


def summarize_validity_protocol(processed_calls: list[ProcessedCall]) -> ValidityProtocolCounts:
    return ValidityProtocolCounts(
        total_calls=len(processed_calls),
        original_parse_failures=sum(1 for c in processed_calls if c.parse_failed_original),
        format_only_retries_attempted=sum(1 for c in processed_calls if c.format_only_retry_attempted),
        format_only_retry_successes=sum(1 for c in processed_calls if c.format_only_retry_succeeded is True),
        format_only_retry_failures=sum(1 for c in processed_calls if c.format_only_retry_succeeded is False),
        infeasible_substantive_outputs=sum(1 for c in processed_calls if c.infeasible_substantive),
        invalid_outputs=sum(1 for c in processed_calls if c.status == "INVALID"),
        sensitivity_only_repairs_available=sum(1 for c in processed_calls if c.repaired_action_id is not None),
    )


# =============================================================================
# Bundle staging/validation (never calls a provider API; ingests an
# uploaded ZIP of already-collected fixture/CSV data only)
# =============================================================================

# Bundle layout uploaded via the shared stage -> validate -> publish flow
# (rulereveal.zip_staging): a model-prompt registry, per-call API
# metadata, one flat responses table with ONE ROW PER ATTEMPT (agent_id,
# domain, menu_id, repetition, attempt_number, raw_response_text), and a
# manifest. attempt_number=1 is the original response; attempt_number=2
# (only present when the original failed to parse) is the one allowed
# format-only retry -- each attempt is its own independently-hashed row
# with its own api_call_metadata.csv row, never a second text field
# embedded on the original attempt's row. Retrying never implies a live
# API call happens during analysis -- these remain static, already-
# uploaded Demo/Official records; ingestion only ever reads them.
LLM_BUNDLE_MANIFEST_FILE = "manifest.json"
LLM_BUNDLE_REGISTRY_FILE = "model_prompt_registry.csv"
LLM_BUNDLE_API_METADATA_FILE = "api_call_metadata.csv"
LLM_BUNDLE_RESPONSES_FILE = "llm_responses.csv"
LLM_RESPONSES_COLUMNS = ["agent_id", "domain", "menu_id", "repetition", "attempt_number", "raw_response_text"]

# =============================================================================
# Pre-parsed ingestion mode (manifest.json's "ingestion_mode": "pre_parsed").
#
# Some collection caches store only the already-parsed decision, never the
# raw reply text/token metadata (a real, declared gap -- see the bundle's
# own manifest.json "schema_gaps" list). Rather than re-parsing text that
# was never captured, this mode ingests the ALREADY-PARSED per-repetition
# action directly: consistency screening becomes "did the same agent pick
# the same already-parsed action across repeats", never a re-derivation of
# what the model said. Everything downstream of screening (regret, novelty,
# selective risk -- rulereveal.llm_case_study_bundle.
# build_demo_llm_quantitative_evaluation) already consumes only a resolved
# canonical action per (agent, menu), so it needs no changes at all: this
# mode only changes how that resolved action is obtained.
# =============================================================================
LLM_PRE_PARSED_INGESTION_MODE = "pre_parsed"
LLM_REPETITIONS_FILE = "llm_repetitions.csv"
LLM_REPETITION_STABILITY_FILE = "llm_repetition_stability.csv"
LLM_REPETITIONS_COLUMNS = ["agent_id", "domain", "menu_id", "repetition", "action", "flags", "outcome_status"]
LLM_REPETITION_STABILITY_COLUMNS = ["agent_id", "n_disagree", "n_menus", "disagreement_rate", "passes_15pct"]
PASSES_15PCT_THRESHOLD = 0.15

# The post-selection repeat pass, in the two halves it was collected in.
# These are NOT in LLM_PRE_PARSED_OPTIONAL_FILES: they used to be, on the
# grounds that they were "present for human audit, never the ingestion
# source of truth", and that was true until rulereveal.content_freeze began
# deriving verification verdicts from them. A file that can move a
# verdict from verified_no to verified_yes has to be validated, so they get
# a declared schema and a structural check (see
# validate_provenance_calls). The concrete cost of not doing this: the
# seed-2099 bundle shipped a manifest saying repeats=3 alongside a
# seven-repeat collection, and nothing caught it for three days.
PROVENANCE_CALLS_FILES = ("provenance_calls.csv", "provenance_calls_extra.csv")
PROVENANCE_CALLS_COLUMNS = [
    "agent_id", "menu_id", "repetition", "attempt_number", "action", "flags",
]

# Optional provenance/audit files a pre-parsed bundle may additionally
# carry -- allow-listed so they are never rejected, but not required and
# not deeply validated here (matching how rulereveal.demo_bundle_export's
# own supplementary notes are treated: present for human audit, never the
# ingestion source of truth).
#
# A COMPUTED SUMMARY BELONGS HERE, NEVER IN THE VALIDATED SET. The pipeline
# must recompute every number such a file states rather than read it:
# consuming a supplier's own summary would launder their claim as this
# repository's verification. PROVENANCE_SUMMARY_2099.json is the live
# example -- the shipped copy said repeats=3, and the only reason that did
# no damage is that nothing read it.
LLM_PRE_PARSED_OPTIONAL_FILES = frozenset({
    "parsed_actions_LONG.csv", "GAPS.md", "INGESTION.md",
    "PROVENANCE_SENSITIVITY_2099.json", "PROVENANCE_SUMMARY_2099.json",
    "matrices/registry_llm_subset.csv", "matrices/registry_llm_scheduling.csv",
    "matrices/llm_agent_summary.csv",
    # NOTE: .py source files (e.g. a collection harness script) are never
    # allow-listed here -- rulereveal.zip_staging rejects any executable-
    # like suffix (.py included) outright, regardless of path allow-
    # listing, as a hard security boundary. Such files must be kept out of
    # the uploaded bundle and preserved separately, unmodified, if needed
    # for reference.
})


def _llm_matrices_action_paths() -> set[str]:
    return {
        f"matrices/llm/{domain}/{bank}/{filename}"
        for domain in DOMAINS
        for bank in BANKS
        for filename in ("actions.csv", "regret.csv", "raw_regret.csv")
    }


def llm_bundle_paths() -> set[str]:
    """The allow-list of every path a staged LLM bundle may contain -- the
    union of the legacy raw-response shape and the pre-parsed shape. An
    allow-listed path need not be present; validate_staged_llm_bundle
    decides, from the manifest's declared ingestion_mode, which files are
    actually required.
    """
    paths = {LLM_BUNDLE_MANIFEST_FILE, LLM_BUNDLE_REGISTRY_FILE, LLM_BUNDLE_API_METADATA_FILE, LLM_BUNDLE_RESPONSES_FILE}
    paths.add(LLM_REPETITIONS_FILE)
    paths.add(LLM_REPETITION_STABILITY_FILE)
    paths |= LLM_PRE_PARSED_OPTIONAL_FILES
    paths |= set(PROVENANCE_CALLS_FILES)
    paths |= _llm_matrices_action_paths()
    return paths


def validate_provenance_calls(rows: list[dict], *, context: str, declared: dict | None = None) -> list[str]:
    """Structural validation of the post-selection repeat pass.

    Returns a list of human-readable errors (empty when valid). Checks the
    declared column set, that every agent-menu cell has the same number of
    repetitions, that repetition indices are contiguous from zero, that
    attempt_number is a positive integer, and that no provider_call_id
    repeats -- a duplicated call id is the signature of a file copied onto
    itself, which is the cheapest way a short pass could be made to look
    like a longer one.

    ``declared``, when given, is the manifest's own ``provenance_pass``
    block. It is CHECKED AGAINST the rows, never trusted in their place.
    The seed-2099 bundle shipped ``repeats: 3`` beside a seven-repeat
    collection; this is the check that would have caught it.
    """
    errors: list[str] = []
    if not rows:
        return [f"{context}: repeat-pass record is empty"]

    missing = [c for c in PROVENANCE_CALLS_COLUMNS if c not in rows[0]]
    if missing:
        return [f"{context}: repeat-pass record is missing required column(s): {missing}"]

    cells: dict[tuple[str, str], list[int]] = {}
    for index, row in enumerate(rows):
        try:
            repetition = int(row["repetition"])
        except (TypeError, ValueError):
            errors.append(f"{context}: row {index} has a non-integer repetition {row['repetition']!r}")
            continue
        try:
            if int(row["attempt_number"] or 1) < 1:
                raise ValueError
        except (TypeError, ValueError):
            errors.append(f"{context}: row {index} has a non-positive attempt_number {row['attempt_number']!r}")
        cells.setdefault((row["agent_id"], row["menu_id"]), []).append(repetition)

    repeat_counts = {len(v) for v in cells.values()}
    if len(repeat_counts) > 1:
        errors.append(
            f"{context}: agent-menu cells do not all have the same repetition count (saw {sorted(repeat_counts)}); "
            "an uneven pass cannot support a modal-action summary"
        )
    for (agent_id, menu_id), reps in sorted(cells.items()):
        if sorted(reps) != list(range(len(reps))):
            errors.append(f"{context}: {agent_id}/{menu_id} has non-contiguous repetitions {sorted(reps)}")
            break

    call_ids = [row["provider_call_id"] for row in rows if row.get("provider_call_id")]
    if call_ids and len(set(call_ids)) != len(call_ids):
        errors.append(
            f"{context}: {len(call_ids) - len(set(call_ids))} duplicated provider_call_id value(s) -- "
            "the same call cannot have been made twice"
        )

    if declared:
        observed = {
            "repeats": max(repeat_counts) if repeat_counts else 0,
            "agents": len({row["agent_id"] for row in rows}),
            "menus": len({row["menu_id"] for row in rows}),
            "cells": len(cells),
        }
        for key, value in observed.items():
            if key in declared and int(declared[key]) != value:
                errors.append(
                    f"{context}: manifest provenance_pass.{key} declares {declared[key]} but the repeat-pass "
                    f"record contains {value}"
                )
    return errors


def stage_llm_bundle(zip_path: str | Path, staging_dir: str | Path) -> Path:
    """Stage an uploaded LLM case-study bundle ZIP, reusing the same ZIP-
    safety infrastructure every bundle-upload flow shares (see
    rulereveal.zip_staging). Never calls a provider API -- this only
    extracts and, separately, validates an already-collected bundle of
    fixture/CSV records.
    """
    return stage_zip_bundle(zip_path, staging_dir, llm_bundle_paths())


def recompute_repetition_stability_from_actions(repetitions_df: pd.DataFrame) -> pd.DataFrame:
    """Recompute, PURELY from already-parsed per-repetition actions (never
    raw text), the same per-agent stability summary a pre-parsed bundle's
    llm_repetition_stability.csv declares -- one row per agent_id with
    n_disagree (menus where repeated calls picked different actions),
    n_menus (menus observed), disagreement_rate, and passes_15pct.

    This is the "never blindly trust a supplied derived number" reconciliation
    already applied everywhere else in this codebase (regret is always
    reconciled against the oracle, never trusted from a supplied file) --
    here applied to a supplied consistency-screening result, entirely from
    the parsed actions already in the bundle, needing no raw text at all.
    """
    rows = []
    for agent_id, agent_group in repetitions_df.groupby("agent_id", sort=True):
        n_menus = 0
        n_disagree = 0
        for _menu_id, menu_group in agent_group.groupby("menu_id", sort=True):
            n_menus += 1
            if menu_group["action"].nunique() > 1:
                n_disagree += 1
        disagreement_rate = (n_disagree / n_menus) if n_menus else 0.0
        rows.append({
            "agent_id": agent_id, "n_disagree": n_disagree, "n_menus": n_menus,
            "disagreement_rate": disagreement_rate, "passes_15pct": disagreement_rate <= PASSES_15PCT_THRESHOLD,
        })
    return pd.DataFrame(rows)


def _validate_staged_pre_parsed_llm_bundle(
    staged_dir: Path,
    manifest: dict[str, Any],
    *,
    valid_choice_ids_by_domain_and_menu: dict[str, dict[str, set[str]]] | None,
) -> dict[str, Any]:
    """Validate a pre-parsed LLM bundle: registry structure (unchanged),
    every already-parsed action's structural/reference validity (reusing
    rulereveal.action_canonicalization/deployed_algorithm_ingestion's
    validators -- never a second implementation), and an independent
    reconciliation of the bundle's own declared consistency-screening
    result against its own parsed actions. Never reads or requires
    raw_response_text.
    """
    bundle_errors: list[str] = []

    registry_path = staged_dir / LLM_BUNDLE_REGISTRY_FILE
    repetitions_path = staged_dir / LLM_REPETITIONS_FILE
    stability_path = staged_dir / LLM_REPETITION_STABILITY_FILE
    for path, name in (
        (registry_path, LLM_BUNDLE_REGISTRY_FILE),
        (repetitions_path, LLM_REPETITIONS_FILE),
        (stability_path, LLM_REPETITION_STABILITY_FILE),
    ):
        if not path.is_file():
            bundle_errors.append(f"missing required file: {name}")
    if bundle_errors:
        return {
            "valid": False, "data_source": manifest.get("data_source"), "final_paper_eligible": False,
            "bundle_errors": bundle_errors, "ingestion_mode": LLM_PRE_PARSED_INGESTION_MODE,
        }

    registry_df = pd.read_csv(registry_path)
    for _, row in registry_df.iterrows():
        bundle_errors.extend(validate_model_prompt_registry_row(row.to_dict()))
    ids = registry_df["agent_id"].tolist()
    duplicates = sorted({a for a in ids if ids.count(a) > 1})
    if duplicates:
        bundle_errors.append(f"duplicate agent_id value(s) in {LLM_BUNDLE_REGISTRY_FILE}: {duplicates}")

    repetitions_df = pd.read_csv(repetitions_path, keep_default_na=False)
    missing_columns = [c for c in LLM_REPETITIONS_COLUMNS if c not in repetitions_df.columns]
    if missing_columns:
        bundle_errors.append(f"{LLM_REPETITIONS_FILE} missing required column(s): {missing_columns}")
    else:
        key_cols = ["agent_id", "domain", "menu_id", "repetition"]
        dup_mask = repetitions_df.duplicated(subset=key_cols, keep=False)
        if dup_mask.any():
            dupes = repetitions_df.loc[dup_mask, key_cols].drop_duplicates().to_dict("records")
            bundle_errors.append(f"{LLM_REPETITIONS_FILE} contains duplicate (agent_id, domain, menu_id, repetition) row(s): {dupes[:10]}")

        # Every already-parsed action must still be a structurally valid,
        # feasible canonical action for its own menu -- reusing the exact
        # validator every other action matrix in this system is checked
        # with (never a second implementation).
        for domain, domain_group in repetitions_df.groupby("domain"):
            for menu_id, menu_group in domain_group.groupby("menu_id"):
                valid_ids = (valid_choice_ids_by_domain_and_menu or {}).get(domain, {}).get(menu_id)
                for _, row in menu_group.iterrows():
                    errs = validate_canonical_actions(
                        {menu_id: row["action"]}, domain, {menu_id: valid_ids} if valid_ids is not None else {},
                    )
                    bundle_errors.extend(f"{LLM_REPETITIONS_FILE} agent {row['agent_id']!r}: {e}" for e in errs)

    stability_df = pd.read_csv(stability_path)
    missing_stability_columns = [c for c in LLM_REPETITION_STABILITY_COLUMNS if c not in stability_df.columns]
    if missing_stability_columns:
        bundle_errors.append(f"{LLM_REPETITION_STABILITY_FILE} missing required column(s): {missing_stability_columns}")
    elif not missing_columns:
        # Independent reconciliation: recompute stability purely from the
        # parsed actions and require it to match the bundle's own declared
        # numbers -- never blindly trust a supplied derived result.
        recomputed = recompute_repetition_stability_from_actions(repetitions_df).set_index("agent_id")
        declared = stability_df.set_index("agent_id")
        for agent_id in declared.index:
            if agent_id not in recomputed.index:
                bundle_errors.append(f"{LLM_REPETITION_STABILITY_FILE}: agent {agent_id!r} has no rows in {LLM_REPETITIONS_FILE}")
                continue
            rec = recomputed.loc[agent_id]
            dec = declared.loc[agent_id]
            if int(rec["n_disagree"]) != int(dec["n_disagree"]) or int(rec["n_menus"]) != int(dec["n_menus"]):
                bundle_errors.append(
                    f"{LLM_REPETITION_STABILITY_FILE}: agent {agent_id!r} declares n_disagree={dec['n_disagree']!r}/"
                    f"n_menus={dec['n_menus']!r}, but recomputing from {LLM_REPETITIONS_FILE} gives "
                    f"n_disagree={rec['n_disagree']}/n_menus={rec['n_menus']}"
                )
            elif bool(rec["passes_15pct"]) != bool(dec["passes_15pct"]):
                bundle_errors.append(
                    f"{LLM_REPETITION_STABILITY_FILE}: agent {agent_id!r} declares passes_15pct={dec['passes_15pct']!r}, "
                    f"but recomputing from {LLM_REPETITIONS_FILE} gives {bool(rec['passes_15pct'])}"
                )

    # The action matrices (matrices/llm/<domain>/<bank>/actions.csv) are the
    # source of truth for FINAL agents' actions across the full candidate/
    # matched/shifted banks -- required only for domains this bundle's own
    # registry actually declares (never both domains unconditionally).
    declared_domains = sorted(set(registry_df["domain"])) if "domain" in registry_df.columns else []
    for domain in declared_domains:
        if domain not in DOMAINS:
            bundle_errors.append(f"model_prompt_registry.csv declares unknown domain {domain!r}")
            continue
        for bank in BANKS:
            actions_path = staged_dir / "matrices" / "llm" / domain / bank / "actions.csv"
            if not actions_path.is_file():
                bundle_errors.append(f"missing required file: matrices/llm/{domain}/{bank}/actions.csv")
                continue
            actions_df = pd.read_csv(actions_path, index_col=0)
            for menu_id in actions_df.columns:
                valid_ids = (valid_choice_ids_by_domain_and_menu or {}).get(domain, {}).get(menu_id)
                for agent_id, action_id in actions_df[menu_id].items():
                    errs = validate_canonical_actions(
                        {menu_id: action_id}, domain, {menu_id: valid_ids} if valid_ids is not None else {},
                    )
                    bundle_errors.extend(f"matrices/llm/{domain}/{bank}/actions.csv agent {agent_id!r}: {e}" for e in errs)

    valid = not bundle_errors
    data_source = manifest.get("data_source")
    return {
        "valid": valid,
        "data_source": data_source,
        "final_paper_eligible": valid and data_source == "external",
        "bundle_errors": bundle_errors,
        "ingestion_mode": LLM_PRE_PARSED_INGESTION_MODE,
        "validity_protocol_counts": None,
        "attempt_records": [],
    }


def validate_staged_llm_bundle(
    staged_dir: str | Path,
    *,
    valid_choice_ids_by_domain_and_menu: dict[str, dict[str, set[str]]] | None = None,
    min_repetitions: int = MIN_STABILITY_REPETITIONS,
) -> dict[str, Any]:
    """Full validation of a staged LLM case-study bundle: registry
    structure (rulereveal.llm_schemas.validate_model_prompt_registry_row),
    no-secrets check on the API-call metadata, and the parse/retry/
    validity protocol applied to every response row (rulereveal.
    llm_ingestion.process_llm_call). Returns a checklist dict mirroring
    rulereveal.matrix_upload.validate_staged_bundle's shape.
    """
    staged_dir = Path(staged_dir)
    bundle_errors: list[str] = []

    registry_path = staged_dir / LLM_BUNDLE_REGISTRY_FILE
    metadata_path = staged_dir / LLM_BUNDLE_API_METADATA_FILE
    responses_path = staged_dir / LLM_BUNDLE_RESPONSES_FILE
    manifest_path = staged_dir / LLM_BUNDLE_MANIFEST_FILE

    manifest_probe: dict[str, Any] = {}
    if manifest_path.is_file():
        try:
            manifest_probe = json.loads(manifest_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            return {
                "valid": False, "data_source": None, "final_paper_eligible": False,
                "bundle_errors": ["manifest.json is not valid JSON"], "validity_protocol_counts": None,
            }
        if manifest_probe.get("ingestion_mode") == LLM_PRE_PARSED_INGESTION_MODE:
            return _validate_staged_pre_parsed_llm_bundle(
                staged_dir, manifest_probe, valid_choice_ids_by_domain_and_menu=valid_choice_ids_by_domain_and_menu,
            )

    # Legacy raw-response bundle shape: report every missing required file
    # together (never short-circuit on the first one alone).
    for path, name in ((registry_path, LLM_BUNDLE_REGISTRY_FILE), (metadata_path, LLM_BUNDLE_API_METADATA_FILE),
                       (responses_path, LLM_BUNDLE_RESPONSES_FILE), (manifest_path, LLM_BUNDLE_MANIFEST_FILE)):
        if not path.is_file():
            bundle_errors.append(f"missing required file: {name}")
    if bundle_errors:
        return {"valid": False, "data_source": None, "final_paper_eligible": False, "bundle_errors": bundle_errors, "validity_protocol_counts": None}

    registry_df = pd.read_csv(registry_path)
    for _, row in registry_df.iterrows():
        bundle_errors.extend(validate_model_prompt_registry_row(row.to_dict()))

    ids = registry_df["agent_id"].tolist()
    duplicates = sorted({a for a in ids if ids.count(a) > 1})
    if duplicates:
        bundle_errors.append(f"duplicate agent_id value(s) in {LLM_BUNDLE_REGISTRY_FILE}: {duplicates}")

    declared_schema_gaps = frozenset(manifest_probe.get("schema_gaps") or ())

    metadata_df = pd.read_csv(metadata_path)
    for _, row in metadata_df.iterrows():
        bundle_errors.extend(validate_no_secrets(row.to_dict()))
        bundle_errors.extend(validate_api_call_metadata_row(row.to_dict(), schema_gaps=declared_schema_gaps))

    responses_df = pd.read_csv(responses_path, keep_default_na=False)
    missing_columns = [c for c in LLM_RESPONSES_COLUMNS if c not in responses_df.columns]
    if missing_columns:
        bundle_errors.append(f"{LLM_BUNDLE_RESPONSES_FILE} missing required column(s): {missing_columns}")
        processed_calls: list[ProcessedCall] = []
        attempt_records: list[AttemptRecord] = []
    else:
        # Duplicate-attempt detection: no (agent_id, domain, menu_id,
        # repetition, attempt_number) combination may appear twice -- a
        # duplicated row would otherwise silently double-count one
        # observation as two independent ones.
        key_cols = ["agent_id", "domain", "menu_id", "repetition", "attempt_number"]
        dup_mask = responses_df.duplicated(subset=key_cols, keep=False)
        if dup_mask.any():
            dupes = responses_df.loc[dup_mask, key_cols].drop_duplicates().to_dict("records")
            bundle_errors.append(f"{LLM_BUNDLE_RESPONSES_FILE} contains duplicate (agent_id, domain, menu_id, repetition, attempt_number) row(s): {dupes}")

        # Real per-attempt hash check: every response row with a matching
        # api_call_metadata.csv entry must carry a genuine sha256 of its own
        # raw_response_text, never a placeholder string.
        checksum_by_key = {}
        if {"agent_id", "menu_id", "repetition", "attempt_number", "response_checksum"}.issubset(metadata_df.columns):
            for _, mrow in metadata_df.iterrows():
                checksum_by_key[(mrow["agent_id"], mrow["menu_id"], mrow["repetition"], mrow["attempt_number"])] = mrow["response_checksum"]
        for _, row in responses_df.iterrows():
            recorded = checksum_by_key.get((row["agent_id"], row["menu_id"], row["repetition"], row["attempt_number"]))
            if recorded is not None:
                expected = response_checksum_for(row["raw_response_text"])
                if recorded != expected:
                    bundle_errors.append(
                        f"api_call_metadata.csv response_checksum for agent {row['agent_id']!r}, menu "
                        f"{row['menu_id']!r}, repetition {row['repetition']}, attempt {row['attempt_number']}: "
                        "does not match sha256(raw_response_text) -- a real hash of the actual response content "
                        "is required, not a placeholder"
                    )

        processed_calls = []
        attempt_records = []
        group_cols = ["agent_id", "domain", "menu_id", "repetition"]
        for (agent_id, domain, menu_id, repetition), group in responses_df.groupby(group_cols, sort=False):
            group = group.sort_values("attempt_number", kind="mergesort")
            attempts = [text or None for text in group["raw_response_text"].tolist()]
            valid_ids = (valid_choice_ids_by_domain_and_menu or {}).get(domain, {}).get(menu_id)
            try:
                aggregate, records = process_llm_call_attempts(
                    agent_id=agent_id, domain=domain, menu_id=menu_id, repetition=int(repetition),
                    attempts=attempts, valid_choice_ids=valid_ids,
                )
            except ValueError as exc:
                bundle_errors.append(
                    f"agent {agent_id!r} menu {menu_id!r} repetition {repetition}: {exc}"
                )
                continue
            processed_calls.append(aggregate)
            attempt_records.extend(records)

    # Minimum-repetition enforcement: every FINAL-status agent must have
    # at least min_repetitions observations per menu (screening-status
    # agents are not held to this yet -- screening itself may use fewer).
    if not missing_columns and "status" in registry_df.columns:
        final_agent_ids = set(registry_df.loc[registry_df["status"] == "final", "agent_id"])
        if final_agent_ids:
            # nunique(repetition), never a row count -- a repetition with a
            # retry contributes 2 attempt rows but is still ONE repetition.
            counts = responses_df[responses_df["agent_id"].isin(final_agent_ids)].groupby(["agent_id", "menu_id"])["repetition"].nunique()
            under_minimum = counts[counts < min_repetitions]
            for (agent_id, menu_id), count in under_minimum.items():
                bundle_errors.append(
                    f"final agent {agent_id!r} has only {count} repetition(s) for menu {menu_id!r}, "
                    f"below the required minimum of {min_repetitions}"
                )

    data_source = manifest_probe.get("data_source")

    valid = not bundle_errors
    return {
        "valid": valid,
        "data_source": data_source,
        "final_paper_eligible": valid and data_source == "external",
        "bundle_errors": bundle_errors,
        "validity_protocol_counts": summarize_validity_protocol(processed_calls) if valid else None,
        # One row per ATTEMPT (never per repetition) -- so a retry's own
        # independent parse/feasibility outcome and its distinct reason
        # are never collapsed into the aggregate ProcessedCall alone.
        "attempt_records": [r.__dict__ for r in attempt_records] if valid else [],
    }
