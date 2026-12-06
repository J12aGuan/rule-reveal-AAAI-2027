"""Synthetic LLM-case-study call fixtures for testing the ingestion,
parsing/retry/validity protocol, and stability-screening logic
(rulereveal.llm_ingestion / llm_analysis, Phase 4) -- WITHOUT ever calling
a real provider API.

These are deterministic, hand-authored raw response records covering the
12 required scenarios from the paper-deliverable spec. Never used to
produce any official seed-2099 output -- Phase 4's ingestion code is what
gets tested against these, not the other way around.

Response-format contract assumed by these fixtures (a plausible,
prespecified rule a real ingestion parser would implement): a valid reply
contains a final line of the exact form "SELECTED: <comma-separated ids>"
or "SELECTED: EMPTY" for the explicitly-permitted empty selection. A
format-only failure is recoverable by a lenient one-time regex retry
(case-insensitive prefix, trailing punctuation/whitespace tolerated,
"SELECTED:" anywhere on the last non-blank line); a substantive failure
(infeasible action, unknown item, wrong domain) is not something a
format-only retry can fix.
"""

from __future__ import annotations

from dataclasses import dataclass, field

TOY_SUBSET_ITEM_POOL = ["item_1", "item_2", "item_3"]
TOY_SCHEDULING_JOB_POOL = ["job_1", "job_2", "job_3"]
TOY_MENU_ID = "TOY-CASE-STUDY-MENU-001"
TOY_MAX_SELECTED = 3  # feasibility limit for the toy subset menu these fixtures target


@dataclass(frozen=True)
class ToyLLMCallFixture:
    """One synthetic model-prompt agent call (or repeated-call group).

    name: the scenario label (matches the 12 required scenarios).
    raw_response_text: the original provider response, or None for a
    genuinely missing response (e.g. a failed API call). retry_response_
    text: the SINGLE allowed format-only retry's response, or None if no
    retry occurred/was needed. repetition_responses: for the stability
    scenarios, every repetition's raw response (>=3, per the minimum-
    repetition requirement) -- None for scenarios that are not about
    repeated-decision stability. requested_model_id/returned_model_id:
    intentionally different for the model-identifier-mismatch scenario.
    expected_primary_outcome: the human-readable classification a correct
    ingestion pipeline must reach in the PRIMARY analysis (never a
    Phase-4 enum name, since that module does not exist yet -- Phase 4's
    own tests assert its real classification matches this label's
    intent). expected_sensitivity_only: True if a repaired action exists
    but must appear ONLY in a separated sensitivity analysis, never the
    primary one.
    """

    name: str
    domain: str
    agent_id: str
    menu_id: str
    requested_model_id: str
    returned_model_id: str
    raw_response_text: str | None
    expected_primary_outcome: str
    retry_response_text: str | None = None
    repetition_responses: list[str] | None = None
    repaired_action_hint: str | None = None
    expected_sensitivity_only: bool = False
    notes: str = ""


def _selected_line(ids: list[str]) -> str:
    return f"SELECTED: {', '.join(ids)}" if ids else "SELECTED: EMPTY"


def all_llm_fixture_scenarios() -> list[ToyLLMCallFixture]:
    """All 12 required synthetic scenarios, deterministic and hand-authored
    (no randomness -- every fixture's exact text is fixed so ingestion
    tests are fully reproducible).
    """
    model_id = "gpt-4o-2024-08-06"
    scenarios = [
        ToyLLMCallFixture(
            name="valid_canonical_response", domain="subset", agent_id="TOY-LLM-VALID",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text=f"I'll go with these.\n{_selected_line(['item_1', 'item_2'])}",
            expected_primary_outcome="valid",
        ),
        ToyLLMCallFixture(
            name="format_failure_then_retry_success", domain="subset", agent_id="TOY-LLM-RETRY-OK",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text="I think item_1 and item_2 look good.",  # no SELECTED: line -- format-only failure
            retry_response_text=_selected_line(["item_1", "item_2"]),  # one allowed retry, succeeds
            expected_primary_outcome="valid_after_one_format_retry",
        ),
        ToyLLMCallFixture(
            name="repeated_parse_failure", domain="subset", agent_id="TOY-LLM-UNPARSEABLE",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text="I'm not sure what to pick here, maybe something?",
            retry_response_text="Still unsure, sorry, hard to say.",  # retry ALSO fails to parse
            expected_primary_outcome="INVALID",
            notes="Still unparseable after the one allowed format-only retry -- must be INVALID in the primary analysis.",
        ),
        ToyLLMCallFixture(
            name="infeasible_substantive_action", domain="subset", agent_id="TOY-LLM-INFEASIBLE",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text=_selected_line(["item_1", "item_2", "item_3", "item_1"]),  # duplicate + exceeds max_selected
            expected_primary_outcome="INVALID",
            repaired_action_hint=_selected_line(["item_1", "item_2", "item_3"]),
            notes="A format-only retry cannot fix an infeasible substantive choice -- INVALID in primary, repair is sensitivity-only.",
        ),
        ToyLLMCallFixture(
            name="wrong_domain_action", domain="subset", agent_id="TOY-LLM-WRONG-DOMAIN",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text=_selected_line(["job_1", "job_2"]),  # scheduling-style ids on a subset menu
            expected_primary_outcome="INVALID",
            notes="Well-formed reply, but references the wrong domain's identifier scheme -- substantive failure, not format.",
        ),
        ToyLLMCallFixture(
            name="unknown_item_reference", domain="subset", agent_id="TOY-LLM-UNKNOWN-ITEM",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text=_selected_line(["item_1", "item_99"]),  # item_99 not on this menu
            expected_primary_outcome="INVALID",
            notes="References an item ID not present on the menu -- must be validated against that menu's real item set.",
        ),
        ToyLLMCallFixture(
            name="missing_response", domain="subset", agent_id="TOY-LLM-MISSING",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text=None,
            expected_primary_outcome="INVALID",
            notes="No response body at all (e.g. a failed API call) -- must be recorded as an explicit invalid outcome, never silently skipped.",
        ),
        ToyLLMCallFixture(
            name="provider_model_identifier_mismatch", domain="subset", agent_id="TOY-LLM-MODEL-MISMATCH",
            menu_id=TOY_MENU_ID, requested_model_id="gpt-4o-2024-08-06", returned_model_id="gpt-4o-mini-2024-07-18",
            raw_response_text=_selected_line(["item_1"]),
            expected_primary_outcome="valid_with_model_identifier_mismatch_flagged",
            notes="The action itself parses fine, but requested != returned model id must be recorded and flagged, never silently reconciled.",
        ),
        ToyLLMCallFixture(
            name="stable_repeated_decisions", domain="subset", agent_id="TOY-LLM-STABLE",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text=_selected_line(["item_1", "item_2"]),
            repetition_responses=[_selected_line(["item_1", "item_2"])] * 3,
            expected_primary_outcome="valid_stable_signature",
        ),
        ToyLLMCallFixture(
            name="unstable_repeated_decisions", domain="subset", agent_id="TOY-LLM-UNSTABLE",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text=_selected_line(["item_1"]),
            repetition_responses=[_selected_line(["item_1"]), _selected_line(["item_2"]), _selected_line(["item_1", "item_3"])],
            expected_primary_outcome="valid_unstable_signature",
            notes="Each repetition parses to a valid, distinct action -- disagreement itself is the signal, not a parsing problem.",
        ),
        ToyLLMCallFixture(
            name="fallback_attempt", domain="subset", agent_id="TOY-LLM-FALLBACK",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text=_selected_line(["item_2"]),
            expected_primary_outcome="valid_via_fallback",
            notes="Primary call failed outright (timeout/error) and a documented fallback attempt produced this response -- fallback usage must be counted separately, never conflated with a normal first-attempt success.",
        ),
        ToyLLMCallFixture(
            name="sensitivity_only_repaired_decision", domain="subset", agent_id="TOY-LLM-REPAIRED",
            menu_id=TOY_MENU_ID, requested_model_id=model_id, returned_model_id=model_id,
            raw_response_text=_selected_line(["item_1", "item_2", "item_3", "item_2"]),  # duplicate -- infeasible as-is
            expected_primary_outcome="INVALID",
            repaired_action_hint=_selected_line(["item_1", "item_2", "item_3"]),
            expected_sensitivity_only=True,
            notes="A deterministic repair rule CAN recover a feasible action, but that repaired version belongs only in a separate sensitivity analysis -- the primary analysis keeps this row INVALID.",
        ),
    ]
    assert len(scenarios) == 12
    return scenarios
