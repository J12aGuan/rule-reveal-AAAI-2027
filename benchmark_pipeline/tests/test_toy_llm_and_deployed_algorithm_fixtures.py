"""Tests locking in the LLM and deployed-algorithm toy fixtures' documented
properties (tests/toy_llm_fixtures.py, tests/toy_deployed_algorithm_
fixtures.py). These are computational test fixtures only -- never used to
produce any official seed-2099 output -- but Phase 4/Phase 2's real
ingestion code needs these scenarios to actually exhibit the behavior
their names claim.
"""

from __future__ import annotations

from tests.toy_deployed_algorithm_fixtures import (
    TOY_CANDIDATE_MENU_IDS,
    TOY_MATCHED_MENU_IDS,
    build_toy_deployed_algorithm_fixtures,
)
from tests.toy_llm_fixtures import all_llm_fixture_scenarios


def test_all_twelve_llm_scenarios_present():
    scenarios = all_llm_fixture_scenarios()
    names = {s.name for s in scenarios}
    assert len(scenarios) == 12
    assert len(names) == 12  # every scenario name unique


def test_valid_scenario_has_parseable_selected_line():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "valid_canonical_response")
    assert "SELECTED:" in scenario.raw_response_text
    assert scenario.retry_response_text is None


def test_format_failure_then_retry_success_has_no_selected_line_originally():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "format_failure_then_retry_success")
    assert "SELECTED:" not in scenario.raw_response_text
    assert scenario.retry_response_text is not None
    assert "SELECTED:" in scenario.retry_response_text


def test_repeated_parse_failure_has_unparseable_retry_too():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "repeated_parse_failure")
    assert "SELECTED:" not in scenario.raw_response_text
    assert "SELECTED:" not in scenario.retry_response_text
    assert scenario.expected_primary_outcome == "INVALID"


def test_infeasible_action_has_a_repair_hint_marked_sensitivity_only_by_convention():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "infeasible_substantive_action")
    assert scenario.expected_primary_outcome == "INVALID"
    assert scenario.repaired_action_hint is not None


def test_sensitivity_only_scenario_is_flagged_and_invalid_in_primary():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "sensitivity_only_repaired_decision")
    assert scenario.expected_sensitivity_only is True
    assert scenario.expected_primary_outcome == "INVALID"
    assert scenario.repaired_action_hint is not None


def test_missing_response_scenario_has_none_raw_text():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "missing_response")
    assert scenario.raw_response_text is None


def test_model_identifier_mismatch_scenario_has_differing_ids():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "provider_model_identifier_mismatch")
    assert scenario.requested_model_id != scenario.returned_model_id


def test_stable_repetitions_scenario_has_at_least_three_identical_repetitions():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "stable_repeated_decisions")
    assert len(scenario.repetition_responses) >= 3
    assert len(set(scenario.repetition_responses)) == 1


def test_unstable_repetitions_scenario_has_at_least_three_distinct_repetitions():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "unstable_repeated_decisions")
    assert len(scenario.repetition_responses) >= 3
    assert len(set(scenario.repetition_responses)) > 1


def test_wrong_domain_scenario_uses_job_ids_not_item_ids():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "wrong_domain_action")
    assert "job_" in scenario.raw_response_text
    assert scenario.domain == "subset"


def test_unknown_item_scenario_references_out_of_menu_item():
    scenario = next(s for s in all_llm_fixture_scenarios() if s.name == "unknown_item_reference")
    assert "item_99" in scenario.raw_response_text


# --- Deployed-algorithm fixtures ---------------------------------------------


def test_deployed_algorithm_fixtures_include_deterministic_and_randomized():
    agents = build_toy_deployed_algorithm_fixtures()
    deterministic = [a for a in agents if a.deterministic]
    randomized = [a for a in agents if not a.deterministic]
    assert len(deterministic) >= 3
    assert len(randomized) >= 1


def test_deployed_algorithm_fixtures_have_unique_agent_ids():
    agents = build_toy_deployed_algorithm_fixtures()
    ids = [a.algorithm_agent_id for a in agents]
    assert len(ids) == len(set(ids))


def test_deterministic_repeat_agent_matches_its_original_exactly():
    agents = {a.algorithm_agent_id: a for a in build_toy_deployed_algorithm_fixtures()}
    original = agents["TOY-ALG-GREEDY-REWARD"]
    repeat = agents["TOY-ALG-GREEDY-REWARD-REPEAT"]
    assert original.candidate_actions == repeat.candidate_actions
    assert original.matched_actions == repeat.matched_actions
    assert original.algorithm_family == repeat.algorithm_family


def test_randomized_agent_reproduces_identically_given_same_seed():
    agents_a = {a.algorithm_agent_id: a for a in build_toy_deployed_algorithm_fixtures()}
    agents_b = {a.algorithm_agent_id: a for a in build_toy_deployed_algorithm_fixtures()}
    rand_a = agents_a["TOY-ALG-RANDOMIZED-SATISFICER"]
    rand_b = agents_b["TOY-ALG-RANDOMIZED-SATISFICER"]
    assert rand_a.seed == rand_b.seed
    assert rand_a.candidate_actions == rand_b.candidate_actions


def test_every_agent_has_full_candidate_and_deployment_bank_coverage():
    agents = build_toy_deployed_algorithm_fixtures()
    for agent in agents:
        assert set(agent.candidate_actions) == set(TOY_CANDIDATE_MENU_IDS)
        assert set(agent.matched_actions) == set(TOY_MATCHED_MENU_IDS)
        assert set(agent.matched_regret) == set(TOY_MATCHED_MENU_IDS)
        assert all(0.0 <= v for v in agent.matched_regret.values())
