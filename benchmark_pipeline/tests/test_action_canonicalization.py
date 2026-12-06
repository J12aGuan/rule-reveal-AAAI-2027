"""Tests for src/rulereveal/action_canonicalization.py: the canonical
action-ID contract the matrix producer is expected to follow when writing
actions.csv. Also covers that J2's binary-equality comparison and
candidate-menu coverage behave correctly when fed canonicalized IDs.
"""

from __future__ import annotations

import numpy as np
import pytest

import pandas as pd

from rulereveal.action_canonicalization import (
    RESERVED_EMPTY_ACTION_IDS,
    canonicalize_scheduling_action,
    canonicalize_subset_action,
    validate_canonical_action,
)
from rulereveal.j2 import build_menu_coverage, compute_action_distance
from rulereveal.oracle import EMPTY_SCHEDULE_ACTION_ID, EMPTY_SUBSET_ACTION_ID
from tests.conftest import REPO_ROOT

_FROZEN_SHIFTED_SUBSET_MENU_SUMMARY = (
    REPO_ROOT / "data" / "generated" / "runs" / "seed_2099_cfg_8f11d6007bac"
    / "shifted_deployment" / "subset" / "menu_summary.csv"
)

# --- Subset: order-invariant -----------------------------------------------


def test_subset_action_id_is_order_invariant():
    a = canonicalize_subset_action(["item_3", "item_1", "item_5"])
    b = canonicalize_subset_action(["item_5", "item_3", "item_1"])
    assert a == b == "subset:item_1|item_3|item_5"


def test_subset_action_id_different_sets_differ():
    a = canonicalize_subset_action(["item_1", "item_2"])
    b = canonicalize_subset_action(["item_1", "item_3"])
    assert a != b


def test_subset_action_id_rejects_duplicate_items():
    with pytest.raises(ValueError, match="duplicate"):
        canonicalize_subset_action(["item_1", "item_1", "item_2"])


def test_subset_action_id_rejects_empty_selection():
    with pytest.raises(ValueError, match="empty"):
        canonicalize_subset_action([])


def test_subset_action_id_rejects_invalid_item_id():
    with pytest.raises(ValueError):
        canonicalize_subset_action(["item_1", ""])
    with pytest.raises(ValueError):
        canonicalize_subset_action(["item_1", "  "])
    with pytest.raises(ValueError, match="reserved"):
        canonicalize_subset_action(["item_1", "bad|id"])
    with pytest.raises(ValueError, match="reserved"):
        canonicalize_subset_action(["item_1", "bad:id"])
    with pytest.raises(ValueError, match="whitespace"):
        canonicalize_subset_action(["item_1", " item_2"])


def test_subset_action_id_single_item():
    assert canonicalize_subset_action(["item_7"]) == "subset:item_7"


# --- Scheduling: order-sensitive --------------------------------------------


def test_scheduling_action_id_is_order_sensitive():
    a = canonicalize_scheduling_action(["job_1", "job_2", "job_3"])
    b = canonicalize_scheduling_action(["job_1", "job_3", "job_2"])
    assert a == "schedule:job_1|job_2|job_3"
    assert b == "schedule:job_1|job_3|job_2"
    assert a != b


def test_scheduling_action_id_preserves_given_order_not_sorted():
    result = canonicalize_scheduling_action(["job_3", "job_1", "job_2"])
    assert result == "schedule:job_3|job_1|job_2"


def test_scheduling_action_id_rejects_duplicate_jobs():
    with pytest.raises(ValueError, match="duplicate"):
        canonicalize_scheduling_action(["job_1", "job_2", "job_1"])


def test_scheduling_action_id_rejects_empty_selection():
    with pytest.raises(ValueError, match="empty"):
        canonicalize_scheduling_action([])


def test_scheduling_action_id_rejects_invalid_job_id():
    with pytest.raises(ValueError, match="reserved"):
        canonicalize_scheduling_action(["job_1", "bad|id"])


# --- Namespacing: subset and scheduling IDs never collide -------------------


def test_subset_and_scheduling_prefixes_prevent_accidental_collision():
    subset_id = canonicalize_subset_action(["1", "2"])
    scheduling_id = canonicalize_scheduling_action(["1", "2"])
    assert subset_id == "subset:1|2"
    assert scheduling_id == "schedule:1|2"
    assert subset_id != scheduling_id


# --- J2 binary equality + candidate coverage on canonicalized IDs -----------


def test_j2_treats_reordered_subset_selections_as_the_same_action():
    # Two agents pick the same item set in different orders -> same canonical ID
    # -> J2's binary-equality comparison must treat them as agreeing, not separated.
    agent_0_id = canonicalize_subset_action(["item_1", "item_3", "item_5"])
    agent_1_id = canonicalize_subset_action(["item_5", "item_3", "item_1"])
    assert agent_0_id == agent_1_id

    actions = np.array([[agent_0_id], [agent_1_id]])
    distance = compute_action_distance(actions, np.array([1.0]))
    assert distance[0, 1] == 0.0

    coverage = build_menu_coverage(actions)
    assert coverage == [0]  # bit for pair (0, 1) is unset: not separated


def test_j2_treats_reordered_scheduling_selections_as_different_actions():
    # Same job set, different order -> different canonical IDs -> J2 must
    # treat these agents as disagreeing (separated), unlike the subset case.
    agent_0_id = canonicalize_scheduling_action(["job_1", "job_2", "job_3"])
    agent_1_id = canonicalize_scheduling_action(["job_1", "job_3", "job_2"])
    assert agent_0_id != agent_1_id

    actions = np.array([[agent_0_id], [agent_1_id]])
    distance = compute_action_distance(actions, np.array([1.0]))
    assert distance[0, 1] == 1.0

    coverage = build_menu_coverage(actions)
    assert coverage == [1]  # bit for pair (0, 1) is set: separated


def test_candidate_coverage_comparison_subset_vs_scheduling_semantics():
    # Three agents, one candidate menu. Agents 0 and 1 chose the same subset
    # in different orders (must agree); agent 2 chose a genuinely different
    # scheduling order of the same jobs used elsewhere (must differ from a
    # same-set-different-order peer).
    subset_a = canonicalize_subset_action(["item_1", "item_2"])
    subset_b = canonicalize_subset_action(["item_2", "item_1"])
    subset_c = canonicalize_subset_action(["item_1", "item_3"])
    assert subset_a == subset_b
    assert subset_a != subset_c

    actions = np.array([[subset_a], [subset_b], [subset_c]])
    coverage = build_menu_coverage(actions)
    # pair_bit_index 0=(0,1) 1=(0,2) 2=(1,2) for build_pair_index(3).
    # (0,1) same action -> bit 0 unset; (0,2) and (1,2) differ -> bits 1,2 set.
    assert coverage == [0b110]


# --- Sorting rule: plain lexicographic, not natural/numeric -----------------


def test_item_10_sorts_before_item_2_lexicographically():
    # Documents the exact deterministic rule: plain Python string sort
    # (Unicode code point comparison), not a "natural"/numeric-aware sort.
    # '1' < '2' at the first differing character, so "item_10" < "item_2".
    result = canonicalize_subset_action(["item_2", "item_10", "item_1"])
    assert result == "subset:item_1|item_10|item_2"


def test_sort_order_is_still_deterministic_regardless_of_input_order():
    a = canonicalize_subset_action(["item_9", "item_10", "item_2"])
    b = canonicalize_subset_action(["item_10", "item_2", "item_9"])
    assert a == b == "subset:item_10|item_2|item_9"


# --- validate_canonical_action: format checking ------------------------------


def test_validate_canonical_action_accepts_well_formed_subset_id():
    validate_canonical_action("subset:item_1|item_3|item_5", "subset")  # no raise


def test_validate_canonical_action_accepts_well_formed_scheduling_id():
    validate_canonical_action("schedule:job_1|job_3|job_2", "scheduling")  # no raise


def test_validate_canonical_action_rejects_wrong_prefix():
    with pytest.raises(ValueError, match="must start with"):
        validate_canonical_action("schedule:item_1|item_2", "subset")
    with pytest.raises(ValueError, match="must start with"):
        validate_canonical_action("subset:job_1|job_2", "scheduling")


def test_validate_canonical_action_rejects_missing_prefix():
    with pytest.raises(ValueError, match="must start with"):
        validate_canonical_action("item_1|item_2", "subset")


def test_validate_canonical_action_rejects_unknown_domain():
    with pytest.raises(ValueError, match="domain must be one of"):
        validate_canonical_action("subset:item_1", "bogus")


def test_validate_canonical_action_rejects_empty_string():
    with pytest.raises(ValueError, match="nonempty"):
        validate_canonical_action("", "subset")


def test_validate_canonical_action_rejects_empty_component():
    with pytest.raises(ValueError, match="empty component"):
        validate_canonical_action("subset:item_1||item_2", "subset")


def test_validate_canonical_action_rejects_no_components_after_prefix():
    with pytest.raises(ValueError, match="no components"):
        validate_canonical_action("subset:", "subset")


def test_validate_canonical_action_rejects_whitespace_component():
    with pytest.raises(ValueError, match="whitespace"):
        validate_canonical_action("subset:item_1| item_2", "subset")


def test_validate_canonical_action_rejects_duplicate_components():
    with pytest.raises(ValueError, match="duplicate components"):
        validate_canonical_action("subset:item_1|item_2|item_1", "subset")
    with pytest.raises(ValueError, match="duplicate components"):
        validate_canonical_action("schedule:job_1|job_2|job_1", "scheduling")


def test_validate_canonical_action_rejects_unsorted_subset_id():
    with pytest.raises(ValueError, match="must be sorted"):
        validate_canonical_action("subset:item_3|item_1|item_5", "subset")


def test_validate_canonical_action_allows_unsorted_scheduling_id():
    validate_canonical_action("schedule:job_3|job_1|job_2", "scheduling")  # no raise: order is meaningful


def test_validate_canonical_action_accepts_output_of_canonicalize_functions():
    subset_id = canonicalize_subset_action(["item_5", "item_1", "item_3"])
    scheduling_id = canonicalize_scheduling_action(["job_3", "job_1", "job_2"])
    validate_canonical_action(subset_id, "subset")  # no raise
    validate_canonical_action(scheduling_id, "scheduling")  # no raise


def test_validate_canonical_action_checks_membership_against_known_menu_ids():
    validate_canonical_action("subset:item_1|item_2", "subset", valid_choice_ids={"item_1", "item_2", "item_3"})
    with pytest.raises(ValueError, match="unknown component"):
        validate_canonical_action("subset:item_1|item_99", "subset", valid_choice_ids={"item_1", "item_2", "item_3"})


def test_validate_canonical_action_skips_membership_check_when_not_given():
    validate_canonical_action("subset:item_1|item_99", "subset", valid_choice_ids=None)  # no raise


# --- Reserved empty action ("select/schedule nothing") ----------------------
#
# Both banks' oracle enumeration always includes the empty action as
# feasible (rulereveal.oracle.enumerate_feasible_subset_actions /
# enumerate_feasible_schedules unconditionally start from it -- there is no
# per-menu opt-out in the current generator), so real agents may legitimately
# choose it. RESERVED_EMPTY_ACTION_IDS is the single source of truth shared
# with rulereveal.oracle.EMPTY_SUBSET_ACTION_ID / EMPTY_SCHEDULE_ACTION_ID.


def test_reserved_empty_action_ids_match_oracle_constants():
    # Guards against the two modules drifting apart now that oracle.py
    # imports these values from here instead of defining its own copies.
    assert RESERVED_EMPTY_ACTION_IDS["subset"] == EMPTY_SUBSET_ACTION_ID == "subset:EMPTY"
    assert RESERVED_EMPTY_ACTION_IDS["scheduling"] == EMPTY_SCHEDULE_ACTION_ID == "schedule:EMPTY"


def test_validate_canonical_action_accepts_exact_subset_empty():
    validate_canonical_action("subset:EMPTY", "subset")  # no raise
    # Bypasses the item-existence check entirely -- valid regardless of
    # what real items exist on the menu, since it has no item components.
    validate_canonical_action("subset:EMPTY", "subset", valid_choice_ids={"item_1", "item_2"})  # no raise


def test_validate_canonical_action_accepts_exact_schedule_empty():
    validate_canonical_action("schedule:EMPTY", "scheduling")  # no raise
    validate_canonical_action("schedule:EMPTY", "scheduling", valid_choice_ids={"job_1"})  # no raise


def test_validate_canonical_action_rejects_empty_sentinel_in_wrong_domain():
    with pytest.raises(ValueError, match="must start with"):
        validate_canonical_action("subset:EMPTY", "scheduling")
    with pytest.raises(ValueError, match="must start with"):
        validate_canonical_action("schedule:EMPTY", "subset")


def test_validate_canonical_action_rejects_case_and_whitespace_variants_of_empty():
    # Only the exact string is the reserved sentinel. Any other casing or
    # whitespace is treated as an ordinary (and here, nonexistent) item/job
    # ID -- real callers always pass valid_choice_ids built from the menu's
    # real item/job pool, which never contains a literal "EMPTY"/"empty".
    choice_ids = {"item_1", "item_2"}
    with pytest.raises(ValueError, match="unknown component"):
        validate_canonical_action("subset:empty", "subset", valid_choice_ids=choice_ids)
    with pytest.raises(ValueError, match="whitespace"):
        validate_canonical_action("subset:EMPTY ", "subset", valid_choice_ids=choice_ids)
    with pytest.raises(ValueError, match="must start with"):
        validate_canonical_action(" subset:EMPTY", "subset", valid_choice_ids=choice_ids)
    with pytest.raises(ValueError, match="unknown component"):
        validate_canonical_action("schedule:empty", "scheduling", valid_choice_ids={"job_1"})


def test_validate_canonical_action_rejects_empty_mixed_with_a_real_component():
    valid_ids = {"item_1", "item_2"}
    with pytest.raises(ValueError, match="unknown component"):
        validate_canonical_action("subset:EMPTY|item_1", "subset", valid_choice_ids=valid_ids)
    # "item_1|EMPTY" is rejected too, but for a different reason first: 'E'
    # sorts before 'i', so this ordering fails the sorted-components check
    # before the unknown-component check is even reached -- still correctly
    # rejected, just via a different (equally valid) error path.
    with pytest.raises(ValueError, match="must be sorted"):
        validate_canonical_action("subset:item_1|EMPTY", "subset", valid_choice_ids=valid_ids)
    with pytest.raises(ValueError, match="unknown component"):
        validate_canonical_action("schedule:EMPTY|job_1", "scheduling", valid_choice_ids={"job_1"})
    with pytest.raises(ValueError, match="unknown component"):
        validate_canonical_action("schedule:job_1|EMPTY", "scheduling", valid_choice_ids={"job_1"})


def test_validate_canonical_action_rejects_duplicated_empty_component():
    with pytest.raises(ValueError, match="duplicate components"):
        validate_canonical_action("subset:EMPTY|EMPTY", "subset")
    with pytest.raises(ValueError, match="duplicate components"):
        validate_canonical_action("schedule:EMPTY|EMPTY", "scheduling")


def test_canonicalize_functions_do_not_infer_empty_sentinel_from_empty_list():
    # The sentinel must be written explicitly; an empty selection list is
    # still rejected outright (see
    # test_subset_action_id_rejects_empty_selection /
    # test_scheduling_action_id_rejects_empty_selection above) rather than
    # silently becoming "subset:EMPTY"/"schedule:EMPTY".
    with pytest.raises(ValueError, match="empty"):
        canonicalize_subset_action([])
    with pytest.raises(ValueError, match="empty"):
        canonicalize_scheduling_action([])


def test_empty_action_agrees_with_itself_in_coverage_and_distance():
    # Two agents both choosing the empty action must agree (not separated),
    # exactly like any other pair of agents choosing the same action --
    # J2's distance/coverage math is binary-equality-based and needs no
    # special case for this string.
    a = RESERVED_EMPTY_ACTION_IDS["subset"]
    b = RESERVED_EMPTY_ACTION_IDS["subset"]
    actions = np.array([[a], [b]])
    distance = compute_action_distance(actions, np.array([1.0]))
    assert distance[0, 1] == 0.0
    coverage = build_menu_coverage(actions)
    assert coverage == [0]  # bit unset: not separated


def test_empty_action_disagrees_with_a_nonempty_action_in_coverage_and_distance():
    empty_id = RESERVED_EMPTY_ACTION_IDS["subset"]
    nonempty_id = canonicalize_subset_action(["item_1"])
    actions = np.array([[empty_id], [nonempty_id]])
    distance = compute_action_distance(actions, np.array([1.0]))
    assert distance[0, 1] == 1.0
    coverage = build_menu_coverage(actions)
    assert coverage == [1]  # bit set: separated

    # Same check for scheduling.
    empty_schedule_id = RESERVED_EMPTY_ACTION_IDS["scheduling"]
    nonempty_schedule_id = canonicalize_scheduling_action(["job_1"])
    actions = np.array([[empty_schedule_id], [nonempty_schedule_id]])
    distance = compute_action_distance(actions, np.array([1.0]))
    assert distance[0, 1] == 1.0
    coverage = build_menu_coverage(actions)
    assert coverage == [1]


@pytest.mark.skipif(
    not _FROZEN_SHIFTED_SUBSET_MENU_SUMMARY.exists(),
    reason="frozen seed_2099_cfg_8f11d6007bac menu run not present locally",
)
def test_empty_sentinel_matches_the_frozen_generators_own_output():
    """Documents that this is not a hypothetical string: the frozen
    seed_2099_cfg_8f11d6007bac menu run's own oracle summary already writes
    'subset:EMPTY' as a real, feasible oracle_action_id -- the current
    generator makes the empty action universally feasible for every subset
    menu (rulereveal.oracle.enumerate_feasible_subset_actions has no
    per-menu opt-out), so validate_canonical_action must accept it.
    """
    summary_df = pd.read_csv(_FROZEN_SHIFTED_SUBSET_MENU_SUMMARY, keep_default_na=False)
    empty_rows = summary_df[summary_df["oracle_action_id"] == "subset:EMPTY"]
    assert len(empty_rows) > 0, "expected the frozen run to contain genuine empty-oracle menus"
    for oracle_action_id in empty_rows["oracle_action_id"]:
        validate_canonical_action(oracle_action_id, "subset")  # no raise
        validate_canonical_action(oracle_action_id, "subset", valid_choice_ids={"some_real_item"})  # no raise
