"""Canonical action-ID formatting and format validation for J2's
actions.csv contract.

The matrix producer remains responsible for choosing an agent's raw action and
converting it into a canonical action-ID string before writing it into
actions.csv (see docs/J2_DATA_CONTRACT.md). This module is a small,
self-contained helper for producing and checking IDs consistent with that
contract -- it does not evaluate agents, enumerate the action space, or
compute regret. J2 (src/rulereveal/j2.py) never calls this module for its
own distance/coverage math -- it only ever compares whatever strings
already appear in actions.csv with binary equality. This module *is*
called by the loader (src/rulereveal/j2_data.py) to check that the producer's
exported strings are well-formed before J2 trusts them.

Subset selection is order-invariant: `canonicalize_subset_action` sorts
item IDs deterministically, so any permutation of the same selected item
set produces an identical ID (and a duplicated item ID is rejected, not
silently deduplicated). Scheduling is order-sensitive:
`canonicalize_scheduling_action` preserves the given job order verbatim
(only rejecting duplicates and invalid IDs), so two different orderings of
the same job set are, correctly, two different actions.

Sorting rule (must match exactly between this module and any portable
copy of it, e.g. portable_validator/action_canonicalization.py): subset item
IDs are sorted with Python's default string (`str.__lt__`) ordering --
plain lexicographic comparison by Unicode code point, *not* a
"natural"/numeric-aware sort. Concretely:

    sorted(["item_1", "item_2", "item_10"]) == ["item_1", "item_10", "item_2"]

"item_10" sorts before "item_2" because the character '1' (at the first
differing position) is less than '2' -- this is standard string sorting,
not a bug, but it means the sorted order does *not* match numeric order
once IDs reach two digits. This only affects what the joined string looks
like; it never affects correctness (two agents selecting the same set
always get the same joined string, since the sort is a deterministic pure
function of the set's contents -- see `_validate_ids`/reserved-character
handling below for why the join is also unambiguous to split back apart).

Reserved characters: item/job IDs must not contain `|` (the field
delimiter) or `:` (the domain-prefix delimiter), must not be empty or
whitespace-only, and must not have leading/trailing whitespace (an ID
that only differs by surrounding whitespace would be a silent, ambiguous
duplicate). These are rejected outright, never stripped or normalized.

Reserved empty action: `subset:EMPTY` and `schedule:EMPTY`
(`RESERVED_EMPTY_ACTION_IDS`) are the two canonical encodings of "selected/
scheduled nothing" -- both banks' oracle enumeration always includes the
empty action as feasible (see `rulereveal.oracle`), and real agents may
legitimately choose it, so `validate_canonical_action` accepts these two
exact strings unconditionally. They are not missing-data markers and never
a substitute for a blank cell; a blank/whitespace-only cell is unrelated
and still rejected elsewhere (`rulereveal.j2_data.load_actions_csv`).
`canonicalize_subset_action([])`/`canonicalize_scheduling_action([])` still
raise -- the sentinel must be written explicitly, never inferred from an
empty selection list.
"""

from __future__ import annotations

_DELIMITER = "|"
_RESERVED_CHARACTERS = ("|", ":")
_DOMAIN_PREFIXES = {"subset": "subset:", "scheduling": "schedule:"}

# Reserved canonical encoding of the empty action (select/schedule nothing).
# Both banks' oracle enumeration always includes the empty action as feasible
# (see rulereveal.oracle.enumerate_feasible_subset_actions /
# enumerate_feasible_schedules -- there is no per-menu flag to check, since
# the current generator makes it universally feasible), and real agents may
# legitimately choose it. It is not a missing-data marker and never a
# substitute for a blank cell -- an empty/whitespace-only cell is unrelated
# and remains rejected by rulereveal.j2_data.load_actions_csv. Exactly one
# reserved string per domain; the *entire* cell must equal it verbatim, with
# no other component alongside it. "subset:EMPTY|item_1", "subset:EMPTY|EMPTY",
# "subset:empty", "subset:EMPTY " etc. are not the sentinel and fall through
# to the ordinary checks below like any other action string.
EMPTY_COMPONENT = "EMPTY"
RESERVED_EMPTY_ACTION_IDS = {domain: prefix + EMPTY_COMPONENT for domain, prefix in _DOMAIN_PREFIXES.items()}


def _validate_ids(ids: list[str], id_kind: str) -> None:
    if not ids:
        raise ValueError(f"cannot build a canonical action ID from an empty {id_kind} list")
    for raw_id in ids:
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ValueError(f"invalid {id_kind} {raw_id!r}: must be a nonempty string")
        if raw_id != raw_id.strip():
            raise ValueError(f"invalid {id_kind} {raw_id!r}: must not have leading/trailing whitespace")
        if any(ch in raw_id for ch in _RESERVED_CHARACTERS):
            raise ValueError(
                f"invalid {id_kind} {raw_id!r}: must not contain {_RESERVED_CHARACTERS} "
                "(reserved as canonical-ID delimiters)"
            )
    if len(set(ids)) != len(ids):
        dupes = sorted({x for x in ids if ids.count(x) > 1})
        raise ValueError(f"duplicate {id_kind} values in selection: {dupes}")


def canonicalize_subset_action(selected_item_ids: list[str]) -> str:
    """Order-invariant canonical ID for a chosen subset of items.

    [item_3, item_1, item_5] and [item_5, item_3, item_1] both produce
    'subset:item_1|item_3|item_5': item IDs are validated and checked for
    duplicates (rejected, never silently merged), then sorted
    deterministically (plain lexicographic order -- see module docstring
    for the item_2-vs-item_10 example) before joining -- so identical
    selected sets always produce identical IDs regardless of the order
    they were chosen or listed in.
    """
    _validate_ids(selected_item_ids, "item ID")
    return _DOMAIN_PREFIXES["subset"] + _DELIMITER.join(sorted(selected_item_ids))


def canonicalize_scheduling_action(ordered_job_ids: list[str]) -> str:
    """Order-sensitive canonical ID for a chosen, ordered sequence of jobs.

    [job_1, job_2, job_3] and [job_1, job_3, job_2] are different actions
    ('schedule:job_1|job_2|job_3' vs 'schedule:job_1|job_3|job_2'): job IDs
    are validated and checked for duplicates (rejected), but the given
    order is preserved verbatim -- never sorted -- since scheduling order
    changes the outcome.
    """
    _validate_ids(ordered_job_ids, "job ID")
    return _DOMAIN_PREFIXES["scheduling"] + _DELIMITER.join(ordered_job_ids)


def validate_canonical_action(
    action_id: str, domain: str, valid_choice_ids: "set[str] | None" = None
) -> None:
    """Validate that action_id is a well-formed canonical ID for domain.

    This is the reverse/checking counterpart of canonicalize_subset_action
    / canonicalize_scheduling_action -- given a string already written into
    actions.csv, confirm it actually follows the contract, rather than
    trusting it blindly. Raises ValueError with a specific message on any
    problem; returns None (no exception) if valid.

    Checks, for domain in {"subset", "scheduling"}:
      - action_id is a nonempty string with the correct domain prefix
        ("subset:" or "schedule:").
      - The remainder is nonempty and splits into one or more '|'-separated
        components, each a valid, nonempty, whitespace-free ID containing
        no reserved character.
      - No component is duplicated.
      - For domain == "subset": components must already be in sorted
        order (the exact order canonicalize_subset_action would produce)
        -- an unsorted subset ID is rejected as malformed, since it could
        not have come from a correct canonicalization and its set-equality
        with a properly-sorted ID for the same set could otherwise be
        missed by J2's binary string-equality comparison.
      - For domain == "scheduling": order is not checked (any order is
        potentially valid -- order is meaningful data, not a formatting
        choice).
      - If valid_choice_ids is given (e.g. that specific menu's real
        item_id/job_id set), every component must be a member of it --
        this catches an exported action that references an item/job not
        actually present on that menu. When valid_choice_ids is None, this
        check is skipped (the caller does not have that menu's schema
        available).
      - Exception: the reserved empty-action sentinel for this domain (see
        RESERVED_EMPTY_ACTION_IDS -- "subset:EMPTY" for domain == "subset",
        "schedule:EMPTY" for domain == "scheduling") is always accepted
        as-is, skipping every check below (there are no components to
        check). Only an exact match is recognized -- the wrong domain's
        sentinel, wrong case, surrounding whitespace, or EMPTY combined
        with any other component are all rejected by the ordinary checks
        below, not specially recognized.
    """
    if domain not in _DOMAIN_PREFIXES:
        raise ValueError(f"domain must be one of {sorted(_DOMAIN_PREFIXES)}, got {domain!r}")
    prefix = _DOMAIN_PREFIXES[domain]

    if not isinstance(action_id, str) or not action_id:
        raise ValueError(f"invalid canonical action ID {action_id!r}: must be a nonempty string")
    if action_id == RESERVED_EMPTY_ACTION_IDS[domain]:
        return  # reserved empty action: feasible by design, no item/job components to check
    if not action_id.startswith(prefix):
        raise ValueError(f"invalid canonical action ID {action_id!r}: must start with {prefix!r} for domain {domain!r}")

    remainder = action_id[len(prefix):]
    if not remainder:
        raise ValueError(f"invalid canonical action ID {action_id!r}: no components after {prefix!r}")

    components = remainder.split(_DELIMITER)
    for component in components:
        if not component or not component.strip():
            raise ValueError(f"invalid canonical action ID {action_id!r}: contains an empty component")
        if component != component.strip():
            raise ValueError(f"invalid canonical action ID {action_id!r}: component {component!r} has surrounding whitespace")

    if len(set(components)) != len(components):
        dupes = sorted({c for c in components if components.count(c) > 1})
        raise ValueError(f"invalid canonical action ID {action_id!r}: duplicate components {dupes}")

    if domain == "subset" and components != sorted(components):
        raise ValueError(
            f"invalid canonical action ID {action_id!r}: subset components must be sorted "
            f"(expected {_DELIMITER.join(sorted(components))!r})"
        )

    if valid_choice_ids is not None:
        unknown = [c for c in components if c not in valid_choice_ids]
        if unknown:
            raise ValueError(f"invalid canonical action ID {action_id!r}: unknown component(s) {sorted(unknown)}")
