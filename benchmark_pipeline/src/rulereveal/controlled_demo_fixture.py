"""The controlled functional Demo fixture (v2).

WHY THIS EXISTS
---------------
The maintained Demo Core bundle
(5b3a604b961ad003f079195c5515c4f0a585a324c6720a2984e794338ed83ff3) is
structurally valid but scientifically uninformative: matched and shifted
select the same two menus, the wrong-regime penalty is exactly zero,
selected-set overlap is 100%, and every coordinate stops at step 2 with
zero marginal gain. That fixture cannot exercise the branches Source of
Truth Section 12 requires of a "functional synthetic demo".

The cause is structural, not a bug. Its reference agents disagree almost
everywhere (independently-seeded stochastic policies), so a single menu
already separates nearly every reference pair and greedy saturates
immediately.

THE CONTROLLED DESIGN
---------------------
This fixture inverts that. Every controlled reference agent follows ONE
shared base ranking, so by default they all pick the same action and no
menu separates anything. Each agent owns exactly one deviation "channel";
on menus assigned to its channel (and only there) it takes the runner-up
action (see rulereveal.demo_matrices._controlled_choice).

With one channel per agent:

* a channel-k menu separates agent k from every other agent, and separates
  no pair that excludes k;
* pair (i, j) is therefore separated ONLY by channel-i or channel-j menus;
* covering all C(n,2) pairs needs nearly every channel, so marginal gain
  stays positive step after step at B=8 instead of saturating at step 2;
* WHICH channels greedy picks depends on the deployment pair weights, so
  matched and shifted genuinely select different suites and the
  wrong-regime penalty becomes nonzero.

IDENTITY AND SAFETY
-------------------
This fixture is a SEPARATE, explicitly versioned Demo identity. It never
overwrites the existing published Demo Core bundle, and it is generated and
exercised in isolated roots. Everything it produces is demo_synthetic and
not paper eligible, and can never be paper evidence (Source of Truth
Sections 12 and 18).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from rulereveal.demo_matrices import (
    CONTROLLED_ALL_CHANNELS,
    CONTROLLED_POLICY_PREFIX,
    DemoAgentSpec,
    generate_demo_matrices,
)

# Explicit fixture version -- part of this fixture's identity, and bumped
# whenever its agent design changes in a way that alters generated matrices.
CONTROLLED_FIXTURE_VERSION = "controlled-demo-v2"

# Seeds are explicit and SEPARATE from the frozen menu bank's menu_seed=2099
# (Source of Truth Section 4). These only affect synthetic agent behavior and
# baseline sampling, never menu generation.
CONTROLLED_ANALYSIS_SEED = 7001
CONTROLLED_RANDOM_BASELINE_SEED = 7002

# 18 reference agents -- the SAME count as the existing fixture (Source of
# Truth Section 12 asks for "enough diverse reference agents", and the count
# is not what was broken). Each owns one deviation channel.
NUM_CONTROLLED_CHANNELS = 18


def _controlled_policy(channel: int) -> str:
    return f"{CONTROLLED_POLICY_PREFIX}{channel}"


def _outside_policy() -> str:
    """Deviates on EVERY menu, so it differs from each reference agent on all
    but that agent's own channel -- the maximal-novelty outside-library
    behavior a threshold must be able to abstain on."""
    return f"{CONTROLLED_POLICY_PREFIX}{CONTROLLED_ALL_CHANNELS}"


CONTROLLED_REFERENCE_AGENTS: tuple[DemoAgentSpec, ...] = tuple(
    DemoAgentSpec(
        agent_id=f"CTRL-REF-{channel:02d}",
        agent_family=f"controlled_channel_{channel:02d}",
        subset_policy=_controlled_policy(channel),
        scheduling_policy=_controlled_policy(channel),
    )
    for channel in range(NUM_CONTROLLED_CHANNELS)
)

# 13 calibration agents per domain (Source of Truth Section 12: ~12-15).
#
# Novelty is designed, never post-processed:
#   * CTRL-CAL-TWIN-xx reuse an existing reference channel exactly -> novelty
#     0 against that reference agent, and two twins of the SAME channel give
#     the nearest-reference TIE case;
#   * CTRL-CAL-NEAR-xx use a channel that exists in the library but pair it
#     with a different scheduling channel -> small, nonzero novelty;
#   * CTRL-CAL-OUT-xx use channels OUTSIDE the reference library's range ->
#     larger novelty, and are the outside-family agents.
#
# Ten of the thirteen are twins/near-twins, which is what lets the confirmed
# rule (>= 10 accepted at MAE <= 0.05) have a genuine happy path without
# relaxing either threshold.
CONTROLLED_CALIBRATION_AGENTS: tuple[DemoAgentSpec, ...] = (
    DemoAgentSpec("CTRL-CAL-TWIN-00", "controlled_channel_00", _controlled_policy(0), _controlled_policy(0)),
    DemoAgentSpec("CTRL-CAL-TWIN-00B", "controlled_channel_00", _controlled_policy(0), _controlled_policy(0)),
    DemoAgentSpec("CTRL-CAL-TWIN-01", "controlled_channel_01", _controlled_policy(1), _controlled_policy(1)),
    DemoAgentSpec("CTRL-CAL-TWIN-02", "controlled_channel_02", _controlled_policy(2), _controlled_policy(2)),
    DemoAgentSpec("CTRL-CAL-TWIN-03", "controlled_channel_03", _controlled_policy(3), _controlled_policy(3)),
    DemoAgentSpec("CTRL-CAL-TWIN-04", "controlled_channel_04", _controlled_policy(4), _controlled_policy(4)),
    DemoAgentSpec("CTRL-CAL-TWIN-05", "controlled_channel_05", _controlled_policy(5), _controlled_policy(5)),
    DemoAgentSpec("CTRL-CAL-TWIN-06", "controlled_channel_06", _controlled_policy(6), _controlled_policy(6)),
    DemoAgentSpec("CTRL-CAL-NEAR-07", "controlled_channel_07", _controlled_policy(7), _controlled_policy(8)),
    DemoAgentSpec("CTRL-CAL-NEAR-09", "controlled_channel_09", _controlled_policy(9), _controlled_policy(10)),
    DemoAgentSpec("CTRL-CAL-OUT-ALL", "controlled_outside_all", _outside_policy(), _outside_policy()),
    DemoAgentSpec("CTRL-CAL-OUT-ALL-B", "controlled_outside_all_b", _outside_policy(), "adversarial"),
    DemoAgentSpec("CTRL-CAL-OUT-ADVERSARIAL", "controlled_outside_adversarial", "adversarial", "adversarial"),
)

# 8 test agents per domain (Source of Truth Section 12: ~8-10), spanning both
# sides of any frozen threshold IN BOTH DOMAINS: twins/near-twins should be
# accepted, outside-family and adversarial agents abstained.
CONTROLLED_TEST_AGENTS: tuple[DemoAgentSpec, ...] = (
    DemoAgentSpec("CTRL-TEST-TWIN-00", "controlled_channel_00", _controlled_policy(0), _controlled_policy(0)),
    DemoAgentSpec("CTRL-TEST-TWIN-02", "controlled_channel_02", _controlled_policy(2), _controlled_policy(2)),
    DemoAgentSpec("CTRL-TEST-TWIN-04", "controlled_channel_04", _controlled_policy(4), _controlled_policy(4)),
    DemoAgentSpec("CTRL-TEST-TWIN-06", "controlled_channel_06", _controlled_policy(6), _controlled_policy(6)),
    DemoAgentSpec("CTRL-TEST-NEAR-11", "controlled_channel_11", _controlled_policy(11), _controlled_policy(12)),
    DemoAgentSpec("CTRL-TEST-OUT-ALL", "controlled_outside_all", _outside_policy(), _outside_policy()),
    DemoAgentSpec("CTRL-TEST-OUT-ALL-B", "controlled_outside_all_b", _outside_policy(), "adversarial"),
    DemoAgentSpec("CTRL-TEST-OUT-ADVERSARIAL", "controlled_outside_adversarial", "adversarial", "adversarial"),
)


def generate_controlled_demo_matrices(
    menu_run_dir: str | Path, matrix_run_dir: str | Path, *, run_id: str | None = None,
) -> dict[str, Any]:
    """Generate the controlled functional Demo core matrix bundle.

    Uses the SAME real generator, oracle, feasible-action enumeration, and
    regret computation as every other Demo bundle -- only the agent roster
    and their deviation-channel policies differ. Nothing here bypasses a
    validator.
    """
    return generate_demo_matrices(
        menu_run_dir, matrix_run_dir, run_id=run_id,
        reference_roster=CONTROLLED_REFERENCE_AGENTS,
        calibration_roster=CONTROLLED_CALIBRATION_AGENTS,
        test_roster=CONTROLLED_TEST_AGENTS,
        num_channels=NUM_CONTROLLED_CHANNELS,
        stochastic_seed=CONTROLLED_ANALYSIS_SEED,
    )
