"""Integration tests for scripts/run_j2.py: driven as a subprocess (like
tests/test_previews.py drives generate_menu_banks.py), with all output
confined to pytest's tmp_path.

Result identity: results/j2/<run_id>/<domain>/<deployment-condition>/
<distance-type>/<mode>[/eps_X]/inputs_<hash12>/ -- the inputs_<hash12>
leaf is a hash of run_id + config + every input's actual content (agent
priors, resolved deployment weights, and the four actions.csv/regret.csv
files used), so it is not predictable from the CLI args alone. Tests parse
it from the runner's own stdout ("  results: <path>") rather than
hardcoding it.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH
from tests.toy_matrices import write_toy_matrices

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
RUN_J2_SCRIPT = REPO_ROOT / "scripts" / "run_j2.py"
NUM_MENUS = 5
NUM_AGENTS = 4

REQUIRED_OUTPUT_FILES = [
    "config.json", "validation.json", "action_distance.npy", "regret_distance.npy",
    "selected_distance.npy", "pair_weights.npy", "pair_weights.csv", "pair_index.csv",
    "menu_coverage.csv", "deployment_weights.csv", "reference_agents.csv", "runtime.json",
]


@pytest.fixture(scope="module")
def menu_run_dir(tmp_path_factory) -> Path:
    data_dir = tmp_path_factory.mktemp("data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir),
            "--seed", "77",
            "--num-menus", str(NUM_MENUS),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture()
def matrix_run_dir(tmp_path, menu_run_dir) -> Path:
    matrix_dir = tmp_path / "matrices" / menu_run_dir.name
    write_toy_matrices(menu_run_dir, matrix_dir, num_agents=NUM_AGENTS, seed=3)
    return matrix_dir


def _run_j2(menu_run_dir, matrix_run_dir, output_dir, domain="subset", deployment_condition="matched_deployment",
            distance_type="regret", mode="graded", epsilon=None, deployment_weights=None) -> subprocess.CompletedProcess:
    args = [
        sys.executable, str(RUN_J2_SCRIPT),
        "--menu-run-dir", str(menu_run_dir),
        "--matrix-run-dir", str(matrix_run_dir),
        "--output-dir", str(output_dir),
        "--domain", domain,
        "--deployment-condition", deployment_condition,
        "--distance-type", distance_type,
        "--mode", mode,
    ]
    if epsilon is not None:
        args += ["--epsilon", str(epsilon)]
    if deployment_weights is not None:
        args += ["--deployment-weights", str(deployment_weights)]
    return subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True)


def _result_dir_from_stdout(result: subprocess.CompletedProcess) -> Path:
    match = re.search(r"^\s*results: (.+)$", result.stdout, re.MULTILINE)
    assert match, f"no 'results: <path>' line in stdout:\n{result.stdout}"
    return Path(match.group(1).strip())


def test_runner_saves_all_required_files(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir)
    assert result.returncode == 0, result.stderr
    result_dir = _result_dir_from_stdout(result)
    for filename in REQUIRED_OUTPUT_FILES:
        assert (result_dir / filename).exists(), filename


def test_result_dir_is_keyed_by_run_id_and_input_hash(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir)
    assert result.returncode == 0, result.stderr
    result_dir = _result_dir_from_stdout(result)
    parts = result_dir.relative_to(output_dir).parts
    assert parts[0] == menu_run_dir.name  # run_id is its own path segment
    assert parts[1:5] == ("subset", "matched_deployment", "regret", "graded")
    assert parts[-1].startswith("inputs_")
    config = json.loads((result_dir / "config.json").read_text())
    assert result_dir.name == f"inputs_{config['input_hash']}"


def test_runner_defaults_to_uniform_deployment_weights(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir)
    assert result.returncode == 0, result.stderr
    result_dir = _result_dir_from_stdout(result)
    weights_df = pd.read_csv(result_dir / "deployment_weights.csv")
    assert weights_df["weight"].tolist() == pytest.approx([1 / len(weights_df)] * len(weights_df))


def test_runner_records_checksums_and_runtime(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir)
    assert result.returncode == 0, result.stderr
    result_dir = _result_dir_from_stdout(result)
    runtime = json.loads((result_dir / "runtime.json").read_text())
    assert "matrix_checksums" in runtime
    for key in (
        "candidate_actions_csv", "candidate_regret_csv",
        "deployment_actions_csv", "deployment_regret_csv",
    ):
        assert key in runtime["matrix_checksums"]
        assert len(runtime["matrix_checksums"][key]) == 64  # sha256 hex digest
    assert "agent_prior_checksum" in runtime
    assert "deployment_weight_checksum" in runtime
    assert "input_hash" in runtime
    assert runtime["runtime_seconds"] >= 0
    assert "started_at" in runtime and "finished_at" in runtime


def test_runner_saves_candidate_regret_even_for_action_distance_run(tmp_path, menu_run_dir, matrix_run_dir):
    # Needed later for a max-regret baseline even though this run's selected distance is action.
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir, distance_type="action")
    assert result.returncode == 0, result.stderr
    result_dir = _result_dir_from_stdout(result)
    assert (result_dir / "regret_distance.npy").exists()
    runtime = json.loads((result_dir / "runtime.json").read_text())
    assert "candidate_regret_csv" in runtime["matrix_checksums"]


def test_runner_does_not_overwrite_another_configuration(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    r1 = _run_j2(menu_run_dir, matrix_run_dir, output_dir, distance_type="action", mode="graded")
    r2 = _run_j2(menu_run_dir, matrix_run_dir, output_dir, distance_type="regret", mode="graded")
    r3 = _run_j2(menu_run_dir, matrix_run_dir, output_dir, distance_type="action", mode="threshold", epsilon=0.3)
    assert r1.returncode == 0 and r2.returncode == 0 and r3.returncode == 0

    action_graded = _result_dir_from_stdout(r1)
    regret_graded = _result_dir_from_stdout(r2)
    action_threshold = _result_dir_from_stdout(r3)
    assert "threshold" in str(action_threshold) and "eps_0.3000" in str(action_threshold)
    assert action_graded.exists() and regret_graded.exists() and action_threshold.exists()
    assert len({action_graded, regret_graded, action_threshold}) == 3
    for d in (action_graded, regret_graded, action_threshold):
        for f in REQUIRED_OUTPUT_FILES:
            assert (d / f).exists()


def test_different_run_ids_never_share_a_result_path(tmp_path, menu_run_dir):
    # Two different menu-bank runs (seed 1 vs seed 2), same nominal J2
    # config, pointed at the *same* --output-dir root: must never collide.
    data_dir = tmp_path / "data"
    other_result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH),
            "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir),
            "--seed", "999",
            "--num-menus", str(NUM_MENUS),
            "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert other_result.returncode == 0, other_result.stderr
    other_menu_run_dir = next((data_dir / "runs").iterdir())
    assert other_menu_run_dir.name != menu_run_dir.name

    matrix_dir_a = tmp_path / "matrices" / menu_run_dir.name
    matrix_dir_b = tmp_path / "matrices" / other_menu_run_dir.name
    write_toy_matrices(menu_run_dir, matrix_dir_a, num_agents=NUM_AGENTS, seed=3)
    write_toy_matrices(other_menu_run_dir, matrix_dir_b, num_agents=NUM_AGENTS, seed=3)

    output_dir = tmp_path / "results"
    ra = _run_j2(menu_run_dir, matrix_dir_a, output_dir)
    rb = _run_j2(other_menu_run_dir, matrix_dir_b, output_dir)
    assert ra.returncode == 0 and rb.returncode == 0

    dir_a = _result_dir_from_stdout(ra)
    dir_b = _result_dir_from_stdout(rb)
    assert dir_a != dir_b
    assert dir_a.exists() and dir_b.exists()
    assert dir_a.relative_to(output_dir).parts[0] == menu_run_dir.name
    assert dir_b.relative_to(output_dir).parts[0] == other_menu_run_dir.name


def test_changed_agent_priors_produce_a_new_result_and_preserve_the_old_one(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    r1 = _run_j2(menu_run_dir, matrix_run_dir, output_dir)
    assert r1.returncode == 0, r1.stderr
    dir_before = _result_dir_from_stdout(r1)
    contents_before = (dir_before / "pair_weights.csv").read_text()

    # Edit priors (still valid: nonnegative, sums to 1) and rerun the exact same CLI config.
    agents_path = matrix_run_dir / "reference_agents.csv"
    df = pd.read_csv(agents_path)
    df["current_prior"] = 1.0 / len(df)
    df.loc[0, "current_prior"] = 0.9
    remaining = (1.0 - 0.9) / (len(df) - 1)
    df.loc[1:, "current_prior"] = remaining
    df.to_csv(agents_path, index=False)

    r2 = _run_j2(menu_run_dir, matrix_run_dir, output_dir)
    assert r2.returncode == 0, r2.stderr
    dir_after = _result_dir_from_stdout(r2)

    assert dir_after != dir_before
    assert dir_before.exists()  # old result untouched, not overwritten
    assert (dir_before / "pair_weights.csv").read_text() == contents_before
    assert dir_after.exists()


def test_identical_rerun_reuses_the_same_result_path(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    r1 = _run_j2(menu_run_dir, matrix_run_dir, output_dir)
    r2 = _run_j2(menu_run_dir, matrix_run_dir, output_dir)
    assert r1.returncode == 0 and r2.returncode == 0
    assert _result_dir_from_stdout(r1) == _result_dir_from_stdout(r2)


def test_runner_rejects_mismatched_run_ids(tmp_path, menu_run_dir):
    bad_matrix_dir = tmp_path / "matrices" / "seed_1_cfg_deadbeef0000"
    write_toy_matrices(menu_run_dir, bad_matrix_dir, num_agents=NUM_AGENTS, seed=1)
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, bad_matrix_dir, output_dir)
    assert result.returncode != 0
    assert "does not match" in result.stderr


def test_runner_uses_candidate_actions_for_coverage(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir)
    assert result.returncode == 0, result.stderr
    result_dir = _result_dir_from_stdout(result)
    coverage_df = pd.read_csv(result_dir / "menu_coverage.csv")
    candidate_menu_ids_df = pd.read_csv(menu_run_dir / "candidate" / "subset" / "menus.csv")
    # --num-menus overrides candidate_standard_menus/candidate_stress_menus
    # uniformly, so the candidate bank ends up with 2 * NUM_MENUS menus.
    assert len(coverage_df) == len(candidate_menu_ids_df) == NUM_MENUS * 2
    assert set(coverage_df["menu_id"]) == set(candidate_menu_ids_df["menu_id"])


def test_runner_uses_only_selected_deployment_condition_for_distance(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    r_matched = _run_j2(menu_run_dir, matrix_run_dir, output_dir, deployment_condition="matched_deployment")
    r_shifted = _run_j2(menu_run_dir, matrix_run_dir, output_dir, deployment_condition="shifted_deployment")
    assert r_matched.returncode == 0 and r_shifted.returncode == 0

    matched_distance = np.load(_result_dir_from_stdout(r_matched) / "selected_distance.npy")
    shifted_distance = np.load(_result_dir_from_stdout(r_shifted) / "selected_distance.npy")
    assert not np.allclose(matched_distance, shifted_distance)


def test_threshold_mode_requires_epsilon_cli(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir, mode="threshold")
    assert result.returncode != 0
    assert "--epsilon is required" in result.stderr


def test_graded_mode_rejects_epsilon_cli(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir, mode="graded", epsilon=0.1)
    assert result.returncode != 0
    assert "must not be given" in result.stderr


def test_epsilon_out_of_range_rejected_cli(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir, mode="threshold", epsilon=1.5)
    assert result.returncode != 0
    assert "must be between 0 and 1" in result.stderr


def test_custom_deployment_weights_are_used(tmp_path, menu_run_dir, matrix_run_dir):
    menus_df = pd.read_csv(menu_run_dir / "matched_deployment" / "subset" / "menus.csv")
    menu_ids = menus_df.sort_values("bank_menu_index")["menu_id"].tolist()
    n = len(menu_ids)
    custom_weights = [0.0] * n
    custom_weights[0] = 1.0  # all mass on the first deployment menu
    weights_path = tmp_path / "custom_weights.csv"
    pd.DataFrame({"menu_index": list(range(n)), "menu_id": menu_ids, "weight": custom_weights}).to_csv(
        weights_path, index=False
    )

    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir, deployment_weights=weights_path)
    assert result.returncode == 0, result.stderr
    result_dir = _result_dir_from_stdout(result)
    weights_df = pd.read_csv(result_dir / "deployment_weights.csv")
    assert weights_df.sort_values("menu_index")["weight"].tolist() == pytest.approx(custom_weights)


def test_invalid_custom_deployment_weights_rejected(tmp_path, menu_run_dir, matrix_run_dir):
    menus_df = pd.read_csv(menu_run_dir / "matched_deployment" / "subset" / "menus.csv")
    menu_ids = menus_df.sort_values("bank_menu_index")["menu_id"].tolist()
    n = len(menu_ids)
    weights_path = tmp_path / "bad_weights.csv"
    pd.DataFrame({"menu_index": list(range(n)), "menu_id": menu_ids, "weight": [0.1] * n}).to_csv(
        weights_path, index=False
    )
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir, deployment_weights=weights_path)
    assert result.returncode != 0
    assert "Invalid deployment weights" in result.stderr


def test_no_partial_output_after_failure(tmp_path, menu_run_dir, matrix_run_dir):
    output_dir = tmp_path / "results"
    result = _run_j2(menu_run_dir, matrix_run_dir, output_dir, mode="threshold")  # missing epsilon -> fails
    assert result.returncode != 0
    assert not output_dir.exists() or not any(output_dir.rglob("config.json"))
