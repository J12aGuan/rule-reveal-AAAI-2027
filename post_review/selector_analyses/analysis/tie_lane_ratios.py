"""Read-only J0 audit: the three tie-sensitive scheduling ratios in two lanes.

- ``native_local_default``: THIS build's own default (float-argmax) Core
  actions, unmodified. No historical witness is loaded or overlaid and the
  witness binding is not touched; production bundle 07 still refuses an x86
  build. On x86 this lane equals the preserved historical witness.
- ``macos_package_default_forensic``: the same Core with the 26 reference-agent
  scheduling cells replaced by the co-optimal actions recovered in
  results/j0/core_tie_diagnosis.json, i.e. the archive's documented
  current-default realization.

Both lanes use the submitted ``tie_validation._ClaimEngine`` (bundle 07's
computation). Compare with the documented historical-witness and macOS
current-default values in EXPECTED_RESULTS.json.
Output: results/j0/tie_lane_ratios.json
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "supplementary"
sys.path.insert(0, str(SOURCE / "benchmark_pipeline" / "src"))
from rulereveal import tie_validation as tv  # noqa: E402

RUN_ID = "seed_2099_cfg_8f11d6007bac"


class LocalDefaultInputs:
    """The subset of TieValidationInputs used by _ClaimEngine, without witness."""

    def __init__(self, source: Path):
        store = source / "reference_artifacts"
        core = store / "Generated_Input" / RUN_ID / "01_core_matrices.zip"
        seed = store / "Seed" / RUN_ID / "seed_package.zip"
        with zipfile.ZipFile(core) as zf:
            self.actions = {bank: pd.read_csv(io.BytesIO(zf.read(f"scheduling/{bank}/actions.csv")),
                                              dtype=str, keep_default_na=False) for bank in tv.BANKS}
            ref = pd.read_csv(io.BytesIO(zf.read("reference_agents.csv")))
            self.cand_regret = pd.read_csv(io.BytesIO(zf.read("scheduling/candidate/regret.csv")))
        if "agent_index" not in ref.columns:
            ref = ref.reset_index().rename(columns={"index": "agent_index"})
        self.reference_agents = ref.sort_values("agent_index", kind="mergesort").reset_index(drop=True)
        with zipfile.ZipFile(seed) as zf:
            self.embeddings = pd.read_csv(io.BytesIO(zf.read(f"{RUN_ID}/candidate/scheduling/menu_embeddings.csv")))


def forensic_overlay(actions, cells):
    lane = {bank: frame.copy() for bank, frame in actions.items()}
    for cell in cells:
        frame = lane[cell["bank"]]
        row = frame.index[frame.agent_id == cell["agent_id"]]
        if len(row) != 1 or frame.at[row[0], cell["menu_id"]] != cell["local_native_action"]:
            raise ValueError(f"local action differs from diagnosis record at {cell}")
        frame.at[row[0], cell["menu_id"]] = cell["expected_package_default_action_forensic"]
    return lane


def main():
    inputs = LocalDefaultInputs(SOURCE)
    engine = tv._ClaimEngine(inputs)
    diagnosis = json.loads((ROOT / "results" / "j0" / "core_tie_diagnosis.json").read_text())
    cells = diagnosis["forensic_expected_package_default_actions"]
    lanes = {"native_local_default": engine.evaluate(tv._matrices(inputs.actions))}
    if len(cells) == 26:
        lanes["macos_package_default_forensic"] = engine.evaluate(tv._matrices(forensic_overlay(inputs.actions, cells)))
    expected = json.loads((SOURCE / "EXPECTED_RESULTS.json").read_text())
    out = {"schema": "rulereveal-tie-lane-ratios/1", "run_id": RUN_ID, "lanes": lanes,
           "forensic_cells": len(cells),
           "documented_expectations": {k: v for k, v in expected.items() if "tie" in k.lower() or "ratio" in k.lower()},
           "paper_values": {"wrong_regime_penalty_scheduling_action_b16": 2.02,
                            "residual_ratio_scheduling_random": 112.3, "baseline_ratio_range": [53.2, 233.8]}}
    output = ROOT / "results" / "j0" / "tie_lane_ratios.json"
    output.write_text(json.dumps(out, indent=1, default=str) + "\n", encoding="utf-8")
    # Observation records for the J0 manifest (freeze_inputs.py --measurements).
    checks = []
    for lane, documented in (("macos_package_default_forensic", "current_default"), ("native_local_default", "historical_witness")):
        if lane not in lanes:
            continue
        values = lanes[lane]
        for metric, actual in (("wrong_regime_penalty_scheduling_action_b16", values["wrong_regime_penalty_scheduling_action_b16"]),
                               ("residual_ratio_scheduling_random", values["residual_ratio_scheduling_random"]),
                               ("baseline_ratio_range_scheduling", [values["baseline_ratio_low"], values["baseline_ratio_high"]])):
            checks.append({"check_id": f"historical_ratios.{documented}.{metric}", "actual": actual,
                           "evidence_path": "results/j0/tie_lane_ratios.json",
                           "row_key": f"lanes.{lane}" + ("; this build's realization equals the preserved witness at every exact-tie cell"
                                                         " (core_tie_diagnosis.json); the binding still rejects the build" if lane == "native_local_default" else "")})
    (output.parent / "tie_lane_measurements.json").write_text(json.dumps({"checks": checks}, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1, default=str))


if __name__ == "__main__":
    main()
