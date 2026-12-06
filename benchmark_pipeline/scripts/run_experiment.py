#!/usr/bin/env python3
"""J6: run one unified experiment from a YAML/JSON config file.

Usage:
    python scripts/run_experiment.py --config experiment.yaml

See src/rulereveal/j6.py's run_experiment() docstring for the full
contract. Example config:

    menu_run_dir: data/generated/runs/<run_id>
    matrix_run_dir: matrices/<run_id>
    output_dir: results/j6
    domain: subset
    deployment_condition: matched_deployment
    distance_type: regret
    mode: graded
    budget_max: 50
    seed: 2027
    methods:
      - name: rulereveal_direct
      - name: rulereveal_lazy
      - name: random
        num_repetitions: 100
      - name: max_average_regret
      - name: unweighted_disagreement
      - name: kcenter
      - name: facility_location
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from rulereveal.j6 import run_experiment  # noqa: E402
from rulereveal.validation import ValidationError  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one J6 experiment from a config file.")
    parser.add_argument("--config", type=Path, required=True, help="YAML or JSON config file.")
    return parser.parse_args()


def _load_config(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        return yaml.safe_load(text)
    return json.loads(text)


def main() -> None:
    args = _parse_args()
    config = _load_config(args.config)
    try:
        result_dir = run_experiment(config)
    except ValidationError as exc:
        print(f"J6 experiment failed: {exc}", file=sys.stderr)
        sys.exit(1)
    print(f"J6 results: {result_dir}")


if __name__ == "__main__":
    main()
