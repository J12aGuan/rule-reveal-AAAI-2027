"""J5 scale diagnostics for P9/P12: priors, A(empty), A(full), B8 residual,
diagnostic radius and the random-suite repetitions behind each B8 cell.

Reads the submitted priors from the Core reference registry (via the common
input export) and the per-suite diagnostics written by run_work_packet.py.
The bootstrap diagnostic-value ratio is defined in the submitted
bootstrap_deployment.py as F_full(S_boot) / F_full(S_full): both numerator and
denominator are evaluated with full-bank weights, so it is not an independent
target validation.

Outputs (results/rebuttal_20261027/):
  reference_priors.csv       domain, agent_id, prior
  j5_scale_diagnostics.csv   one row per domain x target at B8
"""
from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "supplementary" / "benchmark_pipeline" / "src"))
from input_export import load_inputs  # noqa: E402
from run_work_packet import write_csv  # noqa: E402

RESULTS = ROOT / "results" / "rebuttal_20261027"
BOOTSTRAP_RATIO = "F_full(S_boot) / F_full(S_full), full-bank pair weights in numerator and denominator (bootstrap_deployment.py)"


def main():
    inputs = load_inputs(ROOT / "supplementary", ROOT / "cache" / "export")
    priors = pd.concat([pd.DataFrame({"domain": domain, "agent_id": data.reference_ids, "prior": data.priors})
                        for domain, data in inputs.items()], ignore_index=True)
    write_csv(priors, RESULTS / "reference_priors.csv")
    diagnostics = pd.read_csv(RESULTS / "suite_diagnostics.csv", float_precision="round_trip")
    diagnostics = diagnostics[diagnostics.budget == 8]
    rows = []
    for (domain, target), group in diagnostics.groupby(["domain", "target"], sort=False):
        suite = group[group.method == "rulereveal"].iloc[0]
        draws = group[group.method == "random"].A
        prior = priors[priors.domain == domain].prior
        references = int(suite.reference_count)
        rows.append({"domain": domain, "target": target, "budget": 8,
                     "reference_count": references, "pairs": references * (references - 1) // 2,
                     "prior_min": prior.min(), "prior_max": prior.max(), "prior_sum": prior.sum(),
                     "A_empty": suite.A_empty, "A_full": suite.A_full, "A_rulereveal": suite.A,
                     "normalized_coverage_rulereveal": 1 - suite.A / suite.A_empty,
                     "normalized_coverable_residual_rulereveal": suite.normalized_coverable_residual,
                     "diagnostic_radius_rulereveal": suite.diagnostic_radius,
                     "random_draws": len(draws), "random_A_mean": draws.mean(), "random_A_median": draws.median(),
                     "random_A_p5": draws.quantile(.05), "random_A_p95": draws.quantile(.95),
                     "bootstrap_ratio_definition": BOOTSTRAP_RATIO, "evidence_class": "A"})
    frame = pd.DataFrame(rows)
    write_csv(frame, RESULTS / "j5_scale_diagnostics.csv")
    print(frame.drop(columns="bootstrap_ratio_definition").to_string())


if __name__ == "__main__":
    main()
