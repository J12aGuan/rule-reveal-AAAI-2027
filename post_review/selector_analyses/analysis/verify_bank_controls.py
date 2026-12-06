"""Independently verify J3 restriction outputs from saved observations/metadata."""
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd

from input_export import load_inputs

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "rebuttal_20261027"


def main():
    frames = {name: pd.read_csv(OUTPUT / f"{name}.csv", float_precision="round_trip", dtype={"seed": "string"}) for name in ("bank_controls", "bank_suites", "bank_predictions_long")}
    summary, suites, predictions = [frames[name] for name in frames]
    inputs = load_inputs(ROOT / "supplementary", ROOT / "cache" / "export")
    checks = []

    def check(name, passed, detail=""):
        checks.append({"check_id": name, "passed": bool(passed), "detail": detail})

    check("observation.error_identity", np.allclose(predictions.prediction_error, abs(predictions.predicted_regret - predictions.actual_regret), rtol=0, atol=1e-15))
    check("observation.unique_suite_agent_readout", not predictions.duplicated(["suite_id", "agent_id", "readout"]).any())
    for domain, data in inputs.items():
        meta = data.menu_metadata["candidate"].set_index("menu_id")
        train = set(data.candidate_actions.columns[:250])
        references = data.candidate_actions.loc[data.reference_ids]
        prior = data.priors
        upper = np.triu(np.ones((len(prior), len(prior)), dtype=bool), 1)
        for target_name in data.targets:
            actions = data.reference_deployment_actions[target_name].loc[data.reference_ids].to_numpy()
            distance = np.mean(actions[:, None, :] != actions[None, :, :], axis=2)
            weights = prior[:, None] * prior[None, :] * distance
            for restriction in ("full", "matched_origin", "shifted_origin"):
                cell = predictions[(predictions.domain == domain) & (predictions.target == target_name) & (predictions.bank_restriction == restriction)]
                label = f"{domain}/{target_name}/{restriction}"
                check(f"{label}.methods", set(cell.method) == {"rulereveal", "unweighted_disagreement", "random"})
                for (method, draw, readout), group in cell.groupby(["method", "draw", "readout"]):
                    check(f"{label}/{method}/{draw}/{readout}.common_test_agents", set(group.agent_id) == set(data.test_ids))
                draw_ids = set(cell.loc[cell.method == "random", "draw"])
                check(f"{label}.random100", draw_ids == set(range(100)))
                cell_suites = suites[(suites.domain == domain) & (suites.target == target_name) & (suites.bank_restriction == restriction)]
                for row in cell_suites.itertuples():
                    menus = json.loads(row.selected_menu_ids)
                    check(f"{row.suite_id}.budget", len(menus) == 8 and len(set(menus)) == 8)
                    conditions = meta.loc[menus, "candidate_condition"]
                    check(f"{row.suite_id}.source_composition", int((conditions == "standard").sum()) == row.selected_standard_origin_count and int((conditions == "stress").sum()) == row.selected_stress_origin_count)
                    if restriction != "full":
                        wanted = "standard" if restriction == "matched_origin" else "stress"
                        check(f"{row.suite_id}.restriction", conditions.eq(wanted).all())
                    check(f"{row.suite_id}.direct_training_overlap", len(set(menus) & train) == row.selected_training_menu_overlap_count)
                    if row.method == "random":
                        payload = f"20261027|J3|{domain}|{restriction}|{row.draw}".encode()
                        seed = int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
                        check(f"{row.suite_id}.seed", int(row.seed) == seed)
                    signatures = references.loc[:, menus].to_numpy()
                    same = np.all(signatures[:, None, :] == signatures[None, :, :], axis=2)
                    ambiguity = float(weights[upper & same].sum())
                    radius = float(distance[upper & same].max()) if (upper & same).any() else 0.
                    check(f"{row.suite_id}.A", abs(ambiguity-row.A) < 1e-15)
                    check(f"{row.suite_id}.radius", abs(radius-row.diagnostic_radius) < 1e-14)
    for row in summary.itertuples():
        group = predictions[(predictions.domain == row.domain) & (predictions.target == row.target) & (predictions.bank_restriction == row.bank_restriction) & (predictions.method == row.method) & (predictions.readout == row.readout)]
        represented = group.represented_family.astype(str).str.lower().isin(("true", "1"))
        if row.population == "represented_family_test":
            group = group[represented]
        elif row.population == "original_outside_family_test":
            group = group[~represented]
        errors = group.groupby("agent_id").prediction_error.mean()
        label = f"summary.{row.domain}/{row.target}/{row.bank_restriction}/{row.method}/{row.readout}/{row.population}"
        check(label, len(errors) == row.agent_count and abs(errors.mean()-row.mae) < 1e-15)
    random = suites[suites.method == "random"]
    for key, group in random.groupby(["domain", "bank_restriction", "draw"]):
        check(f"random_paired_across_regimes.{key}", group.selected_menu_ids.nunique() == 1)
    failures = [row for row in checks if not row["passed"]]
    report = {"schema": "rulereveal-bank-control-verification/1", "updated_utc": datetime.now(timezone.utc).isoformat(), "checks": len(checks), "passed": len(checks)-len(failures), "failed": len(failures), "prediction_rows": len(predictions), "suite_count": len(suites), "failures": failures, "coauthor_signoff": "pending"}
    (OUTPUT / "bank_controls_verification.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    print(json.dumps(report, indent=2))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
