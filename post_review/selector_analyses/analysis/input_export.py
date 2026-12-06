"""Read-only bridge from the frozen Seed/Core inputs to the common evaluator.

Only derived, content-addressed scalar-candidate caches are written. All scalar
scores use the submitted canonical ``score_actions_on_bank``. Repeated identical
observed actions on one menu are scored once and reused; missing responses are
never passed to that scorer as invented invalid actions.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable
import argparse
import csv
import hashlib
import io
import json
import sys
import zipfile

import numpy as np
import pandas as pd

try:
    from .evaluator import TargetBank, read_labeled_csv
except ImportError:
    from evaluator import TargetBank, read_labeled_csv

_LOCAL_SOURCE = Path(__file__).resolve().parents[1] / "supplementary" / "benchmark_pipeline" / "src"
if _LOCAL_SOURCE.is_dir() and str(_LOCAL_SOURCE) not in sys.path:
    sys.path.insert(0, str(_LOCAL_SOURCE))

from rulereveal.deployed_algorithm_analysis import load_bank_frames, score_actions_on_bank
import rulereveal.deployed_algorithm_analysis as scoring_module


RUN_ID = "seed_2099_cfg_8f11d6007bac"
BANKS = ("candidate", "matched_deployment", "shifted_deployment")
DOMAINS = ("subset", "scheduling")


@dataclass
class ExportedDomain:
    domain: str
    run_id: str
    reference_ids: list[str]
    priors: np.ndarray
    metadata_by_agent: dict[str, dict]
    candidate_actions: pd.DataFrame
    candidate_regrets: pd.DataFrame
    targets: dict[str, TargetBank]
    reference_deployment_actions: dict[str, pd.DataFrame]
    candidate_embeddings: pd.DataFrame
    menu_metadata: dict[str, pd.DataFrame]
    registry: pd.DataFrame
    calibration_ids: list[str]
    test_ids: list[str]
    reference_agents: pd.DataFrame
    export_manifest: dict



def _portable(path):
    """Path relative to the workspace when inside it, for portable records."""
    try:
        return Path(path).resolve().relative_to(_LOCAL_SOURCE.parents[2]).as_posix()
    except ValueError:
        return str(path)

def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


class _CoreReader:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.archive = zipfile.ZipFile(path) if path.is_file() else None
        self.prefix = ""
        if self.archive:
            names = self.archive.namelist()
            if "manifest.json" not in names:
                manifests = [name for name in names if name.count("/") == 1 and name.endswith("/manifest.json")]
                if len(manifests) != 1:
                    raise ValueError(f"{path}: no unambiguous core manifest")
                self.prefix = manifests[0][:-len("manifest.json")]

    def read(self, name: str) -> bytes:
        return self.archive.read(self.prefix + name) if self.archive else (self.path / name).read_bytes()

    def close(self):
        if self.archive:
            self.archive.close()

    def dataframe(self, name: str) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(self.read(name)), keep_default_na=False, float_precision="round_trip")

    def matrix(self, name: str, *, numeric: bool) -> pd.DataFrame:
        rows = list(csv.reader(io.StringIO(self.read(name).decode("utf-8-sig"))))
        if not rows or len(rows[0]) < 2 or rows[0][0] != "agent_id":
            raise ValueError(f"{name}: expected agent_id-first labeled matrix")
        header, records = rows[0], rows[1:]
        if len(set(header)) != len(header) or any(len(row) != len(header) for row in records):
            raise ValueError(f"{name}: duplicate columns or malformed row")
        agents = [row[0] for row in records]
        if not agents or len(set(agents)) != len(agents) or any(not agent for agent in agents):
            raise ValueError(f"{name}: empty/duplicate agent IDs")
        if any(not value.strip() for row in records for value in row[1:]):
            raise ValueError(f"{name}: missing response; refusing to invent an invalid action")
        frame = pd.DataFrame([row[1:] for row in records], index=agents, columns=header[1:])
        frame.index.name = "agent_id"
        if numeric:
            frame = frame.astype(float)
            values = frame.to_numpy()
            if not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
                raise ValueError(f"{name}: invalid normalized regret")
        return frame


def score_candidate_responses(
    domain: str,
    bank_dir: Path,
    actions: pd.DataFrame,
    *,
    progress: Callable[[str], None] | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Canonical per-menu regret for a complete observed-action matrix.

    Oracle enumeration is reused across agents that wrote exactly the same
    action on the same menu. Each unique observed (menu, action) is still scored
    by the submitted function, with no alternative regret implementation.
    """
    notify = progress or (lambda message: None)
    if not actions.index.is_unique or not actions.columns.is_unique:
        raise ValueError("candidate actions must have unique agent/menu labels")
    if actions.isna().any().any() or any(not str(value).strip() for value in actions.to_numpy().ravel()):
        raise ValueError("missing candidate response; refusing to manufacture an invalid action")
    menus, choices, comps = load_bank_frames(Path(bank_dir), domain)
    if set(actions.columns) != set(menus.menu_id):
        raise ValueError(f"{domain}: candidate action menus do not exactly match the frozen Seed")
    unique = {menu: list(dict.fromkeys(str(value) for value in actions[menu])) for menu in actions.columns}
    score_lookup = {}
    invalid_pairs = []
    passes = max(map(len, unique.values()))
    for position in range(passes):
        observed = {menu: values[position] for menu, values in unique.items() if len(values) > position}
        scores = score_actions_on_bank(domain, menus, choices, comps, observed)
        for menu, score in scores.items():
            score_lookup[(menu, observed[menu])] = score.normalized_regret
            if score.status != "valid":
                invalid_pairs.append({"menu_id": menu, "action_id": observed[menu], "status": score.status})
        notify(f"{domain}: canonical candidate scoring pass {position + 1}/{passes}, {len(observed)} menus")
    result = pd.DataFrame(
        [[score_lookup[(menu, str(actions.loc[agent, menu]))] for menu in actions.columns] for agent in actions.index],
        index=actions.index.copy(), columns=actions.columns.copy(), dtype=float,
    )
    result.index.name = "agent_id"
    return result, {
        "scorer": "rulereveal.deployed_algorithm_analysis.score_actions_on_bank",
        "unique_menu_action_pairs": len(score_lookup),
        "observed_response_cells": int(actions.size),
        "invalid_observed_pairs": invalid_pairs,
    }


def _cached_candidate_scores(domain, bank_dir, actions, cache_dir, progress):
    inputs = {
        "schema": 1,
        "domain": domain,
        "actions": _sha(actions.to_csv(index=True, lineterminator="\n").encode()),
        "scorer_source": _sha(Path(scoring_module.__file__).read_bytes()),
        "bank_files": {path.name: _sha(path.read_bytes()) for path in sorted(bank_dir.glob("*.csv"))},
    }
    key = _sha(json.dumps(inputs, sort_keys=True).encode())
    cache = Path(cache_dir) / f"candidate_scores_{domain}_{key[:20]}"
    csv_path = cache.with_suffix(".csv")
    json_path = cache.with_suffix(".json")
    if csv_path.exists() and json_path.exists():
        record = json.loads(json_path.read_text(encoding="utf-8"))
        if record["input_key"] != key or record["csv_sha256"] != _sha(csv_path.read_bytes()):
            raise ValueError(f"derived candidate cache corrupted: {csv_path}")
        scores = read_labeled_csv(csv_path, numeric=True)
        if list(scores.index) != list(actions.index) or list(scores.columns) != list(actions.columns):
            raise ValueError("cached candidate score labels differ from the actions")
        return scores, {**record, "cache_status": "reused", "cache_path": _portable(csv_path)}
    scores, details = score_candidate_responses(domain, bank_dir, actions, progress=progress)
    cache.parent.mkdir(parents=True, exist_ok=True)
    scores.to_csv(csv_path, lineterminator="\n")
    record = {"input_key": key, "inputs": inputs, **details, "csv_sha256": _sha(csv_path.read_bytes())}
    json_path.write_text(json.dumps(record, indent=2, sort_keys=True), encoding="utf-8")
    return scores, {**record, "cache_status": "created", "cache_path": _portable(csv_path)}


def load_inputs(
    source_root: str | Path,
    cache_dir: str | Path,
    *,
    run_id: str = RUN_ID,
    progress: Callable[[str], None] | None = None,
    score_reference_crosscheck: bool = True,
    expected_candidate_count: int = 500,
    core_path: str | Path | None = None,
    seed_run_dir: str | Path | None = None,
) -> dict[str, ExportedDomain]:
    """Load generated inputs with exact label alignment and provenance checks.

    ``source_root`` is the extracted supplementary root. Defaults resolve the
    generated Seed run and Generated_Input core ZIP documented in the packet.
    A derived complete scalar matrix is cached per domain. The public Core
    package does not preserve heldout deployment actions; target ``actions`` is
    therefore None and behavioral disagreement is explicitly unavailable.
    """
    root = Path(source_root)
    seed = Path(seed_run_dir) if seed_run_dir else root / "benchmark_pipeline" / "data" / "generated" / "runs" / run_id
    core = Path(core_path) if core_path else root / "reference_artifacts" / "Generated_Input" / run_id / "01_core_matrices.zip"
    seed_manifest = json.loads((seed / "manifest.json").read_text(encoding="utf-8"))
    reader = _CoreReader(core)
    try:
        core_manifest = json.loads(reader.read("manifest.json"))
        if any(manifest.get("run_id") != run_id for manifest in (seed_manifest, core_manifest)):
            raise ValueError("Seed and core must name the requested frozen run")
        if seed_manifest.get("full_config_hash") != core_manifest.get("full_config_hash"):
            raise ValueError("Seed/core full_config_hash mismatch")
        for member, expected in core_manifest.get("files", {}).items():
            if _sha(reader.read(member)) != expected:
                raise ValueError(f"core manifest checksum mismatch: {member}")
        for domain_banks in seed_manifest["banks"].values():
            for entry in domain_banks.values():
                for name, relative in entry["files"].items():
                    if _sha((seed / relative).read_bytes()) != entry["checksums"][name]:
                        raise ValueError(f"Seed manifest checksum mismatch: {relative}")
        references = reader.dataframe("reference_agents.csv").sort_values("agent_index", kind="mergesort")
        reference_ids = references.agent_id.astype(str).tolist()
        priors = references.current_prior.to_numpy(dtype=float)
        if not np.isfinite(priors).all() or (priors < 0).any() or abs(float(priors.sum()) - 1.0) > 1e-6:
            raise ValueError("reference prior vector must be nonnegative finite and sum to 1")
        registry_all = reader.dataframe("agent_registry.csv")
        exported = {}
        for domain in DOMAINS:
            registry = registry_all[registry_all.domain == domain].copy()
            registry["represented_family"] = registry.represented_family.astype(str).str.lower().eq("true")
            if registry.agent_id.duplicated().any():
                raise ValueError(f"{domain}: duplicate registry agent IDs")
            calibration = registry.loc[registry.split == "calibration", "agent_id"].tolist()
            tests = registry.loc[registry.split == "test", "agent_id"].tolist()
            eval_ids = calibration + tests
            if set(registry.loc[registry.split == "reference", "agent_id"]) != set(reference_ids):
                raise ValueError(f"{domain}: reference registry/matrix mismatch")
            if len(set(reference_ids + eval_ids)) != len(reference_ids + eval_ids):
                raise ValueError(f"{domain}: split IDs overlap")
            ref_actions = reader.matrix(f"{domain}/candidate/actions.csv", numeric=False)
            eval_actions = reader.matrix(f"{domain}/candidate/evaluation_actions.csv", numeric=False)
            if set(ref_actions.index) != set(reference_ids) or set(eval_actions.index) != set(eval_ids):
                raise ValueError(f"{domain}: candidate action populations mismatch registry")
            candidate_menus = list(ref_actions.columns)
            if len(candidate_menus) != expected_candidate_count or list(eval_actions.columns) != candidate_menus:
                raise ValueError(f"{domain}: candidate menu count/order mismatch")
            actions = pd.concat([ref_actions.loc[reference_ids], eval_actions.loc[eval_ids]])
            ref_regrets = reader.matrix(f"{domain}/candidate/regret.csv", numeric=True).loc[reference_ids, candidate_menus]
            scoring_actions = actions if score_reference_crosscheck else actions.loc[eval_ids]
            scores, score_manifest = _cached_candidate_scores(
                domain, seed / "candidate" / domain, scoring_actions, Path(cache_dir), progress,
            )
            crosscheck = {"status": "not_requested"}
            if score_reference_crosscheck:
                difference = np.abs(scores.loc[reference_ids, candidate_menus].to_numpy() - ref_regrets.to_numpy())
                crosscheck = {
                    "status": "verified_with_tolerance",
                    "max_absolute_difference": float(difference.max()),
                    "exactly_equal_cells": int((difference == 0).sum()),
                    "total_cells": int(difference.size),
                    "absolute_tolerance": 1e-10,
                }
                if difference.max() > 1e-10:
                    raise ValueError(f"{domain}: canonical candidate scoring differs from submitted reference regrets: {difference.max()}")
            candidate_regrets = pd.concat([ref_regrets, scores.loc[eval_ids, candidate_menus]])
            menus = {}
            targets = {}
            reference_deployment_actions = {}
            for bank in BANKS:
                metadata = pd.read_csv(seed / bank / domain / "menus.csv", keep_default_na=False, float_precision="round_trip")
                menus[bank] = metadata
                if bank == "candidate":
                    if set(metadata.menu_id) != set(candidate_menus):
                        raise ValueError(f"{domain}: Seed candidate metadata does not match response menu IDs")
                    continue
                reference_targets = reader.matrix(f"{domain}/{bank}/regret.csv", numeric=True)
                reference_deployment_actions[bank] = reader.matrix(f"{domain}/{bank}/actions.csv", numeric=False).loc[reference_ids]
                evaluation_targets = reader.matrix(f"{domain}/{bank}/evaluation_deployment_regret.csv", numeric=True)
                target_menus = list(reference_targets.columns)
                if list(evaluation_targets.columns) != target_menus or set(metadata.menu_id) != set(target_menus):
                    raise ValueError(f"{domain}/{bank}: target menu identity/order mismatch")
                if list(reference_deployment_actions[bank].columns) != target_menus:
                    raise ValueError(f"{domain}/{bank}: reference deployment action menu order mismatch")
                if set(reference_targets.index) != set(reference_ids) or set(evaluation_targets.index) != set(eval_ids):
                    raise ValueError(f"{domain}/{bank}: target populations mismatch registry")
                target_regrets = pd.concat([reference_targets.loc[reference_ids], evaluation_targets.loc[eval_ids]])
                targets[bank] = TargetBank(f"{run_id}/{domain}/{bank}", target_regrets, None)
            embeddings = pd.read_csv(seed / "candidate" / domain / "menu_embeddings.csv", keep_default_na=False, float_precision="round_trip")
            if set(embeddings.menu_id) != set(candidate_menus):
                raise ValueError(f"{domain}: candidate embedding IDs mismatch")
            embeddings = embeddings.set_index("menu_id", drop=False).loc[candidate_menus].reset_index(drop=True)
            metadata_by_agent = {row["agent_id"]: row for row in registry.to_dict("records")}
            exported[domain] = ExportedDomain(
                domain, run_id, reference_ids.copy(), priors.copy(), metadata_by_agent,
                actions, candidate_regrets, targets, reference_deployment_actions, embeddings, menus, registry,
                calibration, tests, references.copy(),
                {
                    "schema": 1, "run_id": run_id, "domain": domain,
                    "seed_run_dir": _portable(seed), "core_source": _portable(core),
                    "core_manifest_sha256": _sha(reader.read("manifest.json")),
                    "seed_manifest_sha256": _sha((seed / "manifest.json").read_bytes()),
                    "source_checksums_verified": True,
                    "candidate_scoring": score_manifest,
                    "reference_score_crosscheck": crosscheck,
                    "reference_count": len(reference_ids), "calibration_count": len(calibration), "test_count": len(tests),
                    "candidate_count": len(candidate_menus),
                    "deployment_counts": {bank: len(value.regrets.columns) for bank, value in targets.items()},
                    "deployment_behavioral_distance": "unavailable: official core removes heldout deployment action scratch files",
                },
            )
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        (cache_root / "input_export_manifest.json").write_text(
            json.dumps({domain: value.export_manifest for domain, value in exported.items()}, indent=2), encoding="utf-8",
        )
        return exported
    finally:
        reader.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--run-id", default=RUN_ID)
    args = parser.parse_args()
    domains = load_inputs(args.source_root, args.cache_dir, run_id=args.run_id, progress=lambda line: print(line, flush=True))
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    output = args.cache_dir / "input_export_manifest.json"
    output.write_text(json.dumps({domain: value.export_manifest for domain, value in domains.items()}, indent=2), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
