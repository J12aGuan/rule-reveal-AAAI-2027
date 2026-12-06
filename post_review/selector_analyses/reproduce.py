"""One offline entry point for Jiaming's RuleReveal rebuttal evidence (J0-J5 and
the independent checks of Nicholas's packet).

    python3 reproduce.py                 # every stage in order (about 2 h on 4 cores, 3.3 h on 2)
    python3 reproduce.py --stage j1 j2   # selected stages; earlier stages must have run
    python3 reproduce.py --list

Runs on Linux or macOS with CPython 3.12-3.14 (tested: 3.14.0, Linux x86-64).
Network is needed once, for the pinned dependency install in the env stage.
No LLM API is called; preserved observations are replayed offline. The
production store, witness and witness binding are never modified or bypassed.

Everything is rebuilt from ../sources/RuleReveal_submitted_supplementary.zip:
build/submitted_original/ (pristine extraction), supplementary/ (working
copy with its .venv and regenerated store), cache/ (score caches), results/
and logs/. Compare a rerun with the shipped results using
analysis/compare_results.py.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
PACKAGE = ROOT.parent
SUBMITTED_ZIP = PACKAGE / "sources" / "RuleReveal_submitted_supplementary.zip"
NICHOLAS = PACKAGE / "nicholas" / "nicholas_packet_v4_3"
SOURCE = ROOT / "supplementary"
PIPELINE = SOURCE / "benchmark_pipeline"
PYTHON = SOURCE / ".venv" / "bin" / "python"
RUN_ID = "seed_2099_cfg_8f11d6007bac"
R = "results/rebuttal_20261027"
LOGS = ROOT / "logs"


def log(message):
    print(f"[{datetime.now(timezone.utc).strftime('%H:%M:%S')}] {message}", flush=True)


def run(name, args, cwd=ROOT, allowed=(0,), pythonpath=True):
    """Run one step with the package interpreter; output goes to logs/<name>.log."""
    LOGS.mkdir(exist_ok=True)
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", MPLCONFIGDIR=str(ROOT / "cache" / "matplotlib"))
    env.pop("PYTHONPATH", None)
    if pythonpath:
        env["PYTHONPATH"] = str(PIPELINE / "src")
    command = [str(PYTHON), *args] if args[0].endswith(".py") or args[0] == "-m" else args
    log(f"{name}: {' '.join(os.path.relpath(a, ROOT) if isinstance(a, Path) else str(a) for a in args)}")
    start = time.monotonic()
    with (LOGS / f"{name}.log").open("w", encoding="utf-8") as stream:
        stream.write(json.dumps({"argv": [os.path.relpath(a, ROOT) if isinstance(a, Path) else str(a) for a in args], "cwd": os.path.relpath(cwd, ROOT),
                                 "started_utc": datetime.now(timezone.utc).isoformat()}) + "\n")
        stream.flush()
        code = subprocess.run(command, cwd=cwd, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        stream.write(json.dumps({"exit_code": code, "elapsed_seconds": round(time.monotonic() - start, 1)}) + "\n")
    if code not in allowed:
        print((LOGS / f"{name}.log").read_text(encoding="utf-8")[-4000:])
        raise SystemExit(f"{name} failed with exit code {code}; see logs/{name}.log")
    log(f"{name}: done in {time.monotonic() - start:.0f}s" + (f" (exit {code}, expected)" if code else ""))
    return code


def extract(destination):
    with zipfile.ZipFile(SUBMITTED_ZIP) as archive:
        archive.extractall(destination)


def verify_sha256sums(root):
    lines = [l.split(None, 1) for l in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines() if l.strip()]
    bad = [name for digest, name in lines
           if hashlib.sha256((root / name.lstrip("*")).read_bytes()).hexdigest() != digest]
    if bad:
        raise SystemExit(f"SHA256SUMS failed for {len(bad)} files in {root}: {bad[:5]}")
    return len(lines)


def stage_env(args):
    """Extract the submitted package (pristine + working copy) and create its pinned .venv."""
    original = ROOT / "build" / "submitted_original"
    if not (original / "RuleReveal").is_dir():
        extract(original)
    if not SOURCE.is_dir():
        staging = ROOT / "build" / "working_copy"
        extract(staging)
        (staging / "RuleReveal").rename(SOURCE)
        shutil.rmtree(staging)
    log(f"SHA256SUMS: {verify_sha256sums(original / 'RuleReveal')} files verified (pristine), "
        f"{verify_sha256sums(SOURCE)} (working copy)")
    if not PYTHON.is_file():
        # Resolve symlinked shims (pyenv/uv): a venv made from a symlink path can lose its stdlib.
        interpreter = os.path.realpath(shutil.which(args.python) or args.python)
        env = dict(os.environ, PYTHON=interpreter)
        LOGS.mkdir(exist_ok=True)
        with (LOGS / "setup_env.log").open("w", encoding="utf-8") as stream:
            code = subprocess.run(["bash", "setup_env.sh"], cwd=SOURCE, env=env, stdout=stream, stderr=subprocess.STDOUT).returncode
        if code:
            raise SystemExit("setup_env.sh failed; see logs/setup_env.log (needs CPython 3.12-3.14 and PyPI access)")
    ready = subprocess.run([str(PYTHON), "-c", "import sys, numpy, pandas, scipy, sklearn; print('environment ready:', sys.version.split()[0], "
                            "numpy.__version__, pandas.__version__, scipy.__version__, sklearn.__version__)"],
                           capture_output=True, text=True, check=True).stdout.strip()
    log(f"{ready} (tested: 3.14.0 2.3.5 2.3.3 1.16.3 1.9.0)")


def stage_inputs(args):
    """REPRODUCIBILITY.md sections 3-6: Seed, Core + tie structure, deployed, LLM-derived."""
    run("generate_seed", ["scripts/generate_menu_banks.py", "--subset-config", "configs/subset_generation.yaml",
                          "--scheduling-config", "configs/scheduling_generation.yaml", "--output-dir", "data/generated",
                          "--seed", "2099", "--skip-previews"], cwd=PIPELINE, pythonpath=False)
    run("freeze_seed", ["scripts/freeze_run.py", "--run-id", RUN_ID], cwd=PIPELINE, pythonpath=False)
    run("persist_seed", ["scripts/persist_seed_package.py", "--run-id", RUN_ID], cwd=PIPELINE, pythonpath=False)
    run("fingerprint_seed", ["benchmark_pipeline/scripts/scientific_fingerprint.py", "--run-id", RUN_ID], cwd=SOURCE, pythonpath=False)
    for component in ("core", "deployed", "llm"):
        run(f"produce_{component}", ["produce_inputs.py", "--run-id", RUN_ID, "--components", component],
            cwd=SOURCE / "agent_runner", pythonpath=False)
    # Exit 3 (SCIENTIFIC-INPUT MISMATCH) is the expected witness-binding verdict on x86 builds.
    run("fingerprint_full", ["benchmark_pipeline/scripts/scientific_fingerprint.py", "--run-id", RUN_ID], cwd=SOURCE,
        allowed=(0, 3), pythonpath=False)


def stage_official(args):
    """REPRODUCIBILITY.md section 7: generate-all and bundles 01-05; bundle 07's answer is recorded."""
    port = args.port
    base = f"http://127.0.0.1:{port}"
    LOGS.mkdir(exist_ok=True)
    stream = (LOGS / "dashboard_server.log").open("a", encoding="utf-8")
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    env.pop("PYTHONPATH", None)
    server = subprocess.Popen([str(PYTHON), "scripts/serve_dashboard.py", "--port", str(port), "--no-previews"],
                              cwd=PIPELINE, env=env, stdout=stream, stderr=subprocess.STDOUT)

    def call(path, data=None, timeout=3600):
        request = urllib.request.Request(base + path, data=None if data is None else json.dumps(data).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, response.read()

    record = {"schema": "rulereveal-official-run/1"}
    try:
        for _ in range(120):
            try:
                call("/", timeout=5)
                break
            except (urllib.error.URLError, ConnectionError):
                time.sleep(2)
        # The resume record lives in the working copy, which never ships, so a fresh
        # machine always runs generate-all; logs/generate_all_job.json is only a copy.
        job_file = SOURCE / ".reproduce_generate_all_job.json"
        job = json.loads(job_file.read_text(encoding="utf-8")) if job_file.is_file() else {}
        if job.get("status") == "completed":
            # Resume after an interruption: the study is persisted on disk; bundle builds are idempotent.
            log(f"official: reusing completed generate-all job {job['job_id']} (study {job['payload']['study_id']})")
        else:
            log("official: generate-all (official track, about 30-40 min)")
            _, body = call(f"/api/runs/{RUN_ID}/generate-all", {"confirm": True, "track": "official"})
            job_id = json.loads(body)["job_id"]
            while True:
                time.sleep(30)
                job = json.loads(call(f"/api/jobs/{job_id}")[1])
                if job["status"] in ("completed", "failed", "error", "cancelled"):
                    break
            job_file.write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
        (LOGS / "generate_all_job.json").write_text(json.dumps(job, indent=1) + "\n", encoding="utf-8")
        if job["status"] != "completed":
            raise SystemExit(f"generate-all ended with status {job['status']}: {job.get('error')}")
        study = job["payload"]["study_id"]
        record.update(study_id=study, generate_all_status=job["status"], generate_all_track=job["payload"].get("track"),
                      generate_all_minutes=round((job["finished_at"] - job["started_at"]) / 60, 1))
        bundles = {"01": f"core-matrices/download?study_id={study}", "02": f"main-results/download?study_id={study}",
                   "03": f"robustness/download?study_id={study}",
                   "04": f"llm-case-study/download?study_id={study}&main_results_study_id={study}",
                   "05": f"content-freeze-verification/download?study_id={study}&main_results_study_id={study}"}
        record["bundles"] = {}
        for number, path in bundles.items():
            log(f"official: bundle {number}")
            status, body = call(f"/api/runs/{RUN_ID}/paper-bundles/{path}")
            record["bundles"][number] = {"http_status": status, "bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
        try:
            status, body = call(f"/api/runs/{RUN_ID}/paper-bundles/tie-validation/download")
            record["bundle_07"] = {"http_status": status, "bytes": len(body)}
        except urllib.error.HTTPError as error:
            record["bundle_07"] = {"http_status": error.code, "response": error.read().decode("utf-8", "replace")[:2000],
                                   "interpretation": "refused by design: the witness binding is pinned to the macOS tie hash; not bypassed"}
    finally:
        server.terminate()
        server.wait(timeout=60)
        stream.close()
    (ROOT / "results" / "j0").mkdir(parents=True, exist_ok=True)
    (ROOT / "results" / "j0" / "official_run.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8")


def stage_j0(args):
    """Tie diagnosis, both tie lanes of the three ratios, held-out ties, regeneration summary."""
    run("j0_core_tie_diagnosis", ["analysis/diagnose_core_ties.py"])
    run("j0_tie_lane_ratios", ["analysis/tie_lane_ratios.py"])
    run("j0_heldout_tie_audit", ["analysis/heldout_tie_audit.py"], pythonpath=False)
    run("j0_regeneration_summary", ["analysis/j0_regeneration.py"])


def stage_j1(args):
    """Cross-selector grid (B4/B8/B16), core J4 cutoff audit, J0 manifest, contrasts, figure, tie sensitivities."""
    run("j1_work_packet", ["analysis/run_work_packet.py"])
    run("j1_finalize", ["analysis/finalize_results.py"])
    run("j0_independent_original_check", ["analysis/independent_original_check.py"])
    run("j0_manifest", ["analysis/freeze_inputs.py", "--measurements", f"{R}/measured_checks.json", "results/j0/tie_lane_measurements.json"])
    run("j1_verify_primary", ["analysis/verify_primary_results.py"])
    run("j1_agent_contrasts", ["analysis/agent_contrasts.py"])
    run("j1_figure", ["analysis/figure_by_population.py"])
    run("j1_tie_lane_sensitivity", ["analysis/tie_lane_sensitivity.py", "--budgets", "8,4,16"])
    run("j1_heldout_tie_sensitivity", ["analysis/heldout_tie_sensitivity.py"])
    run("j1_consistent_tie_sensitivity", ["analysis/consistent_tie_sensitivity.py"])


def stage_j2(args):
    """Two-fold separated deployment samples (B8, seven selectors)."""
    run("j2_split_evaluation", ["analysis/split_evaluation.py"])
    run("j2_verify", ["analysis/verify_split_results.py"])


def stage_j3(args):
    """Matched-half bank restriction; mixture-weight grids with action and regret distance."""
    run("j3_bank_controls", ["analysis/bank_controls.py"])
    run("j3_verify_bank", ["analysis/verify_bank_controls.py"])
    run("j3_mixture_action", ["analysis/mixture_controls.py"])
    run("j3_verify_mixture_action", ["analysis/verify_mixture_results.py", "--distance-type", "action"])
    run("j3_mixture_regret", ["analysis/mixture_controls.py", "--distance-type", "regret"])
    run("j3_verify_mixture_regret", ["analysis/verify_mixture_results.py", "--distance-type", "regret",
                                     "--results-dir", f"{R}/mixture_regret"])


def stage_j4(args):
    """Cutoff audit on external algorithms and the 19 LLM configurations."""
    run("j4_external", ["analysis/external_evaluation.py"])
    run("j4_verify_external", ["analysis/verify_external_results.py"])
    run("j4_llm_population", ["analysis/llm_population.py"])


def stage_j5(args):
    """Scale diagnostics (priors, A(empty), A(full), radius, random draws) and the claims ledger."""
    run("j5_scale_diagnostics", ["analysis/j5_scale_diagnostics.py"])
    run("j5_claims", ["analysis/claims.py"])


def stage_nicholas(args):
    """Independent re-computation of Nicholas's N0-N4 and additions, then the row-by-row comparison with his packet."""
    packet = args.nicholas.resolve()
    fresh = packet / "N3" / "fresh_llm" / "provenance_calls_fresh.csv"
    run("n0_n3_independent", ["analysis/n0_n3_independent.py", packet])
    run("n1_n2_proximity_independent", ["analysis/n_independent.py", "--nicholas", packet])
    run("n4_score_aliasing_independent", ["analysis/n4_score_aliasing_independent.py"])
    run("n_j2_on_his_folds", ["analysis/j2_on_nicholas_folds.py", packet / "J2" / "deployment_folds.csv"])
    run("n_v3_checks", ["analysis/verify_nicholas_v3.py", packet])
    run("n_fresh_llm", ["analysis/verify_fresh_llm.py", fresh])
    run("n_fresh_llm_lanes", ["analysis/verify_fresh_llm_targets.py", fresh])
    run("n_compare_with_packet", ["analysis/compare_with_nicholas.py", packet])


def stage_tests(args):
    """Unit tests of the analysis code."""
    run("unit_tests", ["-m", "unittest", "discover", "-s", "analysis", "-p", "test_*.py", "-v"])


STAGES = {"env": stage_env, "inputs": stage_inputs, "official": stage_official, "j0": stage_j0, "j1": stage_j1,
          "j2": stage_j2, "j3": stage_j3, "j4": stage_j4, "j5": stage_j5, "nicholas": stage_nicholas, "tests": stage_tests}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", nargs="+", choices=list(STAGES), help="stages to run (default: all, in order)")
    parser.add_argument("--list", action="store_true", help="list the stages and exit")
    parser.add_argument("--python", default=shutil.which("python3.14") or "python3", help="interpreter for setup_env.sh")
    parser.add_argument("--port", type=int, default=8765, help="local dashboard port for the official stage")
    parser.add_argument("--nicholas", type=Path, default=NICHOLAS, help="Nicholas's packet directory")
    args = parser.parse_args()
    if args.list:
        for name, function in STAGES.items():
            print(f"{name:9s} {(function.__doc__ or '').strip()}")
        return
    started = time.monotonic()
    for name in args.stage or list(STAGES):
        log(f"=== stage {name}")
        STAGES[name](args)
    log(f"all requested stages finished in {(time.monotonic() - started) / 3600:.2f} h")


if __name__ == "__main__":
    main()
