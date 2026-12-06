"""Assemble the outermost "reproducibility package" bundle (Work Packet
J10), numbered 06, from the already-built, already-verified paper bundles.

One implementation shared by two callers, so they can never diverge in
what they package:

- scripts/build_reproducibility_package.py (CLI): reads the four OFFICIAL
  bundle ZIPs from disk.
- rulereveal.server's reproducibility-package readiness/download
  endpoints: build the four bundle ZIPs in-memory (Official OR Demo track,
  by calling the existing per-bundle download routes as plain functions)
  and pass their bytes straight through.

Nothing here ever recomputes a scientific result -- every function takes
already-built bundle ZIP bytes as input. If a required upstream bundle
isn't ready, the caller must not call this at all (see
rulereveal.server's own readiness gate for this bundle).
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from datetime import datetime, timezone
from typing import Any

from rulereveal.bundle_common import BUNDLE_FILENAMES
from rulereveal.demo_bundle_export import demo_export_filename

BUNDLE_TYPE_ORDER: tuple[str, ...] = ("core_matrices", "main_results", "robustness", "llm_case_study")

# The content-freeze verification bundle (05) is packaged when the caller
# supplies it and omitted, with the omission recorded in MANIFEST.json,
# when it does not exist for this track. It is optional rather than
# required because it audits the OFFICIAL frozen artifacts against the
# manuscript: a Demo-track "verification" of demo data against the paper's
# real numbers would verify nothing while carrying a name that implies it
# had. See rulereveal.content_freeze_bundle.
OPTIONAL_BUNDLE_TYPE_ORDER: tuple[str, ...] = ("content_freeze_verification",)

# 06, not 05: this package embeds every bundle below it, so it must carry
# the highest number -- see rulereveal.bundle_common.BUNDLE_FILENAMES for
# the containment-ordering rule the whole numbering follows.
REPRODUCIBILITY_PACKAGE_FILENAME = "06_reproducibility_package_seed2099.zip"


def reproducibility_package_filename(*, official: bool) -> str:
    return REPRODUCIBILITY_PACKAGE_FILENAME if official else demo_export_filename(REPRODUCIBILITY_PACKAGE_FILENAME)


def bundle_filename_for_track(bundle_type: str, *, official: bool) -> str:
    return BUNDLE_FILENAMES[bundle_type] if official else demo_export_filename(BUNDLE_FILENAMES[bundle_type])


_AAAI_CHECKLIST_MD_OFFICIAL = """\
# AAAI Reproducibility Checklist Responses

For the {run_id} OFFICIAL paper bundles in this package.

1. **All claims in the paper are validated against experiments.** Yes --
   see CLAIM_LEDGER.json/.html, extracted from the Robustness bundle's own
   claim_audit.json/.html, which checks each claim against the actual
   computed evidence rather than asserting it.
2. **All experiments use a fixed, documented random seed.** Yes -- the
   frozen menu-bank seed is recorded in run_id ({run_id}); every
   stochastic sub-procedure (bootstrap resampling, random-baseline
   repetitions, scaling-grid subsampling) derives its own seed
   deterministically from a documented base seed, recorded in each
   bundle's own manifest/summary JSON.
3. **All datasets/models used are clearly described, with a link or
   explicit license.** The candidate/deployment menu banks and reference-
   agent registry are packaged in full in the Core Matrices bundle; there
   is no external dataset or pretrained model dependency beyond this
   repository's own generated menu banks and the externally-supplied
   reference-agent/deployed-algorithm/LLM evaluation data packaged in the
   same bundle.
4. **A clear description of the computing infrastructure used is
   provided.** Yes -- see MANIFEST.json's `hardware`/`software_environment`
   fields (sourced from the Robustness bundle's scaling_grid.json) and
   requirements-frozen.txt for exact dependency versions.
5. **All source code required for conducting experiments is included, or
   a working link is provided.** The producing source tree (identified by
   the anonymous checksum in MANIFEST.json's source_snapshot) contains
   every module used to produce these bundles.
6. **All results are reproducible from the released code and data.** Yes,
   modulo the caveat in REPRODUCE.md's "known non-determinism" note: this
   package wraps already-computed bundles rather than re-running the full
   pipeline, since the official bundles require an externally-sourced
   Matrix/Deployed-Algorithm/LLM bundle to already be published (see
   REPRODUCE.md step 1).
7. **A complete description of the experimental setup, including exact
   hyperparameters, is provided.** Yes -- every bundle's own manifest/
   summary JSON records its exact configuration (budget, distance_type,
   deployment_condition, repetition counts, alpha grids, etc.); nothing is
   left implicit.
"""

_AAAI_CHECKLIST_MD_DEMO = """\
# AAAI Reproducibility Checklist Responses -- DEMO / SYNTHETIC PACKAGE

**This package is DEMO_ONLY -- built from synthetic/demo data, NOT the
paper's official evidence, and is NOT paper eligible.** It exists so the
same packaging/reproduction workflow can be rehearsed end-to-end before
the externally-sourced Matrix/Deployed-Algorithm/LLM bundles are
published. Every bundle inside carries artifact_class="demo",
official_result=false, paper_eligible=false -- see each bundle's own
manifest.json.

For the official checklist responses, generate and download the
Official-track reproducibility package instead once every upstream
Official bundle is ready.
"""


def _reproduce_md(run_id: str | None, matrix_bundle_id: str | None, source_snapshot: str | None, *, official: bool) -> str:
    track_label = "Official" if official else "Demo"
    step1 = (
        "An externally-sourced core-matrices bundle, deployed-algorithm bundle, and "
        "LLM case-study bundle must already be published for this run_id (see "
        "portable_validator/README.md). This package does not perform that step -- "
        "it is the input, never regenerated here (Seed and Input must remain "
        "unchanged per the work packet)."
        if official else
        "The Demo track uses synthetic/demo data generated by this repository's own "
        "demo-data tooling -- no externally-sourced bundle is required."
    )
    build_action = "build-official-analysis" if official else "build-demo-analysis"
    download_action = "download" if official else "demo-download"
    step2b = (
        "```\n"
        "python scripts/build_content_freeze_bundle.py \\\n"
        "    --bundles-dir <dir with the four zips from step 2> \\\n"
        f"    --menu-banks data/generated/runs/{run_id} \\\n"
        f"    --llm-slot <published LLM slot for {run_id}> \\\n"
        "    --robustness-dir <official robustness output dir> \\\n"
        f"    --output {BUNDLE_FILENAMES['content_freeze_verification']}\n"
        "```\n\n"
        "This recomputes the content-freeze deliverables from the four bundles above and\n"
        "packages them. It makes no language-model or provider API call. Skip it and the package\n"
        "in step 3 still builds, recording the omission in MANIFEST.json's\n"
        "`optional_bundles_omitted`."
        if official else
        "Not applicable on the Demo track: the content-freeze verification bundle audits the\n"
        "OFFICIAL frozen artifacts against the manuscript's numbers, so there is no meaningful\n"
        "Demo-track counterpart and none is produced."
    )
    return f"""# Reproduction Instructions ({track_label} track)

run_id: `{run_id}`
matrix_bundle_id: `{matrix_bundle_id}`
source_snapshot: `{source_snapshot}` — anonymous checksum of the producing source tree (deliberately not a repository commit id)

## Step 1 -- {"publish the Official Matrix / Deployed-Algorithm / LLM bundles" if official else "generate Demo data"}

{step1}

## Step 2 -- build each bundle

From a running `rulereveal.server` instance (`python scripts/serve_dashboard.py`
or equivalent), issue, in order:

```
POST /api/runs/{run_id}/paper-bundles/core-matrices/{"validate" if official else "demo-validate"}
POST /api/runs/{run_id}/paper-bundles/main-results/{"validate" if official else "demo-validate"}
POST /api/runs/{run_id}/paper-bundles/robustness/{build_action}   {{"confirm": true}}
POST /api/runs/{run_id}/paper-bundles/llm-case-study/{"validate" if official else "demo-validate"}
```

then download each with the corresponding `GET .../{download_action}`
endpoint. Each of these four calls is deterministic given the same
published inputs and the same source snapshot.

## Step 2b -- build the content-freeze verification bundle (05)

{step2b}

## Step 3 -- package the reproducibility bundle

Either click "Download Bundle" on the Reproducibility Package card in the
Paper Deliverables tab ({track_label} track selected), or from the CLI:

```
python scripts/build_reproducibility_package.py --bundles-dir <dir with the 4 zips> --output {reproducibility_package_filename(official=official)}
```

## Known non-determinism

None expected: every stochastic step (bootstrap, random baseline,
scaling-grid subsampling) uses an explicit, recorded seed. Wall-clock
timing figures (runtime_memory.json, scaling_grid.json) will vary by
hardware -- see MANIFEST.json's hardware/software_environment fields for
what this package's own numbers were measured on.
"""


def build_reproducibility_package(
    bundle_bytes: dict[str, bytes],
    *,
    official: bool,
    requirements_frozen_bytes: bytes = b"",
    source_snapshot: str | None = None,
) -> bytes:
    """Wrap the already-built bundle ZIPs (keyed by canonical bundle type)
    into the one immutable reproducibility package.

    The four subject bundles (core_matrices/main_results/robustness/
    llm_case_study) are required. The content-freeze verification bundle is
    packaged when supplied and recorded under
    ``optional_bundles_omitted`` when not, so a reader can always tell
    "this package predates the verification bundle" apart from "this
    package silently dropped it".

    Contents: the bundle ZIPs unchanged, a
    MANIFEST.json (per-bundle sha256 + the registry/menu-bank/
    source-snapshot identity), REPRODUCE.md, AAAI_CHECKLIST.md,
    requirements-frozen.txt, and CLAIM_LEDGER.json/.html (copied straight
    out of the Robustness bundle's own claim_audit.json/.html -- the SAME
    claim-to-source ledger, never a second one).

    official=False packages the Demo-track bundles instead, with every
    filename/label rewritten to make that unambiguous -- never silently
    presented as paper-eligible evidence.
    """
    missing_types = set(BUNDLE_TYPE_ORDER) - set(bundle_bytes)
    if missing_types:
        raise ValueError(f"bundle_bytes is missing required bundle type(s): {sorted(missing_types)}")
    unknown_types = set(bundle_bytes) - set(BUNDLE_TYPE_ORDER) - set(OPTIONAL_BUNDLE_TYPE_ORDER)
    if unknown_types:
        raise ValueError(f"bundle_bytes carries unknown bundle type(s): {sorted(unknown_types)}")

    packaged_types = tuple(BUNDLE_TYPE_ORDER) + tuple(
        bt for bt in OPTIONAL_BUNDLE_TYPE_ORDER if bt in bundle_bytes
    )
    filenames = {bt: bundle_filename_for_track(bt, official=official) for bt in packaged_types}

    core_manifest = json.loads(zipfile.ZipFile(io.BytesIO(bundle_bytes["core_matrices"])).read("manifest.json"))
    run_id = core_manifest.get("run_id")
    matrix_bundle_id = core_manifest.get("matrix_bundle_id")
    # Fall back only to the core manifest's own source_snapshot -- never to a
    # legacy code_commit key, whose value would be a publicly resolvable
    # repository commit id and must not surface in this package.
    resolved_source_snapshot = source_snapshot or core_manifest.get("source_snapshot")
    menu_bank_hash = core_manifest.get("menu_bank_hash")
    agent_registry_hash = core_manifest.get("agent_registry_hash")

    robustness_zip = zipfile.ZipFile(io.BytesIO(bundle_bytes["robustness"]))
    robustness_names = set(robustness_zip.namelist())
    claim_json_name = "claim_audit.json" if official else "claim_audit_demo.json"
    claim_html_name = "claim_audit.html" if official else "claim_audit_demo.html"
    scaling_name = "scaling_grid.json" if official else "scaling_grid_demo.json"
    claim_audit_json = robustness_zip.read(claim_json_name) if claim_json_name in robustness_names else b"{}"
    claim_audit_html = robustness_zip.read(claim_html_name) if claim_html_name in robustness_names else b""
    hardware = software_environment = None
    if scaling_name in robustness_names:
        scaling_payload = json.loads(robustness_zip.read(scaling_name))
        hardware = scaling_payload.get("hardware")
        software_environment = scaling_payload.get("software_environment")

    manifest: dict[str, Any] = {
        "package_type": "reproducibility_package",
        "bundle_filename": reproducibility_package_filename(official=official),
        "artifact_class": "official" if official else "demo",
        "official_result": official,
        "paper_eligible": official,
        "run_id": run_id,
        "matrix_bundle_id": matrix_bundle_id,
        "menu_bank_hash": menu_bank_hash,
        "agent_registry_hash": agent_registry_hash,
        "source_snapshot": resolved_source_snapshot,
        "hardware": hardware,
        "software_environment": software_environment,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "bundles": {
            filenames[bt]: {"sha256": hashlib.sha256(bundle_bytes[bt]).hexdigest(), "size_bytes": len(bundle_bytes[bt])}
            for bt in packaged_types
        },
        "optional_bundles_omitted": [
            bt for bt in OPTIONAL_BUNDLE_TYPE_ORDER if bt not in bundle_bytes
        ],
        # A bare omitted-list cannot distinguish "this package predates the
        # bundle" from "that bundle deliberately does not exist on this
        # track", and those mean very different things to someone auditing a
        # download. Say which.
        "optional_bundles_omitted_reason": {
            bt: (
                "Official-track only: the content-freeze verification bundle audits the frozen artifacts against "
                "the manuscript's numbers, so a Demo-track build would report verification verdicts about "
                "synthetic data and none is produced (see rulereveal.content_freeze_bundle)."
                if not official else
                "not supplied to this build; build it with scripts/build_content_freeze_bundle.py and repackage to "
                "include it."
            )
            for bt in OPTIONAL_BUNDLE_TYPE_ORDER if bt not in bundle_bytes
        },
        "reproduction_command": (
            f"python scripts/build_reproducibility_package.py --bundles-dir <dir> "
            f"--output {reproducibility_package_filename(official=official)}"
        ),
    }

    checklist_md = (
        _AAAI_CHECKLIST_MD_OFFICIAL.format(run_id=run_id) if official else _AAAI_CHECKLIST_MD_DEMO
    )

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        for bt in packaged_types:
            zf.writestr(filenames[bt], bundle_bytes[bt])
        zf.writestr("MANIFEST.json", json.dumps(manifest, indent=2, sort_keys=True))
        zf.writestr("REPRODUCE.md", _reproduce_md(run_id, matrix_bundle_id, resolved_source_snapshot, official=official))
        zf.writestr("AAAI_CHECKLIST.md", checklist_md)
        zf.writestr("requirements-frozen.txt", requirements_frozen_bytes)
        zf.writestr("CLAIM_LEDGER.json", claim_audit_json)
        zf.writestr("CLAIM_LEDGER.html", claim_audit_html)
    return buffer.getvalue()
