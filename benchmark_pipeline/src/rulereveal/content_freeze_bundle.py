"""Canonical exporter for 05_content_freeze_verification_seed2099.zip.

The fifth bundle carries the cross-cutting deliverables of the Final
Empirical Content-Freeze Work Packet, plus the diagnostic radius (Task 9).
Every filename and label here is author-neutral because this bundle ships
with the paper submission. They live together in
one bundle rather than scattered across 01-04 because each of them spans
several subject bundles at once: the score baseline joins core matrices to
main results, the result manifest checks every bundle against the
manuscript, and the content-freeze summary is a statement about the set as
a whole. Filing them under any single subject bundle would make the bundle
that hosted them look like their source, which is exactly backwards -- they
are an audit OF those bundles.

Numbering: 05 sits after the four bundles it audits and before 06, the
reproducibility package that contains every bundle including this one. See
rulereveal.bundle_common.BUNDLE_FILENAMES for the containment rule.

Built on both tracks. A Demo build compares synthetic data against the real
manuscript's numbers and so cannot verify anything -- but omitting it would
leave the Demo track unable to show the deliverable set a reader actually
receives, which is worse. It is disambiguated by labelling instead: Demo
builds carry artifact_class=demo, paper_eligible=false, the DEMO_ONLY_
filename, and a HOLD status whose blocking items state plainly that the
numbers are synthetic.

Like every other bundle exporter, this module never recomputes a scientific
result at packaging time: rulereveal.content_freeze has already written the
deliverables to a staging directory, and this module packages those
exact bytes with their checksums.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from rulereveal.bundle_common import (
    BUNDLE_FILENAMES,
    SOURCE_FIELDS_BY_BUNDLE_TYPE,
    UNCERTAINTY_DEFINITION_BY_BUNDLE_TYPE,
    BundleFile,
    build_bundle_manifest,
    build_bundle_zip,
    read_bundle_files,
)
from rulereveal.content_freeze import DELIVERABLE_FILENAMES, ContentFreezeResult
from rulereveal.demo_bundle_export import demo_export_filename

BUNDLE_TYPE = "content_freeze_verification"

_README = """\
# Content-Freeze Verification (Bundle 05)

The cross-cutting verification deliverables for run `{run_id}`: the eight
tasks of the Final Empirical Content-Freeze Work Packet, plus the diagnostic
radius the manuscript's evaluation-measures appendix says it reports and the
duplicate-policy audit behind its split-audit counts.

| File | Task | What it answers |
|---|---|---|
| `score_baseline.csv` | 1 | Action-signature vs score-vector prediction at the same budget on the same menus |
| `distance_specification.csv` | 2 | Action disagreement vs regret distance, side by side |
| `bootstrap_stability.csv` | 3 | One row per bootstrap replicate, 500 per coordinate |
| `llm_attrition.csv` | 4 | 48 screened -> 30 stable -> 19 analysed -> 15 repeat-pass, per configuration |
| `llm_sensitivity.md` | 5 | The 250-template deployment sample: what is verified, what is unresolved |
| `result_manifest.csv` | 7 | Every manuscript number, its source, and its verified_yes/verified_no verdict |
| `figure2_agent_level.csv` | 8 | One row per agent plotted in Figure 2 |
| `diagnostic_radius.csv` | 9 | eps(S) per coordinate at B = 4, 8, 16, with its residual-ambiguity cross-check |
| `duplicate_policy_audit.csv` | 10 | Agents sharing a full candidate-bank action vector with a reference policy |
| `content_freeze_summary.md` | 6, 8, 9, 10, gate | Repeat-consensus findings, figure audit, diagnostic radius, duplicate-policy audit, and the freeze-gate status |

## Status

**CONTENT-FREEZE STATUS: {status}**

{status_note}

## What this bundle is not

It does not recompute or restate the science in bundles 01-04; it audits
them. Where a manuscript number and a frozen artifact disagree, the
disagreement is recorded as `verified_no` in the result manifest with both
values shown, and is never reconciled by adjusting either side.

No language-model call, provider API call, or network request of any kind
was made to produce anything in this bundle.

## Reproduce

```
python scripts/build_content_freeze_bundle.py \\
    --bundles-dir <dir with 01-04 zips> \\
    --menu-banks data/generated/runs/{run_id} \\
    --llm-slot <published LLM slot for {run_id}> \\
    --robustness-dir <official robustness output dir> \\
    --output {bundle_filename}
```
"""


def build_content_freeze_bundle(
    result: ContentFreezeResult,
    *,
    run_id: str,
    full_config_hash: str,
    matrix_bundle_id: str | None,
    source_snapshot: str | None,
    analysis_implementation_version: str,
    audited_bundle_checksums: dict[str, str],
    data_source: str = "external",
    official: bool = True,
    execution_id: str | None = None,
    menu_bank_hash: str | None = None,
    agent_registry_hash: str | None = None,
    sanitizer: Any = None,
) -> bytes:
    """Package an already-written content-freeze staging directory.

    ``audited_bundle_checksums`` maps each audited bundle's filename to the
    sha256 of the exact ZIP this audit ran against, so a reader can prove
    the verdicts belong to the bundles in their hands.

    This bundle was once Official-only, on the reasoning that a Demo build
    would report verdicts about demo data against the manuscript's real
    numbers. It is now built on both tracks, because a Demo track that cannot
    show this bundle cannot show the deliverable set a reader will actually
    receive. The objection is answered by labelling rather than omission: a
    Demo build carries artifact_class=demo, paper_eligible=false, the
    DEMO_ONLY_ filename, and -- because its synthetic numbers cannot match the
    manuscript -- a HOLD status whose blocking items say exactly that. It is
    never mistakable for the Official audit.
    """
    missing = [name for name in DELIVERABLE_FILENAMES if not (result.output_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"content-freeze staging directory {result.output_dir} is missing deliverable(s): {missing}"
        )

    files = [
        BundleFile(arcname=name, source_path=result.output_dir / name, label=name)
        for name in DELIVERABLE_FILENAMES
    ]
    contents, file_list = read_bundle_files(files, sanitizer=sanitizer)

    manifest = build_bundle_manifest(
        bundle_type=BUNDLE_TYPE,
        bundle_filename=(
            BUNDLE_FILENAMES[BUNDLE_TYPE] if official
            else demo_export_filename(BUNDLE_FILENAMES[BUNDLE_TYPE])
        ),
        run_id=run_id,
        full_config_hash=full_config_hash,
        matrix_bundle_id=matrix_bundle_id,
        matrix_bundle_checksums=None,
        source_snapshot=source_snapshot,
        analysis_implementation_version=analysis_implementation_version,
        upstream_ids={
            "audited_bundles": audited_bundle_checksums,
            "audited_source_files": result.source_checksums,
        },
        file_list=file_list,
        data_source=data_source,
        final_paper_eligible=official,
        readiness="ready",
        blocking_reasons=[],
        artifact_class="official" if official else "demo",
        official_result=official,
        analysis_complete=True,
        demo_ready=not official,
        official_ready=official,
        paper_eligible=official,
        execution_id=execution_id,
        menu_bank_hash=menu_bank_hash,
        agent_registry_hash=agent_registry_hash,
        source_fields=SOURCE_FIELDS_BY_BUNDLE_TYPE[BUNDLE_TYPE],
        uncertainty_definition=UNCERTAINTY_DEFINITION_BY_BUNDLE_TYPE[BUNDLE_TYPE],
    )
    # The freeze gate is part of this bundle's identity, not a detail buried
    # in one of its files: a reader resolving "is the content frozen?" must
    # get the answer, and the reasons, from the manifest alone.
    manifest["content_freeze_status"] = result.status
    manifest["blocking_items"] = list(result.blocking_items)
    # Author-neutral by design: this manifest ships with the paper submission.
    manifest["packet"] = "Final Empirical Content-Freeze Work Packet (Tasks 1-8), plus Task 9 diagnostic radius"
    manifest["deliverable_checksums"] = dict(result.deliverable_checksums)
    manifest["claim_rows"] = len(result.manifest_rows)
    manifest["claim_rows_verified_no"] = sum(
        1 for row in result.manifest_rows if row["verified_yes_no"] == "verified_no"
    )
    manifest["generation_command"] = (
        "python scripts/build_content_freeze_bundle.py --bundles-dir <dir> --menu-banks <run dir> "
        "--llm-slot <slot> --robustness-dir <dir> --output " + BUNDLE_FILENAMES[BUNDLE_TYPE]
    )
    manifest["no_model_or_api_calls"] = True
    manifest["generated_at"] = manifest.get("generated_at") or datetime.now(timezone.utc).isoformat()

    status_note = (
        "Every required deliverable is complete and internally consistent."
        if result.status == "PASS"
        else "Blocking items:\n\n"
        + "\n".join(f"{index}. {item}" for index, item in enumerate(result.blocking_items, start=1))
    )
    readme = _README.format(
        run_id=run_id,
        status=result.status,
        status_note=status_note,
        bundle_filename=BUNDLE_FILENAMES[BUNDLE_TYPE],
    )
    return build_bundle_zip(
        contents=contents, manifest=manifest, readme_lines=readme.splitlines(), sanitizer=sanitizer,
    )


def audited_bundle_checksums(bundles_dir: Path) -> dict[str, str]:
    """sha256 of each audited bundle ZIP currently on disk."""
    from rulereveal.content_freeze import sha256_of

    checksums: dict[str, str] = {}
    for bundle_type in ("core_matrices", "main_results", "robustness", "llm_case_study"):
        path = bundles_dir / BUNDLE_FILENAMES[bundle_type]
        if path.is_file():
            checksums[path.name] = sha256_of(path)
    return checksums
