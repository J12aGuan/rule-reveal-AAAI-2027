"""Bundle 05 (content-freeze verification) packaging, and the six-bundle
numbering it introduces.

The numbering rule these tests pin is containment: 01-04 are the subject
bundles, 05 audits them, and 06 contains everything. A container carrying a
lower number than its contents would tell a reader that 05 contains 06.
"""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

from rulereveal.bundle_common import (
    BUNDLE_FILENAMES,
    SOURCE_FIELDS_BY_BUNDLE_TYPE,
    UNCERTAINTY_DEFINITION_BY_BUNDLE_TYPE,
)
from rulereveal.content_freeze import DELIVERABLE_FILENAMES, ContentFreezeResult
from rulereveal.content_freeze_bundle import BUNDLE_TYPE, build_content_freeze_bundle
from rulereveal.reproducibility_package import (
    BUNDLE_TYPE_ORDER,
    OPTIONAL_BUNDLE_TYPE_ORDER,
    REPRODUCIBILITY_PACKAGE_FILENAME,
    build_reproducibility_package,
    reproducibility_package_filename,
)


# --- numbering --------------------------------------------------------------


def test_bundle_numbering_follows_containment():
    assert BUNDLE_FILENAMES["core_matrices"].startswith("01_")
    assert BUNDLE_FILENAMES["main_results"].startswith("02_")
    assert BUNDLE_FILENAMES["robustness"].startswith("03_")
    assert BUNDLE_FILENAMES["llm_case_study"].startswith("04_")
    assert BUNDLE_FILENAMES["content_freeze_verification"].startswith("05_")
    # The container is last, because it embeds every bundle above it.
    assert REPRODUCIBILITY_PACKAGE_FILENAME.startswith("06_")


def test_bundle_filenames_are_unique_and_numbered_once_each():
    numbers = [name.split("_", 1)[0] for name in BUNDLE_FILENAMES.values()]
    numbers.append(REPRODUCIBILITY_PACKAGE_FILENAME.split("_", 1)[0])
    assert numbers == sorted(numbers)
    assert len(set(numbers)) == len(numbers)


def test_no_bundle_still_claims_the_old_number_five_reproducibility_name():
    assert "05_reproducibility_package" not in REPRODUCIBILITY_PACKAGE_FILENAME
    assert reproducibility_package_filename(official=True) == "06_reproducibility_package_seed2099.zip"
    assert reproducibility_package_filename(official=False) == "DEMO_ONLY_06_reproducibility_package_seed2099.zip"


def test_every_bundle_type_declares_source_fields_and_uncertainty():
    for bundle_type in BUNDLE_FILENAMES:
        assert bundle_type in SOURCE_FIELDS_BY_BUNDLE_TYPE
        assert bundle_type in UNCERTAINTY_DEFINITION_BY_BUNDLE_TYPE
        assert UNCERTAINTY_DEFINITION_BY_BUNDLE_TYPE[bundle_type].strip()


# --- bundle 05 packaging ----------------------------------------------------


def _staged_result(tmp_path: Path, *, status: str = "HOLD", blocking: list[str] | None = None) -> ContentFreezeResult:
    staging = tmp_path / "deliverables"
    staging.mkdir()
    for name in DELIVERABLE_FILENAMES:
        (staging / name).write_text(f"stub for {name}\n", encoding="utf-8")
    return ContentFreezeResult(
        output_dir=staging,
        blocking_items=list(blocking or ["something is unresolved"]),
        status=status,
        manifest_rows=[
            {"claim_id": "a", "verified_yes_no": "verified_yes"},
            {"claim_id": "b", "verified_yes_no": "verified_no"},
        ],
        source_checksums={"core_matrices/agent_registry.csv": "abc"},
        deliverable_checksums={name: "def" for name in DELIVERABLE_FILENAMES},
    )


def _build(result: ContentFreezeResult, **overrides) -> zipfile.ZipFile:
    kwargs = dict(
        run_id="seed_2099_cfg_8f11d6007bac", full_config_hash="hash", matrix_bundle_id="mbid",
        source_snapshot="snapshot", analysis_implementation_version="4",
        audited_bundle_checksums={"01_core_matrices_seed2099.zip": "aaa"},
    )
    kwargs.update(overrides)
    return zipfile.ZipFile(io.BytesIO(build_content_freeze_bundle(result, **kwargs)))


def test_bundle_contains_all_eight_deliverables_plus_the_standard_bundle_files(tmp_path):
    archive = _build(_staged_result(tmp_path))
    names = set(archive.namelist())
    assert set(DELIVERABLE_FILENAMES) <= names
    assert {"manifest.json", "README.md", "contents.json"} <= names
    # Nothing else: the packet asks for the eight files plus the repository's
    # normal manifest/README/checksum files, and no duplicated science.
    assert names == set(DELIVERABLE_FILENAMES) | {"manifest.json", "README.md", "contents.json"}


def test_manifest_records_freeze_status_blocking_items_and_audited_identities(tmp_path):
    result = _staged_result(tmp_path, status="HOLD", blocking=["task 6 unresolved"])
    manifest = json.loads(_build(result).read("manifest.json"))
    assert manifest["content_freeze_status"] == "HOLD"
    assert manifest["blocking_items"] == ["task 6 unresolved"]
    assert manifest["upstream_ids"]["audited_bundles"] == {"01_core_matrices_seed2099.zip": "aaa"}
    assert manifest["upstream_ids"]["audited_source_files"]["core_matrices/agent_registry.csv"] == "abc"
    assert manifest["run_id"] == "seed_2099_cfg_8f11d6007bac"
    assert manifest["source_snapshot"] == "snapshot"
    assert "code_commit" not in manifest
    assert manifest["no_model_or_api_calls"] is True
    assert "build_content_freeze_bundle.py" in manifest["generation_command"]
    assert manifest["claim_rows"] == 2 and manifest["claim_rows_verified_no"] == 1


def test_readme_surfaces_the_freeze_status_and_its_blocking_items(tmp_path):
    result = _staged_result(tmp_path, status="HOLD", blocking=["repeat pass has three repetitions, not seven"])
    readme = _build(result).read("README.md").decode("utf-8")
    assert "CONTENT-FREEZE STATUS: HOLD" in readme
    assert "repeat pass has three repetitions, not seven" in readme


def test_pass_status_readme_does_not_list_blocking_items(tmp_path):
    result = _staged_result(tmp_path, status="PASS", blocking=[])
    readme = _build(result).read("README.md").decode("utf-8")
    assert "CONTENT-FREEZE STATUS: PASS" in readme
    assert "Blocking items" not in readme


def test_demo_track_build_is_labelled_demo_rather_than_mislabelled(tmp_path):
    """A Demo content-freeze bundle must never look like the Official audit.

    This exporter used to REFUSE a Demo build outright, on the reasoning that
    its verdicts would compare demo data against the manuscript's real
    numbers. It now builds one, because a Demo track that cannot show this
    bundle cannot show the deliverable set a reader actually receives. The
    original objection is answered by labelling instead of omission -- so the
    labelling is what this test pins, and every field that says "this is the
    paper's evidence" must be false.
    """
    manifest = json.loads(_build(_staged_result(tmp_path), official=False).read("manifest.json"))
    assert manifest["artifact_class"] == "demo"
    assert manifest["official_result"] is False
    assert manifest["paper_eligible"] is False
    assert manifest["final_paper_eligible"] is False
    assert manifest["official_ready"] is False
    assert manifest["demo_ready"] is True
    assert manifest["bundle_filename"].startswith("DEMO_ONLY_")


def test_official_track_build_is_still_labelled_official(tmp_path):
    """The Demo path must not have weakened the Official labelling."""
    manifest = json.loads(_build(_staged_result(tmp_path), official=True).read("manifest.json"))
    assert manifest["artifact_class"] == "official"
    assert manifest["official_result"] is True
    assert manifest["paper_eligible"] is True
    assert not manifest["bundle_filename"].startswith("DEMO_ONLY_")


def test_missing_deliverable_fails_loudly(tmp_path):
    result = _staged_result(tmp_path)
    (result.output_dir / "result_manifest.csv").unlink()
    with pytest.raises(FileNotFoundError, match="result_manifest.csv"):
        _build(result)


# --- bundle 06 embeds bundle 05 --------------------------------------------


def _fake_bundle(name: str, extra: dict[str, bytes] | None = None) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        zf.writestr("manifest.json", json.dumps({
            "run_id": "seed_2099_cfg_8f11d6007bac", "matrix_bundle_id": "mbid",
            "source_snapshot": "snapshot", "menu_bank_hash": "mb", "agent_registry_hash": "ar",
        }))
        for arcname, data in (extra or {}).items():
            zf.writestr(arcname, data)
    return buffer.getvalue()


def _four_bundles() -> dict[str, bytes]:
    return {
        "core_matrices": _fake_bundle("core"),
        "main_results": _fake_bundle("main"),
        "robustness": _fake_bundle("rob", {"claim_audit.json": b"[]", "claim_audit.html": b"<i></i>"}),
        "llm_case_study": _fake_bundle("llm"),
    }


def test_package_embeds_bundle_05_when_supplied():
    bundles = _four_bundles()
    bundles["content_freeze_verification"] = _fake_bundle("freeze")
    archive = zipfile.ZipFile(io.BytesIO(build_reproducibility_package(bundles, official=True)))
    names = set(archive.namelist())
    assert BUNDLE_FILENAMES["content_freeze_verification"] in names
    manifest = json.loads(archive.read("MANIFEST.json"))
    assert BUNDLE_FILENAMES["content_freeze_verification"] in manifest["bundles"]
    assert manifest["optional_bundles_omitted"] == []
    assert manifest["bundle_filename"] == "06_reproducibility_package_seed2099.zip"


def test_package_records_the_omission_rather_than_dropping_bundle_05_silently():
    archive = zipfile.ZipFile(io.BytesIO(build_reproducibility_package(_four_bundles(), official=True)))
    manifest = json.loads(archive.read("MANIFEST.json"))
    assert BUNDLE_FILENAMES["content_freeze_verification"] not in archive.namelist()
    assert manifest["optional_bundles_omitted"] == ["content_freeze_verification"]


def test_package_still_requires_all_four_subject_bundles():
    bundles = _four_bundles()
    del bundles["robustness"]
    with pytest.raises(ValueError, match="missing required bundle type"):
        build_reproducibility_package(bundles, official=True)


def test_package_rejects_an_unknown_bundle_type():
    bundles = _four_bundles()
    bundles["not_a_bundle"] = b"x"
    with pytest.raises(ValueError, match="unknown bundle type"):
        build_reproducibility_package(bundles, official=True)


def test_optional_bundle_order_is_disjoint_from_required():
    assert not set(BUNDLE_TYPE_ORDER) & set(OPTIONAL_BUNDLE_TYPE_ORDER)
    assert BUNDLE_TYPE in OPTIONAL_BUNDLE_TYPE_ORDER


def test_reproduce_md_documents_the_content_freeze_step_for_the_official_track():
    archive = zipfile.ZipFile(io.BytesIO(build_reproducibility_package(_four_bundles(), official=True)))
    reproduce = archive.read("REPRODUCE.md").decode("utf-8")
    assert "build_content_freeze_bundle.py" in reproduce
    assert "06_reproducibility_package_seed2099.zip" in reproduce


def test_reproduce_md_marks_the_content_freeze_step_not_applicable_on_the_demo_track():
    archive = zipfile.ZipFile(io.BytesIO(build_reproducibility_package(_four_bundles(), official=False)))
    reproduce = archive.read("REPRODUCE.md").decode("utf-8")
    assert "Not applicable on the Demo track" in reproduce


def test_omission_records_why_not_just_that():
    """A bare omitted-list cannot distinguish "this package predates the
    bundle" from "that bundle deliberately does not exist on this track".
    Someone auditing a download needs to know which."""
    demo = zipfile.ZipFile(io.BytesIO(build_reproducibility_package(_four_bundles(), official=False)))
    reason = json.loads(demo.read("MANIFEST.json"))["optional_bundles_omitted_reason"]
    assert "Official-track only" in reason["content_freeze_verification"]

    official = zipfile.ZipFile(io.BytesIO(build_reproducibility_package(_four_bundles(), official=True)))
    reason = json.loads(official.read("MANIFEST.json"))["optional_bundles_omitted_reason"]
    assert "build it with" in reason["content_freeze_verification"]


def test_no_reason_recorded_when_nothing_was_omitted():
    bundles = _four_bundles()
    bundles["content_freeze_verification"] = _fake_bundle("freeze")
    z = zipfile.ZipFile(io.BytesIO(build_reproducibility_package(bundles, official=True)))
    m = json.loads(z.read("MANIFEST.json"))
    assert m["optional_bundles_omitted"] == [] and m["optional_bundles_omitted_reason"] == {}
