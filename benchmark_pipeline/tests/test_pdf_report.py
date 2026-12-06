"""Tests for rulereveal.pdf_report: server-side PDF rendering of the
pre- and post-generation validation reports.

These tests exercise the PDF bytes directly (not through the HTTP layer --
see tests/test_server.py / test_server_lifecycle.py for the endpoint
tests) and check structural properties: valid PDF signature, every check's
requirement text appears somewhere in the extracted text, multipage
tables carry no missing rows, and failed checks are distinguishable from
passed ones.
"""

from __future__ import annotations

import base64
import re
import subprocess
import sys
import zlib

import pytest

from rulereveal.generation_validation import validate_generation_config
from rulereveal.pdf_report import render_postgeneration_pdf, render_pregeneration_pdf
from rulereveal.run_requirements import evaluate_run_requirements
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"


@pytest.fixture(scope="module")
def small_run_dir(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("pdf_report_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "88002", "--num-menus", "6", "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


def _extract_pdf_text(pdf_bytes: bytes) -> str:
    """Minimal, dependency-free text extraction: decompress every FlateDecode
    stream and pull out the literal strings inside Tj/TJ show-text
    operators. Good enough to assert "this substring appears somewhere in
    the rendered PDF" without adding a PDF-parsing dependency.
    """
    text_chunks = []
    for stream_match in re.finditer(rb"stream\r?\n(.*?)endstream", pdf_bytes, re.DOTALL):
        raw = stream_match.group(1)
        try:
            decompressed = zlib.decompress(raw)
        except zlib.error:
            try:
                decompressed = zlib.decompress(base64.a85decode(raw.strip().rstrip(b"~>")))
            except (zlib.error, ValueError):
                continue
        for m in re.finditer(rb"\(((?:[^()\\]|\\.)*)\)\s*Tj", decompressed):
            text_chunks.append(m.group(1))
        for m in re.finditer(rb"\[((?:[^\[\]]|\\.)*)\]\s*TJ", decompressed):
            for piece in re.finditer(rb"\(((?:[^()\\]|\\.)*)\)", m.group(1)):
                text_chunks.append(piece.group(1))
    joined = b" ".join(text_chunks)
    decoded = joined.decode("latin-1", errors="ignore")
    return decoded.replace("\\(", "(").replace("\\)", ")")


def _norm(text: str) -> str:
    """Collapse all whitespace for a layout-insensitive substring check --
    the hand-rolled extractor above sometimes inserts spurious whitespace
    at TJ-array boundaries (e.g. around a wrapped "<="), which reflects an
    extraction-script quirk, not the PDF's actual rendered glyph stream.
    """
    return re.sub(r"\s+", "", text)


# --- Pre-generation PDF -----------------------------------------------------


@pytest.fixture(scope="module")
def pregeneration_validation():
    return validate_generation_config(SUBSET_CONFIG_PATH, SCHEDULING_CONFIG_PATH, 2029, runs_root=None)


def test_pregeneration_pdf_has_valid_signature(pregeneration_validation):
    pdf_bytes = render_pregeneration_pdf(pregeneration_validation, seed=2029)
    assert pdf_bytes[:5] == b"%PDF-"
    assert pdf_bytes.rstrip().endswith(b"%%EOF")


def test_pregeneration_pdf_contains_seed_and_run_id(pregeneration_validation):
    pdf_bytes = render_pregeneration_pdf(pregeneration_validation, seed=2029)
    text = _extract_pdf_text(pdf_bytes)
    assert "2029" in text
    assert pregeneration_validation["predicted_run_id"] in text


def test_pregeneration_pdf_contains_summary_text(pregeneration_validation):
    pdf_bytes = render_pregeneration_pdf(pregeneration_validation, seed=2029)
    text = _extract_pdf_text(pdf_bytes)
    total = len(pregeneration_validation["checks"])
    passed = sum(1 for c in pregeneration_validation["checks"] if c["status"] == "pass")
    assert f"{passed} of {total} checks passed" in text


def test_pregeneration_pdf_contains_every_check_requirement(pregeneration_validation):
    pdf_bytes = render_pregeneration_pdf(pregeneration_validation, seed=2029)
    text = _norm(_extract_pdf_text(pdf_bytes))
    from rulereveal.validation_report import humanize_label

    for check in pregeneration_validation["checks"]:
        assert _norm(humanize_label(check["requirement"])) in text, check["requirement"]


def test_pregeneration_pdf_with_failing_config_shows_fail_marker(tmp_path):
    bad_subset = tmp_path / "bad_subset.yaml"
    bad_subset.write_text(SUBSET_CONFIG_PATH.read_text(encoding="utf-8").replace("250", "251"), encoding="utf-8")
    validation = validate_generation_config(bad_subset, SCHEDULING_CONFIG_PATH, 2029, runs_root=None)
    assert validation["valid"] is False
    pdf_bytes = render_pregeneration_pdf(validation, seed=2029)
    text = _extract_pdf_text(pdf_bytes)
    assert "FAIL" in text


# --- Post-generation PDF -----------------------------------------------------


def _run_meta(run_id: str) -> dict:
    return {
        "run_id": run_id, "root_seed": 88002, "full_config_hash": "abc123def456" * 5,
        "generator_version": "2.0.0", "run_schema_version": 2, "run_status": "generated",
    }


def test_postgeneration_pdf_has_valid_signature(small_run_dir):
    result = evaluate_run_requirements(small_run_dir)
    pdf_bytes = render_postgeneration_pdf(result, _run_meta(small_run_dir.name), freeze_eligible=result["valid"])
    assert pdf_bytes[:5] == b"%PDF-"
    assert pdf_bytes.rstrip().endswith(b"%%EOF")


def test_postgeneration_pdf_contains_run_id_and_seed(small_run_dir):
    result = evaluate_run_requirements(small_run_dir)
    pdf_bytes = render_postgeneration_pdf(result, _run_meta(small_run_dir.name), freeze_eligible=result["valid"])
    text = _extract_pdf_text(pdf_bytes)
    assert small_run_dir.name in text
    assert "88002" in text


def test_postgeneration_pdf_contains_summary_and_freeze_message(small_run_dir):
    result = evaluate_run_requirements(small_run_dir)
    pdf_bytes = render_postgeneration_pdf(result, _run_meta(small_run_dir.name), freeze_eligible=False)
    text = _extract_pdf_text(pdf_bytes)
    total = len(result["checks"])
    passed = sum(1 for c in result["checks"] if c["status"] == "pass")
    assert f"{passed} of {total} checks passed" in text
    assert "does not qualify" in text


def test_postgeneration_pdf_multipage_tables_have_no_missing_check(small_run_dir):
    # 6-menu fixture still produces 50+ checks -- this is exactly the
    # "long table spanning multiple pages" case the report has to handle
    # without dropping rows.
    result = evaluate_run_requirements(small_run_dir)
    assert len(result["checks"]) > 20
    pdf_bytes = render_postgeneration_pdf(result, _run_meta(small_run_dir.name), freeze_eligible=result["valid"])
    text = _norm(_extract_pdf_text(pdf_bytes))
    from rulereveal.validation_report import humanize_label

    for check in result["checks"]:
        assert _norm(humanize_label(check["requirement"])) in text, check["requirement"]


def test_postgeneration_pdf_failed_checks_are_marked(small_run_dir):
    # The 6-menu fixture never matches the 500/250/250/1000/1000 confirmed
    # counts, so it always has failing checks -- exactly the case that
    # must render distinguishably (FAIL marker), not just a color swatch.
    result = evaluate_run_requirements(small_run_dir)
    assert result["valid"] is False
    pdf_bytes = render_postgeneration_pdf(result, _run_meta(small_run_dir.name), freeze_eligible=False)
    text = _extract_pdf_text(pdf_bytes)
    assert "FAIL" in text


def test_postgeneration_pdf_records_custom_targets(small_run_dir):
    from rulereveal.run_requirements import resolve_validation_profile

    overrides = {"min_feasible_subset_actions": 1}
    result = evaluate_run_requirements(small_run_dir, overrides)
    pdf_bytes = render_postgeneration_pdf(
        result, _run_meta(small_run_dir.name), freeze_eligible=False, custom_targets=overrides,
    )
    text = _extract_pdf_text(pdf_bytes)
    assert "min_feasible_subset_actions" in text or "minimum feasible subset actions" in text.lower()


def test_postgeneration_pdf_six_bank_overview_present(small_run_dir):
    result = evaluate_run_requirements(small_run_dir)
    pdf_bytes = render_postgeneration_pdf(result, _run_meta(small_run_dir.name), freeze_eligible=result["valid"])
    text = _extract_pdf_text(pdf_bytes)
    assert "Six-bank overview" in text
    assert "Subset selection" in text
    assert "Scheduling" in text
