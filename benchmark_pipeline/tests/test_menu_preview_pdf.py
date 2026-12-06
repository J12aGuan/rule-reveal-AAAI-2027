"""Tests for rulereveal.menu_preview_pdf: the deterministic, server-side
PDF export for menu-bank previews.

This is the fix for the traced bug where browser print-to-PDF against the
HTML preview could silently drop the final forced page (a footer claiming
"Page 5 of 6" while the saved PDF actually had only five pages, missing
the fifth menu) -- see the module's own docstring. These tests prove the
server-generated export never has that problem: exact page count, every
requested menu present, and no dependency on browser pagination.

Also proves: displayed-menu count always equals the exported page count,
pairing information (base/sibling/shift-variable) appears only for
matched/shifted deployment banks (never candidate), labels are
human-readable, and generation is deterministic (repeated calls over the
same CSVs produce the same menu set and page count every time).

Uses pypdf (a real PDF parser, dev-only test dependency) to extract text
and count pages -- not a hand-rolled regex over raw PDF bytes, which was
tried first and found to occasionally miss a page's text depending on how
reportlab happened to encode that page's content stream, which would make
these tests unreliable for the exact thing they're supposed to prove.
"""

from __future__ import annotations

import io
import subprocess
import sys

import pandas as pd
import pytest
from pypdf import PdfReader

from rulereveal.menu_preview_pdf import render_bank_preview_pdf
from rulereveal.visualization import PREVIEW_SPECS, RunContext
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
NUM_MENUS = 5  # candidate_standard=candidate_stress=deployment_templates=5 -- see generation_runner.py


@pytest.fixture(scope="module")
def run_dir(tmp_path_factory):
    data_dir = tmp_path_factory.mktemp("menu_preview_pdf_data")
    result = subprocess.run(
        [
            sys.executable, str(GENERATE_SCRIPT),
            "--subset-config", str(SUBSET_CONFIG_PATH), "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
            "--output-dir", str(data_dir), "--seed", "62029", "--num-menus", str(NUM_MENUS), "--skip-previews",
        ],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    run_dirs = [p for p in (data_dir / "runs").iterdir() if p.is_dir()]
    assert len(run_dirs) == 1
    return run_dirs[0]


@pytest.fixture(scope="module")
def run_context(run_dir):
    return RunContext(run_id=run_dir.name, root_seed=62029, short_config_hash=run_dir.name.split("_cfg_")[1])


def _pdf_pages_text(pdf_bytes: bytes) -> list[str]:
    reader = PdfReader(io.BytesIO(pdf_bytes))
    return [page.extract_text() for page in reader.pages]


def _expected_menu_ids(run_dir, bank: str, domain: str, n: int) -> list[str]:
    menus_df = pd.read_csv(run_dir / bank / domain / "menus.csv")
    return menus_df.sort_values("bank_menu_index")["menu_id"].head(n).tolist()


ALL_BANK_DOMAIN_SPECS = [(bank, domain, title, subtitle) for bank, domain, _fn, title, subtitle in PREVIEW_SPECS]


@pytest.mark.parametrize("bank,domain,title,subtitle", ALL_BANK_DOMAIN_SPECS)
def test_all_six_previews_have_five_pages_and_five_expected_menu_ids(run_dir, run_context, bank, domain, title, subtitle):
    pdf_bytes = render_bank_preview_pdf(run_dir, bank, domain, 5, run_context, title, subtitle)
    pages = _pdf_pages_text(pdf_bytes)
    assert len(pages) == 5

    expected_ids = _expected_menu_ids(run_dir, bank, domain, 5)
    assert len(expected_ids) == 5
    full_text = "\n".join(pages)
    for menu_id in expected_ids:
        assert menu_id in full_text, f"{menu_id} missing from {bank}/{domain} PDF export"


def test_matched_scheduling_pdf_contains_final_menu_id(run_dir, run_context):
    # This is the exact bug reported: SCH-MATCH-000005 absent from the
    # browser-print PDF while the footer claimed "Page 5 of 6".
    pdf_bytes = render_bank_preview_pdf(run_dir, "matched_deployment", "scheduling", 5, run_context,
                                        "RuleReveal Matched Deployment Scheduling Menus", "subtitle")
    pages = _pdf_pages_text(pdf_bytes)
    assert len(pages) == 5
    expected_ids = _expected_menu_ids(run_dir, "matched_deployment", "scheduling", 5)
    fifth_menu_id = expected_ids[-1]
    assert fifth_menu_id in "\n".join(pages)
    assert fifth_menu_id in pages[-1]  # its own dedicated final page, not squeezed elsewhere


def test_shifted_scheduling_pdf_contains_final_menu_id(run_dir, run_context):
    pdf_bytes = render_bank_preview_pdf(run_dir, "shifted_deployment", "scheduling", 5, run_context,
                                         "RuleReveal Shifted Deployment Scheduling Menus", "subtitle")
    pages = _pdf_pages_text(pdf_bytes)
    assert len(pages) == 5
    expected_ids = _expected_menu_ids(run_dir, "shifted_deployment", "scheduling", 5)
    fifth_menu_id = expected_ids[-1]
    assert fifth_menu_id in "\n".join(pages)
    assert fifth_menu_id in pages[-1]


def test_displayed_count_matches_actual_page_count_when_bank_has_fewer_menus(run_dir, run_context):
    # Requesting more menus than the bank actually has must never crash or
    # pad -- displayed count and exported page count both fall back to the
    # bank's true total.
    total = len(pd.read_csv(run_dir / "candidate" / "subset" / "menus.csv"))
    pdf_bytes = render_bank_preview_pdf(run_dir, "candidate", "subset", total + 50, run_context,
                                        "RuleReveal Candidate Subset Menus", "subtitle")
    assert len(_pdf_pages_text(pdf_bytes)) == total


def test_pdf_generation_is_deterministic(run_dir, run_context):
    first = render_bank_preview_pdf(run_dir, "matched_deployment", "subset", 5, run_context,
                                     "RuleReveal Matched Deployment Subset Menus", "subtitle")
    second = render_bank_preview_pdf(run_dir, "matched_deployment", "subset", 5, run_context,
                                      "RuleReveal Matched Deployment Subset Menus", "subtitle")
    first_pages = _pdf_pages_text(first)
    second_pages = _pdf_pages_text(second)
    assert len(first_pages) == len(second_pages)
    assert first_pages == second_pages


def test_no_localhost_url_in_pdf_output(run_dir, run_context):
    pdf_bytes = render_bank_preview_pdf(run_dir, "matched_deployment", "scheduling", 5, run_context,
                                        "RuleReveal Matched Deployment Scheduling Menus", "subtitle")
    text = "\n".join(_pdf_pages_text(pdf_bytes))
    assert "127.0.0.1" not in text
    assert "localhost" not in text.lower()


def test_pairing_info_present_only_for_deployment_banks(run_dir, run_context):
    matched_pdf = render_bank_preview_pdf(run_dir, "matched_deployment", "scheduling", 5, run_context,
                                          "RuleReveal Matched Deployment Scheduling Menus", "subtitle")
    matched_text = "\n".join(_pdf_pages_text(matched_pdf))
    assert "Base menu ID" in matched_text
    assert "Paired sibling menu ID" in matched_text
    assert "Shift variable" in matched_text

    candidate_pdf = render_bank_preview_pdf(run_dir, "candidate", "scheduling", 5, run_context,
                                            "RuleReveal Candidate Scheduling Menus", "subtitle")
    candidate_text = "\n".join(_pdf_pages_text(candidate_pdf))
    assert "Base menu ID" not in candidate_text


def test_shifted_subset_shows_risk_as_shift_variable(run_dir, run_context):
    pdf_bytes = render_bank_preview_pdf(run_dir, "shifted_deployment", "subset", 5, run_context,
                                        "RuleReveal Shifted Deployment Subset Menus", "subtitle")
    text = "\n".join(_pdf_pages_text(pdf_bytes))
    assert "Risk" in text


def test_matched_scheduling_shows_deadline_as_shift_variable(run_dir, run_context):
    pdf_bytes = render_bank_preview_pdf(run_dir, "matched_deployment", "scheduling", 5, run_context,
                                        "RuleReveal Matched Deployment Scheduling Menus", "subtitle")
    text = "\n".join(_pdf_pages_text(pdf_bytes))
    assert "Deadline" in text


def test_pdf_labels_are_human_readable_not_raw_column_names(run_dir, run_context):
    scheduling_pdf = render_bank_preview_pdf(run_dir, "candidate", "scheduling", 5, run_context,
                                             "RuleReveal Candidate Scheduling Menus", "subtitle")
    scheduling_text = "\n".join(_pdf_pages_text(scheduling_pdf))
    for humanized in ("Job", "Processing time", "Setup family", "Deadline", "Lateness penalty"):
        assert humanized in scheduling_text
    assert "job_id" not in scheduling_text
    assert "processing_time" not in scheduling_text
    assert "setup_family" not in scheduling_text
    assert "lateness_penalty" not in scheduling_text

    subset_pdf = render_bank_preview_pdf(run_dir, "candidate", "subset", 5, run_context,
                                         "RuleReveal Candidate Subset Menus", "subtitle")
    subset_text = "\n".join(_pdf_pages_text(subset_pdf))
    assert "Item" in subset_text
    assert "item_id" not in subset_text


def test_pdf_valid_signature_and_footer_page_numbers(run_dir, run_context):
    pdf_bytes = render_bank_preview_pdf(run_dir, "matched_deployment", "scheduling", 5, run_context,
                                        "RuleReveal Matched Deployment Scheduling Menus", "subtitle")
    assert pdf_bytes[:5] == b"%PDF-"
    assert pdf_bytes.rstrip().endswith(b"%%EOF")
    pages = _pdf_pages_text(pdf_bytes)
    # The accurate NumberedCanvas footer -- total always equals the real
    # page count (5), never a stale/estimated value.
    assert "Page 1 of 5" in pages[0]
    assert "Page 5 of 5" in pages[-1]


def test_no_blank_or_near_blank_title_page(run_dir, run_context):
    # The title/run-summary shares page 1 with the first menu -- there is
    # never a dedicated, nearly-empty title page.
    pdf_bytes = render_bank_preview_pdf(run_dir, "candidate", "subset", 5, run_context,
                                        "RuleReveal Candidate Subset Menus", "subtitle")
    pages = _pdf_pages_text(pdf_bytes)
    first_page = pages[0]
    assert "RuleReveal Candidate Subset Menus" in first_page
    expected_ids = _expected_menu_ids(run_dir, "candidate", "subset", 5)
    assert expected_ids[0] in first_page
