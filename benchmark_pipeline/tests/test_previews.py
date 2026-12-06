"""Tests for run-scoped HTML preview rendering, the PDF/print controls,
previews/index.html, and the CLI flags that drive them.

Unit-level tests call render_subset_preview / render_scheduling_preview
directly on small in-memory banks to check the static PDF/print markup
(button text, print CSS, titles, unique menu-card ids, run-summary fields)
without touching disk. Integration tests drive the actual CLI scripts end
to end, with all generation and preview output confined to pytest's
tmp_path so nothing pollutes the repository's real data/generated/ or
previews/ directories.

Assertions inspect meaningful, stable markers (element boundaries, exact
attribute/text fragments the templates always emit, or the embedded JSON
catalog) rather than comparing whole HTML strings, so they don't break on
incidental whitespace changes.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

from rulereveal.generators.common import GENERATOR_VERSION
from rulereveal.generators.scheduling import generate_paired_deployment_scheduling_banks
from rulereveal.generators.subset import generate_paired_deployment_subset_banks
from rulereveal.visualization import (
    PREVIEW_SPECS,
    RunContext,
    render_scheduling_preview,
    render_subset_preview,
)
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SMALL_NUM_MENUS, SUBSET_CONFIG_PATH

PYTHON = sys.executable
GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
PREVIEW_SCRIPT = REPO_ROOT / "scripts" / "preview_menu_banks.py"

EXPECTED_FILENAMES = [spec[2] for spec in PREVIEW_SPECS]

SAMPLE_RUN = RunContext(run_id="seed_2027_cfg_deadbeef0000", root_seed=2027, short_config_hash="deadbeef0000")


def _menu_card_count(html: str) -> int:
    return len(re.findall(r'<div class="menu-card"', html))


def _menu_card_ids(html: str) -> list[str]:
    return re.findall(r'id="menu-([^"]+)"', html)


def _run(args: list[str], cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess:
    return subprocess.run([PYTHON, *args], cwd=cwd, capture_output=True, text=True)


def _generate_cli_args(data_dir: Path, preview_dir: Path, seed: int, num_menus: int = SMALL_NUM_MENUS,
                        extra: list[str] | None = None) -> list[str]:
    args = [
        str(GENERATE_SCRIPT),
        "--subset-config", str(SUBSET_CONFIG_PATH),
        "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
        "--output-dir", str(data_dir),
        "--seed", str(seed),
        "--num-menus", str(num_menus),
        "--preview-output-dir", str(preview_dir),
    ]
    return args + (extra or [])


def _extract_embedded_catalog(index_html: str) -> dict:
    match = re.search(
        r'<script id="rulereveal-catalog" type="application/json">(.*?)</script>', index_html, re.DOTALL
    )
    assert match, "index.html is missing the embedded catalog <script> tag"
    return json.loads(match.group(1))


def _only_run_dir(runs_root: Path) -> Path:
    run_dirs = [p for p in runs_root.iterdir() if p.is_dir()]
    assert len(run_dirs) == 1, run_dirs
    return run_dirs[0]


# --- Unit-level: static PDF/print markup and run-summary fields, no disk I/O -


@pytest.fixture(scope="module")
def subset_html(subset_config) -> str:
    _mm, _mi, _mc, menus_df, items_df, comps_df, _summary, _s1, _s2 = generate_paired_deployment_subset_banks(
        subset_config.deployment_template, SMALL_NUM_MENUS, 2027, GENERATOR_VERSION,
        subset_config.oracle_tie_count_threshold, subset_config.oracle_tie_fraction_threshold,
        subset_config.min_feasible_actions, subset_config.max_generation_attempts_per_menu,
    )
    return render_subset_preview(
        "RuleReveal Shifted Deployment Subset Menus", "subtitle", menus_df, items_df, comps_df,
        SMALL_NUM_MENUS, SAMPLE_RUN, "shifted_deployment", "subset",
    )


@pytest.fixture(scope="module")
def scheduling_html(scheduling_config) -> str:
    _mm, _mj, menus_df, jobs_df, _summary, _s1, _s2 = generate_paired_deployment_scheduling_banks(
        scheduling_config.deployment_template, SMALL_NUM_MENUS, 2027, GENERATOR_VERSION,
        scheduling_config.oracle_tie_count_threshold, scheduling_config.oracle_tie_fraction_threshold,
        scheduling_config.min_feasible_actions, scheduling_config.max_generation_attempts_per_menu,
    )
    return render_scheduling_preview(
        "RuleReveal Shifted Deployment Scheduling Menus", "subtitle", menus_df, jobs_df,
        SMALL_NUM_MENUS, SAMPLE_RUN, "shifted_deployment", "scheduling",
    )


def test_previews_contain_page_level_pdf_button(subset_html, scheduling_html):
    for html in (subset_html, scheduling_html):
        assert "Download This Preview as PDF" in html


def test_previews_contain_window_print_call(subset_html, scheduling_html):
    for html in (subset_html, scheduling_html):
        assert "window.print()" in html


def test_previews_contain_print_media_css(subset_html, scheduling_html):
    for html in (subset_html, scheduling_html):
        assert "@media print" in html
        assert ".no-print { display: none !important; }" in html
        assert "break-inside: avoid" in html


def test_previews_contain_correct_document_title(subset_html, scheduling_html):
    assert "<title>RuleReveal Shifted Deployment Subset Menus</title>" in subset_html
    assert "<h1>RuleReveal Shifted Deployment Subset Menus</h1>" in subset_html
    assert "<title>RuleReveal Shifted Deployment Scheduling Menus</title>" in scheduling_html
    assert "<h1>RuleReveal Shifted Deployment Scheduling Menus</h1>" in scheduling_html


def test_previews_display_run_context_fields(subset_html, scheduling_html):
    for html in (subset_html, scheduling_html):
        assert SAMPLE_RUN.run_id in html
        assert str(SAMPLE_RUN.root_seed) in html
        assert SAMPLE_RUN.short_config_hash in html
    assert ">shifted_deployment</td>" in subset_html
    assert ">subset</td>" in subset_html
    assert ">shifted_deployment</td>" in scheduling_html
    assert ">scheduling</td>" in scheduling_html


def test_every_menu_card_contains_print_this_menu_button(subset_html, scheduling_html):
    for html in (subset_html, scheduling_html):
        num_cards = _menu_card_count(html)
        assert num_cards >= 2
        assert html.count("Print This Menu") == num_cards


def test_menu_cards_have_unique_ids_based_on_menu_id(subset_html, scheduling_html):
    for html in (subset_html, scheduling_html):
        ids = _menu_card_ids(html)
        assert len(ids) == _menu_card_count(html)
        assert len(ids) == len(set(ids))
        assert all(re.match(r"^(SUB|SCH)-SHIFT-\d{6}$", i) for i in ids)


def test_individual_print_logic_targets_selected_menu_only(subset_html):
    assert "function printMenu(menuId)" in subset_html
    assert "card.id === menuId" in subset_html
    assert "printing-single" in subset_html
    assert re.search(r"onclick=\"printMenu\('menu-SUB-SHIFT-\d{6}'\)\"", subset_html)


def test_print_controls_use_no_print_class(subset_html, scheduling_html):
    for html in (subset_html, scheduling_html):
        assert "no-print print-menu-button" in html
        assert 'class="preview-controls no-print"' in html


def test_subset_previews_include_item_and_complementarity_tables(subset_html):
    # Labels are human-readable, not raw CSV column names (see
    # test_preview_labels_are_human_readable_not_raw_column_names).
    assert "<th>Item</th>" in subset_html
    assert "<th>Item 1</th>" in subset_html or "No complementarity pairs" in subset_html


def test_scheduling_previews_include_job_table(scheduling_html):
    assert "<th>Job</th>" in scheduling_html
    assert "<th>Setup family</th>" in scheduling_html


def test_shifted_previews_display_shift_variable(subset_html, scheduling_html):
    assert 'class="shift-badge"' in subset_html
    assert "shift: risk" in subset_html
    assert 'class="shift-badge"' in scheduling_html
    assert "shift: deadline" in scheduling_html


# --- Pairing wording / display (matched and shifted are paired, not independent) --


def test_deployment_preview_subtitles_use_paired_wording_not_independent():
    for bank, _domain, _filename, _title, subtitle in PREVIEW_SPECS:
        if bank in ("matched_deployment", "shifted_deployment"):
            assert "independent" not in subtitle.lower(), subtitle
            assert "paired" in subtitle.lower() or "shared deployment templates" in subtitle.lower(), subtitle


def test_matched_and_shifted_preview_meta_shows_pairing_rows(subset_html, scheduling_html):
    assert "Base menu ID" in subset_html
    assert "Paired sibling menu ID" in subset_html
    assert "Shift variable" in subset_html
    assert "Base menu ID" in scheduling_html
    assert "Paired sibling menu ID" in scheduling_html
    assert "Shift variable" in scheduling_html


def test_candidate_preview_does_not_show_deployment_pairing_rows(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    result = _run(_generate_cli_args(data_dir, preview_dir, seed=1))
    assert result.returncode == 0, result.stderr
    run_dir = _only_run_dir(data_dir / "runs")
    for filename in ("candidate_subset.html", "candidate_scheduling.html"):
        html = (preview_dir / "runs" / run_dir.name / filename).read_text()
        assert "Base menu ID" not in html
        assert "Paired sibling menu ID" not in html


def test_matched_and_shifted_previews_show_correct_cross_referenced_sibling_id(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    result = _run(_generate_cli_args(data_dir, preview_dir, seed=1, num_menus=5))
    assert result.returncode == 0, result.stderr
    run_dir = _only_run_dir(data_dir / "runs")
    run_preview_dir = preview_dir / "runs" / run_dir.name

    matched_menus = pd.read_csv(run_dir / "matched_deployment" / "scheduling" / "menus.csv").sort_values("bank_menu_index")
    shifted_menus = pd.read_csv(run_dir / "shifted_deployment" / "scheduling" / "menus.csv").sort_values("bank_menu_index")
    first_matched_id = matched_menus.iloc[0]["menu_id"]
    first_matched_base = matched_menus.iloc[0]["base_menu_id"]
    expected_sibling_id = shifted_menus[shifted_menus["base_menu_id"] == first_matched_base].iloc[0]["menu_id"]

    matched_html = (run_preview_dir / "matched_deployment_scheduling.html").read_text()
    idx = matched_html.index(f"menu-{first_matched_id}")
    window = matched_html[idx:idx + 1500]
    assert expected_sibling_id in window
    assert "Deadline" in window


def test_shifted_subset_previews_show_risk_shift_variable_label(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    result = _run(_generate_cli_args(data_dir, preview_dir, seed=1, num_menus=5))
    assert result.returncode == 0, result.stderr
    run_dir = _only_run_dir(data_dir / "runs")
    html = (preview_dir / "runs" / run_dir.name / "shifted_deployment_subset.html").read_text()
    assert "Shift variable" in html
    assert "Risk" in html


def test_all_six_bank_previews_contain_five_expected_menu_ids(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    result = _run(_generate_cli_args(data_dir, preview_dir, seed=1, num_menus=5))
    assert result.returncode == 0, result.stderr
    run_dir = _only_run_dir(data_dir / "runs")
    run_preview_dir = preview_dir / "runs" / run_dir.name

    for bank, domain, filename, _title, _subtitle in PREVIEW_SPECS:
        menus_df = pd.read_csv(run_dir / bank / domain / "menus.csv").sort_values("bank_menu_index")
        expected_ids = menus_df["menu_id"].head(5).tolist()
        assert len(expected_ids) == 5
        html = (run_preview_dir / filename).read_text()
        for menu_id in expected_ids:
            assert menu_id in html, f"{menu_id} missing from {filename}"
        # The fifth (last-displayed) menu specifically -- matches the
        # exact symptom reported for the PDF export bug.
        assert expected_ids[-1] in html


# --- Print-CSS heading-wrap regression -----------------------------------------


def test_print_css_prevents_character_by_character_header_wrapping(subset_html, scheduling_html):
    for html in (subset_html, scheduling_html):
        assert "th { white-space: nowrap; }" in html or "white-space: nowrap;" in html
    # The old blanket `td, th { word-break: break-word; }` print rule (which
    # could wrap a short header like "job_id" one character per line in a
    # narrow column) must be gone -- td may still wrap, th never does.
    assert "td, th { word-break: break-word; }" not in scheduling_html


# --- Integration: full CLI, isolated tmp_path --------------------------------


def test_generate_creates_previews_inside_correct_run_directory(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    result = _run(_generate_cli_args(data_dir, preview_dir, seed=1))
    assert result.returncode == 0, result.stderr

    run_dir = _only_run_dir(data_dir / "runs")
    run_id = run_dir.name
    run_preview_dir = preview_dir / "runs" / run_id
    for filename in EXPECTED_FILENAMES:
        assert (run_preview_dir / filename).exists(), filename
    # Nothing is written directly under previews/ itself (only under runs/<run_id>/).
    assert not (preview_dir / "candidate_subset.html").exists()


def test_preview_reflects_freshly_generated_csv_menu_ids(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    result = _run(_generate_cli_args(data_dir, preview_dir, seed=1))
    assert result.returncode == 0, result.stderr

    run_dir = _only_run_dir(data_dir / "runs")
    csv_first_id = (run_dir / "candidate" / "subset" / "menus.csv").read_text().splitlines()[1].split(",")[0]
    html = (preview_dir / "runs" / run_dir.name / "candidate_subset.html").read_text()
    assert csv_first_id in html


def test_menus_per_preview_controls_displayed_menu_count(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    result = _run(_generate_cli_args(
        data_dir, preview_dir, seed=1, num_menus=6, extra=["--menus-per-preview", "3"]
    ))
    assert result.returncode == 0, result.stderr
    run_dir = _only_run_dir(data_dir / "runs")
    html = (preview_dir / "runs" / run_dir.name / "candidate_subset.html").read_text()
    assert _menu_card_count(html) == 3


def test_menus_per_preview_rejects_zero(tmp_path):
    result = _run(_generate_cli_args(
        tmp_path / "data", tmp_path / "previews", seed=1, extra=["--menus-per-preview", "0"]
    ))
    assert result.returncode != 0
    assert "positive integer" in result.stderr


def test_menus_per_preview_rejects_negative(tmp_path):
    result = _run(_generate_cli_args(
        tmp_path / "data", tmp_path / "previews", seed=1, extra=["--menus-per-preview", "-2"]
    ))
    assert result.returncode != 0
    assert "positive integer" in result.stderr


def test_menus_per_preview_exceeding_available_shows_all(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    # --num-menus overrides candidate_standard_menus/candidate_stress_menus
    # uniformly, so num_menus=2 produces 2 standard + 2 stress = 4 candidate menus.
    result = _run(_generate_cli_args(
        data_dir, preview_dir, seed=1, num_menus=2, extra=["--menus-per-preview", "1000"]
    ))
    assert result.returncode == 0, result.stderr
    run_dir = _only_run_dir(data_dir / "runs")
    html = (preview_dir / "runs" / run_dir.name / "candidate_subset.html").read_text()
    assert _menu_card_count(html) == 4


def test_skip_previews_prevents_new_preview_files(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    result = _run(_generate_cli_args(data_dir, preview_dir, seed=1, extra=["--skip-previews"]))
    assert result.returncode == 0, result.stderr
    assert "skipped" in result.stdout.lower()
    assert not preview_dir.exists()
    run_dir = _only_run_dir(data_dir / "runs")
    assert (run_dir / "manifest.json").exists()


def test_skip_previews_does_not_remove_other_runs_previews(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    result_full = _run(_generate_cli_args(data_dir, preview_dir, seed=1))
    assert result_full.returncode == 0, result_full.stderr
    run_dir_1 = _only_run_dir(data_dir / "runs")
    existing = (preview_dir / "runs" / run_dir_1.name / "candidate_subset.html").read_text()

    result_skip = _run(_generate_cli_args(data_dir, preview_dir, seed=2, extra=["--skip-previews"]))
    assert result_skip.returncode == 0, result_skip.stderr

    # Seed 1's previews are untouched; seed 2 (skip-previews) never got any.
    assert (preview_dir / "runs" / run_dir_1.name / "candidate_subset.html").read_text() == existing
    run_dirs = sorted(p.name for p in (data_dir / "runs").iterdir())
    assert len(run_dirs) == 2
    seed2_run_id = [r for r in run_dirs if r != run_dir_1.name][0]
    assert not (preview_dir / "runs" / seed2_run_id).exists()


def test_preview_generation_failure_does_not_delete_valid_run(tmp_path):
    data_dir = tmp_path / "data"
    blocker = tmp_path / "blocker_file"
    blocker.write_text("not a directory")

    result = _run(_generate_cli_args(data_dir, blocker, seed=1))
    assert result.returncode != 0
    assert "Menu-bank generation succeeded, but HTML preview generation failed" in result.stderr

    run_dir = _only_run_dir(data_dir / "runs")
    assert (run_dir / "manifest.json").exists()
    assert (run_dir / "candidate" / "subset" / "menus.csv").exists()
    assert (data_dir / "catalog.json").exists()  # data catalog still updates before the preview stage


# --- previews/index.html ------------------------------------------------------


def test_index_contains_every_valid_run(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _run(_generate_cli_args(data_dir, preview_dir, seed=1))
    _run(_generate_cli_args(data_dir, preview_dir, seed=2))

    index_html = (preview_dir / "index.html").read_text()
    catalog = _extract_embedded_catalog(index_html)
    assert len(catalog["runs"]) == 2
    seeds = sorted(r["root_seed"] for r in catalog["runs"])
    assert seeds == [1, 2]


def test_index_works_without_runtime_json_fetching(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _run(_generate_cli_args(data_dir, preview_dir, seed=1))

    index_html = (preview_dir / "index.html").read_text()
    assert "fetch(" not in index_html
    assert "XMLHttpRequest" not in index_html
    # The catalog is embedded inline, not loaded from previews/catalog.json at runtime.
    catalog = _extract_embedded_catalog(index_html)
    assert catalog["runs"]


def test_seed_dropdown_data_filters_configurations_correctly(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _run(_generate_cli_args(data_dir, preview_dir, seed=1))
    _run(_generate_cli_args(data_dir, preview_dir, seed=2))

    index_html = (preview_dir / "index.html").read_text()
    catalog = _extract_embedded_catalog(index_html)
    by_seed = {}
    for r in catalog["runs"]:
        by_seed.setdefault(r["root_seed"], []).append(r["run_id"])
    assert set(by_seed.keys()) == {1, 2}
    assert len(by_seed[1]) == 1
    assert len(by_seed[2]) == 1
    assert by_seed[1] != by_seed[2]


def test_bank_and_domain_resolve_correct_relative_preview_path(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _run(_generate_cli_args(data_dir, preview_dir, seed=1))

    index_html = (preview_dir / "index.html").read_text()
    catalog = _extract_embedded_catalog(index_html)
    entry = catalog["runs"][0]
    for bank, domain, filename, _title, _subtitle in PREVIEW_SPECS:
        key = f"{bank}_{domain}"
        rel_path = entry["files"][key]
        assert rel_path == f"runs/{entry['run_id']}/{filename}"
        assert (preview_dir / rel_path).exists()
        assert not Path(rel_path).is_absolute()


def test_index_shows_no_absolute_paths(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _run(_generate_cli_args(data_dir, preview_dir, seed=1))
    index_html = (preview_dir / "index.html").read_text()
    assert str(tmp_path) not in index_html


# --- Manual preview command: --run-id / --all-runs ---------------------------


def test_preview_menu_banks_run_id_selector(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    gen_result = _run(_generate_cli_args(data_dir, preview_dir, seed=1, extra=["--skip-previews"]))
    assert gen_result.returncode == 0, gen_result.stderr
    run_id = _only_run_dir(data_dir / "runs").name

    manual_preview_dir = tmp_path / "manual_previews"
    preview_result = _run([
        str(PREVIEW_SCRIPT),
        "--data-dir", str(data_dir),
        "--output-dir", str(manual_preview_dir),
        "--run-id", run_id,
        "--menus-per-bank", "5",
    ])
    assert preview_result.returncode == 0, preview_result.stderr
    for filename in EXPECTED_FILENAMES:
        assert (manual_preview_dir / "runs" / run_id / filename).exists()
    assert (manual_preview_dir / "index.html").exists()
    assert (manual_preview_dir / "catalog.json").exists()
    assert (data_dir / "catalog.json").exists()


def test_preview_menu_banks_all_runs_selector(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _run(_generate_cli_args(data_dir, preview_dir, seed=1, extra=["--skip-previews"]))
    _run(_generate_cli_args(data_dir, preview_dir, seed=2, extra=["--skip-previews"]))
    assert len(list((data_dir / "runs").iterdir())) == 2

    manual_preview_dir = tmp_path / "manual_previews"
    preview_result = _run([
        str(PREVIEW_SCRIPT),
        "--data-dir", str(data_dir),
        "--output-dir", str(manual_preview_dir),
        "--all-runs",
    ])
    assert preview_result.returncode == 0, preview_result.stderr

    run_dirs = list((data_dir / "runs").iterdir())
    for run_dir in run_dirs:
        for filename in EXPECTED_FILENAMES:
            assert (manual_preview_dir / "runs" / run_dir.name / filename).exists()

    catalog = _extract_embedded_catalog((manual_preview_dir / "index.html").read_text())
    assert len(catalog["runs"]) == 2
