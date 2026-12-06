"""Tests for previews/experiment_setup.html generation
(rulereveal.visualization.generate_experiment_setup_page / build_experiment_catalog)
and its wiring into scripts/generate_menu_banks.py and
scripts/preview_menu_banks.py.

previews/experiment_setup.html is the sole authoritative experiment-setup
page; previews/j2_setup.html no longer exists.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from rulereveal import run_catalog
from rulereveal.visualization import build_experiment_catalog, generate_experiment_setup_page
from tests.conftest import REPO_ROOT, SCHEDULING_CONFIG_PATH, SMALL_NUM_MENUS, SUBSET_CONFIG_PATH

GENERATE_SCRIPT = REPO_ROOT / "scripts" / "generate_menu_banks.py"
PREVIEW_SCRIPT = REPO_ROOT / "scripts" / "preview_menu_banks.py"


def _generate(data_dir: Path, preview_dir: Path, seed: int, extra: list[str] | None = None) -> subprocess.CompletedProcess:
    args = [
        sys.executable, str(GENERATE_SCRIPT),
        "--subset-config", str(SUBSET_CONFIG_PATH),
        "--scheduling-config", str(SCHEDULING_CONFIG_PATH),
        "--output-dir", str(data_dir),
        "--seed", str(seed),
        "--num-menus", str(SMALL_NUM_MENUS),
        "--preview-output-dir", str(preview_dir),
    ] + (extra or [])
    result = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return result


def _extract_experiment_catalog(html: str) -> dict:
    match = re.search(
        r'<script id="rulereveal-experiment-catalog" type="application/json">(.*?)</script>', html, re.DOTALL
    )
    assert match, "experiment_setup.html is missing the embedded catalog <script> tag"
    return json.loads(match.group(1))


# --- build_experiment_catalog / generate_experiment_setup_page (direct) --------


def test_generate_creates_experiment_setup_page(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    assert (preview_dir / "experiment_setup.html").exists()


def test_j2_setup_html_no_longer_generated(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    assert not (preview_dir / "j2_setup.html").exists()


def test_experiment_catalog_contains_run_and_six_banks(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    catalog = _extract_experiment_catalog(html)
    assert len(catalog["runs"]) == 1
    run = catalog["runs"][0]
    for domain in ("subset", "scheduling"):
        assert set(run["banks"][domain].keys()) == {"candidate", "matched_deployment", "shifted_deployment"}


def test_only_candidate_bank_has_embeddings_available(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    catalog = _extract_experiment_catalog((preview_dir / "experiment_setup.html").read_text())
    run = catalog["runs"][0]
    for domain in ("subset", "scheduling"):
        assert run["banks"][domain]["candidate"]["has_embeddings"] is True
        assert run["banks"][domain]["matched_deployment"]["has_embeddings"] is False
        assert run["banks"][domain]["shifted_deployment"]["has_embeddings"] is False


def test_global_run_fields_are_not_duplicated_into_bank_entries(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    catalog = _extract_experiment_catalog((preview_dir / "experiment_setup.html").read_text())
    run = catalog["runs"][0]
    for domain in ("subset", "scheduling"):
        for bank_entry in run["banks"][domain].values():
            assert "run_id" not in bank_entry
            assert "root_seed" not in bank_entry
            assert "generator_version" not in bank_entry


def test_bank_entries_carry_deployment_menu_ids_for_weight_validation(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    catalog = _extract_experiment_catalog((preview_dir / "experiment_setup.html").read_text())
    run = catalog["runs"][0]
    matched_ids = run["banks"]["subset"]["matched_deployment"]["menu_ids"]
    assert len(matched_ids) == run["banks"]["subset"]["matched_deployment"]["num_menus"]
    assert len(set(matched_ids)) == len(matched_ids)


def test_page_works_without_runtime_fetch(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert "fetch(" not in html
    assert "XMLHttpRequest" not in html


def test_title_and_heading_are_experiment_setup(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert "<title>RuleReveal Experiment Setup</title>" in html
    assert "<h1>RuleReveal Experiment Setup</h1>" in html


def test_page_not_described_as_only_a_j2_setup_page(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    # The subtitle must describe the broader scope (run selection, six bank
    # summaries, agent priors), not present the page as "only" J2 setup.
    assert "menu-bank configurations" in html
    assert "reference-agent priors" in html


def test_j2_configuration_remains_a_subsection_heading(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert "J2 Configuration" in html


def test_run_id_config_hash_generator_version_marked_read_only(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert "Run ID (read-only)" in html
    assert "Configuration hash (read-only)" in html
    assert "Generator version (read-only)" in html
    assert 'id="g-run-id"' in html and "<td id=\"g-run-id\"></td>" in html


def test_agent_prior_editor_metadata_is_read_only_prior_is_editable(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert "tdIndex.textContent = row.agent_index" in html
    assert "tdId.textContent = row.agent_id" in html
    assert "tdFamily.textContent = row.agent_family" in html
    assert "input.type = 'number'" in html


def test_prior_editor_buttons_present(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    for button_id in ("uniform-priors-btn", "normalize-priors-btn", "reset-priors-btn", "download-agents-btn"):
        assert f'id="{button_id}"' in html


def test_invalid_prior_sum_disables_download(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert "downloadBtn.disabled = !valid" in html
    assert "Math.abs(sum - 1.0) <= PRIOR_TOLERANCE" in html


def test_download_agents_refuses_export_when_invalid(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert "Refusing to export" in html


def test_domain_selection_present(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert 'id="domain-select"' in html
    assert '<option value="subset">subset</option>' in html
    assert '<option value="scheduling">scheduling</option>' in html


def test_matched_and_shifted_deployment_selection_present(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert '<option value="matched_deployment">matched_deployment</option>' in html
    assert '<option value="shifted_deployment">shifted_deployment</option>' in html


def test_action_regret_distance_selection_present(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert '<option value="action">action</option>' in html
    assert '<option value="regret">regret</option>' in html


def test_graded_threshold_mode_selection_present(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert '<option value="graded">graded</option>' in html
    assert '<option value="threshold">threshold</option>' in html


def test_uniform_deployment_weighting_is_default_option(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert '<option value="uniform">Uniform (default)</option>' in html
    assert '<option value="custom">Custom CSV</option>' in html


def test_custom_deployment_weight_validation_present(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert "function validateCustomWeights" in html
    assert "does not match the selected deployment bank" in html


def test_epsilon_field_hidden_by_default_and_toggled_by_mode(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert 'id="epsilon-field" style="display:none;"' in html
    assert "function updateEpsilonVisibility" in html
    assert "modeSelect.value === 'threshold'" in html


def test_j2_config_export_contains_required_fields(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    for field in (
        "run_id:", "root_seed:", "domain:", "deployment_condition:", "distance_type:",
        "mode:", "epsilon:", "agent_prior_filename:", "agent_prior_checksum:",
        "deployment_weighting_mode:", "custom_deployment_weight_filename:",
    ):
        assert field in html


def test_pdf_print_button_and_css_present(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert "Download This Setup as PDF" in html
    assert "window.print()" in html
    assert "@media print" in html
    assert ".no-print { display: none !important; }" in html


def test_printable_config_summary_lives_outside_no_print(tmp_path):
    # Regression check: the J2 selects live inside a no-print controls div,
    # so a separate printable summary (id="cfg-domain" etc.) must exist and
    # stay in sync -- otherwise "Download This Setup as PDF" would hide the
    # actual selected configuration.
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    for field_id in ("cfg-domain", "cfg-deployment", "cfg-distance", "cfg-mode", "cfg-epsilon", "w-mode"):
        assert f'id="{field_id}"' in html
    assert "function updateConfigSummary" in html


def test_page_does_not_implement_j2_math_in_javascript(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    for forbidden in ("function computeActionDistance", "function computeRegretDistance", "function buildPairWeights"):
        assert forbidden not in html


# --- Navigation --------------------------------------------------------------


def test_experiment_setup_links_back_to_index(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    html = (preview_dir / "experiment_setup.html").read_text()
    assert 'href="index.html"' in html


def test_index_links_to_experiment_setup(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    index_html = (preview_dir / "index.html").read_text()
    assert 'href="experiment_setup.html"' in index_html


# --- Integration: doesn't break existing preview/index behavior ----------------


def test_existing_preview_index_and_pdf_controls_still_work(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    index_html = (preview_dir / "index.html").read_text()
    assert "RuleReveal Preview Index" in index_html
    assert (preview_dir / "runs").exists()
    run_dir = next((preview_dir / "runs").iterdir())
    subset_html = (run_dir / "candidate_subset.html").read_text()
    assert "Download This Preview as PDF" in subset_html


def test_experiment_setup_included_when_skip_previews_then_manual_regeneration(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1, extra=["--skip-previews"])
    assert not preview_dir.exists()

    result = subprocess.run(
        [sys.executable, str(PREVIEW_SCRIPT), "--data-dir", str(data_dir), "--output-dir", str(preview_dir), "--all-runs"],
        cwd=REPO_ROOT, capture_output=True, text=True,
    )
    assert result.returncode == 0, result.stderr
    assert (preview_dir / "experiment_setup.html").exists()
    assert not (preview_dir / "j2_setup.html").exists()
    assert "Experiment setup page" in result.stdout


def test_experiment_catalog_updates_with_multiple_runs(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1)
    _generate(data_dir, preview_dir, seed=2)
    catalog = _extract_experiment_catalog((preview_dir / "experiment_setup.html").read_text())
    assert len(catalog["runs"]) == 2
    seeds = sorted(r["root_seed"] for r in catalog["runs"])
    assert seeds == [1, 2]


def test_build_experiment_catalog_matches_run_catalog_discovery(tmp_path):
    data_dir = tmp_path / "data"
    preview_dir = tmp_path / "previews"
    _generate(data_dir, preview_dir, seed=1, extra=["--skip-previews"])
    records = run_catalog.discover_runs(data_dir / "runs")
    catalog = build_experiment_catalog(records)
    assert len(catalog["runs"]) == 1
    out_path = generate_experiment_setup_page(preview_dir, records)
    assert out_path == preview_dir / "experiment_setup.html"
    assert out_path.exists()
