"""Tests for the dashboard's Paper Deliverables tab/section and the Agent
Data tab's external-evaluation-data cards (static/dashboard.html):
structure, accessibility, tab placement, and that every readiness
field/button comes from the API response rather than a duplicated
frontend file/requirement list.

The deployed-algorithm / LLM case-study upload cards live under Agent
Data (never Paper Deliverables, which is output-readiness/downloads
only) -- see the "External Evaluation Data" section requirement.
"""

from __future__ import annotations

import re

from rulereveal.server import DASHBOARD_HTML_PATH


def _html() -> str:
    return DASHBOARD_HTML_PATH.read_text(encoding="utf-8")


def _section(html: str, tab_name: str) -> str:
    match = re.search(rf'<section id="tab-{tab_name}".*?</section>', html, re.DOTALL)
    assert match, f"could not find <section id=\"tab-{tab_name}\"> in dashboard.html"
    return match.group(0)


def test_paper_deliverables_tab_button_and_section_exist():
    html = _html()
    assert 'id="tab-btn-deliverables"' in html
    assert 'id="tab-deliverables"' in html
    assert '"deliverables"' in html  # present in the TAB_NAMES array


def test_four_bundle_cards_present():
    html = _html()
    for bundle_type in ("core_matrices", "main_results", "robustness", "llm_case_study"):
        assert f'id="deliverable-card-{bundle_type}"' in html


def test_each_bundle_card_has_one_compact_status_body():
    # Simplified page: one card per bundle, showing whichever track was
    # most recently generated (deliverableTrack) -- not two separate
    # Official/Demo sub-sections rendered simultaneously.
    html = _html()
    for bundle_type in ("core_matrices", "main_results", "robustness", "llm_case_study"):
        assert f'id="deliverable-card-{bundle_type}"' in html
        assert f'id="deliverable-body-{bundle_type}"' in html


# --- Section placement: Agent Data (yes), Paper Deliverables (no) --------------


def test_upload_cards_present_under_agent_data_tab():
    agents_section = _section(_html(), "agents")
    assert 'id="deployed-algorithm-upload-file"' in agents_section
    assert 'id="deployed-algorithm-upload-stage-btn"' in agents_section
    assert 'id="llm-upload-file"' in agents_section
    assert 'id="llm-upload-stage-btn"' in agents_section


def test_upload_cards_absent_from_paper_deliverables_tab():
    deliverables_section = _section(_html(), "deliverables")
    for control_id in (
        "deployed-algorithm-upload-file", "deployed-algorithm-upload-stage-btn",
        "llm-upload-file", "llm-upload-stage-btn",
    ):
        assert f'id="{control_id}"' not in deliverables_section, (
            f"{control_id} still appears under Paper Deliverables -- it must live only under Agent Data"
        )


def test_agent_data_tab_has_exactly_one_of_each_upload_card():
    # Confirms the move, not a duplication: each control exists exactly
    # once in the whole document (i.e. only under Agent Data).
    html = _html()
    for control_id in ("deployed-algorithm-upload-file", "llm-upload-file"):
        assert html.count(f'id="{control_id}"') == 1


def test_three_upload_section_headings_present_under_agent_data():
    # The tab is three sibling upload sections and nothing else -- the old
    # "External Evaluation Data" preamble card is gone (its scientific
    # constraint now lives in each card's own subtitle, asserted below).
    agents_section = _section(_html(), "agents")
    assert "<h2>Upload a Matrix Bundle</h2>" in agents_section
    assert "<h2>Deployed Algorithms</h2>" in agents_section
    assert "<h2>LLM Case Study</h2>" in agents_section


def test_upload_cards_are_two_separate_cards_not_merged_into_core_matrix_upload():
    agents_section = _section(_html(), "agents")
    assert 'id="deployed-algorithm-card"' in agents_section
    assert 'id="llm-case-study-card"' in agents_section
    # Never merged into the core matrix bundle upload's own ids.
    assert 'id="matrix-upload-file"' in agents_section
    assert agents_section.index('id="matrix-upload-file"') != agents_section.index('id="deployed-algorithm-upload-file"')


def test_required_explanation_text_present_on_each_card():
    agents_section = _section(_html(), "agents")
    assert "These agents cannot influence menu selection or abstention calibration." in agents_section
    assert "Run the final LLM evaluation only after selected menus and abstention thresholds are frozen." in agents_section


def test_no_generate_official_data_button():
    html = _html()
    assert "Generate Official Data" not in html


# --- Demo/example ZIP download buttons ------------------------------------------


def test_demo_download_buttons_present_on_both_agent_data_cards():
    agents_section = _section(_html(), "agents")
    assert 'id="deployed-algorithm-demo-download-btn"' in agents_section
    assert 'id="llm-demo-download-btn"' in agents_section


def test_agent_data_demo_download_buttons_are_clearly_labeled_demo_inputs():
    # These download maintained DEMO_ONLY input datasets (synthetic inputs
    # for rehearsing the pipeline), never a completed Paper Deliverables
    # result. The label must say "Demo" (not "Example"), and no runtime
    # "Generate ... Demo Data" control may remain.
    html = _html()
    agents_section = _section(html, "agents")
    assert "Download Deployed-Algorithm Demo ZIP" in agents_section
    assert "Download LLM-Agent Demo ZIP" in agents_section
    assert 'id="download-core-demo-btn"' in html
    # No runtime generation control remains.
    assert "Generate Complete Demo Agent Data" not in html
    assert "generate-demo-btn" not in html
    assert "regenerate-demo-btn" not in html
    # The old ambiguous "Example ZIP" wording is gone.
    assert "Example ZIP" not in agents_section


def test_demo_download_buttons_wired_to_shared_upload_component():
    # The demo-download click handler lives inside wireBundleUploadCard,
    # reusing uploadUrlSegment (never a hardcoded, duplicated URL per card).
    html = _html()
    assert "${kind}-demo-download-btn" in html
    assert "/demo-download" in html


# --- Current published-data status: removed --------------------------------------


def test_published_status_panels_removed_from_every_upload_card():
    # See test_dashboard_upload_sections.py for the full contract; this keeps
    # the panel from creeping back into the two external-data cards it
    # originally shipped on.
    html = _html()
    agents_section = _section(html, "agents")
    assert 'id="deployed-algorithm-published-status"' not in agents_section
    assert 'id="llm-published-status"' not in agents_section
    assert "Current published-data status" not in html
    assert "loadExternalDataStatus" not in html


# --- Shared stage -> validate -> publish -> discard component preserved --------


def test_upload_file_inputs_have_labels():
    html = _html()
    for control_id in ("deployed-algorithm-upload-file", "llm-upload-file"):
        assert f'for="{control_id}"' in html, f"{control_id} has no associated <label for=...>"


def test_shared_upload_wiring_function_used_for_both_populations():
    # Confirms one shared JS function backs both upload cards -- never a
    # duplicated per-type implementation.
    html = _html()
    assert html.count('wireBundleUploadCard("deployed-algorithm"') == 1
    assert html.count('wireBundleUploadCard("llm"') == 1
    assert "function wireBundleUploadCard(" in html


def test_publish_and_discard_controls_preserved():
    html = _html()
    assert "-upload-publish-btn" in html
    assert "-upload-discard-btn" in html
    assert "/publish" in html
    assert "/discard" in html


# --- Paper Deliverables: simplified automated workflow --------------------------


def test_no_leftover_three_bundles_explanation():
    html = _html()
    assert "Three independent bundles" not in html


def test_page_header_and_description_present():
    html = _html()
    deliverables_section = _section(html, "deliverables")
    assert "<h2>Paper Deliverables</h2>" in deliverables_section
    assert "Generate and download the seven official output bundles (01–07)." in deliverables_section
    assert 'id="deliverable-card-tie_validation"' in deliverables_section


def test_generate_all_buttons_present():
    html = _html()
    assert 'id="generate-all-demo-btn"' in html
    assert 'id="generate-all-official-btn"' in html
    assert "Generate All Demo Deliverables" in html
    assert "Generate All Official Deliverables" in html
    # "Official," never "Actual."
    assert "Actual" not in _section(html, "deliverables")


def test_no_validate_or_preview_manifest_controls_remain():
    html = _html()
    deliverables_section = _section(html, "deliverables")
    for phrase in ("Validate Official Bundle", "Preview Official Manifest", "Validate Demo Bundle", "Preview Demo Manifest"):
        assert phrase not in deliverables_section
    assert 'id="deliverable-validate-' not in html
    assert "Preview Manifest" not in deliverables_section


def test_no_robustness_build_demo_analysis_button_in_ui():
    # Superseded by the generic "Regenerate This Bundle" button -- the
    # backend action (build_robustness_demo_analysis) is still called
    # automatically, just never as its own separate on-screen control.
    html = _html()
    assert 'id="robustness-build-demo-analysis-btn"' not in html
    assert "Build Demo Robustness Analysis" not in html


def test_progress_stage_list_has_the_required_stages():
    html = _html()
    assert 'id="deliverable-stage-list"' in html
    for stage_label in (
        "Validating inputs", "Generating Core Matrices", "Running Main Results",
        "Running Robustness", "Analyzing LLM Case Study", "Validating bundles", "Complete",
    ):
        assert stage_label in html


def test_readiness_card_renderer_reads_fields_from_api_response_not_hardcoded():
    html = _html()
    # The renderer must reference the API's own field names rather than a
    # separate, hand-maintained file list.
    assert "body.readiness" in html
    assert "body.required_inputs" in html
    assert "body.completed_components" in html
    assert "body.missing_components" in html
    assert "body.blocking_reasons" in html


def test_download_button_disabled_unless_ready():
    html = _html()
    assert '${body.readiness === "ready" ? "" : "disabled"}' in html


def test_regenerate_button_present_per_card():
    html = _html()
    assert 'id="deliverable-regenerate-${bundleType}"' in html
    assert "Regenerate This Bundle" in html
    assert "/regenerate" in html


def test_deliverables_tab_refreshes_on_activation():
    html = _html()
    assert 'name === "deliverables"' in html
    assert "refreshAllDeliverableCards" in html


def test_official_and_demo_hit_distinct_endpoint_suffixes():
    # track === "demo" must route to demo-readiness/demo-download; official
    # must route to the plain (un-prefixed) endpoints -- from one shared
    # function, not per-bundle duplicated URLs.
    html = _html()
    assert 'track === "demo" ? `demo-${action}` : action' in html


def test_technical_details_are_collapsed_not_shown_inline():
    html = _html()
    assert '<details class="deliverable-technical-details">' in html
    assert "<summary>Technical details</summary>" in html


def test_status_shown_as_a_compact_badge_with_five_value_vocabulary():
    html = _html()
    assert "function friendlyDeliverableStatus(" in html
    for label in ("Not generated", "Ready", "Blocked"):
        assert f'"{label}"' in html


# --- "Go to Agent Data to upload" missing-data links -----------------------------


def test_missing_external_data_link_navigates_to_correct_agent_data_card():
    html = _html()
    assert "focusAgentDataCard" in html
    assert '"deployed-algorithm-card"' in html
    assert '"llm-case-study-card"' in html
    assert "activateTab(\"agents\")" in html


def test_missing_external_data_link_matches_the_real_readiness_api_wording():
    # rulereveal.main_results_bundle.required_main_results_components names
    # its component "deployed-algorithm population validated" and
    # rulereveal.llm_case_study_bundle.required_llm_case_study_components
    # names its "model-prompt registry validated" -- the frontend match
    # strings must track those real component names, never an invented
    # or stale substring.
    html = _html()
    assert '"deployed-algorithm population"' in html
    assert '"model-prompt registry"' in html


def test_focus_agent_data_card_switches_tab_and_scrolls_to_the_card():
    html = _html()
    match = re.search(r"function focusAgentDataCard\(cardId\) \{(.*?)\n\}", html, re.DOTALL)
    assert match, "focusAgentDataCard function not found"
    body = match.group(1)
    assert 'activateTab("agents")' in body
    assert "scrollIntoView" in body


def test_agent_data_checklist_panel_is_not_rendered_on_screen():
    # No on-screen matrix-bundle checklist panel of any depth remains --
    # row-by-row, expandable, or compact-summary. Validation itself is
    # untouched: it still runs server-side on stage and still gates Publish.
    html = _html()
    assert 'id="matrix-checklist-content"' not in html
    assert 'id="download-matrix-checklist-btn"' not in html
    assert "Current-workflow files" not in html
    assert "Legacy compatibility files" not in html
    assert "Compact validation summary" not in html
    # Publish stays disabled unless the server said the bundle is valid.
    assert '${result.valid ? "" : "disabled"}>Publish' in html


def test_agent_data_cards_have_demo_external_slot_panels_and_delete_controls():
    html = _html()
    for population in ("core", "deployed_algorithm", "llm_case_study"):
        assert f'id="{population}-slots-panel"' in html
    # The render + independent-delete JS is present and pins the dataset id.
    assert "function renderAgentDataSlots(" in html
    assert "function deleteAgentDataTrack(" in html
    assert "expected_dataset_id" in html
    assert "No data to delete" in html
    assert "/agent-data/" in html
