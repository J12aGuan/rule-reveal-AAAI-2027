"""Regression tests for the simplified data-upload page (Agent Data tab of
static/dashboard.html).

The page is exactly three sibling upload sections -- Upload a Matrix Bundle,
Deployed Algorithms, LLM Case Study -- each built from the same short layout:

    title + short description
      -> ZIP chooser
      -> Upload and Validate (+ a Demo ZIP download where one exists)
      -> one concise validation/error message
      -> compact Demo / External published-data cards with dataset ids and
         independent delete controls ("No data to delete" when empty)

This was a PRESENTATION change only. The removed panels ("Current
published-data status", the matrix-bundle checklist panel, per-split
provenance, matrix availability by bank, the demo/synthetic block, and the
raw JSON summaries) had no behavior of their own: staging, validation,
provenance, identity, readiness, invalidation, Demo/Official separation and
deletion all live server-side and are unchanged. The tests below therefore
lock down both halves -- the panels stay gone, and the backend state they
used to display is still computed and still served.

Three layers:

* source-level assertions on the static markup (always run);
* :func:`test_js_dom_harness_proves_upload_sections_still_work`, which runs
  the REAL dashboard ``<script>`` in a DOM stub and drives the actual upload,
  publish and delete handlers (see
  ``tests/js/dashboard_upload_sections.mjs``);
* backend assertions proving the state behind the removed panels survives.
"""

from __future__ import annotations

import re
import shutil
import subprocess

import pytest

from rulereveal.server import DASHBOARD_HTML_PATH
from tests.test_server import menu_run_dir, server_env  # noqa: F401

REPO_ROOT = DASHBOARD_HTML_PATH.parent.parent
JS_HARNESS = REPO_ROOT / "tests" / "js" / "dashboard_upload_sections.mjs"

SECTIONS = [
    ("Upload a Matrix Bundle", "matrix-bundle-card", "matrix-upload"),
    ("Deployed Algorithms", "deployed-algorithm-card", "deployed-algorithm-upload"),
    ("LLM Case Study", "llm-case-study-card", "llm-upload"),
]

# The four-category artifact store added two cards around the three upload
# sections: the Official Inputs readiness panel (read-only) and the
# Collected Input evidence upload (its own validate-then-confirm surface,
# deliberately NOT the shared stage/publish layout of the three above).
ALL_CARD_HEADINGS = [
    "Official Inputs — Live Artifact Store",
    "Upload a Matrix Bundle",
    "Deployed Algorithms",
    "Collected Input — LLM Evidence",
    "LLM Case Study",
]


def _html() -> str:
    return DASHBOARD_HTML_PATH.read_text(encoding="utf-8")


def _agents_section(html: str) -> str:
    match = re.search(r'<section id="tab-agents".*?</section>', html, re.DOTALL)
    assert match, 'could not find <section id="tab-agents"> in dashboard.html'
    return match.group(0)


def _card(html: str, card_id: str) -> str:
    section = _agents_section(html)
    start = section.index(f'id="{card_id}"')
    rest = section[start:]
    end = rest.index("\n  </div>")
    return rest[:end]


# --- All three sections render, in one consistent shape -------------------------


def test_all_three_upload_sections_render():
    section = _agents_section(_html())
    for title, card_id, _prefix in SECTIONS:
        assert f'id="{card_id}"' in section, f"{card_id} section is missing"
        assert f"<h2>{title}</h2>" in section, f"{title} heading is missing"


def test_sections_appear_in_the_specified_order():
    section = _agents_section(_html())
    positions = [section.index(f"<h2>{title}</h2>") for title in ALL_CARD_HEADINGS]
    assert positions == sorted(positions), "cards are not in the specified order"


def test_agent_data_tab_contains_only_the_specified_sections():
    section = _agents_section(_html())
    assert section.count('class="card"') == len(ALL_CARD_HEADINGS), (
        f"the tab must be exactly {len(ALL_CARD_HEADINGS)} cards"
    )
    headings = re.findall(r"<h2>([^<]+)</h2>", section)
    assert headings == ALL_CARD_HEADINGS


def test_each_section_has_the_same_controls_in_the_same_order():
    html = _html()
    for title, card_id, prefix in SECTIONS:
        card = _card(html, card_id)
        expected = [
            f"<h2>{title}</h2>",
            'class="card-subtitle"',                 # short description
            f'for="{prefix}-file"',                  # labeled ZIP chooser
            f'id="{prefix}-file"',
            'accept=".zip"',
            f'id="{prefix}-stage-btn"',              # Upload and Validate
            "Upload and Validate",
            f'id="{prefix}-status"',                 # concise message slot
            f'id="{prefix}-staged-panel"',
        ]
        offset = -1
        for token in expected:
            found = card.find(token, offset + 1)
            assert found > offset, f"{card_id}: {token!r} missing or out of order"
            offset = found


def test_every_section_offers_a_demo_zip_download_in_the_same_button_row():
    html = _html()
    for _title, card_id, _prefix in SECTIONS:
        card = _card(html, card_id)
        demo_buttons = re.findall(r'id="(download-core-demo-btn|[\w-]*demo-download-btn)"', card)
        assert len(demo_buttons) == 1, f"{card_id} has {demo_buttons} demo-download buttons"
        # Primary action first, demo download second, inside one .btn-row.
        row = re.search(r'<div class="btn-row">(.*?)</div>', card, re.DOTALL).group(1)
        assert row.index("btn-primary") < row.index(demo_buttons[0])


def test_every_section_ends_with_its_demo_external_slot_panel():
    html = _html()
    for population, card_id in (
        ("core", "matrix-bundle-card"),
        ("deployed_algorithm", "deployed-algorithm-card"),
        ("llm_case_study", "llm-case-study-card"),
    ):
        card = _card(html, card_id)
        assert f'id="{population}-slots-panel"' in card
        # Nothing is rendered after the Demo/External cards.
        assert card.rindex(f'id="{population}-slots-panel"') > card.rindex("btn-row")


def test_slot_cards_show_dataset_id_and_independent_delete_controls():
    html = _html()
    assert "function renderAgentDataSlots(" in html
    assert "function deleteAgentDataTrack(" in html
    assert "Dataset: ${idText}" in html
    assert "Delete ${title} Data" in html
    assert "No data to delete" in html
    assert "expected_dataset_id" in html


# --- The removed panels stay removed --------------------------------------------


def test_no_current_published_data_status_panel_remains():
    html = _html()
    assert "Current published-data status" not in html
    for panel_id in ("deployed-algorithm-published-status", "llm-published-status"):
        assert f'id="{panel_id}"' not in html
    for helper in ("renderExternalDataStatus", "loadExternalDataStatus", "EXTERNAL_DATA_STATUS_PANEL"):
        assert helper not in html, f"{helper} still exists -- the status panel is not fully gone"


def test_no_validation_status_data_source_or_eligibility_panel_remains():
    section = _agents_section(_html())
    for label in (
        ">Validation status<", ">Overall data source<", ">Data source<",
        ">Final-paper eligibility<",
    ):
        assert label not in section


def test_old_verbose_agent_data_panels_are_absent():
    html = _html()
    for removed in (
        "<h2>Agent data</h2>",
        "Published Demo &amp; External datasets",
        "Per-split provenance",
        "Matrix availability by bank",
        "Demo / synthetic core agent data",
        "renderDemoMatricesControlHtml",
        "wireDemoMatricesControl",
        "Agent registry: ${data.has_agent_registry",
        "DEMO / SYNTHETIC — NOT FOR PAPER RESULTS.",
        "matrix-checklist-content",
        "renderChecklistFilesTable",
        "External Evaluation Data",
    ):
        assert removed not in html, f"{removed!r} is still rendered"


def test_no_raw_json_statistics_are_dumped_on_the_upload_page():
    html = _html()
    assert "JSON.stringify(result, null, 2)" not in html
    assert "JSON.stringify(countReport, null, 2)" not in html


def test_nothing_sits_between_the_upload_controls_and_the_delete_controls():
    """The count cards may sit between upload and deletion; a status panel
    may not."""
    html = _html()
    card = _card(html, "matrix-bundle-card")
    between = card[card.index('id="matrix-upload-staged-panel"'):card.index('id="core-slots-panel"')]
    assert "<details" not in between
    assert "summary" not in between
    assert '<div id="agent-data-content">' in between


# --- Matrix counts come from the active bundle ----------------------------------


def test_matrix_counts_render_from_the_active_bundle_not_hardcoded():
    html = _html()
    assert "function renderAgentCountCardsHtml(" in html
    assert "data.num_reference_agents" in html
    assert "data.num_calibration_agents" in html
    assert "data.num_test_agents" in html
    for label in ("Reference agents", "Calibration agents", "Test agents"):
        assert f'card("{label}"' in html
    # No literal count is baked into the renderer.
    renderer = re.search(r"function renderAgentCountCardsHtml\(data\) \{.*?\n\}", html, re.DOTALL).group(0)
    assert not re.search(r"\b(18|13|8)\b", renderer), "a count literal is hardcoded in the renderer"


def test_missing_bundle_renders_consistent_em_dashes():
    html = _html()
    renderer = re.search(r"function renderAgentCountCardsHtml\(data\) \{.*?\n\}", html, re.DOTALL).group(0)
    assert "data.matrices_available" in renderer
    assert "—" in renderer


# --- Validation is still enforced and still surfaced ----------------------------


def test_upload_still_stages_and_validates_before_publishing():
    html = _html()
    for segment in ("matrix-upload/stage", "${uploadUrlSegment}/stage"):
        assert segment in html
    # Publish is rendered disabled unless the server-side validation passed.
    assert html.count('${result.valid ? "" : "disabled"}>Publish') == 2
    assert "if (publishBtn && result.valid)" in html


def test_validation_failures_remain_visible_as_a_concise_message():
    html = _html()
    assert "function stagedValidationMessageHtml(" in html
    assert "Validation failed — publishing is blocked." in html
    assert "result.bundle_errors" in html
    # One shared renderer: the matrix card and the shared external-data
    # card (which backs both remaining sections) call the same function.
    assert html.count("${stagedValidationMessageHtml(result)}") == 2


def test_destructive_actions_still_confirm():
    html = _html()
    # Publish (both cards) and per-track deletion all go through confirm().
    assert html.count("window.confirm(") >= 3
    delete_fn = re.search(r"async function deleteAgentDataTrack\(.*?\n\}", html, re.DOTALL).group(0)
    assert "window.confirm(" in delete_fn
    assert "PERMANENT and cannot be undone" in delete_fn
    assert "the other source class is not affected" in delete_fn


def test_deletion_is_scoped_to_one_population_and_one_track():
    html = _html()
    delete_fn = re.search(r"async function deleteAgentDataTrack\(.*?\n\}", html, re.DOTALL).group(0)
    assert "/agent-data/${population}/delete" in delete_fn
    assert "JSON.stringify({ track, expected_dataset_id: datasetId, confirm: true })" in delete_fn


def test_upload_page_never_builds_analyses():
    """No analysis/build call may be triggered from the upload sections --
    readiness is only ever read."""
    section = _agents_section(_html())
    assert "build-demo-analysis" not in section
    assert "/analyze" not in section


# --- The real script, driven in a DOM stub --------------------------------------


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required to run the DOM harness")
def test_js_dom_harness_proves_upload_sections_still_work():
    result = subprocess.run(
        ["node", str(JS_HARNESS), str(REPO_ROOT)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, f"DOM harness failed:\n{result.stdout}\n{result.stderr}"
    # Guard against the harness silently degrading into a no-op.
    for expected in (
        "PASS matrix count cards render the active bundle's three counts",
        "PASS counts are not hardcoded -- they follow the /agents response",
        "PASS no active bundle renders em dashes for all three counts",
        "PASS removed Agent-data panels are not rendered",
        "PASS matrix bundle: a validation failure is still visible",
        "PASS deployed algorithms: Publish is disabled while the bundle is invalid",
        "PASS LLM case study: Publish is enabled once validation passed",
        "PASS declining the publish confirmation publishes nothing",
        "PASS confirming publishes with an explicit confirm flag",
        "PASS an empty slot renders a disabled 'No data to delete' button",
        "PASS delete targets only the clicked population",
        "PASS deleting one population never posts a delete for another",
        "PASS deleting External leaves the sibling Demo dataset published",
    ):
        assert expected in result.stdout, f"missing check {expected!r} in:\n{result.stdout}"


# --- Backend state behind the removed panels is unchanged -----------------------


def test_agents_endpoint_still_reports_provenance_and_identity(server_env):
    """Removing the provenance table did not remove the provenance."""
    client, run_id, _paths = server_env
    body = client.get(f"/api/runs/{run_id}/agents").json()
    for field in (
        "matrix_status", "data_source", "data_source_by_split", "matrix_availability",
        "has_agent_registry", "num_reference_agents", "num_calibration_agents", "num_test_agents",
    ):
        assert field in body, f"/agents no longer reports {field}"


def test_checklist_endpoints_still_serve_validation_and_eligibility(server_env):
    """The three panels are gone from the page; the state they displayed is
    still computed and still served."""
    client, run_id, _paths = server_env
    checklist = client.get(f"/api/runs/{run_id}/matrix-checklist")
    assert checklist.status_code == 200
    body = checklist.json()
    for field in ("valid", "data_source", "final_paper_eligible", "files"):
        assert field in body

    for segment in ("deployed-algorithm-checklist", "llm-case-study-checklist"):
        resp = client.get(f"/api/runs/{run_id}/{segment}")
        assert resp.status_code == 200, segment
        assert "valid" in resp.json()
        assert "final_paper_eligible" in resp.json()


def test_slots_endpoint_still_separates_demo_and_external_identity(server_env):
    client, run_id, _paths = server_env
    for population in ("core", "deployed_algorithm", "llm_case_study"):
        tracks = client.get(f"/api/runs/{run_id}/agent-data/{population}/slots").json()["tracks"]
        assert set(tracks) == {"demo", "external"}
        for info in tracks.values():
            assert "present" in info


def test_readiness_still_gates_paper_bundles(server_env):
    """Nothing on the upload page changed how readiness is decided."""
    client, run_id, _paths = server_env
    official = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/readiness").json()
    demo = client.get(f"/api/runs/{run_id}/paper-bundles/core-matrices/demo-readiness").json()
    for body in (official, demo):
        assert body["readiness"] in {"ready", "incomplete", "stale", "blocked"}
        assert "blocking_reasons" in body and "missing_components" in body
    # Official and Demo stay separate identities with separate eligibility.
    assert "paper_eligible" in official and "official_ready" in official
    assert "demo_eligible" in demo and demo["paper_eligible"] is False


def test_publishing_still_requires_confirmation(server_env):
    client, run_id, _paths = server_env
    resp = client.post(
        f"/api/runs/{run_id}/matrix-upload/publish",
        json={"staging_id": "nonexistent", "confirm": False},
    )
    assert resp.status_code >= 400
