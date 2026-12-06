"""Frontend regression tests for the paper-bundle download buttons.

Regression being locked down: clicking "Download Demo Bundle" on Bundle 01
used to run ``window.location.href = downloadUrl``. That starts a top-level
provisional navigation which WebKit/Safari converts into a download only
AFTER cancelling every in-flight ``fetch()`` on the page. Because the four
demo-readiness endpoints take seconds server-side, a user who clicks as soon
as Bundle 01 Demo turns "ready" always has sibling readiness requests still
pending -- those got cancelled, and Safari reports a cancelled request as a
bare ``TypeError: Load failed``, so the Paper Deliverables screen filled with
"Failed to load readiness: Load failed" right after a perfectly good ZIP had
downloaded.

Downloading a bundle is read-only and must never disturb readiness.

Two layers here:

* :func:`test_js_dom_harness_proves_download_does_not_navigate_or_abort_readiness`
  executes the REAL dashboard ``<script>`` in a DOM stub (Node) and drives the
  actual click handler, asserting no navigation happens and that an in-flight
  readiness request survives the download. See
  ``tests/js/dashboard_download_no_navigation.mjs``.
* The source-level tests below always run, so the guarantee is still enforced
  where Node is unavailable.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from rulereveal.server import DASHBOARD_HTML_PATH

REPO_ROOT = DASHBOARD_HTML_PATH.parent.parent
JS_HARNESS = REPO_ROOT / "tests" / "js" / "dashboard_download_no_navigation.mjs"


def _html() -> str:
    return DASHBOARD_HTML_PATH.read_text(encoding="utf-8")


def _deliverable_download_handler(html: str) -> str:
    """The click handler wired to every paper-bundle download button."""
    match = re.search(
        r"const downloadBtn = document\.getElementById\(`deliverable-download-.*?\n    \}\n",
        html,
        re.DOTALL,
    )
    assert match, "could not locate the paper-bundle download button handler"
    return match.group(0)


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js is required to run the DOM harness")
def test_js_dom_harness_proves_download_does_not_navigate_or_abort_readiness():
    result = subprocess.run(
        ["node", str(JS_HARNESS), str(REPO_ROOT)],
        capture_output=True, text=True, timeout=120,
    )
    assert result.returncode == 0, f"DOM harness failed:\n{result.stdout}\n{result.stderr}"
    # Guard against the harness silently degrading into a no-op.
    for expected in (
        "PASS download performed no navigation",
        "PASS ZIP was saved via a download anchor",
        "PASS in-flight sibling readiness was not aborted by the download",
        "PASS bundle 01 demo is still ready after download",
        "PASS repeated downloads still navigate nowhere",
    ):
        assert expected in result.stdout, f"missing check {expected!r} in:\n{result.stdout}"


def test_deliverable_download_handler_never_navigates_the_dashboard():
    handler = _deliverable_download_handler(_html())
    for navigation in ("window.location", "location.href", "location.assign", "location.replace"):
        assert navigation not in handler, (
            f"the paper-bundle download handler must not use {navigation}: a top-level "
            "navigation cancels in-flight readiness fetches in WebKit/Safari"
        )


def test_deliverable_download_handler_uses_the_shared_non_navigating_helper():
    handler = _deliverable_download_handler(_html())
    assert "downloadUrlAsFile(downloadUrl" in handler


def test_download_helper_saves_via_an_anchor_and_reports_http_status():
    html = _html()
    match = re.search(r"async function downloadUrlAsFile\(.*?\n\}\n", html, re.DOTALL)
    assert match, "downloadUrlAsFile helper is missing"
    helper = match.group(0)
    assert "downloadBlob(" in helper, "the helper must save via a blob + <a download>, not a navigation"
    assert "HTTP ${resp.status}" in helper, "a rejected download must surface its HTTP status"
    for navigation in ("window.location", "location.href", "location.assign", "location.replace"):
        assert navigation not in helper


def test_no_dashboard_download_button_navigates_the_page():
    """No download control anywhere may navigate; each would cancel any
    readiness/checklist request that happens to be in flight."""
    html = _html()
    offenders = [
        line.strip()
        for line in html.splitlines()
        if not line.lstrip().startswith(("//", "*", "/*"))
        and ("window.location" in line or re.search(r"\blocation\.(href|assign|replace)\b", line))
    ]
    assert offenders == [], f"navigating download/handler code found: {offenders}"


def test_readiness_failure_reports_endpoint_and_status():
    """Genuine readiness failures stay visible -- but never as a bare
    "Load failed" with no indication of which request failed."""
    html = _html()
    match = re.search(r'status-banner error">Failed to load status: [^\n]*', html)
    assert match, "readiness failure banner is missing"
    banner = match.group(0)
    assert "escapeHtml(e.message)" in banner, "a genuine readiness failure must still be reported"
    assert "escapeHtml(where)" in banner, "the readiness error must name the failing endpoint"
    assert re.search(r"const where = `GET \$\{e\.path \|\| readinessUrl\}\$\{e\.status \? ` -- HTTP \$\{e\.status\}` : \"\"\}`", html), \
        "the readiness error must include the HTTP status when one is available"


def test_api_fetch_attaches_the_requested_path_to_errors():
    html = _html()
    match = re.search(r"async function apiFetch\(path, options\) \{.*?\n\}\n", html, re.DOTALL)
    assert match, "apiFetch is missing"
    api_fetch = match.group(0)
    assert api_fetch.count("err.path = path") == 2, (
        "apiFetch must attach the requested path to BOTH network-level and HTTP errors"
    )
    assert "err.status = resp.status" in api_fetch
