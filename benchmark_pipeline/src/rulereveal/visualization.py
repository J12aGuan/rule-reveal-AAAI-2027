"""Self-contained HTML preview rendering for menu banks and runs.

Produces plain, readable HTML files (inline CSS, no external assets, no
server) that show a sample of menus from a bank so a human can sanity-check
generated content without loading the CSVs into a spreadsheet. Each preview
also carries a small self-contained JavaScript snippet that drives the
browser's own print dialog (used to "export to PDF") -- no PDF library and
no server-side rendering is involved.

Previews are always rendered for one *run* (data/generated/runs/<run_id>/)
at a time. `generate_run_previews` is the single reusable entry point both
scripts/generate_menu_banks.py (automatic regeneration right after a run is
published or reused) and scripts/preview_menu_banks.py (--run-id /
--all-runs) call, so the CSV-reading and HTML-rendering logic exists in
exactly one place. `generate_preview_index` renders previews/index.html, a
self-contained static browser across every run in the preview catalog.
"""

from __future__ import annotations

import html
import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from jinja2 import Environment

_ENV = Environment(autoescape=True)

# (bank, domain, output filename, document title, subtitle)
# Titles are used verbatim as both the <title> element and the visible <h1>,
# so the browser's "Save as PDF" dialog suggests a matching filename.
PREVIEW_SPECS: list[tuple[str, str, str, str, str]] = [
    ("candidate", "subset", "candidate_subset.html", "RuleReveal Candidate Subset Menus",
     "Possible diagnostic subset-selection menus RuleReveal may later select."),
    ("candidate", "scheduling", "candidate_scheduling.html", "RuleReveal Candidate Scheduling Menus",
     "Possible diagnostic scheduling menus RuleReveal may later select."),
    ("matched_deployment", "subset", "matched_deployment_subset.html",
     "RuleReveal Matched Deployment Subset Menus",
     "Normal-condition subset menus from shared deployment templates -- each is paired with one shifted "
     "deployment menu (same base_menu_id) that differs only in item risk."),
    ("matched_deployment", "scheduling", "matched_deployment_scheduling.html",
     "RuleReveal Matched Deployment Scheduling Menus",
     "Normal-condition scheduling menus from shared deployment templates -- each is paired with one shifted "
     "deployment menu (same base_menu_id) that differs only in job deadline."),
    ("shifted_deployment", "subset", "shifted_deployment_subset.html",
     "RuleReveal Shifted Deployment Subset Menus",
     "Also called deployment subsets. Shifted-condition subset menus from the same shared deployment templates "
     "as matched deployment -- each pair differs only in item risk."),
    ("shifted_deployment", "scheduling", "shifted_deployment_scheduling.html",
     "RuleReveal Shifted Deployment Scheduling Menus",
     "Also called deployment schedules. Shifted-condition scheduling menus from the same shared deployment "
     "templates as matched deployment -- each pair differs only in job deadline."),
]

_BASE_CSS = """
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 2rem; color: #222; }
h1 { margin-bottom: 0.2rem; }
.subtitle { color: #666; margin-top: 0; }
.run-summary { margin: 0.75rem 0; }
.run-summary table.meta-table { max-width: 480px; }
.preview-controls { margin: 1rem 0; display: flex; align-items: center; gap: 0.75rem; }
.preview-controls button, .print-menu-button {
  background: #2563eb; color: #fff; border: none; border-radius: 6px;
  padding: 0.5rem 1rem; font-size: 0.9rem; cursor: pointer;
}
.print-menu-button { background: #475569; padding: 0.3rem 0.7rem; font-size: 0.8rem; }
.print-instructions { color: #666; font-size: 0.85rem; }
.menu-card { border: 1px solid #ccc; border-radius: 8px; padding: 1rem 1.25rem; margin-bottom: 1.5rem; }
.menu-card h2 { margin-top: 0; font-size: 1.1rem; display: flex; align-items: center; gap: 0.5rem; }
table { border-collapse: collapse; width: 100%; margin: 0.5rem 0 1rem 0; font-size: 0.9rem; }
th, td { border: 1px solid #ddd; padding: 4px 8px; text-align: right; }
th { background: #f4f4f4; text-align: center; white-space: nowrap; }
td:first-child, th:first-child { text-align: left; }
.meta-table td:first-child { font-weight: 600; text-align: left; width: 220px; }
.meta-table td { text-align: left; }
.pairing-note { color: #444; font-size: 0.85rem; margin: 0.25rem 0 0.75rem; }
.shift-badge { display: inline-block; background: #fde68a; color: #7c4a03; padding: 2px 8px;
  border-radius: 4px; font-size: 0.8rem; margin-left: 0.5rem; }

@media print {
  .no-print { display: none !important; }
  @page { margin: 0.75in; }
  body { background: #fff; color: #000; margin: 0; }
  .menu-card {
    background: #fff;
    border: 1px solid #999;
    box-shadow: none;
    break-inside: avoid;
    page-break-inside: avoid;
  }
  body:not(.printing-single) .menu-card + .menu-card {
    break-before: page;
    page-break-before: always;
  }
  table { width: 100%; table-layout: auto; }
  td { overflow-wrap: break-word; }
  th { white-space: nowrap; }
  thead { display: table-header-group; }
  tr { break-inside: avoid; page-break-inside: avoid; }
  body.printing-single .menu-card { display: none; }
  body.printing-single .menu-card.print-only {
    display: block;
    break-before: auto;
    page-break-before: auto;
  }
}
"""

# Drives the two PDF-export controls entirely client-side via window.print().
# No PDF library, no server: the browser's own print-to-PDF dialog does the
# work. Each preview page is a fully independent document (even when shown
# inside previews/index.html's iframe): window.print() called by script
# running in this page's own window prints this page's own content, per the
# standard's browsing-context scoping -- so no extra plumbing is needed to
# keep "Download This Preview as PDF" and "Print This Menu" scoped correctly
# when the page is loaded inside the index's iframe.
#
# Known limitation (traced, not merely assumed): browser print pagination is
# only an estimate. Forcing one menu per printed page (`break-before: page`
# on every `.menu-card` after the first) is correct in the HTML/CSS itself --
# but some browsers compute the print footer's "Page X of Y" and the actual
# emitted page set in separate passes, and can silently drop the final
# forced page (its content never appears) while still reporting the
# originally-estimated Y in the footer. This has been observed to omit the
# last menu of a five-menu bank from the saved PDF while the footer still
# claimed "Page 5 of 6". This module cannot fix a browser's own print
# engine, so the dashboard server also exposes a deterministic,
# non-print-based PDF export (see rulereveal.menu_preview_pdf and
# server.py's GET /api/previews/{run_id}/{file_key}/pdf) that renders
# exactly the displayed menus with reportlab -- no browser pagination
# involved, so no page can ever go missing.
_SCRIPT = """
function printPage() {
  window.print();
}
function printMenu(menuId) {
  document.body.classList.add('printing-single');
  document.querySelectorAll('.menu-card').forEach(function (card) {
    card.classList.toggle('print-only', card.id === menuId);
  });
  window.print();
}
window.addEventListener('afterprint', function () {
  document.body.classList.remove('printing-single');
  document.querySelectorAll('.menu-card').forEach(function (card) {
    card.classList.remove('print-only');
  });
});
"""

_PAGE_CONTROLS = """
<div class="preview-controls no-print">
  <button type="button" onclick="printPage()">Download This Preview as PDF</button>
  <span class="print-instructions">In the print dialog, choose "Save as PDF." Some browsers can mis-paginate
    and drop the last page -- if the saved PDF is missing its final menu, use the dashboard's
    "Download PDF (server-generated)" button instead, which never depends on browser pagination.</span>
</div>
"""

_RUN_SUMMARY_BLOCK = """
<div class="run-summary">
  <table class="meta-table">
    <tr><td>Run ID</td><td>{{ run.run_id }}</td></tr>
    <tr><td>Root seed</td><td>{{ run.root_seed }}</td></tr>
    <tr><td>Short config hash</td><td>{{ run.short_config_hash }}</td></tr>
    <tr><td>Bank</td><td>{{ bank }}</td></tr>
    <tr><td>Domain</td><td>{{ domain }}</td></tr>
    <tr><td>Displayed menus</td><td>{{ num_displayed }}</td></tr>
    <tr><td>Total menus in bank</td><td>{{ num_total }}</td></tr>
  </table>
</div>
"""

_SUBSET_TEMPLATE = """
<h1>{{ title }}</h1>
<p class="subtitle">{{ subtitle }}</p>
""" + _RUN_SUMMARY_BLOCK + _PAGE_CONTROLS + """
{% for menu in menus %}
<div class="menu-card" id="menu-{{ menu.menu_id }}">
  <h2>{{ menu.menu_id }}
    {% if menu.shift_variable and menu.shift_variable != 'none' %}
      <span class="shift-badge">shift: {{ menu.shift_variable }}</span>
    {% endif %}
    <button type="button" class="no-print print-menu-button"
            onclick="printMenu('menu-{{ menu.menu_id }}')">Print This Menu</button>
  </h2>
  <table class="meta-table">
    <tr><td>Domain</td><td>{{ menu.domain }}</td></tr>
    <tr><td>Bank</td><td>{{ menu.bank }}</td></tr>
    {% if menu.pairing %}
    <tr><td>Base menu ID</td><td>{{ menu.pairing.base_menu_id }}</td></tr>
    <tr><td>Paired sibling menu ID</td><td>{{ menu.pairing.sibling_menu_id or "(not available)" }}</td></tr>
    <tr><td>Shift variable</td><td>{{ menu.pairing.shift_variable_label }}</td></tr>
    {% endif %}
    <tr><td>Capacity</td><td>{{ menu.capacity }}</td></tr>
    <tr><td>Max selected items</td><td>{{ menu.max_selected }}</td></tr>
    <tr><td>Risk coefficient</td><td>{{ menu.risk_coefficient }}</td></tr>
    <tr><td>Category overlap penalty</td><td>{{ menu.category_overlap_penalty }}</td></tr>
    <tr><td>Number of items</td><td>{{ menu.num_items }}</td></tr>
    <tr><td>Number of categories</td><td>{{ menu.num_categories }}</td></tr>
  </table>
  {% if menu.pairing %}
  <p class="pairing-note">Matched and shifted deployment menus are paired, not independent: this menu and
    {{ menu.pairing.sibling_menu_id or "its sibling" }} are the same shared deployment template, differing
    only in {{ menu.pairing.shift_variable_label | lower }}.</p>
  {% endif %}
  <table>
    <thead><tr><th>Item</th><th>Reward</th><th>Cost</th><th>Risk</th><th>Category</th></tr></thead>
    <tbody>
    {% for item in menu.item_rows %}
    <tr><td>{{ item.item_id }}</td><td>{{ item.reward }}</td><td>{{ item.cost }}</td>
        <td>{{ item.risk }}</td><td>{{ item.category }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
  {% if menu.complementarities %}
  <table>
    <thead><tr><th>Item 1</th><th>Item 2</th><th>Bonus</th></tr></thead>
    <tbody>
    {% for pair in menu.complementarities %}
    <tr><td>{{ pair.item_id_1 }}</td><td>{{ pair.item_id_2 }}</td><td>{{ pair.bonus }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
  {% else %}
  <p><em>No complementarity pairs.</em></p>
  {% endif %}
</div>
{% endfor %}
"""

_SCHEDULING_TEMPLATE = """
<h1>{{ title }}</h1>
<p class="subtitle">{{ subtitle }}</p>
""" + _RUN_SUMMARY_BLOCK + _PAGE_CONTROLS + """
{% for menu in menus %}
<div class="menu-card" id="menu-{{ menu.menu_id }}">
  <h2>{{ menu.menu_id }}
    {% if menu.shift_variable and menu.shift_variable != 'none' %}
      <span class="shift-badge">shift: {{ menu.shift_variable }}</span>
    {% endif %}
    <button type="button" class="no-print print-menu-button"
            onclick="printMenu('menu-{{ menu.menu_id }}')">Print This Menu</button>
  </h2>
  <table class="meta-table">
    <tr><td>Domain</td><td>{{ menu.domain }}</td></tr>
    <tr><td>Bank</td><td>{{ menu.bank }}</td></tr>
    {% if menu.pairing %}
    <tr><td>Base menu ID</td><td>{{ menu.pairing.base_menu_id }}</td></tr>
    <tr><td>Paired sibling menu ID</td><td>{{ menu.pairing.sibling_menu_id or "(not available)" }}</td></tr>
    <tr><td>Shift variable</td><td>{{ menu.pairing.shift_variable_label }}</td></tr>
    {% endif %}
    <tr><td>Time capacity</td><td>{{ menu.time_capacity }}</td></tr>
    <tr><td>Max selected jobs</td><td>{{ menu.max_selected_jobs }}</td></tr>
    <tr><td>Setup switch time</td><td>{{ menu.setup_switch_time }}</td></tr>
    <tr><td>Setup switch penalty</td><td>{{ menu.setup_switch_penalty }}</td></tr>
    <tr><td>Completion time coefficient</td><td>{{ menu.completion_time_coefficient }}</td></tr>
    <tr><td>Number of jobs</td><td>{{ menu.num_jobs }}</td></tr>
    <tr><td>Number of setup families</td><td>{{ menu.num_setup_families }}</td></tr>
  </table>
  {% if menu.pairing %}
  <p class="pairing-note">Matched and shifted deployment menus are paired, not independent: this menu and
    {{ menu.pairing.sibling_menu_id or "its sibling" }} are the same shared deployment template, differing
    only in {{ menu.pairing.shift_variable_label | lower }}.</p>
  {% endif %}
  <table>
    <thead><tr><th>Job</th><th>Reward</th><th>Processing time</th><th>Setup family</th>
        <th>Deadline</th><th>Lateness penalty</th></tr></thead>
    <tbody>
    {% for job in menu.jobs %}
    <tr><td>{{ job.job_id }}</td><td>{{ job.reward }}</td><td>{{ job.processing_time }}</td>
        <td>{{ job.setup_family }}</td><td>{{ job.deadline }}</td><td>{{ job.lateness_penalty }}</td></tr>
    {% endfor %}
    </tbody>
  </table>
</div>
{% endfor %}
"""


def _wrap_html(title: str, body: str) -> str:
    # title is always one of the fixed PREVIEW_SPECS strings today, but this
    # is plain f-string interpolation (not run through Jinja's autoescaping
    # like the rest of the page), so it is escaped explicitly here too --
    # defense in depth against any future caller passing untrusted text.
    safe_title = html.escape(title)
    return (
        f"<!doctype html>\n<html><head><meta charset='utf-8'><title>{safe_title}</title>"
        f"<style>{_BASE_CSS}</style></head><body>{body}<script>{_SCRIPT}</script></body></html>\n"
    )


@dataclass(frozen=True)
class RunContext:
    """Run-level identity shown at the top of every preview page for that run."""

    run_id: str
    root_seed: int
    short_config_hash: str


# Matched and shifted deployment menus are paired, not independent (see
# docs/MENU_BANK_DESIGN.md section 1): each shares a base_menu_id with
# exactly one sibling in the other deployment bank. Candidate menus are
# never paired -- they carry no base_menu_id at all.
SIBLING_BANK: dict[str, str] = {"matched_deployment": "shifted_deployment", "shifted_deployment": "matched_deployment"}
SHIFT_VARIABLE_LABEL: dict[str, str] = {"subset": "Risk", "scheduling": "Deadline"}


def pairing_info_for_menu(menu_row: dict, bank: str, domain: str, sibling_menus_df: pd.DataFrame | None) -> dict | None:
    """Base/sibling/shift-variable info for one matched or shifted deployment
    menu, or None for a candidate menu (which is never paired).

    Looks up the sibling purely by matching `base_menu_id` in the other
    deployment bank's already-loaded menus_df -- never recomputes or
    guesses a pairing, and returns None for `sibling_menu_id` (never raises)
    if `sibling_menus_df` wasn't supplied or no match is found.
    """
    if bank not in SIBLING_BANK:
        return None
    base_menu_id = menu_row.get("base_menu_id") or ""
    sibling_menu_id = None
    if sibling_menus_df is not None and base_menu_id:
        match = sibling_menus_df[sibling_menus_df["base_menu_id"] == base_menu_id]
        if len(match):
            sibling_menu_id = match.iloc[0]["menu_id"]
    return {
        "base_menu_id": base_menu_id,
        "sibling_menu_id": sibling_menu_id,
        "shift_variable_label": SHIFT_VARIABLE_LABEL.get(domain, ""),
    }


def render_subset_preview(
    title: str, subtitle: str, menus_df: pd.DataFrame, items_df: pd.DataFrame,
    comps_df: pd.DataFrame, menus_per_bank: int, run_context: RunContext, bank: str, domain: str,
    sibling_menus_df: pd.DataFrame | None = None,
) -> str:
    """Render a self-contained HTML preview for a sample of one run's subset bank."""
    sample_ids = menus_df.sort_values("bank_menu_index")["menu_id"].head(menus_per_bank).tolist()
    menus = []
    for menu_id in sample_ids:
        menu_row = menus_df[menus_df["menu_id"] == menu_id].iloc[0].to_dict()
        menu_row["item_rows"] = items_df[items_df["menu_id"] == menu_id].sort_values(
            "item_index"
        ).to_dict("records")
        menu_row["complementarities"] = comps_df[comps_df["menu_id"] == menu_id].to_dict("records")
        menu_row["pairing"] = pairing_info_for_menu(menu_row, bank, domain, sibling_menus_df)
        menus.append(menu_row)
    template = _ENV.from_string(_SUBSET_TEMPLATE)
    body = template.render(
        title=title, subtitle=subtitle, menus=menus, run=run_context, bank=bank, domain=domain,
        num_displayed=len(sample_ids), num_total=len(menus_df),
    )
    return _wrap_html(title, body)


def render_scheduling_preview(
    title: str, subtitle: str, menus_df: pd.DataFrame, jobs_df: pd.DataFrame, menus_per_bank: int,
    run_context: RunContext, bank: str, domain: str, sibling_menus_df: pd.DataFrame | None = None,
) -> str:
    """Render a self-contained HTML preview for a sample of one run's scheduling bank."""
    sample_ids = menus_df.sort_values("bank_menu_index")["menu_id"].head(menus_per_bank).tolist()
    menus = []
    for menu_id in sample_ids:
        menu_row = menus_df[menus_df["menu_id"] == menu_id].iloc[0].to_dict()
        menu_row["jobs"] = jobs_df[jobs_df["menu_id"] == menu_id].sort_values(
            "job_index"
        ).to_dict("records")
        menu_row["pairing"] = pairing_info_for_menu(menu_row, bank, domain, sibling_menus_df)
        menus.append(menu_row)
    template = _ENV.from_string(_SCHEDULING_TEMPLATE)
    body = template.render(
        title=title, subtitle=subtitle, menus=menus, run=run_context, bank=bank, domain=domain,
        num_displayed=len(sample_ids), num_total=len(menus_df),
    )
    return _wrap_html(title, body)


def write_html(html: str, path: Path) -> None:
    """Write an HTML preview to disk, creating parent directories as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(html, encoding="utf-8")


def validate_menus_per_bank(menus_per_bank: int) -> None:
    """Raise ValueError if menus_per_bank is not a positive integer."""
    if menus_per_bank < 1:
        raise ValueError(f"menus_per_bank must be a positive integer, got {menus_per_bank}")


@dataclass(frozen=True)
class PreviewResult:
    """Outcome of rendering one preview file, for CLI summaries."""

    path: Path
    bank: str
    domain: str
    num_displayed: int
    num_total: int


def generate_run_previews(
    run_data_dir: Path, run_preview_dir: Path, menus_per_preview: int, run_context: RunContext,
) -> list[PreviewResult]:
    """Render and write all six HTML previews for one run.

    Reads menus/items/jobs/complementarities directly from run_data_dir
    (data/generated/runs/<run_id>/), so previews always match whatever CSV
    content is currently published for that run -- never a cached in-memory
    copy. This is the single function both scripts/generate_menu_banks.py
    (called automatically right after a run is published or reused) and
    scripts/preview_menu_banks.py (--run-id / --all-runs) use, so no
    rendering logic is duplicated between them.

    If requested menus_per_preview exceeds a bank's menu count, all
    available menus are shown rather than raising an error.
    """
    validate_menus_per_bank(menus_per_preview)
    results: list[PreviewResult] = []
    for bank, domain, filename, title, subtitle in PREVIEW_SPECS:
        bank_dir = run_data_dir / bank / domain
        menus_df = pd.read_csv(bank_dir / "menus.csv")

        sibling_menus_df = None
        if bank in SIBLING_BANK:
            sibling_bank_dir = run_data_dir / SIBLING_BANK[bank] / domain
            sibling_menus_path = sibling_bank_dir / "menus.csv"
            if sibling_menus_path.exists():
                sibling_menus_df = pd.read_csv(sibling_menus_path)

        if domain == "subset":
            items_df = pd.read_csv(bank_dir / "items.csv")
            comps_path = bank_dir / "complementarities.csv"
            comps_df = pd.read_csv(comps_path) if comps_path.exists() else pd.DataFrame(
                columns=["menu_id", "item_id_1", "item_id_2", "bonus"]
            )
            html = render_subset_preview(
                title, subtitle, menus_df, items_df, comps_df, menus_per_preview, run_context, bank, domain,
                sibling_menus_df=sibling_menus_df,
            )
        else:
            jobs_df = pd.read_csv(bank_dir / "jobs.csv")
            html = render_scheduling_preview(
                title, subtitle, menus_df, jobs_df, menus_per_preview, run_context, bank, domain,
                sibling_menus_df=sibling_menus_df,
            )

        out_path = run_preview_dir / filename
        write_html(html, out_path)
        results.append(
            PreviewResult(
                path=out_path,
                bank=bank,
                domain=domain,
                num_displayed=min(menus_per_preview, len(menus_df)),
                num_total=len(menus_df),
            )
        )
    return results


_INDEX_TEMPLATE = """<!doctype html>
<html><head><meta charset="utf-8"><title>RuleReveal Preview Index</title>
<style>
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 2rem; color: #222; }
h1 { margin-bottom: 0.2rem; }
.subtitle { color: #666; margin-top: 0; }
.controls { display: flex; flex-wrap: wrap; gap: 1rem; align-items: end; margin: 1.5rem 0; }
.field { display: flex; flex-direction: column; gap: 0.25rem; }
.field label { font-size: 0.85rem; font-weight: 600; color: #444; }
select { padding: 0.4rem 0.5rem; font-size: 0.9rem; min-width: 220px; }
button#load-preview-btn {
  background: #2563eb; color: #fff; border: none; border-radius: 6px;
  padding: 0.55rem 1.1rem; font-size: 0.9rem; cursor: pointer;
}
.summary { margin: 1rem 0; padding: 0.75rem 1rem; background: #f4f4f4; border-radius: 6px; font-size: 0.9rem; }
.message { color: #b91c1c; font-weight: 600; min-height: 1.2rem; }
iframe#preview-frame {
  width: 100%; height: 80vh; border: 1px solid #ccc; border-radius: 6px;
  resize: vertical; overflow: auto;
}
.empty-state { padding: 2rem; text-align: center; color: #666; border: 1px dashed #ccc; border-radius: 8px; }
</style>
</head>
<body>
<p><a href="experiment_setup.html">&rarr; Experiment setup (six bank summaries, agent priors, J2 configuration)</a></p>
<h1>RuleReveal Preview Index</h1>
<p class="subtitle">Browse generated menu-bank preview runs. Choose a seed, configuration, bank, and
domain, then Load Preview. The loaded preview keeps its own PDF controls.</p>

<div id="controls" class="controls">
  <div class="field">
    <label for="seed-select">Seed</label>
    <select id="seed-select"></select>
  </div>
  <div class="field">
    <label for="config-select">Configuration</label>
    <select id="config-select"></select>
  </div>
  <div class="field">
    <label for="bank-select">Bank</label>
    <select id="bank-select">
      <option value="candidate">candidate</option>
      <option value="matched_deployment">matched_deployment</option>
      <option value="shifted_deployment">shifted_deployment</option>
    </select>
  </div>
  <div class="field">
    <label for="domain-select">Domain</label>
    <select id="domain-select">
      <option value="subset">subset</option>
      <option value="scheduling">scheduling</option>
    </select>
  </div>
  <div class="field">
    <button type="button" id="load-preview-btn">Load Preview</button>
  </div>
</div>

<div id="summary" class="summary">No preview loaded yet.</div>
<div id="message" class="message"></div>
<div id="preview-area">
  <iframe id="preview-frame" title="Loaded menu bank preview"></iframe>
</div>
<div id="empty-state" class="empty-state" style="display:none;">
  No preview runs are available yet. Generate a run, then run
  scripts/generate_menu_banks.py or scripts/preview_menu_banks.py to populate this index.
</div>

<script id="rulereveal-catalog" type="application/json">__RULEREVEAL_CATALOG_JSON__</script>
<script>
(function () {
  var catalog = JSON.parse(document.getElementById('rulereveal-catalog').textContent);
  var runs = catalog.runs || [];

  var seedSelect = document.getElementById('seed-select');
  var configSelect = document.getElementById('config-select');
  var bankSelect = document.getElementById('bank-select');
  var domainSelect = document.getElementById('domain-select');
  var loadBtn = document.getElementById('load-preview-btn');
  var summary = document.getElementById('summary');
  var message = document.getElementById('message');
  var frame = document.getElementById('preview-frame');
  var previewArea = document.getElementById('preview-area');
  var emptyState = document.getElementById('empty-state');
  var controls = document.getElementById('controls');

  var STORAGE_KEY = 'rulereveal_preview_selection';

  function uniqueSeeds() {
    var seen = {};
    var out = [];
    runs.forEach(function (r) {
      if (!seen[r.root_seed]) { seen[r.root_seed] = true; out.push(r.root_seed); }
    });
    out.sort(function (a, b) { return a - b; });
    return out;
  }

  function runsForSeed(seed) {
    return runs.filter(function (r) { return r.root_seed === seed; });
  }

  function findRun(runId) {
    for (var i = 0; i < runs.length; i++) {
      if (runs[i].run_id === runId) { return runs[i]; }
    }
    return null;
  }

  function newestRun() {
    if (runs.length === 0) { return null; }
    var sorted = runs.slice().sort(function (a, b) {
      if (a.generation_timestamp !== b.generation_timestamp) {
        return a.generation_timestamp < b.generation_timestamp ? 1 : -1;
      }
      return a.run_id < b.run_id ? 1 : -1;
    });
    return sorted[0];
  }

  function populateSeedSelect(selectedSeed) {
    seedSelect.innerHTML = '';
    uniqueSeeds().forEach(function (seed) {
      var opt = document.createElement('option');
      opt.value = String(seed);
      opt.textContent = String(seed);
      seedSelect.appendChild(opt);
    });
    if (selectedSeed !== undefined && selectedSeed !== null) {
      seedSelect.value = String(selectedSeed);
    }
  }

  function populateConfigSelect(seed, selectedRunId) {
    configSelect.innerHTML = '';
    runsForSeed(seed).forEach(function (r) {
      var opt = document.createElement('option');
      opt.value = r.run_id;
      opt.textContent = 'cfg_' + r.short_config_hash + ' (generator ' + r.generator_version + ')';
      configSelect.appendChild(opt);
    });
    if (selectedRunId) {
      configSelect.value = selectedRunId;
    }
  }

  function saveSelection() {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify({
        runId: configSelect.value, bank: bankSelect.value, domain: domainSelect.value,
      }));
    } catch (err) {
      // localStorage unavailable (e.g. some browsers under file://, or
      // private-browsing mode): the selection just won't persist.
    }
  }

  function loadSavedSelection() {
    try {
      var raw = window.localStorage.getItem(STORAGE_KEY);
      return raw ? JSON.parse(raw) : null;
    } catch (err) {
      return null;
    }
  }

  function loadPreview() {
    message.textContent = '';
    var run = findRun(configSelect.value);
    var key = bankSelect.value + '_' + domainSelect.value;
    var relPath = run && run.files ? run.files[key] : null;
    if (!run || !relPath) {
      message.textContent = 'Preview not found for this selection.';
      frame.removeAttribute('src');
      summary.textContent = 'No preview loaded.';
      return;
    }
    frame.src = relPath;
    summary.textContent = 'Run ' + run.run_id + ' | seed ' + run.root_seed +
      ' | cfg_' + run.short_config_hash + ' | ' + bankSelect.value + ' / ' + domainSelect.value;
    saveSelection();
  }

  function initialize() {
    if (runs.length === 0) {
      controls.style.display = 'none';
      previewArea.style.display = 'none';
      summary.style.display = 'none';
      emptyState.style.display = 'block';
      return;
    }

    var saved = loadSavedSelection();
    var savedRun = saved ? findRun(saved.runId) : null;
    var initialRun = savedRun || newestRun();

    populateSeedSelect(initialRun.root_seed);
    populateConfigSelect(initialRun.root_seed, initialRun.run_id);
    bankSelect.value = (saved && saved.bank) || 'candidate';
    domainSelect.value = (saved && saved.domain) || 'subset';

    seedSelect.addEventListener('change', function () {
      populateConfigSelect(Number(seedSelect.value));
    });
    loadBtn.addEventListener('click', loadPreview);

    loadPreview();
  }

  initialize();
})();
</script>
</body></html>
"""


def generate_preview_index(preview_root: Path, preview_catalog: dict) -> Path:
    """Render and write previews/index.html, a self-contained static preview browser.

    The current preview catalog is embedded directly as JSON inside the
    page (never fetched at runtime with fetch()/XHR), so the index works
    when opened directly from disk via a file:// URL, with no server, build
    step, or network access required. "</" sequences inside the embedded
    JSON are escaped so no catalog value (all of which are built internally
    from validated run IDs, hashes, and generated timestamps -- never raw
    external input) could prematurely close the enclosing <script> tag.
    """
    safe_json = json.dumps(preview_catalog, sort_keys=True).replace("</", "<\\/")
    html = _INDEX_TEMPLATE.replace("__RULEREVEAL_CATALOG_JSON__", safe_json)
    out_path = preview_root / "index.html"
    write_html(html, out_path)
    return out_path


# --- previews/experiment_setup.html: RuleReveal experiment setup webpage -----
#
# A separate page from previews/index.html. It lets a human inspect one
# generated run end to end -- pick a run, review its six menu-bank
# configurations, edit reference-agent priors -- and, in its "J2
# Configuration" (a.k.a. pair-distance-and-weighting) subsection, assemble
# a J2 run configuration (domain, deployment condition, distance type,
# pair-weight mode, epsilon, deployment weighting) for scripts/run_j2.py.
# It is the sole authoritative experiment-setup page (previews/j2_setup.html
# no longer exists) and never recomputes J2's distances or pair weights
# itself; Python (src/rulereveal/j2.py) remains the sole authoritative
# implementation. All Run ID / configuration hash / generator version /
# bank details are embedded at generation time from validated manifests,
# never fetched at runtime.

_BANK_ROW_FIELDS_SUBSET = [
    ("num_menus", "Number of menus"),
    ("num_item_rows", "Number of item rows"),
    ("num_complementarity_rows", "Number of complementarity pairs"),
    ("shift_variable", "Shift variable"),
]

_BANK_ROW_FIELDS_SCHEDULING = [
    ("num_menus", "Number of menus"),
    ("num_job_rows", "Number of job rows"),
    ("shift_variable", "Shift variable"),
]


def _bank_menu_ids(run_dir: Path, bank: str, domain: str) -> list[str]:
    menus_path = run_dir / bank / domain / "menus.csv"
    menus_df = pd.read_csv(menus_path)
    return menus_df.sort_values("bank_menu_index", kind="mergesort")["menu_id"].tolist()


def build_experiment_catalog(records: list) -> dict:
    """Build the embedded-JSON catalog for previews/experiment_setup.html from validated run records.

    records is a list of rulereveal.run_catalog.RunRecord-like objects (not
    imported here to avoid a circular import with run_catalog, which
    already imports this module for PREVIEW_SPECS); only .run_id,
    .root_seed, .full_config_hash, .short_config_hash, .generator_version,
    .generation_timestamp, and .manifest are used, all duck-typed.

    Every field is read from each run's already-checksum-verified manifest
    (or the menus.csv files it points at) -- nothing here is user-editable
    input, so no HTML-escaping is required for the embedded JSON itself
    (the "</" guard below is defense in depth, same as generate_preview_index).
    """
    runs = []
    for r in sorted(records, key=lambda rec: (rec.root_seed, rec.short_config_hash, rec.run_id)):
        manifest = r.manifest
        banks: dict[str, dict] = {"subset": {}, "scheduling": {}}
        for domain, row_fields in (("subset", _BANK_ROW_FIELDS_SUBSET), ("scheduling", _BANK_ROW_FIELDS_SCHEDULING)):
            for bank in ("candidate", "matched_deployment", "shifted_deployment"):
                entry = manifest["banks"][domain][bank]
                menu_ids = _bank_menu_ids(r.run_dir, bank, domain)
                banks[domain][bank] = {
                    **{key: entry[key] for key, _label in row_fields},
                    "distribution": entry["distribution"],
                    "has_embeddings": "menu_embeddings_csv" in entry.get("files", {}),
                    "menu_ids": menu_ids,
                }
        runs.append(
            {
                "run_id": r.run_id,
                "root_seed": r.root_seed,
                "full_config_hash": r.full_config_hash,
                "short_config_hash": r.short_config_hash,
                "generator_version": r.generator_version,
                "generation_timestamp": r.generation_timestamp,
                "banks": banks,
            }
        )
    return {
        "catalog_version": 1,
        "bank_row_fields": {
            "subset": [{"key": k, "label": label} for k, label in _BANK_ROW_FIELDS_SUBSET],
            "scheduling": [{"key": k, "label": label} for k, label in _BANK_ROW_FIELDS_SCHEDULING],
        },
        "runs": runs,
    }


_EXPERIMENT_SETUP_CSS = """
body { font-family: -apple-system, Helvetica, Arial, sans-serif; margin: 2rem; color: #222; max-width: 1100px; }
h1 { margin-bottom: 0.2rem; }
h2 { margin-top: 2rem; border-bottom: 2px solid #e5e7eb; padding-bottom: 0.3rem; }
h3 { margin-bottom: 0.3rem; }
.subtitle { color: #666; margin-top: 0; }
.controls, .field-row { display: flex; flex-wrap: wrap; gap: 1rem; align-items: end; margin: 1rem 0; }
.field { display: flex; flex-direction: column; gap: 0.25rem; }
.field label { font-size: 0.85rem; font-weight: 600; color: #444; }
select, input[type=number], input[type=file] { padding: 0.4rem 0.5rem; font-size: 0.9rem; }
select, input[type=number] { min-width: 200px; }
button {
  background: #2563eb; color: #fff; border: none; border-radius: 6px;
  padding: 0.5rem 1rem; font-size: 0.9rem; cursor: pointer;
}
button.secondary { background: #475569; }
button:disabled { background: #9ca3af; cursor: not-allowed; }
table { border-collapse: collapse; width: 100%; margin: 0.5rem 0 1rem 0; font-size: 0.88rem; }
th, td { border: 1px solid #ddd; padding: 4px 8px; text-align: left; }
th { background: #f4f4f4; }
.meta-table td:first-child { font-weight: 600; width: 220px; }
.bank-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 1rem; }
.bank-card { border: 1px solid #ccc; border-radius: 8px; padding: 1rem; }
.bank-card h3 { margin-top: 0; }
.badge { display: inline-block; background: #dbeafe; color: #1e3a8a; padding: 2px 8px; border-radius: 4px; font-size: 0.78rem; }
.badge.missing { background: #fee2e2; color: #991b1b; }
.msg { font-size: 0.85rem; margin: 0.3rem 0; min-height: 1.1rem; }
.msg.error { color: #b91c1c; font-weight: 600; }
.msg.ok { color: #15803d; font-weight: 600; }
input.prior-input { width: 90px; }
.empty-state { padding: 2rem; text-align: center; color: #666; border: 1px dashed #ccc; border-radius: 8px; }

@media print {
  .no-print { display: none !important; }
  @page { margin: 0.6in; }
  body { background: #fff; color: #000; }
  table { break-inside: auto; }
  tr { break-inside: avoid; }
  thead { display: table-header-group; }
  h2, .bank-card { break-inside: avoid; }
}
"""

_EXPERIMENT_SETUP_TEMPLATE = (
    """<!doctype html>
<html><head><meta charset="utf-8"><title>RuleReveal Experiment Setup</title>
<style>"""
    + _EXPERIMENT_SETUP_CSS
    + """</style>
</head>
<body>
<p class="no-print"><a href="index.html">&larr; Preview index</a></p>
<h1>RuleReveal Experiment Setup</h1>
<p class="subtitle">Inspect a generated run end to end: pick a run, review its six menu-bank
configurations, edit reference-agent priors, and (in "J2 Configuration" below) assemble a J2 run
configuration -- distance type, pair-weight mode, epsilon, deployment weighting -- for
scripts/run_j2.py. This page only configures and visualizes; it never recalculates J2's distances or
pair weights itself.</p>

<h2>Run selection</h2>
<div class="controls no-print">
  <div class="field">
    <label for="seed-select">Seed</label>
    <select id="seed-select"></select>
  </div>
  <div class="field">
    <label for="config-select">Configuration</label>
    <select id="config-select"></select>
  </div>
  <div class="field">
    <button type="button" id="load-run-btn">Load Run</button>
  </div>
</div>
<div id="empty-state" class="empty-state" style="display:none;">
  No valid generated runs are available yet. Run scripts/generate_menu_banks.py, then regenerate this page.
</div>

<div id="setup-body" style="display:none;">

<h2>Global run information</h2>
<table class="meta-table">
  <tr><td>Run ID (read-only)</td><td id="g-run-id"></td></tr>
  <tr><td>Root seed (read-only)</td><td id="g-root-seed"></td></tr>
  <tr><td>Configuration hash (read-only)</td><td id="g-config-hash"></td></tr>
  <tr><td>Generator version (read-only)</td><td id="g-generator-version"></td></tr>
  <tr><td>Generation date (read-only)</td><td id="g-generation-date"></td></tr>
</table>
<p class="msg">Run ID, configuration hash, and generator version are generated automatically and are never
editable here. To use a different seed, choose it above and click Load Run -- if that seed has not been
generated yet, generate it first with scripts/generate_menu_banks.py (this page never creates a new run).</p>

<h2>Six menu-bank configurations</h2>
<div class="bank-grid" id="bank-grid"></div>

<h2>Agent prior editor</h2>
<div class="field-row no-print">
  <div class="field">
    <label for="agent-csv-input">Upload reference_agents.csv</label>
    <input type="file" id="agent-csv-input" accept=".csv">
  </div>
</div>
<table id="agent-table">
  <thead><tr><th>agent_index</th><th>agent_id</th><th>agent_family</th><th>current_prior</th></tr></thead>
  <tbody id="agent-table-body"></tbody>
</table>
<p class="msg" id="agent-sum-msg">No agent file uploaded yet.</p>
<div class="field-row no-print">
  <button type="button" id="uniform-priors-btn" disabled>Set Uniform Priors</button>
  <button type="button" id="normalize-priors-btn" class="secondary" disabled>Normalize Priors</button>
  <button type="button" id="reset-priors-btn" class="secondary" disabled>Reset Uploaded Values</button>
  <button type="button" id="download-agents-btn" disabled>Download Updated Agent CSV</button>
</div>

<h2>J2 Configuration (Pair-Distance and Weighting)</h2>
<div class="controls no-print">
  <div class="field">
    <label for="domain-select">Domain</label>
    <select id="domain-select">
      <option value="subset">subset</option>
      <option value="scheduling">scheduling</option>
    </select>
  </div>
  <div class="field">
    <label for="deployment-select">Deployment condition</label>
    <select id="deployment-select">
      <option value="matched_deployment">matched_deployment</option>
      <option value="shifted_deployment">shifted_deployment</option>
    </select>
  </div>
  <div class="field">
    <label for="distance-select">Distance type</label>
    <select id="distance-select">
      <option value="action">action</option>
      <option value="regret">regret</option>
    </select>
  </div>
  <div class="field">
    <label for="mode-select">Pair-weight mode</label>
    <select id="mode-select">
      <option value="graded">graded</option>
      <option value="threshold">threshold</option>
    </select>
  </div>
  <div class="field" id="epsilon-field" style="display:none;">
    <label for="epsilon-input">Epsilon (0-1, threshold mode only)</label>
    <input type="number" id="epsilon-input" min="0" max="1" step="0.01" value="0.1">
  </div>
</div>
<table class="meta-table">
  <tr><td>Domain</td><td id="cfg-domain"></td></tr>
  <tr><td>Deployment condition</td><td id="cfg-deployment"></td></tr>
  <tr><td>Distance type</td><td id="cfg-distance"></td></tr>
  <tr><td>Pair-weight mode</td><td id="cfg-mode"></td></tr>
  <tr id="cfg-epsilon-row"><td>Epsilon</td><td id="cfg-epsilon"></td></tr>
</table>

<h3>Deployment-menu weighting</h3>
<div class="controls no-print">
  <div class="field">
    <label for="weighting-select">Weighting</label>
    <select id="weighting-select">
      <option value="uniform">Uniform (default)</option>
      <option value="custom">Custom CSV</option>
    </select>
  </div>
  <div class="field" id="custom-weights-field" style="display:none;">
    <label for="weights-csv-input">Upload deployment-weight CSV (menu_index,menu_id,weight)</label>
    <input type="file" id="weights-csv-input" accept=".csv">
  </div>
</div>
<p class="msg" id="weighting-msg"></p>
<table class="meta-table">
  <tr><td>Deployment weighting mode</td><td id="w-mode"></td></tr>
  <tr><td>Selected domain / deployment condition</td><td id="w-context"></td></tr>
  <tr><td>Number of deployment menus</td><td id="w-num-menus"></td></tr>
  <tr><td>Resulting uniform weight (1 / N)</td><td id="w-uniform-value"></td></tr>
</table>

<h2>Export</h2>
<div class="controls no-print">
  <button type="button" id="download-config-btn">Download J2 Configuration</button>
  <button type="button" id="print-btn">Download This Setup as PDF</button>
</div>
<p class="print-instructions no-print" style="color:#666;font-size:0.85rem;">
  In the print dialog, choose "Save as PDF."</p>

</div>

<script id="rulereveal-experiment-catalog" type="application/json">__RULEREVEAL_EXPERIMENT_CATALOG_JSON__</script>
<script>
(function () {
  var catalog = JSON.parse(document.getElementById('rulereveal-experiment-catalog').textContent);
  var runs = catalog.runs || [];
  var bankRowFields = catalog.bank_row_fields;

  var seedSelect = document.getElementById('seed-select');
  var configSelect = document.getElementById('config-select');
  var loadBtn = document.getElementById('load-run-btn');
  var emptyState = document.getElementById('empty-state');
  var setupBody = document.getElementById('setup-body');
  var bankGrid = document.getElementById('bank-grid');

  var currentRun = null;
  var PRIOR_TOLERANCE = 1e-6;

  // --- Run selection ------------------------------------------------------

  function uniqueSeeds() {
    var seen = {}, out = [];
    runs.forEach(function (r) { if (!seen[r.root_seed]) { seen[r.root_seed] = true; out.push(r.root_seed); } });
    out.sort(function (a, b) { return a - b; });
    return out;
  }
  function runsForSeed(seed) { return runs.filter(function (r) { return r.root_seed === seed; }); }
  function findRun(runId) {
    for (var i = 0; i < runs.length; i++) { if (runs[i].run_id === runId) { return runs[i]; } }
    return null;
  }

  function populateSeedSelect() {
    seedSelect.innerHTML = '';
    uniqueSeeds().forEach(function (seed) {
      var opt = document.createElement('option');
      opt.value = String(seed); opt.textContent = String(seed);
      seedSelect.appendChild(opt);
    });
  }
  function populateConfigSelect(seed) {
    configSelect.innerHTML = '';
    runsForSeed(seed).forEach(function (r) {
      var opt = document.createElement('option');
      opt.value = r.run_id;
      opt.textContent = 'cfg_' + r.short_config_hash + ' (generator ' + r.generator_version + ')';
      configSelect.appendChild(opt);
    });
  }

  function setText(id, value) { document.getElementById(id).textContent = String(value); }

  function renderGlobal(run) {
    setText('g-run-id', run.run_id);
    setText('g-root-seed', run.root_seed);
    setText('g-config-hash', run.full_config_hash);
    setText('g-generator-version', run.generator_version);
    setText('g-generation-date', run.generation_timestamp);
  }

  function formatValue(v) {
    if (Array.isArray(v)) { return '[' + v.join(', ') + ']'; }
    return String(v);
  }

  function renderBankCard(domain, bank, entry) {
    var card = document.createElement('div');
    card.className = 'bank-card';
    var h3 = document.createElement('h3');
    h3.textContent = domain + ' / ' + bank;
    card.appendChild(h3);

    var table = document.createElement('table');
    var tbody = document.createElement('tbody');
    bankRowFields[domain].forEach(function (field) {
      var tr = document.createElement('tr');
      var td1 = document.createElement('td'); td1.textContent = field.label;
      var td2 = document.createElement('td'); td2.textContent = formatValue(entry[field.key]);
      tr.appendChild(td1); tr.appendChild(td2);
      tbody.appendChild(tr);
    });
    Object.keys(entry.distribution).sort().forEach(function (key) {
      var tr = document.createElement('tr');
      var td1 = document.createElement('td'); td1.textContent = key;
      var td2 = document.createElement('td'); td2.textContent = formatValue(entry.distribution[key]);
      tr.appendChild(td1); tr.appendChild(td2);
      tbody.appendChild(tr);
    });
    table.appendChild(tbody);
    card.appendChild(table);

    var badge = document.createElement('span');
    badge.className = 'badge' + (entry.has_embeddings ? '' : ' missing');
    badge.textContent = entry.has_embeddings ? 'candidate menu embeddings available' : 'no candidate menu embeddings (not the candidate bank)';
    card.appendChild(badge);
    return card;
  }

  function renderBanks(run) {
    bankGrid.innerHTML = '';
    ['subset', 'scheduling'].forEach(function (domain) {
      ['candidate', 'matched_deployment', 'shifted_deployment'].forEach(function (bank) {
        bankGrid.appendChild(renderBankCard(domain, bank, run.banks[domain][bank]));
      });
    });
  }

  function loadRun() {
    var run = findRun(configSelect.value);
    if (!run) { return; }
    currentRun = run;
    renderGlobal(run);
    renderBanks(run);
    updateWeightingContext();
    setupBody.style.display = 'block';
  }

  function initializeRunSelection() {
    if (runs.length === 0) {
      document.querySelector('.controls').style.display = 'none';
      emptyState.style.display = 'block';
      return;
    }
    populateSeedSelect();
    seedSelect.value = String(runs[0].root_seed);
    populateConfigSelect(runs[0].root_seed);
    seedSelect.addEventListener('change', function () { populateConfigSelect(Number(seedSelect.value)); });
    loadBtn.addEventListener('click', loadRun);
    loadRun();
  }

  // --- Agent prior editor ---------------------------------------------------

  var agentRows = [];        // current editable state: {agent_index, agent_id, agent_family, current_prior}
  var agentRowsUploaded = []; // snapshot exactly as uploaded (for Reset)

  function parseCsv(text) {
    var lines = text.replace(/\\r\\n/g, '\\n').split('\\n').filter(function (l) { return l.length > 0; });
    if (lines.length === 0) { return { header: [], rows: [] }; }
    var header = lines[0].split(',').map(function (h) { return h.trim(); });
    var rows = lines.slice(1).map(function (line) { return line.split(',').map(function (c) { return c.trim(); }); });
    return { header: header, rows: rows };
  }

  function agentPriorSum() {
    return agentRows.reduce(function (sum, r) { return sum + (parseFloat(r.current_prior) || 0); }, 0);
  }

  function renderAgentTable() {
    var tbody = document.getElementById('agent-table-body');
    tbody.innerHTML = '';
    agentRows.forEach(function (row, idx) {
      var tr = document.createElement('tr');
      var tdIndex = document.createElement('td'); tdIndex.textContent = row.agent_index;
      var tdId = document.createElement('td'); tdId.textContent = row.agent_id;
      var tdFamily = document.createElement('td'); tdFamily.textContent = row.agent_family;
      var tdPrior = document.createElement('td');
      var input = document.createElement('input');
      input.type = 'number'; input.className = 'prior-input'; input.min = '0'; input.step = 'any';
      input.value = row.current_prior;
      input.addEventListener('input', function () {
        agentRows[idx].current_prior = input.value;
        updateAgentSumMessage();
      });
      tdPrior.appendChild(input);
      tr.appendChild(tdIndex); tr.appendChild(tdId); tr.appendChild(tdFamily); tr.appendChild(tdPrior);
      tbody.appendChild(tr);
    });
    updateAgentSumMessage();
  }

  function updateAgentSumMessage() {
    var msg = document.getElementById('agent-sum-msg');
    var downloadBtn = document.getElementById('download-agents-btn');
    if (agentRows.length === 0) {
      msg.textContent = 'No agent file uploaded yet.';
      msg.className = 'msg';
      downloadBtn.disabled = true;
      return;
    }
    var sum = agentPriorSum();
    var negative = agentRows.some(function (r) { return (parseFloat(r.current_prior) || 0) < 0; });
    var valid = !negative && Math.abs(sum - 1.0) <= PRIOR_TOLERANCE;
    msg.textContent = 'Current prior sum: ' + sum.toFixed(6) + (valid ? ' (valid)' : ' (invalid: must be nonnegative and sum to 1)');
    msg.className = 'msg ' + (valid ? 'ok' : 'error');
    downloadBtn.disabled = !valid;
  }

  document.getElementById('agent-csv-input').addEventListener('change', function (evt) {
    var file = evt.target.files[0];
    if (!file) { return; }
    var reader = new FileReader();
    reader.onload = function () {
      var parsed = parseCsv(String(reader.result));
      var col = {};
      parsed.header.forEach(function (name, i) { col[name] = i; });
      var required = ['agent_index', 'agent_id', 'agent_family', 'current_prior'];
      var missing = required.filter(function (r) { return !(r in col); });
      if (missing.length > 0) {
        alert('reference_agents.csv is missing required columns: ' + missing.join(', '));
        return;
      }
      var n = parsed.rows.length;
      agentRows = parsed.rows.map(function (cells, i) {
        var priorRaw = cells[col.current_prior];
        var prior = (priorRaw === '' || priorRaw === undefined) ? (1 / n) : parseFloat(priorRaw);
        return {
          agent_index: cells[col.agent_index],
          agent_id: cells[col.agent_id],
          agent_family: cells[col.agent_family],
          current_prior: String(prior),
        };
      });
      agentRowsUploaded = agentRows.map(function (r) { return Object.assign({}, r); });
      renderAgentTable();
      ['uniform-priors-btn', 'normalize-priors-btn', 'reset-priors-btn'].forEach(function (id) {
        document.getElementById(id).disabled = false;
      });
    };
    reader.readAsText(file);
  });

  document.getElementById('uniform-priors-btn').addEventListener('click', function () {
    var n = agentRows.length;
    if (n === 0) { return; }
    agentRows.forEach(function (r) { r.current_prior = String(1 / n); });
    renderAgentTable();
  });

  document.getElementById('normalize-priors-btn').addEventListener('click', function () {
    var sum = agentPriorSum();
    if (sum <= 0) { alert('Cannot normalize: current priors sum to ' + sum + ' (must be positive).'); return; }
    agentRows.forEach(function (r) { r.current_prior = String((parseFloat(r.current_prior) || 0) / sum); });
    renderAgentTable();
  });

  document.getElementById('reset-priors-btn').addEventListener('click', function () {
    agentRows = agentRowsUploaded.map(function (r) { return Object.assign({}, r); });
    renderAgentTable();
  });

  document.getElementById('download-agents-btn').addEventListener('click', function () {
    var sum = agentPriorSum();
    var negative = agentRows.some(function (r) { return (parseFloat(r.current_prior) || 0) < 0; });
    if (negative || Math.abs(sum - 1.0) > PRIOR_TOLERANCE) {
      alert('Refusing to export: priors must be nonnegative and sum to 1 (current sum: ' + sum + ').');
      return;
    }
    var lines = ['agent_index,agent_id,agent_family,current_prior'];
    agentRows.forEach(function (r) {
      lines.push([r.agent_index, r.agent_id, r.agent_family, r.current_prior].join(','));
    });
    downloadTextFile('reference_agents_updated.csv', lines.join('\\n') + '\\n');
  });

  // --- J2 configuration controls --------------------------------------------

  var domainSelect = document.getElementById('domain-select');
  var deploymentSelect = document.getElementById('deployment-select');
  var distanceSelect = document.getElementById('distance-select');
  var modeSelect = document.getElementById('mode-select');
  var epsilonField = document.getElementById('epsilon-field');
  var epsilonInput = document.getElementById('epsilon-input');
  var weightingSelect = document.getElementById('weighting-select');
  var customWeightsField = document.getElementById('custom-weights-field');
  var weightsCsvInput = document.getElementById('weights-csv-input');
  var weightingMsg = document.getElementById('weighting-msg');

  var customWeightsFile = null;   // {name, rows: [{menu_index, menu_id, weight}]}
  var customWeightsValid = false;

  // Printable summary of the *current* J2 configuration: lives outside any
  // .no-print element so "Download This Setup as PDF" always shows the
  // actual selected values, never a hidden or stale snapshot -- kept in
  // sync via updateConfigSummary() on every control change, and on load.
  function updateConfigSummary() {
    document.getElementById('cfg-domain').textContent = domainSelect.value;
    document.getElementById('cfg-deployment').textContent = deploymentSelect.value;
    document.getElementById('cfg-distance').textContent = distanceSelect.value;
    document.getElementById('cfg-mode').textContent = modeSelect.value;
    var epsilonRow = document.getElementById('cfg-epsilon-row');
    if (modeSelect.value === 'threshold') {
      epsilonRow.style.display = '';
      document.getElementById('cfg-epsilon').textContent = epsilonInput.value;
    } else {
      epsilonRow.style.display = 'none';
    }
    document.getElementById('w-mode').textContent = weightingSelect.value === 'custom'
      ? 'Custom CSV' + (customWeightsFile ? ' (' + customWeightsFile.name + ')' : ' (no file uploaded yet)')
      : 'Uniform (default)';
  }

  function updateEpsilonVisibility() {
    epsilonField.style.display = (modeSelect.value === 'threshold') ? 'flex' : 'none';
    updateConfigSummary();
  }
  modeSelect.addEventListener('change', updateEpsilonVisibility);
  distanceSelect.addEventListener('change', updateConfigSummary);
  epsilonInput.addEventListener('input', updateConfigSummary);
  updateEpsilonVisibility();

  function currentDeploymentMenuIds() {
    if (!currentRun) { return []; }
    return currentRun.banks[domainSelect.value][deploymentSelect.value].menu_ids;
  }

  function updateWeightingContext() {
    var menuIds = currentDeploymentMenuIds();
    var n = menuIds.length;
    document.getElementById('w-context').textContent = domainSelect.value + ' / ' + deploymentSelect.value;
    document.getElementById('w-num-menus').textContent = String(n);
    document.getElementById('w-uniform-value').textContent = n > 0 ? (1 / n).toFixed(8) : 'n/a';
    if (weightingSelect.value === 'custom' && customWeightsFile) {
      validateCustomWeights();
    } else {
      weightingMsg.textContent = weightingSelect.value === 'uniform'
        ? 'Using uniform weights (1 / ' + n + ' per deployment menu).' : '';
      weightingMsg.className = 'msg';
    }
    updateConfigSummary();
  }
  domainSelect.addEventListener('change', updateWeightingContext);
  deploymentSelect.addEventListener('change', updateWeightingContext);

  weightingSelect.addEventListener('change', function () {
    customWeightsField.style.display = (weightingSelect.value === 'custom') ? 'flex' : 'none';
    updateWeightingContext();
  });

  function validateCustomWeights() {
    var expected = currentDeploymentMenuIds();
    var rows = customWeightsFile.rows;
    var errors = [];
    if (rows.length !== expected.length) {
      errors.push('row count ' + rows.length + ' does not match ' + expected.length + ' deployment menus');
    }
    var seen = {};
    rows.forEach(function (r) {
      if (seen[r.menu_id]) { errors.push('duplicate menu_id ' + r.menu_id); }
      seen[r.menu_id] = true;
    });
    var byIndex = rows.slice().sort(function (a, b) { return a.menu_index - b.menu_index; });
    for (var i = 0; i < byIndex.length; i++) {
      if (Number(byIndex[i].menu_index) !== i) { errors.push('menu_index is not consecutive starting at 0'); break; }
    }
    if (errors.length === 0) {
      for (var j = 0; j < byIndex.length; j++) {
        if (byIndex[j].menu_id !== expected[j]) {
          errors.push('menu_id order/content does not match the selected deployment bank');
          break;
        }
      }
    }
    var weightSum = 0, negative = false;
    rows.forEach(function (r) {
      var w = parseFloat(r.weight);
      if (isNaN(w) || w < 0) { negative = true; }
      weightSum += isNaN(w) ? 0 : w;
    });
    if (negative) { errors.push('weight values must be nonnegative numbers'); }
    if (Math.abs(weightSum - 1.0) > PRIOR_TOLERANCE) { errors.push('weights sum to ' + weightSum.toFixed(6) + ', expected 1.0'); }

    customWeightsValid = errors.length === 0;
    weightingMsg.textContent = customWeightsValid
      ? 'Custom weights file "' + customWeightsFile.name + '" is valid.'
      : 'Invalid custom weights file: ' + errors.join('; ');
    weightingMsg.className = 'msg ' + (customWeightsValid ? 'ok' : 'error');
    updateConfigSummary();
  }

  weightsCsvInput.addEventListener('change', function (evt) {
    var file = evt.target.files[0];
    if (!file) { return; }
    var reader = new FileReader();
    reader.onload = function () {
      var parsed = parseCsv(String(reader.result));
      var col = {};
      parsed.header.forEach(function (name, i) { col[name] = i; });
      var required = ['menu_index', 'menu_id', 'weight'];
      var missing = required.filter(function (r) { return !(r in col); });
      if (missing.length > 0) {
        alert('Deployment weight CSV is missing required columns: ' + missing.join(', '));
        return;
      }
      customWeightsFile = {
        name: file.name,
        rows: parsed.rows.map(function (cells) {
          return { menu_index: cells[col.menu_index], menu_id: cells[col.menu_id], weight: cells[col.weight] };
        }),
      };
      validateCustomWeights();
    };
    reader.readAsText(file);
  });

  // --- Export ----------------------------------------------------------------

  function downloadTextFile(filename, text) {
    var blob = new Blob([text], { type: 'text/csv' });
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url; a.download = filename;
    document.body.appendChild(a); a.click(); document.body.removeChild(a);
    URL.revokeObjectURL(url);
  }

  function simpleFallbackHash(text) {
    var h = 2166136261;
    for (var i = 0; i < text.length; i++) {
      h ^= text.charCodeAt(i);
      h = (h * 16777619) >>> 0;
    }
    return 'fnv1a-' + h.toString(16);
  }

  function withAgentChecksum(callback) {
    if (agentRows.length === 0) { callback(null, null); return; }
    var lines = ['agent_index,agent_id,agent_family,current_prior'];
    agentRows.forEach(function (r) { lines.push([r.agent_index, r.agent_id, r.agent_family, r.current_prior].join(',')); });
    var text = lines.join('\\n') + '\\n';
    if (window.crypto && window.crypto.subtle && window.isSecureContext !== false) {
      window.crypto.subtle.digest('SHA-256', new TextEncoder().encode(text)).then(function (buf) {
        var hex = Array.prototype.map.call(new Uint8Array(buf), function (b) { return b.toString(16).padStart(2, '0'); }).join('');
        callback('sha256', hex);
      }).catch(function () { callback('fnv1a', simpleFallbackHash(text)); });
    } else {
      callback('fnv1a', simpleFallbackHash(text));
    }
  }

  document.getElementById('download-config-btn').addEventListener('click', function () {
    if (!currentRun) { alert('Load a run first.'); return; }
    if (modeSelect.value === 'threshold') {
      var eps = parseFloat(epsilonInput.value);
      if (isNaN(eps) || eps < 0 || eps > 1) { alert('Epsilon must be between 0 and 1 in threshold mode.'); return; }
    }
    if (weightingSelect.value === 'custom' && !customWeightsValid) {
      alert('Custom deployment-weight file is invalid; fix it or switch to Uniform before exporting.');
      return;
    }
    withAgentChecksum(function (algorithm, checksum) {
      var config = {
        run_id: currentRun.run_id,
        root_seed: currentRun.root_seed,
        domain: domainSelect.value,
        deployment_condition: deploymentSelect.value,
        distance_type: distanceSelect.value,
        mode: modeSelect.value,
        epsilon: modeSelect.value === 'threshold' ? parseFloat(epsilonInput.value) : null,
        agent_prior_filename: agentRows.length > 0 ? 'reference_agents_updated.csv' : null,
        agent_prior_checksum_algorithm: algorithm,
        agent_prior_checksum: checksum,
        deployment_weighting_mode: weightingSelect.value,
        custom_deployment_weight_filename: (weightingSelect.value === 'custom' && customWeightsFile) ? customWeightsFile.name : null,
      };
      downloadTextFile('j2_config_' + currentRun.run_id + '.json', JSON.stringify(config, null, 2));
    });
  });

  document.getElementById('print-btn').addEventListener('click', function () { window.print(); });

  // --- Init --------------------------------------------------------------

  initializeRunSelection();
})();
</script>
</body></html>
"""
)


def generate_experiment_setup_page(preview_root: Path, records: list) -> Path:
    """Render and write previews/experiment_setup.html: the RuleReveal experiment setup page.

    records is the same list of validated run records generate_preview_index
    consumes (rulereveal.run_catalog.discover_runs output). The full catalog
    (six bank configurations, distributions, embedding availability, and
    every deployment bank's menu_id list) is embedded as JSON at generation
    time -- this page never fetches catalog.json or any run file at
    runtime, so it works from a plain file:// URL with no server.

    This is the sole authoritative experiment-setup page -- there is no
    previews/j2_setup.html anymore (it covered only the J2-configuration
    slice of what this page now covers end to end, and has been removed).
    """
    catalog = build_experiment_catalog(records)
    safe_json = json.dumps(catalog, sort_keys=True).replace("</", "<\\/")
    html = _EXPERIMENT_SETUP_TEMPLATE.replace("__RULEREVEAL_EXPERIMENT_CATALOG_JSON__", safe_json)
    out_path = preview_root / "experiment_setup.html"
    write_html(html, out_path)
    return out_path
