"""Server-side PDF rendering for the pre- and post-generation validation
reports.

Consumes only the already-grouped/labeled report dicts from
rulereveal.validation_report (which themselves only present the exact
output of rulereveal.generation_validation.validate_generation_config and
rulereveal.run_requirements.evaluate_run_requirements) -- this module never
computes a status, target, or actual value; it only lays already-computed
text out on a page. Uses reportlab (pure-Python-installable, no system
graphics libraries required) so PDF generation works the same way in a
headless test environment as it does on a developer machine -- no browser
print dialog involved.
"""

from __future__ import annotations

import io
from datetime import datetime, timezone

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from rulereveal.generators.common import GENERATOR_VERSION
from rulereveal.run_identity import RUN_SCHEMA_VERSION
from rulereveal.validation_report import (
    build_postgeneration_report,
    build_pregeneration_report,
    build_run_pregeneration_identity_report,
)

PAGE_SIZE = LETTER
MARGIN = 0.6 * inch
_CONTENT_WIDTH = PAGE_SIZE[0] - 2 * MARGIN

STATUS_SYMBOL = {"pass": "✓", "warn": "▲", "fail": "✗"}
STATUS_TEXT = {"pass": "PASS", "warn": "WARN", "fail": "FAIL"}
# Grayscale-safe: every status also carries a distinct symbol and bold text,
# never color alone (background tint is a secondary, print-degradable cue).
STATUS_BG = {
    "pass": colors.HexColor("#e6f4ea"), "warn": colors.HexColor("#fdf0dc"), "fail": colors.HexColor("#fbe2e1"),
}
HEADER_BG = colors.HexColor("#243b53")
GRID_COLOR = colors.HexColor("#c7d0da")
LABEL_BG = colors.HexColor("#eef2f7")


def _escape(value) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle(name="ReportBody", fontSize=8.5, leading=11, alignment=TA_LEFT))
    ss.add(ParagraphStyle(name="ReportBodyBold", parent=ss["ReportBody"], fontName="Helvetica-Bold"))
    ss.add(ParagraphStyle(name="ReportHeaderCell", parent=ss["ReportBody"], fontName="Helvetica-Bold", textColor=colors.white))
    ss.add(ParagraphStyle(name="ReportMono", parent=ss["ReportBody"], fontName="Courier", fontSize=7.5, leading=9))
    ss.add(ParagraphStyle(name="SectionHeading", parent=ss["Heading2"], spaceBefore=14, spaceAfter=5))
    ss.add(ParagraphStyle(name="SubHeading", parent=ss["Heading3"], spaceBefore=9, spaceAfter=4))
    return ss


def _p(value, style) -> Paragraph:
    return Paragraph(_escape(value), style)


def _status_paragraph(status: str, style) -> Paragraph:
    symbol = STATUS_SYMBOL.get(status, "?")
    label = STATUS_TEXT.get(status, str(status).upper())
    return Paragraph(f"<b>{symbol} {label}</b>", style)


def _table_style(checks: list[dict], header_span: int) -> TableStyle:
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID_COLOR),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fb")]),
    ]
    for i, c in enumerate(checks, start=1):
        bg = STATUS_BG.get(c.get("status"))
        if bg:
            commands.append(("BACKGROUND", (0, i), (-1, i), bg))
    return TableStyle(commands)


def _checks_table(checks: list[dict], styles, show_domain_bank: bool) -> Table:
    header = ["Requirement", "Target", "Actual", "Status", "Explanation"]
    if show_domain_bank:
        header.append("Domain / Bank")
    data = [[Paragraph(h, styles["ReportHeaderCell"]) for h in header]]
    for c in checks:
        row = [
            _p(c.get("display_requirement", c["requirement"]), styles["ReportBody"]),
            _p(c.get("display_target", c["target"]), styles["ReportBody"]),
            _p(c.get("display_actual", c["actual"]), styles["ReportBody"]),
            _status_paragraph(c["status"], styles["ReportBody"]),
            _p(c.get("display_explanation", c["explanation"]), styles["ReportBody"]),
        ]
        if show_domain_bank:
            row.append(_p(c.get("display_domain_bank", "—"), styles["ReportBody"]))
        data.append(row)
    if show_domain_bank:
        col_widths = [w * _CONTENT_WIDTH for w in (0.20, 0.11, 0.11, 0.09, 0.34, 0.15)]
    else:
        col_widths = [w * _CONTENT_WIDTH for w in (0.26, 0.14, 0.14, 0.10, 0.36)]
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(_table_style(checks, len(header)))
    return table


def _paired_deployment_shift_pdf_table(rows: list[dict], styles) -> Table:
    """'Paired deployment shift' table: Domain, Valid pairs, Oracle action
    changed, Oracle size changed, Status -- one row per domain (see
    rulereveal.validation_report._paired_deployment_shift_table).
    """
    header = ["Domain", "Valid pairs", "Oracle action changed", "Oracle size changed", "Status"]
    data = [[Paragraph(h, styles["ReportHeaderCell"]) for h in header]]
    for row in rows:
        problems_suffix = f" — {row['display_pairing_problems']}" if row["pairing_problems"] else ""
        data.append([
            _p(row["display_domain"], styles["ReportBody"]),
            _p(row["display_valid_pairs"] + problems_suffix, styles["ReportBody"]),
            _p(row["display_oracle_action_changed"], styles["ReportBody"]),
            _p(row["display_oracle_size_changed"], styles["ReportBody"]),
            _status_paragraph(row["status"], styles["ReportBody"]),
        ])
    col_widths = [w * _CONTENT_WIDTH for w in (0.16, 0.26, 0.24, 0.24, 0.10)]
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(_table_style(rows, len(header)))
    return table


def _empty_oracle_share_pdf_table(rows: list[dict], styles) -> Table:
    """'Empty-oracle share' table: Domain, Bank, Empty oracles, Total menus,
    Share, Required, Status -- one row per bank, all six (see
    rulereveal.validation_report._empty_oracle_share_table).
    """
    header = ["Domain", "Bank", "Empty oracles", "Total menus", "Share", "Required", "Status"]
    data = [[Paragraph(h, styles["ReportHeaderCell"]) for h in header]]
    for row in rows:
        data.append([
            _p(row["display_domain"], styles["ReportBody"]),
            _p(row["display_bank"], styles["ReportBody"]),
            _p(str(row["empty_oracle_count"]), styles["ReportBody"]),
            _p(str(row["total_menus"]), styles["ReportBody"]),
            _p(row["display_share"], styles["ReportBody"]),
            _p(row["display_required"], styles["ReportBody"]),
            _status_paragraph(row["status"], styles["ReportBody"]),
        ])
    col_widths = [w * _CONTENT_WIDTH for w in (0.16, 0.20, 0.15, 0.14, 0.13, 0.13, 0.09)]
    table = Table(data, colWidths=col_widths, repeatRows=1)
    table.setStyle(_table_style(rows, len(header)))
    return table


def _meta_table(rows: list[tuple[str, str, bool]], styles) -> Table:
    """rows: (label, value, monospace)."""
    data = [
        [_p(label, styles["ReportBodyBold"]), _p(value, styles["ReportMono"] if mono else styles["ReportBody"])]
        for label, value, mono in rows
    ]
    table = Table(data, colWidths=[1.7 * inch, _CONTENT_WIDTH - 1.7 * inch])
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, GRID_COLOR),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (0, -1), LABEL_BG),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def _overall_banner(valid: bool, headline: str, message: str, styles) -> Table:
    color = colors.HexColor("#1a7a3c") if valid else colors.HexColor("#b3261e")
    label = "OVERALL: PASS" if valid else "OVERALL: FAIL"
    symbol = STATUS_SYMBOL["pass"] if valid else STATUS_SYMBOL["fail"]
    text = f'<font color="{color}"><b>{symbol} {label}</b></font> — {_escape(headline)}. {_escape(message)}'
    table = Table([[Paragraph(text, styles["ReportBody"])]], colWidths=[_CONTENT_WIDTH])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, -1), STATUS_BG["pass"] if valid else STATUS_BG["fail"]),
        ("BOX", (0, 0), (-1, -1), 0.6, color),
        ("LEFTPADDING", (0, 0), (-1, -1), 8), ("RIGHTPADDING", (0, 0), (-1, -1), 8),
        ("TOPPADDING", (0, 0), (-1, -1), 6), ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]))
    return table


def _page_decorator(footer_left: str):
    def _draw(canvas, doc):
        canvas.saveState()
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#555555"))
        canvas.drawString(MARGIN, 0.4 * inch, footer_left)
        canvas.drawRightString(PAGE_SIZE[0] - MARGIN, 0.4 * inch, f"Page {canvas.getPageNumber()}")
        canvas.restoreState()
    return _draw


def _needs_attention_block(needs_attention: list[dict], styles) -> list:
    if not needs_attention:
        return []
    story = [Paragraph("Needs attention", styles["SectionHeading"])]
    for c in needs_attention:
        symbol = STATUS_SYMBOL.get(c["status"], "?")
        label = STATUS_TEXT.get(c["status"], c["status"].upper())
        header_bits = [b for b in (c.get("display_domain_bank"), c.get("display_requirement", c["requirement"])) if b and b != "—"]
        header_text = " — ".join(header_bits) if header_bits else c.get("display_requirement", c["requirement"])
        story.append(Paragraph(f"<b>{symbol} {label}</b> &nbsp; {_escape(header_text)}", styles["ReportBodyBold"]))
        story.append(Paragraph(
            f"Actual: {_escape(c.get('display_actual', c['actual']))} &nbsp;|&nbsp; "
            f"Required: {_escape(c.get('display_target', c['target']))}",
            styles["ReportBody"],
        ))
        story.append(Paragraph(_escape(c.get("display_explanation", c["explanation"])), styles["ReportBody"]))
        story.append(Spacer(1, 6))
    return story


def _grouped_sections_story(sections: list[dict], styles, heading: str) -> list:
    """Shared 'grouped checklist' rendering used by every pre-generation
    PDF variant (draft, saved-at-generation-time artifact, and the
    detailed checklist appended to the selected-run identity report) --
    one section heading per group, its own checks table, in declaration
    order. Never recomputes anything; purely lays out an already-grouped
    `sections` list (see rulereveal.validation_report._group_checks).
    """
    story = [Paragraph(heading, styles["SectionHeading"])]
    for section in sections:
        title = section["title"]
        counts = section["counts"]
        status_note = "all passing" if section["all_pass"] else f"{counts['failed']} failed, {counts['warned']} warned"
        story.append(Paragraph(f"{title} ({status_note})", styles["SubHeading"]))
        story.append(_checks_table(section["checks"], styles, show_domain_bank=False))
        story.append(Spacer(1, 6))
    return story


def render_pregeneration_pdf(validation: dict, seed: int, generated_at: str | None = None) -> bytes:
    """Render the *draft* pre-generation validation PDF from
    validate_generation_config's exact output for a proposed seed, checked
    against the repository's current configuration. Never recomputes a
    check -- purely lays out
    rulereveal.validation_report.build_pregeneration_report(validation).

    This is always a draft/proposed-run check, never the official report
    for an existing, selected run (see
    rulereveal.pdf_report.render_run_pregeneration_identity_pdf and
    rulereveal.server's /api/runs/{run_id}/pre-generation-validation/pdf
    for that) -- the title, filename, and an explicit statement below all
    say so, so this PDF can never be mistaken for authoritative evidence
    about an already-generated run.
    """
    report = build_pregeneration_report(validation)
    styles = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=PAGE_SIZE, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
        title="Draft Pre-generation Validation Report (Proposed Seed)",
    )
    timestamp = generated_at or datetime.now(timezone.utc).isoformat()

    story = [
        Paragraph("RuleReveal Menus", styles["Title"]),
        Paragraph("Draft Pre-generation Validation Report", styles["Heading2"]),
        Paragraph(f"Proposed seed {seed} -- not the validation report for any selected existing run.", styles["ReportBodyBold"]),
        Spacer(1, 8),
        _meta_table([
            ("Generated", timestamp, False),
            ("Proposed seed", str(seed), False),
            ("Predicted proposed run ID", report["predicted_run_id"] or "—", True),
            ("Current generator configuration hash", report["configuration_hash"] or "—", True),
            ("Generator version", GENERATOR_VERSION, False),
            ("Schema version", str(RUN_SCHEMA_VERSION), False),
        ], styles),
        Spacer(1, 6),
        Paragraph(
            "This is a proposed-run check. It is not the validation report for the selected existing run. "
            "It evaluates only the seed and repository configuration entered above at the moment this PDF "
            "was generated; it never reads or represents an already-published run's saved manifest.",
            styles["ReportBodyBold"],
        ),
        Spacer(1, 6),
        _overall_banner(report["summary"]["valid"], report["summary"]["headline"], report["summary"]["message"], styles),
        Spacer(1, 4),
        Paragraph(
            f"Passed: {report['summary']['passed']} &nbsp;|&nbsp; "
            f"Warned: {report['summary']['warned']} &nbsp;|&nbsp; "
            f"Failed: {report['summary']['failed']} &nbsp;|&nbsp; "
            f"Total: {report['summary']['total']}",
            styles["ReportBody"],
        ),
    ]

    existing_run = report["existing_run"]
    if existing_run and existing_run.get("status") != "none":
        story.append(Spacer(1, 6))
        story.append(Paragraph("Existing-run status", styles["SubHeading"]))
        story.append(Paragraph(
            f"Status: <b>{_escape(existing_run.get('status'))}</b> — {_escape(existing_run.get('explanation', ''))}",
            styles["ReportBody"],
        ))

    story.extend(_needs_attention_block(report["needs_attention"], styles))
    story.extend(_grouped_sections_story(report["sections"], styles, "Validation checklist, grouped"))

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "Pre-generation validation confirms the configuration itself is internally consistent -- "
        "parses, has valid types and ranges, and matches the confirmed bank-size and parity rules. "
        "It cannot guarantee empirical, stochastic properties of the menus that configuration would "
        "produce (such as oracle-tie balance or the largest oracle-action-size share) -- those can "
        "only be checked after generation; see the post-generation validation report.",
        styles["ReportBody"],
    ))

    doc.build(story, onFirstPage=_page_decorator("RuleReveal Menus — Pre-generation Validation"),
              onLaterPages=_page_decorator("RuleReveal Menus — Pre-generation Validation"))
    return buf.getvalue()


def render_saved_pregeneration_validation_pdf(validation: dict, seed: int, run_id: str, generated_at: str | None = None) -> bytes:
    """Render the pre-generation validation PDF *saved as an immutable
    artifact* inside a run directory at generation time (see
    rulereveal.generation_runner._generate_and_publish_run) --
    pre_generation_validation.pdf.

    Unlike render_pregeneration_pdf (the Generate tab's *draft* check for
    a not-yet-generated proposed seed, which explicitly disclaims "not the
    validation report for the selected existing run"), this PDF *is*
    already tied to a specific, real run_id at the moment it's rendered --
    it is generation's own historical record of the exact detailed
    checklist that passed right before this run's menus were written, and
    is never regenerated or recomputed afterward. `validation` must be
    validate_generation_config's exact output computed during this same
    generation call -- never recomputes a check.
    """
    report = build_pregeneration_report(validation)
    styles = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=PAGE_SIZE, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
        title="Pre-generation Validation Report — Recorded at Generation Time",
    )
    timestamp = generated_at or datetime.now(timezone.utc).isoformat()

    story = [
        Paragraph("RuleReveal Menus", styles["Title"]),
        Paragraph("Pre-generation Validation Report — Recorded at Generation Time", styles["Heading2"]),
        Paragraph(
            f"Saved for run {run_id}. This report reflects the exact configuration used to generate this "
            "run, captured at generation time -- it is stored as an immutable artifact and is never "
            "regenerated from a possibly-changed repository configuration.",
            styles["ReportBodyBold"],
        ),
        Spacer(1, 8),
        _meta_table([
            ("Recorded at generation time", timestamp, False),
            ("Run ID", run_id, True),
            ("Menu-generation seed", str(seed), False),
            ("Configuration hash", report["configuration_hash"] or "—", True),
            ("Generator version", GENERATOR_VERSION, False),
            ("Schema version", str(RUN_SCHEMA_VERSION), False),
        ], styles),
        Spacer(1, 10),
        _overall_banner(report["summary"]["valid"], report["summary"]["headline"], report["summary"]["message"], styles),
        Spacer(1, 4),
        Paragraph(
            f"Passed: {report['summary']['passed']} &nbsp;|&nbsp; "
            f"Warned: {report['summary']['warned']} &nbsp;|&nbsp; "
            f"Failed: {report['summary']['failed']} &nbsp;|&nbsp; "
            f"Total: {report['summary']['total']}",
            styles["ReportBody"],
        ),
    ]

    story.extend(_needs_attention_block(report["needs_attention"], styles))
    story.extend(_grouped_sections_story(report["sections"], styles, "Validation checklist, grouped"))

    story.append(Spacer(1, 10))
    story.append(Paragraph(
        "This is the detailed configuration checklist recorded when this run was generated -- see "
        "resolved_generation_config.json and pre_generation_validation.json in this run's own directory for "
        "the same content in machine-readable form. manifest.json records each file's SHA-256 checksum; the "
        "selected-run pre-generation report re-verifies these before ever presenting this checklist again.",
        styles["ReportBody"],
    ))

    doc.build(story, onFirstPage=_page_decorator("RuleReveal Menus — Pre-generation Validation (Recorded)"),
              onLaterPages=_page_decorator("RuleReveal Menus — Pre-generation Validation (Recorded)"))
    return buf.getvalue()


def render_run_pregeneration_identity_pdf(identity_result: dict, generated_at: str | None = None) -> bytes:
    """Render the *official*, selected-run-scoped pre-generation identity
    PDF from evaluate_run_pregeneration_identity's exact output. Never
    recomputes a check -- purely lays out
    rulereveal.validation_report.build_run_pregeneration_identity_report(identity_result).

    Unlike render_pregeneration_pdf (a draft check for a proposed seed
    against the repository's *current* configuration), every value here
    comes from one already-published run's own saved manifest.json --
    seed, run ID, configuration hash, generator/schema version, and run
    status never vary with the Generate tab's seed input or any other
    mutable UI state.
    """
    report = build_run_pregeneration_identity_report(identity_result)
    styles = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=PAGE_SIZE, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
        title="Pre-generation Validation Report — Selected Run",
    )
    timestamp = generated_at or datetime.now(timezone.utc).isoformat()

    story = [
        Paragraph("RuleReveal Menus", styles["Title"]),
        Paragraph("Pre-generation Validation Report — Selected Run", styles["Heading2"]),
        Paragraph("Official report for an already-published, selected run.", styles["ReportBodyBold"]),
        Spacer(1, 8),
        _meta_table([
            ("Report generated", timestamp, False),
            ("Run ID", report["run_id"] or "—", True),
            ("Menu-generation seed", str(report["root_seed"]) if report["root_seed"] is not None else "—", False),
            ("Configuration hash", report["full_config_hash"] or "—", True),
            ("Generator version", report["generator_version"] or "—", False),
            ("Schema version", str(report["run_schema_version"]) if report["run_schema_version"] is not None else "—", False),
            ("Run status", report["run_status"] or "—", False),
        ], styles),
        Spacer(1, 10),
        _overall_banner(report["summary"]["valid"], report["summary"]["headline"], report["summary"]["message"], styles),
        Spacer(1, 4),
        Paragraph(
            f"Passed: {report['summary']['passed']} &nbsp;|&nbsp; "
            f"Warned: {report['summary']['warned']} &nbsp;|&nbsp; "
            f"Failed: {report['summary']['failed']} &nbsp;|&nbsp; "
            f"Total: {report['summary']['total']}",
            styles["ReportBody"],
        ),
    ]

    story.extend(_needs_attention_block(report["needs_attention"], styles))

    story.append(Paragraph("Identity checks", styles["SectionHeading"]))
    story.append(_checks_table(report["checks"], styles, show_domain_bank=False))

    detailed_report = report.get("detailed_report")
    if detailed_report is not None:
        story.append(Spacer(1, 10))
        story.append(Paragraph(
            "Detailed configuration checklist -- recorded at generation time", styles["SectionHeading"],
        ))
        story.append(Paragraph(
            "Loaded from this run's own saved pre_generation_validation.json, checksum-verified above -- the "
            "exact detailed checklist produced when this run was generated. Never recomputed against the "
            "current repository configuration.",
            styles["ReportBody"],
        ))
        story.append(_overall_banner(
            detailed_report["summary"]["valid"], detailed_report["summary"]["headline"],
            detailed_report["summary"]["message"], styles,
        ))
        story.extend(_grouped_sections_story(detailed_report["sections"], styles, "Validation checklist, grouped"))
    else:
        story.append(Spacer(1, 10))
        story.append(Paragraph(
            "This report is derived exclusively from this run's own saved manifest.json and (if recorded and "
            "checksum-verified) its saved pre-generation validation artifacts -- never the Generate tab's "
            "seed input, any other query parameter, or the repository's current configuration files. A "
            "detailed configuration checklist (ranges, parity, thresholds, coefficients) is not available "
            "for this run -- see the \"Detailed configuration checklist\" / integrity row above for why, "
            "rather than this report silently substituting today's repository configuration.",
            styles["ReportBody"],
        ))

    doc.build(story, onFirstPage=_page_decorator("RuleReveal Menus — Pre-generation Validation (Selected Run)"),
              onLaterPages=_page_decorator("RuleReveal Menus — Pre-generation Validation (Selected Run)"))
    return buf.getvalue()


def render_postgeneration_pdf(
    result: dict, run_meta: dict, freeze_eligible: bool, custom_targets: dict | None = None,
    generated_at: str | None = None,
) -> bytes:
    """Render the post-generation validation PDF from evaluate_run_requirements's
    exact output. Never recomputes a check -- purely lays out
    rulereveal.validation_report.build_postgeneration_report(result, freeze_eligible).

    run_meta: {"run_id", "root_seed", "full_config_hash", "generator_version",
    "run_schema_version", "run_status"} -- identity/context fields the
    validator itself never returns (it deliberately never reads the
    manifest's cosmetic/identity fields beyond what it needs to validate).
    custom_targets: only the profile fields that differ from the confirmed
    defaults (see rulereveal.run_requirements.profile_differs_from_defaults),
    recorded here so a report produced under a customized evaluation
    profile is never mistaken for one produced under confirmed defaults.
    """
    report = build_postgeneration_report(result, freeze_eligible=freeze_eligible)
    styles = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=PAGE_SIZE, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
        title="Post-generation Validation Report",
    )
    timestamp = generated_at or datetime.now(timezone.utc).isoformat()

    story = [
        Paragraph("RuleReveal Menus", styles["Title"]),
        Paragraph("Post-generation Validation Report", styles["Heading2"]),
        Spacer(1, 8),
        _meta_table([
            ("Report generated", timestamp, False),
            ("Run ID", run_meta.get("run_id", "—"), True),
            ("Menu-generation seed", str(run_meta.get("root_seed", "—")), False),
            ("Configuration hash", run_meta.get("full_config_hash", "—"), True),
            ("Generator version", run_meta.get("generator_version", "—"), False),
            ("Schema version", str(run_meta.get("run_schema_version", "—")), False),
            ("Run status", run_meta.get("run_status", "—"), False),
        ], styles),
        Spacer(1, 10),
        _overall_banner(report["summary"]["valid"], report["summary"]["headline"],
                        "Active evaluation targets shown below.", styles),
        Spacer(1, 4),
        Paragraph(
            f"Passed: {report['summary']['passed']} &nbsp;|&nbsp; "
            f"Warned: {report['summary']['warned']} &nbsp;|&nbsp; "
            f"Failed: {report['summary']['failed']} &nbsp;|&nbsp; "
            f"Total: {report['summary']['total']}",
            styles["ReportBody"],
        ),
        Spacer(1, 4),
    ]

    freeze_color = "#1a7a3c" if freeze_eligible else "#b3261e"
    freeze_symbol = STATUS_SYMBOL["pass"] if freeze_eligible else STATUS_SYMBOL["fail"]
    story.append(Paragraph(
        f'<font color="{freeze_color}"><b>{freeze_symbol} {_escape(report["summary"]["freeze_message"])}</b></font> '
        "(freeze eligibility always uses the confirmed default targets, never a customized evaluation profile).",
        styles["ReportBody"],
    ))

    if custom_targets:
        story.append(Spacer(1, 6))
        story.append(Paragraph("Active evaluation targets (customized)", styles["SubHeading"]))
        story.append(Paragraph(
            "The checks and six-bank overview in this report were evaluated against these "
            "non-default targets. Freeze eligibility above is unaffected by them.",
            styles["ReportBody"],
        ))
        rows = [[Paragraph(_escape(k), styles["ReportBodyBold"]), Paragraph(_escape(v), styles["ReportBody"])]
                for k, v in custom_targets.items()]
        custom_table = Table([[Paragraph("Target", styles["ReportHeaderCell"]), Paragraph("Custom value", styles["ReportHeaderCell"])]] + rows,
                              colWidths=[_CONTENT_WIDTH * 0.6, _CONTENT_WIDTH * 0.4])
        custom_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("GRID", (0, 0), (-1, -1), 0.4, GRID_COLOR),
            ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ]))
        story.append(custom_table)
    else:
        story.append(Spacer(1, 4))
        story.append(Paragraph("Active evaluation targets: confirmed defaults (no overrides applied).", styles["ReportBody"]))

    story.extend(_needs_attention_block(report["needs_attention"], styles))

    story.append(Paragraph("Six-bank overview", styles["SectionHeading"]))
    overview_header = ["Domain", "Bank", "Menu count", "Feasible-action min.", "Utility range min.", "Largest oracle-size share", "Status"]
    overview_rows = [[Paragraph(h, styles["ReportHeaderCell"]) for h in overview_header]]
    for row in report["six_bank_overview"]:
        overview_rows.append([
            _p(row["display_domain"], styles["ReportBody"]), _p(row["display_bank"], styles["ReportBody"]),
            _p(row["display_menu_count"], styles["ReportBody"]), _p(row["feasible_action_minimum"], styles["ReportBody"]),
            _p(row["utility_range_minimum"], styles["ReportBody"]), _p(row["largest_oracle_size_share"], styles["ReportBody"]),
            _status_paragraph(row["status"], styles["ReportBody"]),
        ])
    overview_widths = [w * _CONTENT_WIDTH for w in (0.15, 0.19, 0.13, 0.16, 0.16, 0.13, 0.08)]
    overview_table = Table(overview_rows, colWidths=overview_widths, repeatRows=1)
    overview_table.setStyle(_table_style(report["six_bank_overview"], len(overview_header)))
    story.append(overview_table)

    story.append(Paragraph("Oracle action-size balance", styles["SectionHeading"]))
    story.append(Paragraph(
        "Largest single oracle-action-size share of accepted menus, compared across all six banks -- "
        "a strict confirmed target (not merely advisory): a bank exceeding it does not qualify for freezing.",
        styles["ReportBody"],
    ))
    story.append(_checks_table(report["oracle_size_comparison"], styles, show_domain_bank=True))

    story.append(Paragraph("Paired deployment shift", styles["SectionHeading"]))
    story.append(Paragraph(
        "Empirical, post-generation-only checks (never guaranteed by configuration alone): the "
        "Paired oracle-action change rate (confirmed target 35%-75%) and the "
        "Paired oracle-size change rate (confirmed target 20%-65%), compared by base_menu_id.",
        styles["ReportBody"],
    ))
    story.append(_paired_deployment_shift_pdf_table(report["paired_deployment_shift"], styles))

    story.append(Paragraph("Empty-oracle share", styles["SectionHeading"]))
    story.append(Paragraph(
        "Empirical, post-generation-only check: the share of menus in each of the six banks whose canonical "
        "oracle action is exactly the domain's empty-action sentinel (subset:EMPTY / schedule:EMPTY, never "
        "inferred from a blank or malformed cell). Confirmed target: <= 10% per bank.",
        styles["ReportBody"],
    ))
    story.append(_empty_oracle_share_pdf_table(report["empty_oracle_share"], styles))

    story.append(Paragraph("Detailed checks, grouped", styles["SectionHeading"]))
    for section in report["sections"]:
        title = section["title"]
        counts = section["counts"]
        status_note = "all passing" if section["all_pass"] else f"{counts['failed']} failed, {counts['warned']} warned"
        story.append(Paragraph(f"{title} ({status_note})", styles["SubHeading"]))
        story.append(_checks_table(section["checks"], styles, show_domain_bank=True))
        story.append(Spacer(1, 6))

    doc.build(story, onFirstPage=_page_decorator("RuleReveal Menus — Post-generation Validation"),
               onLaterPages=_page_decorator("RuleReveal Menus — Post-generation Validation"))
    return buf.getvalue()
