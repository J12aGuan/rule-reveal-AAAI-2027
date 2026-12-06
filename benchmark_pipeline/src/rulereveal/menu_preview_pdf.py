"""Deterministic, server-side PDF export for menu-bank previews.

Browser-native print-to-PDF (`window.print()` against the HTML rendered by
rulereveal.visualization) cannot guarantee an exact page count or that
every displayed menu survives pagination. Traced root cause: the preview
CSS forces one menu per printed page (`break-before: page` on every
`.menu-card` after the first, `break-inside: avoid` on the card itself) --
correct as authored, but some browsers compute the print footer's
"Page X of Y" and the actual emitted page set in separate passes, and can
silently drop the final forced page's content while the footer still
reports the originally-estimated Y. Observed concretely: a five-menu
scheduling preview whose print footer claimed "Page 5 of 6" while the
saved PDF actually had five pages, with the fifth menu (matched/shifted
`...-000005`) entirely absent -- the live HTML preview itself always
contained all five menus; only the browser's print/PDF pass lost the
last one.

This module sidesteps browser pagination entirely: it builds the PDF
directly with reportlab, one page per menu via an explicit PageBreak
flowable (never a CSS-estimated break), with a real page-number footer
computed from the actual rendered page count (see _NumberedCanvas) -- so
the reported total can never disagree with what was actually produced,
and no menu can ever be silently dropped.

Reads the exact same CSV columns and selects the exact same sample of
menus (first `menus_per_bank` by bank_menu_index) as
rulereveal.visualization's HTML preview, and reuses its pairing lookup
(rulereveal.visualization.pairing_info_for_menu) so the two exports never
disagree about which menus are shown or how pairing is described. Never
writes to disk and never touches configuration/validation/matrix/
RuleReveal logic -- purely a read-and-render operation over already-
published bank CSVs, mirroring generate_run_previews's read pattern.
"""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT
from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas as pdfcanvas
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from rulereveal.visualization import RunContext, SIBLING_BANK, pairing_info_for_menu

PAGE_SIZE = LETTER
MARGIN = 0.65 * inch
_CONTENT_WIDTH = PAGE_SIZE[0] - 2 * MARGIN

HEADER_BG = colors.HexColor("#243b53")
GRID_COLOR = colors.HexColor("#c7d0da")
LABEL_BG = colors.HexColor("#eef2f7")

SUBSET_ITEM_HEADERS = ["Item", "Reward", "Cost", "Risk", "Category"]
SUBSET_ITEM_FIELDS = ["item_id", "reward", "cost", "risk", "category"]
COMPLEMENTARITY_HEADERS = ["Item 1", "Item 2", "Bonus"]
COMPLEMENTARITY_FIELDS = ["item_id_1", "item_id_2", "bonus"]
SCHEDULING_JOB_HEADERS = ["Job", "Reward", "Processing time", "Setup family", "Deadline", "Lateness penalty"]
SCHEDULING_JOB_FIELDS = ["job_id", "reward", "processing_time", "setup_family", "deadline", "lateness_penalty"]


def _escape(value) -> str:
    return str(value).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _styles():
    ss = getSampleStyleSheet()
    ss.add(ParagraphStyle(name="PreviewBody", fontSize=9, leading=11.5, alignment=TA_LEFT))
    ss.add(ParagraphStyle(name="PreviewBodyBold", parent=ss["PreviewBody"], fontName="Helvetica-Bold"))
    ss.add(ParagraphStyle(name="PreviewHeaderCell", parent=ss["PreviewBody"], fontName="Helvetica-Bold", textColor=colors.white))
    ss.add(ParagraphStyle(name="PreviewSubtitle", parent=ss["Normal"], fontSize=10, textColor=colors.HexColor("#555555")))
    ss.add(ParagraphStyle(name="MenuHeading", parent=ss["Heading2"], spaceBefore=10, spaceAfter=4))
    return ss


def _p(value, style) -> Paragraph:
    return Paragraph(_escape(value), style)


def _meta_table(rows: list[tuple[str, str]], styles) -> Table:
    data = [[_p(label, styles["PreviewBodyBold"]), _p(value, styles["PreviewBody"])] for label, value in rows]
    table = Table(data, colWidths=[2.1 * inch, _CONTENT_WIDTH - 2.1 * inch])
    table.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, GRID_COLOR),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("BACKGROUND", (0, 0), (0, -1), LABEL_BG),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


def _data_table(headers: list[str], fields: list[str], rows: list[dict], styles) -> Table:
    data = [[Paragraph(h, styles["PreviewHeaderCell"]) for h in headers]]
    for row in rows:
        data.append([_p(row.get(f, ""), styles["PreviewBody"]) for f in fields])
    col_width = _CONTENT_WIDTH / len(headers)
    table = Table(data, colWidths=[col_width] * len(headers), repeatRows=1)
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HEADER_BG),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, GRID_COLOR),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7f9fb")]),
        ("LEFTPADDING", (0, 0), (-1, -1), 4), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 3), ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return table


class _NumberedCanvas(pdfcanvas.Canvas):
    """Draws an accurate "Page X of Y" footer by deferring Y until every
    page has actually been generated -- Y is always exactly the number of
    pages this document really produced, so the footer can never disagree
    with the PDF's actual page count (the bug this module exists to avoid).
    """

    def __init__(self, *args, **kwargs):
        pdfcanvas.Canvas.__init__(self, *args, **kwargs)
        self._saved_page_states: list[dict] = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_footer(total_pages)
            pdfcanvas.Canvas.showPage(self)
        pdfcanvas.Canvas.save(self)

    def _draw_footer(self, total_pages: int) -> None:
        self.setFont("Helvetica", 8)
        self.setFillColor(colors.HexColor("#555555"))
        self.drawRightString(PAGE_SIZE[0] - MARGIN, 0.4 * inch, f"Page {self._pageNumber} of {total_pages}")
        self.drawString(MARGIN, 0.4 * inch, "RuleReveal Menus -- menu-bank preview export")


def _menu_flowables(menu_row: dict, domain: str, bank: str, pairing: dict | None, styles) -> list:
    story = [Paragraph(_escape(menu_row["menu_id"]), styles["MenuHeading"])]

    meta_rows = [("Domain", domain), ("Bank", bank)]
    if pairing:
        meta_rows.extend([
            ("Base menu ID", pairing["base_menu_id"]),
            ("Paired sibling menu ID", pairing["sibling_menu_id"] or "(not available)"),
            ("Shift variable", pairing["shift_variable_label"]),
        ])
    if domain == "subset":
        meta_rows.extend([
            ("Capacity", menu_row.get("capacity")), ("Max selected items", menu_row.get("max_selected")),
            ("Risk coefficient", menu_row.get("risk_coefficient")),
            ("Category overlap penalty", menu_row.get("category_overlap_penalty")),
            ("Number of items", menu_row.get("num_items")), ("Number of categories", menu_row.get("num_categories")),
        ])
    else:
        meta_rows.extend([
            ("Time capacity", menu_row.get("time_capacity")), ("Max selected jobs", menu_row.get("max_selected_jobs")),
            ("Setup switch time", menu_row.get("setup_switch_time")),
            ("Setup switch penalty", menu_row.get("setup_switch_penalty")),
            ("Completion time coefficient", menu_row.get("completion_time_coefficient")),
            ("Number of jobs", menu_row.get("num_jobs")), ("Number of setup families", menu_row.get("num_setup_families")),
        ])
    story.append(_meta_table(meta_rows, styles))

    if pairing:
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            "Matched and shifted deployment menus are paired, not independent: this menu and "
            f"{_escape(pairing['sibling_menu_id'] or 'its sibling')} are the same shared deployment template, "
            f"differing only in {pairing['shift_variable_label'].lower()}.",
            styles["PreviewSubtitle"],
        ))

    story.append(Spacer(1, 6))
    if domain == "subset":
        story.append(_data_table(SUBSET_ITEM_HEADERS, SUBSET_ITEM_FIELDS, menu_row["item_rows"], styles))
        if menu_row["complementarities"]:
            story.append(Spacer(1, 6))
            story.append(_data_table(COMPLEMENTARITY_HEADERS, COMPLEMENTARITY_FIELDS, menu_row["complementarities"], styles))
        else:
            story.append(Paragraph("No complementarity pairs.", styles["PreviewBody"]))
    else:
        story.append(_data_table(SCHEDULING_JOB_HEADERS, SCHEDULING_JOB_FIELDS, menu_row["jobs"], styles))

    return story


def render_bank_preview_pdf(
    run_dir: Path, bank: str, domain: str, menus_per_bank: int, run_context: RunContext, title: str, subtitle: str,
) -> bytes:
    """Render exactly `min(menus_per_bank, total menus in this bank)` pages,
    one per menu, deterministically -- no browser or CSS pagination
    involved. Never writes to disk; returns raw PDF bytes.
    """
    bank_dir = Path(run_dir) / bank / domain
    menus_df = pd.read_csv(bank_dir / "menus.csv")

    sibling_menus_df = None
    if bank in SIBLING_BANK:
        sibling_path = Path(run_dir) / SIBLING_BANK[bank] / domain / "menus.csv"
        if sibling_path.exists():
            sibling_menus_df = pd.read_csv(sibling_path)

    sample_ids = menus_df.sort_values("bank_menu_index")["menu_id"].head(menus_per_bank).tolist()

    menus: list[dict] = []
    if domain == "subset":
        items_df = pd.read_csv(bank_dir / "items.csv")
        comps_path = bank_dir / "complementarities.csv"
        comps_df = pd.read_csv(comps_path) if comps_path.exists() else pd.DataFrame(
            columns=["menu_id", "item_id_1", "item_id_2", "bonus"]
        )
        for menu_id in sample_ids:
            menu_row = menus_df[menus_df["menu_id"] == menu_id].iloc[0].to_dict()
            menu_row["item_rows"] = items_df[items_df["menu_id"] == menu_id].sort_values("item_index").to_dict("records")
            menu_row["complementarities"] = comps_df[comps_df["menu_id"] == menu_id].to_dict("records")
            menus.append(menu_row)
    else:
        jobs_df = pd.read_csv(bank_dir / "jobs.csv")
        for menu_id in sample_ids:
            menu_row = menus_df[menus_df["menu_id"] == menu_id].iloc[0].to_dict()
            menu_row["jobs"] = jobs_df[jobs_df["menu_id"] == menu_id].sort_values("job_index").to_dict("records")
            menus.append(menu_row)

    styles = _styles()
    buf = io.BytesIO()
    doc = SimpleDocTemplate(
        buf, pagesize=PAGE_SIZE, leftMargin=MARGIN, rightMargin=MARGIN, topMargin=MARGIN, bottomMargin=MARGIN,
        title=title,
    )

    # Title/run-summary shares the first page with menu 1 -- never a
    # separate, nearly-blank title page.
    story = [
        Paragraph(title, styles["Title"]),
        Paragraph(subtitle, styles["PreviewSubtitle"]),
        Spacer(1, 6),
        _meta_table([
            ("Run ID", run_context.run_id), ("Root seed", str(run_context.root_seed)),
            ("Short config hash", run_context.short_config_hash), ("Bank", bank), ("Domain", domain),
            ("Displayed menus", str(len(sample_ids))), ("Total menus in bank", str(len(menus_df))),
        ], styles),
        Spacer(1, 10),
    ]

    for i, menu_row in enumerate(menus):
        if i > 0:
            story.append(PageBreak())
        pairing = pairing_info_for_menu(menu_row, bank, domain, sibling_menus_df)
        story.extend(_menu_flowables(menu_row, domain, bank, pairing, styles))

    doc.build(story, canvasmaker=_NumberedCanvas)
    return buf.getvalue()
