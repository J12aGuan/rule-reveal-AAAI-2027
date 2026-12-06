"""PNG companions for the paper bundles' rendered tables.

Charts no longer pass through this module. They are drawn by matplotlib in
rendering.py, which writes SVG, PNG and PDF directly from one in-memory
figure (see rendering.RenderedFigure). The hand-rolled SVG-to-Pillow
rasterizer that used to live here is gone: it re-parsed rendering.py's own
generated SVG and redrew it, and that second, independent implementation
is where rotated category labels ended up mirrored into the plot area --
correct in the SVG, wrong in the PNG that readers actually looked at. Two
renderers for one figure can always disagree; one cannot.

Tables are still rendered here, directly from the same header/row data
render_table_html receives -- never by parsing that HTML back out -- but
now drawn with matplotlib so their type matches the figures exactly, and
styled to the same booktabs conventions: no vertical rules, no shaded
header fill, three horizontal rules only.
"""

from __future__ import annotations

import textwrap
from typing import Any

from rulereveal import paper_style

# Longest header line, in characters, before it is wrapped onto another
# line. Unwrapped, one long header ("Exact-solver mismatches (exhaustive
# vs. branch-and-bound)") sets its whole column's width and stretched
# Table 1 to roughly 16 inches -- far past any page, so it could only be
# placed by shrinking it until the numbers were unreadable. Wrapping the
# header instead costs a little height and keeps the table near text width.
_HEADER_WRAP_CHARS = 18

# Point sizes for tables. Slightly smaller than the figure base size
# because a table carries many more glyphs per inch than a chart does.
_TABLE_FONT_SIZE = 7.0
_TABLE_TITLE_SIZE = 8.5

# Layout constants, in inches.
_ROW_HEIGHT_IN = 0.20
_COL_PAD_IN = 0.12
_TITLE_GAP_IN = 0.30


def _text_width_in(text: str, font_size: float) -> float:
    """Approximate rendered width of `text`. An average-glyph estimate is
    enough here because it is only used to allocate column widths, and it
    is applied identically to every cell in a column."""
    return len(str(text)) * font_size * 0.58 / 72.0


def _build_table_figure(headers: list[str], rows: list[list[Any]], *, title: str):
    """Build (but do not save or close) the same booktabs-styled table
    figure both render_table_to_png_bytes and render_table_companions draw
    from -- one figure-construction implementation, never two that could
    silently drift apart on layout."""
    import matplotlib.pyplot as plt

    str_rows = [[str(v) for v in row] for row in rows]
    wrapped_headers = [textwrap.wrap(str(h), _HEADER_WRAP_CHARS) or [""] for h in headers]
    str_headers = ["\n".join(lines) for lines in wrapped_headers]
    header_lines = max(len(lines) for lines in wrapped_headers)
    header_height = _ROW_HEIGHT_IN * header_lines

    col_widths = [
        max(
            [_text_width_in(line, _TABLE_FONT_SIZE) for line in wrapped_headers[c]]
            + [_text_width_in(r[c], _TABLE_FONT_SIZE) for r in str_rows if c < len(r)]
        )
        + 2 * _COL_PAD_IN
        for c in range(len(wrapped_headers))
    ]
    total_w = sum(col_widths)
    total_h = _TITLE_GAP_IN + header_height + _ROW_HEIGHT_IN * len(str_rows) + 0.12

    def _is_numeric_column(index: int) -> bool:
        """Numbers right-align so their digits line up; text left-aligns.
        Decided per column from the body values rather than by position,
        since a table can carry several leading text columns (Table 2 has
        both a domain and a population column)."""
        values = [r[index] for r in str_rows if index < len(r) and r[index] not in ("", "None")]
        if not values:
            return False
        for value in values:
            try:
                float(value)
            except ValueError:
                return False
        return True

    numeric_columns = [_is_numeric_column(c) for c in range(len(col_widths))]

    with plt.rc_context(paper_style.paper_rc()):
        fig = plt.figure(figsize=(max(total_w, 1.0), max(total_h, 0.6)))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_axis_off()
        ax.set_xlim(0, total_w)
        ax.set_ylim(0, total_h)

        y_title = total_h - 0.12
        ax.text(0, y_title, title, fontsize=_TABLE_TITLE_SIZE, fontweight="bold", va="top", ha="left")

        header_top = total_h - _TITLE_GAP_IN
        # Three rules, no verticals, no fill -- booktabs.
        ax.plot([0, total_w], [header_top, header_top], color="#111111", linewidth=1.0)
        header_bottom = header_top - header_height
        ax.plot([0, total_w], [header_bottom, header_bottom], color="#111111", linewidth=0.5)
        body_bottom = header_bottom - _ROW_HEIGHT_IN * len(str_rows)
        ax.plot([0, total_w], [body_bottom, body_bottom], color="#111111", linewidth=1.0)

        def draw_row(values: list[str], y_center: float, weight: str, va: str = "center") -> None:
            x = 0.0
            for index, value in enumerate(values):
                width = col_widths[index]
                if numeric_columns[index]:
                    ax.text(x + width - _COL_PAD_IN, y_center, value, fontsize=_TABLE_FONT_SIZE,
                            fontweight=weight, va=va, ha="right", linespacing=1.25)
                else:
                    ax.text(x + _COL_PAD_IN, y_center, value, fontsize=_TABLE_FONT_SIZE,
                            fontweight=weight, va=va, ha="left", linespacing=1.25)
                x += width

        # Headers are bottom-aligned so that wrapped headers of differing
        # line counts all sit on the rule above the body, rather than
        # floating at different heights.
        draw_row(str_headers, header_bottom + _ROW_HEIGHT_IN * 0.35, "bold", va="bottom")
        for index, row in enumerate(str_rows):
            draw_row(row, header_bottom - _ROW_HEIGHT_IN * (index + 0.5), "normal")

        return fig


def render_table_to_png_bytes(headers: list[str], rows: list[list[Any]], *, title: str, scale: int = 1) -> bytes:
    """Render one table to PNG, booktabs-styled to match the figures.

    `scale` is accepted for backward compatibility with the previous
    supersampling renderer and is ignored: output resolution now comes
    from the shared savefig DPI, so tables and figures land at the same
    resolution instead of the table being an odd size out.
    """
    import matplotlib.pyplot as plt

    with plt.rc_context(paper_style.paper_rc()):
        fig = _build_table_figure(headers, rows, title=title)
        try:
            return paper_style.save_figure(fig, "png")
        finally:
            plt.close(fig)


def render_table_companions(headers: list[str], rows: list[list[Any]], *, title: str) -> tuple[bytes, bytes, bytes]:
    """Render one table to (png, pdf, svg) -- the vector PDF/SVG plus
    300-DPI PNG companions Work Packet J9 requires for every final table,
    from the SAME in-memory figure so all three formats are guaranteed to
    show identical content (mirroring rendering._finish's convention for
    charts)."""
    import matplotlib.pyplot as plt

    with plt.rc_context(paper_style.paper_rc()):
        fig = _build_table_figure(headers, rows, title=title)
        try:
            png = paper_style.save_figure_keep_open(fig, "png")
            pdf = paper_style.save_figure_keep_open(fig, "pdf")
            svg = paper_style.save_figure_keep_open(fig, "svg")
            return png, pdf, svg
        finally:
            plt.close(fig)
