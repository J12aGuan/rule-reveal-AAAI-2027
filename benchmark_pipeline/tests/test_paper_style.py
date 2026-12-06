"""Tests for rulereveal.paper_style: the centralized semantic
color/marker/label mappings and the measured AAAI-27 page dimensions every
figure is sized against.
"""

from __future__ import annotations

import pytest

from rulereveal import paper_style


def test_named_style_resolves_method_color_by_name_not_dict_position():
    # RuleReveal must be primary blue regardless of what index it happens
    # to land at in a caller's (possibly alphabetically sorted) series
    # dict -- the whole point of a NAMED lookup over a positional one.
    assert paper_style.named_style("rulereveal_direct", index=5)["color"] == "#0072B2"
    assert paper_style.named_style("unweighted_disagreement", index=0)["color"] == "#D55E00"
    assert paper_style.named_style("random", index=2)["color"] == "#7A7A7A"


def test_named_style_resolves_domain_colors():
    assert paper_style.named_style("scheduling", index=3)["color"] == paper_style.DOMAIN_COLORS["scheduling"]
    assert paper_style.named_style("subset", index=0)["color"] == paper_style.DOMAIN_COLORS["subset"]
    assert paper_style.DOMAIN_COLORS["scheduling"] != paper_style.DOMAIN_COLORS["subset"]


def test_named_style_falls_back_to_positional_palette_for_unknown_names():
    # A composite key like "subset: deployed_algorithm" is not itself a
    # recognized method or domain name -- it must still get SOME
    # deterministic style rather than raising.
    style = paper_style.named_style("subset: deployed_algorithm", index=1)
    assert style["color"] == paper_style.SERIES_COLORS[1 % len(paper_style.SERIES_COLORS)]


def test_display_label_maps_internal_identifiers_to_human_readable_text():
    assert paper_style.display_label("rulereveal_direct") == "RuleReveal"
    assert paper_style.display_label("unweighted_disagreement") == "Unweighted disagreement"
    assert paper_style.display_label("deployed_algorithm") == "Deployed algorithm"
    assert paper_style.display_label("llm") == "LLM"
    # Anything not in the semantic maps falls back to the identifier
    # itself, never raising and never fabricating a label.
    assert paper_style.display_label("some_unmapped_id") == "some_unmapped_id"


def test_method_domain_population_maps_have_no_overlapping_keys():
    # A name landing in two maps at once would be ambiguous about which
    # color wins; the maps model disjoint concepts (algorithm choice,
    # evaluation domain, external population) and must stay disjoint.
    assert not (set(paper_style.METHOD_COLORS) & set(paper_style.DOMAIN_COLORS))


def test_sparse_markevery_thins_only_above_the_target_count():
    assert paper_style.sparse_markevery(5, target_markers=7) is None
    assert paper_style.sparse_markevery(7, target_markers=7) is None
    assert paper_style.sparse_markevery(20, target_markers=7) == round(20 / 7)
    assert paper_style.sparse_markevery(1, target_markers=7) is None


def test_aaai_dimensions_match_pdflatex_measured_values():
    # Measured by compiling the OFFICIAL AAAI-27 Author Kit's own
    # aaai2027.sty preamble (real \maketitle, real TeX Gyre Termes fonts)
    # with actual pdfTeX and reading back \the\textwidth /
    # \the\columnwidth / \the\linewidth, converted at 72.27 TeX points per
    # inch (not 72 -- the "big point"/PostScript conversion is a different
    # unit). This is not a guess and not carried over from an older AAAI
    # year's template.
    measured_textwidth_pt = 505.89
    measured_columnwidth_pt = 239.39438
    assert paper_style.AAAI_TEXTWIDTH_IN == pytest.approx(measured_textwidth_pt / 72.27, abs=1e-3)
    assert paper_style.AAAI_COLUMNWIDTH_IN == pytest.approx(measured_columnwidth_pt / 72.27, abs=1e-3)
    # \linewidth == \columnwidth in the twocolumn body (no minipage nesting).
    assert paper_style.AAAI_LINEWIDTH_IN == paper_style.AAAI_COLUMNWIDTH_IN
    # A standalone panel and a multi-panel figure must each be sized so a
    # 1- or 3-panel row lands at (approximately) real AAAI widths, not an
    # arbitrary round number.
    assert paper_style.PANEL_WIDTH_IN == paper_style.AAAI_COLUMNWIDTH_IN
    assert paper_style.PANEL_WIDTH_IN_MULTI * 3 == pytest.approx(paper_style.AAAI_TEXTWIDTH_IN)


def test_paper_rc_uses_frameless_legends_and_faint_solid_grid():
    rc = paper_style.paper_rc()
    assert rc["legend.frameon"] is False
    assert rc["grid.linestyle"] == "-"  # never the old prominent dotted grid
    assert rc["pdf.fonttype"] == 42
    assert rc["svg.fonttype"] == "none"
