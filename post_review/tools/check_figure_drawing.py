"""Check that a figure PDF draws exactly the values of the source-data files.

usage: check_figure_drawing.py fig1 <fig_efficiency.pdf> <fig_efficiency_source_data.json>
       check_figure_drawing.py fig2 <fig_outoflibrary.pdf> <fig_outoflibrary_source_data.json>

The PDF may be the submitted pipeline's drawing or the print-size redraw: the check reads the
vector paths, not the appearance. For every line series the map from data to page coordinates
is fixed from two points of ONE series of the panel, and then every data point of EVERY series
of that panel must lie on the corresponding drawn line (distance in PDF points is reported).
For Figure 2 panel (a) the ends of the mean +/- SE bars are fitted to the source values by one
straight-line map per domain column, the bubble centres are read back through that map and
compared with the observed novelty values, and bubble area is checked to grow linearly with
the count. Needs PyMuPDF, and a PDF whose text is still text for the check of the printed counts.
"""
import collections
import io
import json
import math
import sys

import pymupdf

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
kind, pdf_path, json_path = sys.argv[1:4]
page = pymupdf.open(pdf_path)[0]
data = json.load(open(json_path, encoding='utf-8'))
drawings = page.get_drawings()


def hue(c):
    if c is None:
        return None
    r, g, b = c[:3]
    if abs(r - g) < 0.04 and abs(g - b) < 0.04:
        return 'grey'
    return 'blue' if b > r else 'orange'


def polylines():
    out = []
    for d in drawings:
        items = d['items']
        if not items or any(it[0] != 'l' for it in items) or d.get('color') is None or 's' not in d['type']:
            continue
        pts = [items[0][1]] + [it[2] for it in items]
        pts = [(p.x, p.y) for p in pts]
        dashed = bool(d.get('dashes')) and d['dashes'].strip() not in ('[] 0', '')
        out.append({'pts': pts, 'hue': hue(d['color']), 'dashes': d.get('dashes', ''), 'dashed': dashed,
                    'width': d.get('width') or 0.0, 'rect': d['rect']})
    return out


def dist_to_polyline(p, pts):
    best = 1e9
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 == 0 else max(0.0, min(1.0, ((p[0] - x0) * dx + (p[1] - y0) * dy) / L2))
        best = min(best, math.hypot(p[0] - (x0 + t * dx), p[1] - (y0 + t * dy)))
    return best


def two_point_map(u0, p0, u1, p1):
    b = (p1 - p0) / (u1 - u0)
    return lambda u: p0 + b * (u - u0)


def lsq(us, ps):
    n = len(us)
    mu, mp = sum(us) / n, sum(ps) / n
    b = sum((u - mu) * (p - mp) for u, p in zip(us, ps)) / sum((u - mu) ** 2 for u in us)
    a = mp - b * mu
    return a, b, max(abs(a + b * u - p) for u, p in zip(us, ps))


def band_vertices(h):
    """Vertices of the lightly filled polygons of one hue (the standard-error shading)."""
    out = []
    for d in drawings:
        if d.get('fill') is None or hue(d['fill']) != h or (d.get('fill_opacity') or 1.0) > 0.5:
            continue
        if any(it[0] != 'l' for it in d['items']) or d['rect'].width < 30:
            continue
        for it in d['items']:
            out += [(it[1].x, it[1].y), (it[2].x, it[2].y)]
    return out


def band_check(expected, vertices):
    return max(min(math.hypot(e[0] - v[0], e[1] - v[1]) for v in vertices) for e in expected)


lines = polylines()
ok = True

if kind == 'fig1':
    rows = data['figure1_ambiguity_rows']
    series = [l for l in lines if l['hue'] in ('blue', 'orange', 'grey') and l['width'] > 1.0
              and l['rect'].width > 60 and l['rect'].height > 8]
    series.sort(key=lambda l: l['rect'].x0)
    xs = sorted({round(l['rect'].x0 / 25.0) for l in series})
    print('line series found:', len(series), '(expected 8)')
    groups = collections.defaultdict(list)
    for l in series:
        groups[min(xs, key=lambda v: abs(v - l['rect'].x0 / 25.0))].append(l)
    panels = [groups[k] for k in sorted(groups)]
    assert [len(p) for p in panels] == [3, 3, 2], [len(p) for p in panels]
    hue_of = {'rulereveal_direct': 'blue', 'unweighted_disagreement': 'orange', 'random': 'grey'}
    for panel, domain in zip(panels[:2], ('subset', 'scheduling')):
        val = {m: sorted((r['budget'], r['residual_weighted_ambiguity']) for r in rows
                         if r['domain'] == domain and r['method'] == m and r['budget'] >= 1) for m in hue_of}
        by_hue = {l['hue']: l for l in panel}
        ref = sorted(by_hue['blue']['pts'])
        (b0, v0), (b1, v1) = val['rulereveal_direct'][0], val['rulereveal_direct'][-1]
        fx = two_point_map(math.log2(b0), ref[0][0], math.log2(b1), ref[-1][0])
        fy = two_point_map(math.log10(v0), ref[0][1], math.log10(v1), ref[-1][1])
        for m, h in hue_of.items():
            worst = max(dist_to_polyline((fx(math.log2(b)), fy(math.log10(v))), by_hue[h]['pts']) for b, v in val[m])
            ok &= worst < 0.06
            print('  %-10s %-24s %2d points, largest distance from the drawn line %.4f pt' % (domain, m, len(val[m]), worst))
        x_lo, x_hi = min(p[0] for p in ref) - 1.0, max(p[0] for p in ref) + 1.0
        verts = [v for v in band_vertices('grey') if x_lo <= v[0] <= x_hi]
        exp = []
        for r in rows:
            if r['domain'] == domain and r['method'] == 'random' and r['budget'] >= 1:
                exp += [(fx(math.log2(r['budget'])), fy(math.log10(r['residual_se_lower']))),
                        (fx(math.log2(r['budget'])), fy(math.log10(r['residual_se_upper'])))]
        worst = band_check(exp, verts)
        ok &= worst < 0.06
        print('  %-10s random band (mean -/+ 1 SE)  %2d corners, largest distance from a drawn corner %.4f pt' % (domain, len(exp), worst))
    pen = data['figure1_penalty_rows']
    by_hue = {l['hue']: l for l in panels[2]}
    val = {d: sorted((r['budget'], r['wrong_regime_penalty_ratio']) for r in pen if r['domain'] == d) for d in ('subset', 'scheduling')}
    ref = sorted(by_hue['orange']['pts'])
    fx = two_point_map(math.log2(4), ref[0][0], math.log2(16), ref[-1][0])
    fy = two_point_map(val['subset'][0][1], ref[0][1], val['subset'][-1][1], ref[-1][1])
    for d, h in (('subset', 'orange'), ('scheduling', 'blue')):
        worst = max(dist_to_polyline((fx(math.log2(b)), fy(v)), by_hue[h]['pts']) for b, v in val[d])
        ok &= worst < 0.06
        print('  penalty    %-24s %2d points, largest distance from the drawn line %.4f pt' % (d, len(val[d]), worst))

if kind == 'fig2':
    risk = data['figure2_risk_coverage_rows']
    nov = data['figure2_novelty_rows']
    # ---- panel (b)
    cand = [l for l in lines if l['hue'] in ('blue', 'orange') and l['width'] > 1.0 and l['rect'].width > 40
            and l['rect'].height > 15]
    print('risk curves found:', len(cand), '(expected 3)')
    assert len(cand) == 3

    def series_rows(domain, population):
        return sorted(((r['coverage'], r['accepted_mae']) for r in risk if r['domain'] == domain
                       and r['population'] == population and r['accepted_mae'] is not None))
    wanted = {('subset', 'llm'): series_rows('subset', 'llm'),
              ('scheduling', 'deployed_algorithm'): series_rows('scheduling', 'deployed_algorithm'),
              ('subset', 'deployed_algorithm'): series_rows('subset', 'deployed_algorithm')}
    blue = [l for l in cand if l['hue'] == 'blue']
    orange = sorted((l for l in cand if l['hue'] == 'orange'), key=lambda l: l['rect'].y0)   # the LLM curve reaches higher
    assert len(blue) == 1 and len(orange) == 2
    drawn = {('scheduling', 'deployed_algorithm'): blue[0], ('subset', 'llm'): orange[0],
             ('subset', 'deployed_algorithm'): orange[1]}
    ref = sorted(drawn[('subset', 'llm')]['pts'])
    v = wanted[('subset', 'llm')]
    fx = two_point_map(v[0][0], ref[0][0], v[-1][0], ref[-1][0])
    fy = two_point_map(v[0][1], ref[0][1], v[-1][1], ref[-1][1])
    for key, pts in wanted.items():
        worst = max(dist_to_polyline((fx(c), fy(m)), drawn[key]['pts']) for c, m in pts)
        ok &= worst < 0.06
        print('  risk %-11s %-19s %2d points, largest distance from the drawn line %.4f pt' % (key[0], key[1], len(pts), worst))
        exp = []
        for r in risk:
            if r['domain'] == key[0] and r['population'] == key[1] and r['accepted_mae'] is not None:
                se = r.get('accepted_mae_se') or 0.0
                exp += [(fx(r['coverage']), fy(r['accepted_mae'] - se)), (fx(r['coverage']), fy(r['accepted_mae'] + se))]
        worst = band_check(exp, band_vertices('blue' if key[0] == 'scheduling' else 'orange'))
        ok &= worst < 0.06
        print('       %-11s %-19s band (MAE -/+ 1 SE) %2d corners, largest distance from a drawn corner %.4f pt' % (key[0], key[1], len(exp), worst))

    # ---- panel (a)
    def mean_se(values):
        n = len(values)
        m = sum(values) / n
        return m, (0.0 if n < 2 else (sum((x - m) ** 2 for x in values) / (n - 1)) ** 0.5 / n ** 0.5)
    origins = ('in_library_family', 'outside_family', 'deployed_algorithm', 'llm')
    for domain, h in (('subset', 'orange'), ('scheduling', 'blue')):
        groups = {o: [r['novelty_score'] for r in nov if r['domain'] == domain and r['origin'] == o] for o in origins}
        present = [o for o in origins if groups[o]]
        bars = [l for l in lines if l['hue'] == h and len(l['pts']) == 2 and abs(l['pts'][0][1] - l['pts'][1][1]) < 0.01
                and 0.9 <= l['width'] <= 1.5 and not l['dashed'] and l['rect'].x1 < min(c['rect'].x0 for c in cand) - 20]
        bars.sort(key=lambda l: l['pts'][0][1])
        assert len(bars) == len(present), (domain, len(bars), len(present))
        us, ps = [], []
        for o, bar in zip(present, bars):
            m, se = mean_se(groups[o])
            x0, x1 = sorted(p[0] for p in bar['pts'])
            us += [m - se, m + se]
            ps += [x0, x1]
        a, b, worst = lsq(us, ps)
        ok &= worst < 0.06
        print('  %-10s mean +/- SE bars: %d bar ends against the source values, largest residual %.4f pt' % (domain, len(us), worst))
        # bubbles: closed curved paths filled in the domain colour, left of panel (b)
        bubbles = []
        for d in drawings:
            if d.get('fill') is None or hue(d['fill']) != h or not any(it[0] == 'c' for it in d['items']):
                continue
            r = d['rect']
            if abs(r.width - r.height) > 0.3 or r.width < 2.5 or r.x1 > min(c['rect'].x0 for c in cand) - 20:
                continue
            if (d.get('fill_opacity') or 1.0) > 0.9:
                continue                                   # solid markers (means, legend keys), not bubbles
            bubbles.append(((r.x0 + r.x1) / 2.0, (r.y0 + r.y1) / 2.0, r.width))
        rows_y = sorted({round(y, 1) for _x, y, _w in bubbles})
        assert len(rows_y) == len(present), (domain, rows_y)
        bad = 0
        areas, counts = [], []
        for o, y in zip(present, rows_y):
            want = collections.Counter(groups[o])
            got = {}
            for x, yy, w in bubbles:
                if abs(yy - y) < 0.2:
                    score = (x - a) / b
                    got[round(score * 8) / 8.0] = w
                    if abs(score * 8 - round(score * 8)) > 0.02:
                        bad += 1
            if set(got) != set(want):
                bad += 1
            for s, c in want.items():
                if s in got:
                    areas.append(got[s] ** 2)
                    counts.append(c)
        _a, _b, worst_area = lsq(counts, areas)
        rel = worst_area / max(areas)
        ok &= bad == 0 and rel < 0.03
        print('  %-10s bubbles: %d, positions that do not match an observed novelty value %d; '
              'area linear in the count within %.1f%% of the largest area' % (domain, len(bubbles), bad, 100 * rel))
    # the printed counts
    labels = []
    for blk in page.get_text('dict')['blocks']:
        for ln in blk.get('lines', []):
            for sp in ln['spans']:
                t = sp['text'].strip()
                if t.isdigit() and sp['bbox'][0] < min(c['rect'].x0 for c in cand) - 20 and sp['bbox'][3] < page.rect.height - 30:
                    labels.append(int(t))
    want_counts = sorted(c for (dom, o) in {(r['domain'], r['origin']) for r in nov}
                         for c in collections.Counter(r['novelty_score'] for r in nov if r['domain'] == dom and r['origin'] == o).values())
    if labels:
        same = sorted(labels) == want_counts
        ok &= same
        print('  printed counts: %d labels, equal to the source counts: %s' % (len(labels), same))
    else:
        print('  printed counts: text is outlined in this file, not checked here')

print('RESULT:', 'all drawn values equal the source data' if ok else 'MISMATCH')
sys.exit(0 if ok else 1)
