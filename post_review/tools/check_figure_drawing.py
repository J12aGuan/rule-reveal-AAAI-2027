"""Check that a figure PDF of the paper draws exactly the values of its source-data file.

usage: check_figure_drawing.py fig1 <fig_efficiency.pdf> <fig_efficiency_source_data.json>
       check_figure_drawing.py fig2 <fig_outoflibrary.pdf> <fig_outoflibrary_source_data.json>

The check does not use the drawing script (camera_ready/scripts/draw_figures.py). It reads the
vector paths and the text of the PDF:

* every axis is located by its frame and tick marks, and the map from data to page coordinates
  is fitted to the tick marks and the numbers PRINTED under or beside them (so a tick that is
  drawn in the wrong place, or a scale that is not the stated one, shows up as a fit residual);
* every vertex of every curve, every corner of the shaded band, every marker and every whisker
  must then equal the source data through that map (the largest distance in PDF points is
  printed; the tolerance is 0.02 pt);
* legend entries and labels written beside the curves must name the series they are attached to,
  and the series of a panel must differ in something other than colour;
* for the count table of Figure 2, every printed count, every "accepted n of N" and the position
  of the cutoff rule are recomputed from the per-agent rows;
* the page must be 7.0 in wide and no lettering may be smaller than 9 pt.

Exit status 0 when everything agrees, 1 otherwise. Needs PyMuPDF.
"""
import collections
import io
import json
import math
import sys

import pymupdf

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
TOL = 0.02
kind, pdf_path, json_path = sys.argv[1:4]
page = pymupdf.open(pdf_path)[0]
data = json.load(open(json_path, encoding='utf-8'))
drawings = page.get_drawings()
words = [(pymupdf.Rect(w[:4]), w[4]) for w in page.get_text('words')]
failures = []
worst = [0.0]


def fail(msg):
    failures.append(msg)
    print('  FAIL:', msg)


def ok(cond, msg):
    if not cond:
        fail(msg)
    return cond


def near(a, b, what):
    d = math.hypot(a[0] - b[0], a[1] - b[1])
    worst[0] = max(worst[0], d)
    return ok(d <= TOL, f'{what}: drawn {a[0]:.3f},{a[1]:.3f} expected {b[0]:.3f},{b[1]:.3f} ({d:.3f} pt)')


def rgb(c):
    return None if c is None else tuple(round(255 * v) for v in c[:3])


def polyline(d):
    its = d['items']
    if 's' not in d['type'] or not its or any(i[0] != 'l' for i in its):
        return None
    return [(its[0][1].x, its[0][1].y)] + [(i[2].x, i[2].y) for i in its]


def dash(d):
    s = (d.get('dashes') or '').strip()
    return '' if s in ('', '[] 0') else s


def fit(us, ps):
    n = len(us)
    mu, mp = sum(us) / n, sum(ps) / n
    a = sum((u - mu) * (p - mp) for u, p in zip(us, ps)) / sum((u - mu) ** 2 for u in us)
    b = mp - a * mu
    return a, b, max(abs(a * u + b - p) for u, p in zip(us, ps))


def number(text):
    try:
        return float(text)
    except ValueError:
        return None


class Panel:
    """One pair of axes: frame, tick marks, printed tick values, fitted maps."""

    def __init__(self, pts):
        (self.x0, self.ytop), (_, self.ybase), (self.xmax, _) = pts
        self.xt, self.yt = [], []

    def inside(self, p, slack=TOL):
        return self.x0 - slack <= p[0] <= self.xmax + slack and self.ytop - slack <= p[1] <= self.ybase + slack

    def fit_axes(self, xscale, yscale, name, ylabels_from=None):
        xs, ys = [], []
        for x in sorted(self.xt):
            lab = [number(t) for r, t in words
                   if abs((r.x0 + r.x1) / 2 - x) < 1.0 and self.ybase + 3 < r.y0 < self.ybase + 12]
            ok(len(lab) == 1 and lab[0] is not None, f'{name}: one number under the x tick at {x:.2f}')
            xs.append((x, lab[0] if lab else None))
        for y in sorted(self.yt):
            lab = [number(t) for r, t in words
                   if self.x0 - 12 < r.x1 < self.x0 - 3 and abs((r.y0 + r.y1) / 2 - y) < 2.0]
            ys.append((y, lab[0] if len(lab) == 1 else None))
        if ylabels_from is not None:
            other = sorted(ylabels_from.yvals)
            ok(len(other) == len(ys) and all(abs(a[0] - b[0]) < TOL for a, b in zip(sorted(ys), other)),
               f'{name}: y ticks at the same heights as the labelled panel')
            ys = [(y, v) for (y, _), (_, v) in zip(sorted(ys), other)]
        ok(all(v is not None for _, v in ys), f'{name}: one number beside every y tick')
        self.xvals, self.yvals = xs, ys
        fx = math.log2 if xscale == 'log2' else float
        fy = math.log10 if yscale == 'log10' else float
        ax, bx, rx = fit([fx(v) for _, v in xs], [p for p, _ in xs])
        ay, by, ry = fit([fy(v) for _, v in ys], [p for p, _ in ys])
        ok(rx <= TOL and ry <= TOL, f'{name}: tick marks follow the {xscale}/{yscale} scales (residual {rx:.4f}, {ry:.4f} pt)')
        self.X = lambda v: ax * fx(v) + bx
        self.Y = lambda v: ay * fy(v) + by
        print(f'  {name}: x ticks {[v for _, v in xs]} ({xscale}), y ticks {[v for _, v in ys]} ({yscale}), '
              f'tick fit residual {max(rx, ry):.4f} pt')


def find_panels():
    panels = []
    for d in drawings:
        pts = polyline(d)
        if pts and len(pts) == 3 and (d.get('width') or 0) < 0.6 and abs(pts[0][0] - pts[1][0]) < 1e-6 \
                and abs(pts[1][1] - pts[2][1]) < 1e-6 and pts[0][1] < pts[1][1] and pts[2][0] > pts[1][0]:
            panels.append(Panel(pts))
    panels.sort(key=lambda p: p.x0)
    for d in drawings:
        pts = polyline(d)
        if not pts or len(pts) != 2 or (d.get('width') or 0) >= 0.6 or dash(d):
            continue
        (xa, ya), (xb, yb) = pts
        for p in panels:
            if abs(xa - xb) < 1e-6 and abs(min(ya, yb) - p.ybase) < 1e-6 and abs(abs(ya - yb) - 3) < 1e-6 \
                    and p.x0 - TOL <= xa <= p.xmax + TOL:
                p.xt.append(xa)
            if abs(ya - yb) < 1e-6 and abs(max(xa, xb) - p.x0) < 1e-6 and abs(abs(xa - xb) - 3) < 1e-6 \
                    and p.ytop - TOL <= ya <= p.ybase + TOL:
                p.yt.append(ya)
    return panels


def curves(panel):
    out = []
    for d in drawings:
        pts = polyline(d)
        if pts and (d.get('width') or 0) >= 1.0 and all(panel.inside(p, 0.5) for p in pts):
            out.append({'pts': pts, 'rgb': rgb(d['color']), 'dash': dash(d), 'marks': [], 'shape': None})
    return out


def markers(panel):
    out = []
    for d in drawings:
        its = d['items']
        r = d['rect']
        c = ((r.x0 + r.x1) / 2, (r.y0 + r.y1) / 2)
        if not panel.inside(c, 3.0) or r.width > 6 or r.height > 6:
            continue
        if all(i[0] == 'c' for i in its) and len(its) == 4:
            filled = rgb(d.get('fill')) != (255, 255, 255)
            out.append((c, rgb(d.get('color')), 'filled circle' if filled else 'open circle'))
        elif len(its) == 1 and its[0][0] == 're' and d.get('fill') is not None:
            out.append((c, rgb(d['fill']), 'filled square'))
    return out


def match(panel, name, expected, marked):
    """expected: {series: [(x, y) in data units]}; marked: {series: indices that carry a marker}."""
    cs = curves(panel)
    ok(len(cs) == len(expected), f'{name}: {len(expected)} curves expected, {len(cs)} drawn')
    assigned = {}
    for key, vals in expected.items():
        target = [(panel.X(x), panel.Y(y)) for x, y in vals]
        best = None
        for c in cs:
            if len(c['pts']) != len(target) or id(c) in [id(v) for v in assigned.values()]:
                continue
            dev = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(c['pts'], target))
            if best is None or dev < best[0]:
                best = (dev, c)
        if not ok(best is not None, f'{name}: no drawn curve with {len(target)} vertices for {key}'):
            continue
        worst[0] = max(worst[0], best[0])
        ok(best[0] <= TOL, f'{name}: curve {key} deviates by {best[0]:.3f} pt from the source data')
        best[1]['target'] = target
        assigned[key] = best[1]
    cols = [c['rgb'] for c in assigned.values()]
    ok(len(set(cols)) == len(cols), f'{name}: every curve has its own colour')
    ms = markers(panel)
    for c, col, shape in ms:
        owner = [k for k, v in assigned.items() if v['rgb'] == col]
        if not ok(len(owner) == 1, f'{name}: marker at {c[0]:.1f},{c[1]:.1f} belongs to exactly one curve'):
            continue
        cur = assigned[owner[0]]
        idx = [i for i, t in enumerate(cur['target']) if math.hypot(c[0] - t[0], c[1] - t[1]) <= TOL]
        if ok(len(idx) >= 1, f'{name}: marker of {owner[0]} at {c[0]:.2f},{c[1]:.2f} sits on a data point'):
            cur['marks'].append(idx[0])
            worst[0] = max(worst[0], math.hypot(c[0] - cur['target'][idx[0]][0], c[1] - cur['target'][idx[0]][1]))
        ok(cur['shape'] in (None, shape), f'{name}: one marker shape per curve ({owner[0]})')
        cur['shape'] = shape
    for key, cur in assigned.items():
        ok(sorted(cur['marks']) == sorted(marked[key]),
           f'{name}: markers of {key} at vertices {sorted(cur["marks"])}, expected {sorted(marked[key])}')
    sig = [(c['dash'], c['shape']) for c in assigned.values()]
    ok(len(set(sig)) == len(sig), f'{name}: curves differ in line style or marker, not only in colour')
    n = sum(len(v) for v in expected.values())
    print(f'  {name}: {len(assigned)} curves, {n} vertices, {len(ms)} markers on the source values; '
          f'styles {[(k, v["dash"] or "solid", v["shape"]) for k, v in assigned.items()]}')
    return assigned


def side_labels(panel, assigned, names):
    """Labels written to the right of the last point of each curve (one or two stacked words)."""
    labs = sorted([(r, t) for r, t in words if panel.xmax + 3 < r.x0 < panel.xmax + 12
                   and panel.ytop - 12 < r.y0 < panel.ybase + 12], key=lambda w: w[0].y0)
    groups = []
    for r, t in labs:
        if groups and r.y0 - groups[-1]['y1'] < 4:
            groups[-1]['text'] += ' ' + t
            groups[-1]['y1'] = r.y1
        else:
            groups.append({'text': t, 'y0': r.y0, 'y1': r.y1})
    for key, cur in assigned.items():
        yl = cur['pts'][-1][1]
        g = min(groups, key=lambda g: abs((g['y0'] + g['y1']) / 2 - yl)) if groups else None
        ok(g is not None and g['text'] == names[key] and abs((g['y0'] + g['y1']) / 2 - yl) < 12,
           f'label beside the last point of {key}: found {g and g["text"]!r}, expected {names[key]!r}')
    print(f'  labels beside the curves: {[g["text"] for g in groups]}')


def lettering():
    sizes = [s['size'] for b in page.get_text('dict')['blocks'] if b['type'] == 0
             for ln in b['lines'] for s in ln['spans'] if s['text'].strip()]
    ok(abs(page.rect.width - 504) < 0.01, f'page width {page.rect.width} pt, expected 504 pt (7.0 in)')
    ok(min(sizes) >= 9 - 1e-6, f'smallest lettering {min(sizes):.2f} pt, at least 9 pt required')
    ok(all(page.rect.contains(r) or (r.x0 >= -0.6 and r.x1 <= page.rect.width + 0.6) for r, _ in words), 'all text inside the page')
    fonts = sorted({(f[3], f[2]) for f in page.get_fonts(full=True)})
    ok(all(t != 'Type3' for _, t in fonts), 'no Type 3 font')
    print(f'  page {page.rect.width:g} x {page.rect.height:g} pt, lettering {min(sizes):g} to {max(sizes):g} pt, fonts {fonts}')


def fig1():
    panels = find_panels()
    if not ok(len(panels) == 3, f'three pairs of axes expected, {len(panels)} found'):
        return
    A, B, C = panels
    A.fit_axes('log2', 'log10', 'panel A')
    B.fit_axes('log2', 'log10', 'panel B', ylabels_from=A)
    C.fit_axes('log2', 'linear', 'panel C')
    rows = data['figure1_ambiguity_rows']
    ok(all(r['evaluation_deployment_regime'] == 'shifted_deployment' and r['distance_type'] == 'action' for r in rows),
       'all rows are shifted deployment, action distance')
    names = {'rulereveal_direct': 'RuleReveal', 'unweighted_disagreement': 'Unweighted', 'random': 'Random'}
    legend = {}
    for d in drawings:
        pts = polyline(d)
        if pts and len(pts) == 2 and (d.get('width') or 0) >= 1.0 and pts[0][1] == pts[1][1] and pts[0][1] > A.ybase + 20:
            lab = [t for r, t in words if 0 < r.x0 - max(pts[0][0], pts[1][0]) < 10 and abs((r.y0 + r.y1) / 2 - pts[0][1]) < 4]
            if ok(len(lab) == 1, 'one word beside every legend line'):
                legend[lab[0]] = (rgb(d['color']), dash(d))
    ok(sorted(legend) == sorted(names.values()), f'legend entries {sorted(legend)}')
    for panel, tag, domain in ((A, 'panel A', 'subset'), (B, 'panel B', 'scheduling')):
        title = ' '.join(t for r, t in sorted(words, key=lambda w: w[0].x0) if r.y1 < panel.ytop - 18 and panel.x0 - 45 < r.x0 < panel.xmax)
        ok(('Subset' in title) == (domain == 'subset') and ('Scheduling' in title) == (domain == 'scheduling'), f'{tag} title {title!r} names {domain}')
        exp, marked = {}, {}
        for key in names:
            rr = sorted((r for r in rows if r['domain'] == domain and r['method'] == key and r['budget'] >= 1), key=lambda r: r['budget'])
            ok([r['budget'] for r in rr] == list(range(1, 17)), f'{tag}: budgets 1 to 16 for {key}')
            exp[key] = [(r['budget'], r['residual_weighted_ambiguity']) for r in rr]
            marked[key] = [i for i, r in enumerate(rr) if r['budget'] in (4, 8, 16)]
        got = match(panel, tag, exp, marked)
        for key, cur in got.items():
            ok(legend.get(names[key]) == (cur['rgb'], cur['dash']), f'{tag}: the curve of {key} has the legend style of {names[key]}')
        rr = sorted((r for r in rows if r['domain'] == domain and r['method'] == 'random' and r['budget'] >= 1), key=lambda r: r['budget'])
        want = [(panel.X(r['budget']), panel.Y(r['residual_se_upper'])) for r in rr] + \
               [(panel.X(r['budget']), panel.Y(r['residual_se_lower'])) for r in reversed(rr)]
        bands = [d for d in drawings if d['type'] == 'f' and len(d['items']) >= 6 and all(i[0] == 'l' for i in d['items'])
                 and panel.inside(((d['rect'].x0 + d['rect'].x1) / 2, (d['rect'].y0 + d['rect'].y1) / 2))]
        if ok(len(bands) == 1, f'{tag}: one shaded band'):
            its = bands[0]['items']
            got_pts = [(its[0][1].x, its[0][1].y)] + [(i[2].x, i[2].y) for i in its]
            if math.hypot(got_pts[0][0] - got_pts[-1][0], got_pts[0][1] - got_pts[-1][1]) < 1e-6:
                got_pts = got_pts[:-1]
            if ok(len(got_pts) == len(want), f'{tag}: band has {len(want)} corners'):
                for a, b in zip(got_pts, want):
                    near(a, b, f'{tag} band corner')
                print(f'  {tag}: band corners equal the random mean minus/plus one standard error ({len(want)} corners)')
    pen = data['figure1_penalty_rows']
    exp = {dom: [(r['budget'], r['wrong_regime_penalty_ratio']) for r in sorted((r for r in pen if r['domain'] == dom), key=lambda r: r['budget'])]
           for dom in ('subset', 'scheduling')}
    for dom, vals in exp.items():
        ok(all(abs(r['wrong_regime_numerator'] / r['wrong_regime_denominator'] - r['wrong_regime_penalty_ratio']) < 1e-12
               for r in pen if r['domain'] == dom), f'panel C: ratio equals numerator / denominator ({dom})')
    got = match(C, 'panel C', exp, {k: list(range(len(v))) for k, v in exp.items()})
    side_labels(C, got, {'subset': 'Subset', 'scheduling': 'Scheduling'})
    par = [polyline(d) for d in drawings if polyline(d) and len(polyline(d)) == 2 and dash(d) and (d.get('width') or 0) < 1.0
           and C.inside(polyline(d)[0]) and C.inside(polyline(d)[1])]
    if ok(len(par) == 1, 'panel C: one dashed reference line'):
        near(par[0][0], (C.x0, C.Y(1.0)), 'panel C reference line, left end')
        near(par[0][1], (C.xmax, C.Y(1.0)), 'panel C reference line, right end')
        print('  panel C: dashed reference line at ratio 1; values', {k: [round(v, 3) for _, v in vals] for k, vals in exp.items()})


def fig2():
    ok(data['budget'] == 8 and data['primary_deployment_condition'] == 'matched_deployment', 'source data are for eight menus, matched deployment')
    obs = data['figure2_novelty_rows']
    # ---- panel A: the table of counts
    rule = [polyline(d) for d in drawings if polyline(d) and len(polyline(d)) == 2 and polyline(d)[0][1] == polyline(d)[1][1]
            and abs(polyline(d)[0][0] - polyline(d)[1][0]) > 200]
    if not ok(len(rule) == 1, 'one horizontal rule under the column heads'):
        return
    yr, xr = rule[0][0][1], max(rule[0][0][0], rule[0][1][0])
    heads = sorted([(r, t) for r, t in words if t.isdigit() and yr - 14 < r.y0 and r.y1 <= yr + 0.01 and r.x1 < xr], key=lambda w: w[0].x0)
    ok([t for _, t in heads] == [str(i) for i in range(9)], f'column heads 0 to 8, found {[t for _, t in heads]}')
    cols = [(r.x0 + r.x1) / 2 for r, _ in heads]
    lines = collections.defaultdict(list)
    for r, t in words:
        if r.y0 > yr and r.x1 <= xr + 1:
            lines[round((r.y0 + r.y1) / 2)].append((r, t))
    origin = {'Represented': 'in_library_family', 'Outside family': 'outside_family', 'External solver': 'deployed_algorithm', 'LLM': 'llm'}
    domain, seen, row_y = None, set(), collections.defaultdict(list)
    for y in sorted(lines):
        ws = sorted(lines[y], key=lambda w: w[0].x0)
        label = ' '.join(t for r, t in ws if r.x1 < cols[0] - 4)
        cells = {i: t for r, t in ws for i, c in enumerate(cols) if abs((r.x0 + r.x1) / 2 - c) < 4 and r.x0 > cols[0] - 8}
        tail = [t for r, t in ws if r.x0 > cols[-1] + 8]
        if not cells and not tail:
            domain = {'Subset selection': 'subset', 'Scheduling': 'scheduling'}.get(label, domain)
            ok(label in ('Subset selection', 'Scheduling'), f'block heading {label!r}')
            continue
        if not ok(label in origin and domain is not None, f'row label {label!r}'):
            continue
        rr = [r for r in obs if r['domain'] == domain and r['origin'] == origin[label]]
        bins = collections.Counter(round(8 * r['novelty_score']) for r in rr)
        ok(all(abs(8 * r['novelty_score'] - round(8 * r['novelty_score'])) < 1e-9 for r in rr), 'novelty is a multiple of 1/8')
        want = {i: str(n) for i, n in bins.items() if n}
        ok(cells == want, f'{domain} / {label}: printed counts {cells}, source {want}')
        acc = sum(r['novelty_score'] <= r['threshold'] + 1e-12 for r in rr)
        ok(acc == sum(r['decision'] == 'accept' for r in rr), f'{domain} / {label}: accepted count equals the recorded decisions')
        ok(tail == [str(acc), 'of', str(len(rr))], f'{domain} / {label}: printed {" ".join(tail)!r}, source "{acc} of {len(rr)}"')
        seen.add((domain, origin[label]))
        row_y[domain].append(y)
        print(f'  panel A, {domain:10s} {label:16s} counts {dict(sorted(bins.items()))}  accepted {acc} of {len(rr)}')
    ok(seen == {(r['domain'], r['origin']) for r in obs}, 'every population of the source data has a row')
    for dom, ys in row_y.items():
        tau = {r['threshold'] for r in obs if r['domain'] == dom}
        k = round(8 * tau.pop())
        vr = [polyline(d) for d in drawings if polyline(d) and len(polyline(d)) == 2 and polyline(d)[0][0] == polyline(d)[1][0]
              and cols[0] < polyline(d)[0][0] < cols[-1] and min(polyline(d)[0][1], polyline(d)[1][1]) < min(ys) + 2
              and max(polyline(d)[0][1], polyline(d)[1][1]) > max(ys) - 2 and min(polyline(d)[0][1], polyline(d)[1][1]) > min(ys) - 14]
        if ok(len(vr) == 1, f'panel A, {dom}: one vertical cutoff rule beside its rows'):
            ok(abs(vr[0][0][0] - (cols[k] + cols[k + 1]) / 2) < 0.6, f'panel A, {dom}: cutoff rule between {k} and {k + 1} mismatches')
            print(f'  panel A, {dom}: cutoff rule between {k} and {k + 1} mismatches (threshold {k}/8)')
    # ---- panel B: error against coverage
    panels = find_panels()
    if not ok(len(panels) == 1, f'one pair of axes expected, {len(panels)} found'):
        return
    B = panels[0]
    B.fit_axes('linear', 'linear', 'panel B')
    risk = data['figure2_risk_coverage_rows']
    names = {('subset', 'deployed_algorithm'): 'Subset solvers', ('scheduling', 'deployed_algorithm'): 'Scheduling solvers', ('subset', 'llm'): 'Subset LLMs'}
    ok({(r['domain'], r['population']) for r in risk} == set(names), 'three populations in the risk-coverage rows')
    exp, se = {}, {}
    for key in names:
        rr = [r for r in risk if (r['domain'], r['population']) == key and r['accepted_mae'] is not None]
        level = {}
        for r in rr:
            prev = level.setdefault(r['accepted_count'], r)
            ok((prev['coverage'], prev['accepted_mae'], prev['accepted_mae_se']) == (r['coverage'], r['accepted_mae'], r['accepted_mae_se']),
               f'{key}: one value per accepted count')
        rs = sorted(level.values(), key=lambda r: r['accepted_count'])
        n = sum(1 for o in obs if (o['domain'], o['origin']) == key)
        ok(all(abs(r['coverage'] - 100 * r['accepted_count'] / n) < 1e-9 for r in rs), f'{key}: coverage equals accepted / {n}')
        exp[key] = [(r['coverage'], r['accepted_mae']) for r in rs]
        se[key] = [(r['coverage'], r['accepted_mae'], r['accepted_mae_se']) for r in rs if r['accepted_mae_se'] is not None]
        ok(all((r['accepted_mae_se'] is None) == (r['accepted_count'] < 2) for r in rs), f'{key}: a standard error whenever two or more agents are accepted')
    got = match(B, 'panel B', exp, {k: list(range(len(v))) for k, v in exp.items()})
    side_labels(B, got, names)
    whisk = []
    for d in drawings:
        pts = polyline(d)
        if pts and len(pts) == 2 and (d.get('width') or 0) < 1.0 and pts[0][0] == pts[1][0] and B.x0 + TOL < pts[0][0] <= B.xmax + TOL \
                and not (abs(min(pts[0][1], pts[1][1]) - B.ybase) < 1e-6 and abs(abs(pts[0][1] - pts[1][1]) - 3) < 1e-6):
            whisk.append((pts, rgb(d['color'])))
    want = [(B.X(x), B.Y(m - s), B.Y(m + s), got[k]['rgb']) for k in se if k in got for x, m, s in se[k]]
    ok(len(whisk) == len(want), f'panel B: {len(want)} whiskers expected, {len(whisk)} drawn')
    for x, ya, yb, col in want:
        hit = [w for w, c in whisk if c == col and abs(w[0][0] - x) <= TOL
               and abs(max(w[0][1], w[1][1]) - max(ya, yb)) <= TOL and abs(min(w[0][1], w[1][1]) - min(ya, yb)) <= TOL]
        ok(len(hit) == 1, f'panel B: whisker at x={x:.2f} from {min(ya, yb):.2f} to {max(ya, yb):.2f}')
    print(f'  panel B: {len(want)} whiskers equal the mean absolute error minus/plus one standard error')


print(f'{kind}: {pdf_path}')
lettering()
{'fig1': fig1, 'fig2': fig2}[kind]()
print(f'  largest distance between a drawn point and its source value: {worst[0]:.4f} pt')
print('RESULT:', 'all checks passed' if not failures else f'{len(failures)} check(s) FAILED')
sys.exit(1 if failures else 0)
