"""Generate the external-algorithm-by-selector table body and print tie-sensitivity summaries.

usage: make_tables3.py <rebuttal_20261027 dir> <out dir>
"""
import csv
import io
import os
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
BS = chr(92)
R, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)

rows = list(csv.DictReader(open(os.path.join(R, 'external_population_summary.csv'), encoding='utf-8')))
names = [
    ('rulereveal', 'RuleReveal'),
    ('unweighted_disagreement', 'Unweighted disagreement'),
    ('score_profile_coreset', 'Score-profile coreset'),
    ('max_average_regret', 'Maximum average regret'),
    ('kcenter', '$k$-center diversity'),
    ('facility_location', 'Facility location'),
    ('random', 'Random (mean of 100)'),
]
methods = sorted({r['method'] for r in rows})
print('methods in file:', methods)
cells = [('subset', 'matched_deployment'), ('subset', 'shifted_deployment'),
         ('scheduling', 'matched_deployment'), ('scheduling', 'shifted_deployment')]


def get(method, readout, budget, dom, tgt):
    hit = [r for r in rows if r['method'] == method and r['readout'] == readout and r['budget'] == str(budget)
           and r['domain'] == dom and r['target'] == tgt]
    assert len(hit) == 1, (method, readout, budget, dom, tgt, len(hit))
    return float(hit[0]['mae']), hit[0]['agent_count'], hit[0]['suite_count']


def body(readout, budget):
    vals = {}
    for key, _ in names:
        mk = key if key in methods else [m for m in methods if m.startswith(key)][0]
        vals[key] = [get(mk, readout, budget, d, t)[0] for d, t in cells]
    lows = [min(vals[k][c] for k, _ in names) for c in range(4)]
    highs = [max(vals[k][c] for k, _ in names) for c in range(4)]
    lines = []
    for key, label in names:
        out = []
        for c in range(4):
            s = '%.3f' % vals[key][c]
            if vals[key][c] == lows[c]:
                s = BS + 'textbf{' + s + '}'
            out.append(s)
        lines.append(label + ' & ' + ' & '.join(out) + ' ' + BS + BS)
    return lines, vals, lows, highs


for readout in ('action_signature', 'score_nn_l1'):
    for budget in (8,):
        lines, vals, lows, highs = body(readout, budget)
        print('==== external algorithms', readout, 'B', budget)
        for l in lines:
            print(l)
        print('range over selectors: %.4f .. %.4f' % (min(lows), max(highs)))
        for c, (d, t) in enumerate(cells):
            order = sorted(names, key=lambda kn: vals[kn[0]][c])
            print('  ', d, t, ' < '.join('%s %.4f' % (k, vals[k][c]) for k, _ in order))
        if readout == 'action_signature':
            lm = [r for r in rows if r['readout'] == 'library_mean']
            lmv = {(r['domain'], r['target']): float(r['mae']) for r in lm}
            lines.append('Library mean (no menus) & ' + ' & '.join('%.3f' % lmv[c] for c in cells) + ' ' + BS + BS)
            open(os.path.join(OUT, 'supp_external_by_selector.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(lines) + '\n')
            print('library mean:', [round(lmv[c], 4) for c in cells])

for sub in ('heldout_tie_sensitivity/heldout_tie_summary.csv', 'consistent_tie_sensitivity/consistent_tie_summary.csv',
            'consistent_tie_sensitivity/consistent_tie_ordering_flips.csv'):
    p = os.path.join(R, sub)
    print('====', sub)
    with open(p, encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i < 30:
                print(line.rstrip()[:400])
