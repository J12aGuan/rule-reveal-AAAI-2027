"""Merge the action-readout and regret-vector cross-selector table bodies side by side.

usage: merge_cross.py <gen dir>
Reads supp_cross_selector_action.tex and supp_cross_selector_score.tex, writes supp_cross_selector_both.tex.
"""
import os
import sys

BS = chr(92)
G = sys.argv[1]
EOL = ' ' + BS + BS


def parse(name):
    blocks = []
    for line in open(os.path.join(G, name), encoding='utf-8').read().splitlines():
        line = line.strip()
        if not line or line == BS + 'midrule':
            continue
        if line.startswith(BS + 'multicolumn'):
            title = line[line.index(BS + 'emph{') + 6:]
            title = title[:title.index('}}')]
            blocks.append([title, []])
            continue
        assert line.endswith(BS + BS), line
        cells = [c.strip() for c in line[:-2].split('&')]
        blocks[-1][1].append(cells)
    return blocks


act = parse('supp_cross_selector_action.tex')
sco = parse('supp_cross_selector_score.tex')
assert [b[0] for b in act] == [b[0] for b in sco]
out = []
for (title, arows), (_, srows) in zip(act, sco):
    if out:
        out.append(BS + 'midrule')
    out.append(BS + 'multicolumn{9}{@{}l}{' + BS + 'emph{' + title + '}}' + EOL)
    smap = {r[0]: r[1:] for r in srows}
    for r in arows:
        if r[0] in smap:
            out.append(' & '.join(r + smap[r[0]]) + EOL)
        else:
            out.append(' & '.join(r) + ' & ' + BS + 'multicolumn{4}{c}{(does not depend on the readout)}' + EOL)
open(os.path.join(G, 'supp_cross_selector_both.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(out) + '\n')
print('\n'.join(out))
