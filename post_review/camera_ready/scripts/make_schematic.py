"""Draw the pipeline schematic used in the Technical Supplement (Figure 3).

usage: make_schematic.py <output directory>

Writes fig_schematic.pdf and fig_schematic.png. The drawing contains no data.
The canvas is as wide as the text block (7.0 in), so the file is placed at its
natural size and its lettering is printed at 9 pt (subscripts are set at the
usual 70 percent of that).
"""
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.text
from matplotlib.patches import FancyBboxPatch

out_dir = sys.argv[1]
os.makedirs(out_dir, exist_ok=True)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'mathtext.fontset': 'dejavusans', 'pdf.fonttype': 42})

FS = 9.0
INK = '#1a1a1a'
EDGE = '#555555'
FILL = '#f5f5f5'
BLUE_FILL = '#dce9f7'
BLUE_EDGE = '#1f5fa8'
RULE = '#8a8a8a'

W = 504.0                     # points: 7.0 in
ROW_H = 52.0                  # a box of four lines
ROW_GAP = 14.0
HEAD_H = 38.0                 # up to three header lines
PAD = 2.0
H = PAD + HEAD_H + 6.0 + 3 * ROW_H + 2 * ROW_GAP + PAD

fig = plt.figure(figsize=(W / 72.0, H / 72.0))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis('off')

# rows (bottom, top), from the top of the canvas downwards
top_of_rows = H - PAD - HEAD_H - 6.0
TOP = (top_of_rows - ROW_H, top_of_rows)
MID = (TOP[0] - ROW_GAP - ROW_H, TOP[0] - ROW_GAP)
BOT = (MID[0] - ROW_GAP - ROW_H, MID[0] - ROW_GAP)

# columns (left, right)
GAP = 12.0
A = (1.0, 102.0)                                  # inputs
B = (A[1] + GAP, A[1] + GAP + 103.0)              # design, first column
C = (B[1] + GAP, B[1] + GAP + 88.0)               # design, second column
S = (C[1] + GAP, C[1] + GAP + 71.0)               # suite
U = (S[1] + GAP, W - 1.0)                         # use
assert abs((U[1] - U[0]) - 91.0) < 0.01, U


def box(col, row, text, face=FILL, edge=EDGE, dashed=False, weight='normal'):
    (x0, x1), (y0, y1) = col, row
    ax.add_patch(FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle='round,pad=0,rounding_size=4.5', linewidth=0.8,
                                facecolor=face, edgecolor=edge, linestyle=(0, (3, 2)) if dashed else 'solid'))
    return ax.text((x0 + x1) / 2, (y0 + y1) / 2, text, ha='center', va='center', fontsize=FS, color=INK,
                   linespacing=1.22, fontweight=weight)


def arrow(p, q):
    ax.annotate('', xy=q, xytext=p, arrowprops=dict(arrowstyle='-|>', lw=0.9, color=INK, shrinkA=0, shrinkB=0,
                                                     mutation_scale=7))


def dashed_line(p, q):
    ax.plot([p[0], q[0]], [p[1], q[1]], color=EDGE, lw=0.8, linestyle=(0, (3, 2)))


def header(x0, x1, text):
    ax.text((x0 + x1) / 2, top_of_rows + 8.5, text, ha='center', va='bottom', fontsize=FS,
            fontweight='bold', color=INK, linespacing=1.2)
    ax.plot([x0, x1], [top_of_rows + 4.0, top_of_rows + 4.0], color=RULE, lw=0.6)


def mid(pair):
    return (pair[0] + pair[1]) / 2.0


header(A[0], A[1], 'Reference library\n$\\Pi$ ($L$ agents),\nrun offline on')
header(B[0], S[1], 'Design: once, from reference agents only')
header(U[0], U[1], 'Use: each\nlater agent')

texts = []
texts.append((A, box(A, TOP, 'Deployment sample\nmenus drawn from\ntarget $\\nu$')))
texts.append((A, box(A, MID, 'Candidate bank\n$\\mathcal{M}_{\\mathrm{test}}$: menus\navailable as tests')))

texts.append((B, box(B, TOP, 'Deployment distance\n$D_{ij}$ for each pair of\nreference agents')))
texts.append((C, box(C, TOP, 'Pair weight\n$w_{ij}=p_i\\,p_j\\,g(D_{ij})$')))
texts.append((B, box(B, MID, 'Separation: menu $m$\nseparates pair $(i,j)$\nif $a_i(m)\\neq a_j(m)$')))
texts.append((C, box(C, MID, 'Greedy weighted\npair coverage,\nbudget $B$')))
texts.append((S, box(S, MID, 'Fixed suite $S$\n$B$ menus', face=BLUE_FILL, edge=BLUE_EDGE, weight='bold')))

wide = (A[0], S[1])
texts.append((wide, box(wide, BOT, 'Finite-library guarantee (reference agents only):\n'
                                   'agents with equal signatures on $S$ are within the\n'
                                   'diagnostic radius $\\epsilon(S)$ of each other in deployment',
                        face='white', dashed=True)))
texts.append((S, box(S, TOP, 'Empirical:\nno guarantee\noutside the\nlibrary', face='white', dashed=True)))

texts.append((U, box(U, MID, 'Agent answers\nthe $B$ menus:\nsignature $\\sigma_S$')))
texts.append((U, box(U, TOP, 'Nearest reference\nsignature(s):\npredicted mean\ndeployment regret')))
texts.append((U, box(U, BOT, 'Novelty $q_S$\nagainst a\ncalibrated cutoff:\naccept or abstain')))

arrow((A[1], mid(TOP)), (B[0], mid(TOP)))
arrow((A[1], mid(MID)), (B[0], mid(MID)))
arrow((B[1], mid(TOP)), (C[0], mid(TOP)))
arrow((B[1], mid(MID)), (C[0], mid(MID)))
arrow((mid(C), TOP[0]), (mid(C), MID[1]))
arrow((C[1], mid(MID)), (S[0], mid(MID)))
arrow((S[1], mid(MID)), (U[0], mid(MID)))
arrow((mid(U), MID[1]), (mid(U), TOP[0]))
arrow((mid(U), MID[0]), (mid(U), BOT[1]))
dashed_line((mid(S), MID[0]), (mid(S), BOT[1]))
dashed_line((S[1], mid(TOP)), (U[0], mid(TOP)))

# every label must fit inside its box with a margin, and be 9 pt or larger
fig.canvas.draw()
renderer = fig.canvas.get_renderer()
scale = 72.0 / fig.dpi
for (x0, x1), t in texts:
    ext = t.get_window_extent(renderer)
    if ext.width * scale > (x1 - x0) - 5.0 or ext.height * scale > ROW_H - 5.0:
        raise SystemExit('text does not fit its box: %r (%.1f x %.1f pt in %.1f x %.1f)'
                         % (t.get_text(), ext.width * scale, ext.height * scale, x1 - x0, ROW_H))
for t in fig.findobj(matplotlib.text.Text):
    if t.get_text().strip() and t.get_fontsize() < FS - 1e-9:
        raise SystemExit('label below %.1f pt: %r' % (FS, t.get_text()))

fig.savefig(os.path.join(out_dir, 'fig_schematic.pdf'), metadata={'CreationDate': None})
fig.savefig(os.path.join(out_dir, 'fig_schematic.png'), dpi=300)
print('wrote', os.path.join(out_dir, 'fig_schematic.pdf'), '%.1f x %.1f pt' % (W, H))
