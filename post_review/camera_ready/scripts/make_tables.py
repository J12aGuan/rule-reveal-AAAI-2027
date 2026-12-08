"""Generate the LaTeX table bodies of the camera-ready version directly from
the post-review result tables.

Usage: make_tables.py <post_review dir> <post_review/llm_invalid_rule dir> <out dir>
(also accepts the authors' original evidence-package root as the first argument)."""
import sys, csv, collections, statistics, os
R, LLM, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
os.makedirs(OUT, exist_ok=True)
JR = R + '/jiaming/results/rebuttal_20261027'; NP = R + '/nicholas/nicholas_packet_v4_3'
if os.path.isdir(R + '/selector_analyses'):  # layout of the shipped post_review/ directory
    JR = R + '/selector_analyses/results/rebuttal_20261027'; NP = R + '/family_library_analyses'
def rd(p):
    with open(p, newline='', encoding='utf-8') as f: return list(csv.DictReader(f))
def w(name, text):
    with open(os.path.join(OUT, name), 'w', encoding='utf-8', newline='\n') as f: f.write(text)
    print('#####', name); print(text)
CELLS = [(d, t) for d in ['subset', 'scheduling'] for t in ['matched', 'shifted']]
SEL = [('rulereveal', 'RuleReveal'), ('unweighted_disagreement', 'Unweighted disagreement'), ('score_profile_coreset', 'Score-profile coreset'),
       ('max_average_regret', 'Maximum average regret'), ('kcenter', '$k$-center diversity'), ('facility_location', 'Facility location'),
       ('random', 'Random (mean of 100)')]
cs = rd(JR + '/cross_selector_summary.csv')
def mae(B, pop, ro, m, d, t):
    rr = [r for r in cs if r['budget'] == str(B) and r['population'] == pop and r['readout'] == ro and r['method'] == m and r['domain'] == d and r['target'] == t + '_deployment']
    if not rr and m == 'library_mean':
        rr = [r for r in cs if r['population'] == pop and r['method'] == m and r['domain'] == d and r['target'] == t + '_deployment']
    assert len(rr) >= 1, (B, pop, ro, m, d, t)
    return float(rr[0]['mae'])
def fmt3(x):  # MAE x 1000, two decimals
    return f"{1000*x:.2f}"
def row(label, vals, best=None, f=fmt3):
    out = []
    for i, v in enumerate(vals):
        s = f(v)
        if best is not None and best[i]: s = r'\textbf{' + s + '}'
        out.append(s)
    return label + ' & ' + ' & '.join(out) + r' \\'
def block(B, pop, ro, selectors=SEL, libmean=True, bold=True):
    vals = {m: [mae(B, pop, ro, m, d, t) for d, t in CELLS] for m, _ in selectors}
    lines = []
    for m, lab in selectors:
        best = [bold and abs(vals[m][i] - min(v[i] for v in vals.values())) < 1e-15 for i in range(4)]
        lines.append(row(lab, vals[m], best))
    if libmean:
        lines.append(row('Library mean (no menus)', [mae(B, pop, ro, 'library_mean', d, t) for d, t in CELLS]))
    return lines

# ---- main-paper Table 1: the seven selectors on both test populations (bold: lowest of the seven)
L = [r'\multicolumn{5}{@{}l}{\emph{Represented-family test agents (56 / 55)}} \\']
L += block(8, 'represented_family_test', 'action_signature', libmean=False)
L.append(r'\midrule')
L.append(r'\multicolumn{5}{@{}l}{\emph{All test agents, with outside-family (60 / 61)}} \\')
L += block(8, 'all_original_test', 'action_signature', libmean=False)
w('main_cross_selector.tex', '\n'.join(L))

# ---- supplement: full cross-selector, both readouts, three strata
for ro, tag in [('action_signature', 'action'), ('score_nn_l1', 'score')]:
    L = []
    for pop, title in [('represented_family_test', 'Represented-family test agents (56 / 55)'), ('all_original_test', 'All test agents (60 / 61)'), ('original_outside_family_test', 'Outside-family test agents (4 / 6)')]:
        L.append(r'\multicolumn{5}{@{}l}{\emph{' + title + r'}} \\')
        L += block(8, pop, ro, libmean=(ro == 'action_signature'))
        L.append(r'\midrule')
    w(f'supp_cross_selector_{tag}.tex', '\n'.join(L[:-1]))
# budgets 4 and 16
L = []
for B in (4, 16):
    L.append(r'\multicolumn{5}{@{}l}{\emph{Budget $B=' + str(B) + r'$}} \\')
    L += block(B, 'represented_family_test', 'action_signature', libmean=False)
    L.append(r'\midrule')
w('supp_cross_selector_budgets.tex', '\n'.join(L[:-1]))

# ---- A and radius per selector at B=8 (random selection: means over the 100 draws)
L = []
for m, lab in SEL:
    vals = []
    for d, t in CELLS:
        r = [r for r in cs if r['budget'] == '8' and r['population'] == 'represented_family_test' and r['readout'] == 'action_signature' and r['method'] == m and r['domain'] == d and r['target'] == t + '_deployment'][0]
        vals.append((float(r['A']), float(r['diagnostic_radius'])))
    L.append(lab + ' & ' + ' & '.join(f"{1e4*a:.2f} & {rad:.3f}" for a, rad in vals) + r' \\')
w('supp_selector_A_radius.tex', '\n'.join(L))

# ---- bootstrap intervals
bc = rd(NP + '/J1/bootstrap_ci.csv')
L = []
for sel, lab in [('unweighted_disagreement', 'Unweighted $-$ RuleReveal'), ('score_profile_coreset', 'Score-profile $-$ RuleReveal')]:
    for d, t in CELLS:
        r = [r for r in bc if r['B'] == '8' and r['readout'] == 'action' and r['selector'] == sel and r['domain'] == d and r['regime'] == t][0]
        lo, hi, df = float(r['diff_ci_lo']), float(r['diff_ci_hi']), float(r['diff_vs_rulereveal'])
        L.append(f"{lab} & {d.capitalize()} & {t} & {1000*df:.2f} & [{1000*lo:.2f}, {1000*hi:.2f}] & {r['agents_rulereveal_better']}/{r['agents_tied']}/{r['agents_rulereveal_worse']} \\\\")
w('supp_bootstrap.tex', '\n'.join(L))
print('n_boot info:', {k: bc[0][k] for k in bc[0] if 'boot' in k or k in ('n_agents',)})

# ---- separated samples (100 splits)
mc = rd(NP + '/J2/multisplit_cells.csv')
sel7 = sorted(set(r['selector'] for r in mc)); print('selectors in multisplit', sel7, 'splits', len(set(r['split'] for r in mc)))
name7 = {'rulereveal_direct': 'RuleReveal', 'unweighted_disagreement': 'Unweighted disagreement', 'score_profile_coreset': 'Score-profile coreset', 'max_average_regret': 'Maximum average regret'}
L = []
lowest_counts = {}
for s in sel7:
    vals = []
    for d, t in CELLS:
        per = collections.defaultdict(dict)
        for r in mc:
            if r['readout'] == 'action' and r['domain'] == d and r['regime'] == t: per[r['split']][r['selector']] = float(r['mae_rep'])
        mean = statistics.fmean(per[k][s] for k in per)
        low = sum(1 for k in per if per[k][s] <= min(per[k].values()) + 1e-15)
        vals.append((mean, low, len(per)))
    lowest_counts[s] = vals
    L.append(name7.get(s, s) + ' & ' + ' & '.join(f"{1000*m:.2f} & {low}" for m, low, n in vals) + r' \\')
w('supp_separated.tex', '\n'.join(L))

# ---- leave-one-family-out
fe = rd(NP + '/N1/family_exclusion.csv')
fam = {'latent_threshold': 'Threshold rules', 'linear_utility': 'Linear scorers'}
print('families', sorted(set((r['domain'], r['family'], r['fold_type']) for r in fe)))
L = []
for d in ['subset', 'scheduling']:
    for family in sorted(set(r['family'] for r in fe if r['domain'] == d and r['fold_type'] == 'broad')):
        for t in ['matched', 'shifted']:
            g = lambda cond: [r for r in fe if r['domain'] == d and r['regime'] == t and r['family'] == family and r['fold_type'] == 'broad' and r['selector'] == 'rulereveal_direct' and r['readout'] == 'action' and r['condition'].startswith(cond)]
            if not g('excluded') or not g('intact'):
                print('LOFO: no rows for', d, family, t, {c: len(g(c)) for c in ('excluded', 'intact', 'sizematched')}); continue
            ex, it, sm = g('excluded')[0], g('intact')[0], g('sizematched')
            smm = statistics.fmean(float(r['mae_family']) for r in sm) if sm else None
            acc = ex['accepted_family']; n = ex['n_test_family']
            def fx(v):
                try: return f"{float(v):.4f}"
                except Exception: return '--'
            accs = f"{int(float(acc))}/{n}" if acc not in ('', None) and ex['calibration_status'] == 'ok' else '--'
            L.append(f"{d.capitalize()} & {family} & {t} & {n} & {ex['library_size']} & {fx(ex['mae_family'])} & {fx(it['mae_family'])} & {fx(smm) if smm is not None else '--'} ({len(sm)}) & {accs} & {fx(ex['accepted_mae_family']) if accs != '--' else '--'} & {fx(ex['abstained_mae_family']) if accs != '--' else '--'} & status={ex['calibration_status']} tau={ex['tau']} cal={ex['calibration_n']} gt005={ex['accepted_err_gt_005_family']} \\\\")
w('supp_lofo_raw.txt', '\n'.join(L))

# ---- main-paper Table 2: matched deployment, the two families that have more than one test agent
# (columns: domain, family, test agents, intact library, mean of the size-matched random removals, family removed)
L = []
for d in ['subset', 'scheduling']:
    for family, lab in [('latent_threshold', 'Threshold'), ('linear_utility', 'Linear')]:
        g = lambda cond: [r for r in fe if r['domain'] == d and r['regime'] == 'matched' and r['family'] == family and r['fold_type'] == 'broad' and r['selector'] == 'rulereveal_direct' and r['readout'] == 'action' and r['condition'].startswith(cond)]
        ex, it, sm = g('excluded')[0], g('intact')[0], g('sizematched')
        assert len(sm) == 10, (d, family, len(sm))
        f4 = lambda v: f"{float(v):.4f}"[1:]
        L.append(f"{d.capitalize() if lab == 'Threshold' else ''} & {lab} & {ex['n_test_family']} & {f4(it['mae_family'])} & {f4(statistics.fmean(float(r['mae_family']) for r in sm))} & {f4(ex['mae_family'])} \\\\")
w('main_family_removal.tex', '\n'.join(L))

fx_rows = rd(NP + '/N1/family_exclusion_fixed_suite.csv')
for r in fx_rows:
    if r['readout'] == 'action' and r['selector'] == 'rulereveal_direct':
        print('fixed', r['domain'], r['regime'], r['fold'], r['library_size'], r['n_test_family'], 'fixed', r['mae_family_fixed_suite'][:7], 'resel', r['mae_family_reselected'][:7], 'intact', r['mae_family_intact'][:7])

# ---- library size
ls = rd(NP + '/N2/library_size.csv')
L = []
for Lsz in ['32', '64', '96', '122']:
    vals = []
    for d in ['subset', 'scheduling']:
        rr = [r for r in ls if r['domain'] == d and r['regime'] == 'matched' and r['L'] == Lsz and r['selector'] == 'rulereveal_direct' and r['readout'] == 'action']
        if not rr: vals.append('-- & -- & --'); continue
        r = rr[0]
        vals.append(f"{float(r['mae_rep_median']):.4f} & {1e4*float(r['A_S_audit122_median']):.2f} & {float(r['radius_audit122_median']):.3f}")
    L.append(f"{Lsz} & " + ' & '.join(vals) + r' \\')
w('supp_library_size.tex', '\n'.join(L))
print('library sizes available', sorted(set((r['domain'], r['regime'], r['L'], r['n_masks']) for r in ls if r['selector'] == 'rulereveal_direct' and r['readout'] == 'action')))
