"""More generated table bodies: language-model table, wrong-regime penalties, bank control.

Usage: make_tables2.py <post_review dir> <post_review/llm_invalid_rule dir> <out dir>"""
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
# ---------------- language models
ag = rd(LLM + '/results/n3_invalid/agents.csv')
ic = rd(LLM + '/results/n3_invalid/invalid_counts.csv')
inv = collections.Counter(); tot = collections.Counter()
for r in ic:
    if r['population'] == 'final_19_july':
        inv[r['agent_id']] += int(r['n_fallback']) + int(r['n_cap_drop']); tot[r['agent_id']] += int(r['n'])
def lane(l, suite='case_study_matched_action'):
    return {r['agent_id']: r for r in ag if r['population'] == 'final_19_july' and r['suite'] == suite and r['lane'] == l}
H, I = lane('historical'), lane('invalid')
pers = {'cost_min': 'cost minimizer', 'reward_max': 'reward maximizer', 'risk_averse': 'risk-averse', 'satisficer': 'satisficer', 'terse': 'terse', 'deliberative': 'deliberative'}
models = ['gpt-4o-2024-08-06', 'gpt-4o-mini-2024-07-18', 'gpt-4.1-2025-04-14', 'claude-sonnet-4-5-20250929', 'claude-haiku-4-5-20251001', 'claude-opus-4-5-20251101', 'grok-4.20-0309-non-reasoning', 'grok-4.20-0309-reasoning']
short = {'gpt-4o-2024-08-06': 'gpt-4o', 'gpt-4o-mini-2024-07-18': 'gpt-4o-mini', 'gpt-4.1-2025-04-14': 'gpt-4.1', 'claude-sonnet-4-5-20250929': 'claude-sonnet-4-5', 'claude-haiku-4-5-20251001': 'claude-haiku-4-5', 'claude-opus-4-5-20251101': 'claude-opus-4-5', 'grok-4.20-0309-non-reasoning': 'grok-4.20 (non-reas.)', 'grok-4.20-0309-reasoning': 'grok-4.20 (reasoning)'}
L = []; nchg_nov = nchg_reg = 0
for m in models:
    for a in sorted(I):
        if not a.startswith('LLM-' + m + '-'): continue
        p = a[len('LLM-' + m + '-'):]
        h, i = H[a], I[a]
        if h['novelty'] != i['novelty']: nchg_nov += 1
        if abs(float(h['true_regret']) - float(i['true_regret'])) > 1e-12: nchg_reg += 1
        assert tot[a] == 1000
        L.append(f"\\texttt{{{short[m]}}} & {pers[p]} & {inv[a]/10:.1f} & {h['novelty']} & {i['novelty']} & {float(h['true_regret']):.3f} & {float(i['true_regret']):.3f} & {float(h['abs_err']):.3f} & {float(i['abs_err']):.3f} & {'acc.' if i['accepted'] in ('True','1','true') else 'abst.'} \\\\")
w('supp_llm_configs.tex', '\n'.join(L))
print('changed novelty', nchg_nov, 'changed regret', nchg_reg, 'total invalid', sum(inv.values()), 'of', sum(tot.values()))
for suite in ('case_study_matched_action', 'shifted_action', 'unweighted_b8'):
    for l in ('historical', 'invalid'):
        d = lane(l, suite); acc = [r for r in d.values() if r['accepted'] in ('True', '1', 'true')]; ab = [r for r in d.values() if r not in acc]
        f = lambda rr, k: statistics.fmean(float(r[k]) for r in rr) if rr else float('nan')
        print(suite, l, 'n', len(d), 'acc', len(acc), 'accMAE', round(f(acc, 'abs_err'), 4), 'abstMAE', round(f(ab, 'abs_err'), 4), 'allMAE', round(f(list(d.values()), 'abs_err'), 4), 'mean regret', round(f(list(d.values()), 'true_regret'), 4), 'median nov', statistics.median(int(r['novelty']) for r in d.values()), 'tau', sorted(set(r['tau'] for r in d.values())))
for pop in ('completion_11', 'relaxed_4000_tokens_5'):
    d = {r['agent_id']: r for r in ag if r['population'] == pop and r['suite'] == 'case_study_matched_action' and r['lane'] == 'invalid'}
    acc = [r for r in d.values() if r['accepted'] in ('True', '1', 'true')]; ab = [r for r in d.values() if r not in acc]
    f = lambda rr, k: statistics.fmean(float(r[k]) for r in rr) if rr else float('nan')
    print(pop, 'n', len(d), 'acc', len(acc), 'accMAE', round(f(acc, 'abs_err'), 4), 'abstMAE', round(f(ab, 'abs_err'), 4))
# top regrets under strict coding
top = sorted(I.values(), key=lambda r: -float(r['true_regret']))[:5]
print('top strict regrets', [(r['agent_id'], round(float(r['true_regret']), 3), r['novelty'], round(float(r['abs_err']), 4)) for r in top])
toph = sorted(H.values(), key=lambda r: -float(r['true_regret']))[:3]
print('top archived regrets', [(r['agent_id'], round(float(r['true_regret']), 3), r['novelty']) for r in toph])

# ---------------- wrong-regime penalties, both directions and both distances
for name, p in [('action', JR + '/mixture_grid.csv'), ('regret', JR + '/mixture_regret/mixture_grid.csv')]:
    mg = rd(p); seen = {}
    for r in mg:
        k = (r['domain'], r['budget'], r['mixture_lambda'], r['strategy'])
        if k not in seen: seen[k] = float(r['A'])
    lams = sorted(set(k[2] for k in seen), key=float); print(name, 'lambdas', lams, 'strategies', sorted(set(k[3] for k in seen)))
    for d in ('subset', 'scheduling'):
        rowS = []; rowM = []
        for B in ('4', '8', '16'):
            l0, l1 = lams[0], lams[-1]   # lambda = weight on matched; 0 = shifted target, 1 = matched target
            rowS.append(seen[(d, B, l0, 'matched_weighted')] / seen[(d, B, l0, 'shifted_weighted')])
            rowM.append(seen[(d, B, l1, 'shifted_weighted')] / seen[(d, B, l1, 'matched_weighted')])
        print(f"{name} {d}: shifted target (matched-weight suite / shifted-weight suite) " + ' / '.join(f'{x:.2f}' for x in rowS) + ' ; matched target (shifted-weight / matched-weight) ' + ' / '.join(f'{x:.2f}' for x in rowM))
    if name == 'action':
        exc = 0; cells = sorted(set(k[:3] for k in seen))
        for c in cells:
            m = seen[c + ('mixture_weighted',)]
            if any(seen[c + (s,)] < m - 1e-15 for s in ('matched_weighted', 'shifted_weighted')): exc += 1; print('  exception', c)
        print('  cells', len(cells), 'exceptions', exc)
# ---------------- bank control
bc = rd(JR + '/bank_controls.csv')
print('restrictions', sorted(set(r['bank_restriction'] for r in bc)))
for d in ('subset', 'scheduling'):
    for t in ('matched_deployment', 'shifted_deployment'):
        out = []
        for br in sorted(set(r['bank_restriction'] for r in bc)):
            rr = [r for r in bc if r['domain'] == d and r['target'] == t and r['bank_restriction'] == br and r['budget'] == '8' and r['method'] == 'rulereveal' and r['readout'] == 'action_signature' and r['population'] == 'represented_family_test']
            if rr: out.append(f"{br}: mae {float(rr[0]['mae']):.4f} A {float(rr[0]['A']):.2e} std/stress {rr[0]['selected_standard_origin_count']}/{rr[0]['selected_stress_origin_count']} trainoverlap {rr[0]['selected_training_menu_overlap_count']}")
        print(d, t, ' | '.join(out))
