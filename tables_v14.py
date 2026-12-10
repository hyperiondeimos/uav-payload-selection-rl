#!/usr/bin/env python3
"""Tables and in-text numbers of the v14 manuscript, in English and Portuguese.

Reads out_v14/ (run_v14.py: random tie-breaking, permuted and shrunk priors,
regret over all training episodes) and writes, for each language L in {en, pt}:
  numbers_L.tex              in-text values as LaTeX macros
  tab_*_L.tex                table bodies (rows only)
plus bench_summary.json with the benchmark aggregates used by the figures.
Nothing in the manuscript's tables or text is typed by hand.

    python tables_v14.py --out ../../reports/v14/generated

Significance: every table marks with an asterisk the differences whose
Holm-adjusted p-value (two-sided paired t-test, adjustment over all cells of
the table) is below 0.05. Intervals are unadjusted 95% intervals (bootstrap
over instances in the benchmark, t over seed blocks in the case study).
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np
from scipy import stats as st

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out_v14')
SC = ['ideal', 'mismatch', 'leakfree', 'severe']
TAG = {'ideal': 'Al', 'mismatch': 'Mi', 'leakfree': 'Lf', 'severe': 'Sv'}
T975 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776, 6: 2.571, 7: 2.447, 8: 2.365, 9: 2.306,
        10: 2.262, 11: 2.228, 12: 2.201}
WORDS = {'0.0': 'Zero', '0.1': 'One', '0.2': 'Two', '0.3': 'Three', '0.4': 'Four', '0.5': 'Five'}
LANGS = ('en', 'pt')


# ---------------------------------------------------------------- formatting
def num(x, nd=3, lang='en', sign=False):
    if sign and round(abs(x), nd) == 0:
        sign, x = False, 0.0          # a difference that rounds to zero carries no sign
    s = f'{x:+.{nd}f}' if sign else f'{x:.{nd}f}'
    if lang == 'pt':
        s = s.replace('.', '{,}')
    return s


def mnum(x, nd=3, lang='en', sign=False):
    """Number in math mode, so that '-' becomes a minus sign."""
    return f'${num(x, nd, lang, sign)}$'


# ---------------------------------------------------------------- case study
def load(p):
    with open(p, encoding='utf-8') as f:
        return json.load(f)


def heldout(root='heldout'):
    H = defaultdict(lambda: defaultdict(dict))
    for d in glob.glob(os.path.join(OUT, root, '*', '*_s*')):
        cfg = os.path.basename(os.path.dirname(d))
        m = re.match(r'(\w+)_s(\d+)$', os.path.basename(d))
        if not m:
            continue
        sc, seed = m.group(1), int(m.group(2))
        for f in glob.glob(os.path.join(d, '*_summary.json')):
            H[cfg][sc].setdefault(seed, {})[os.path.basename(f)[:-13]] = load(f)
    return H


def short():
    S = defaultdict(lambda: defaultdict(dict))
    for d in glob.glob(os.path.join(OUT, 'short', '*', 's*')):
        cfg = os.path.basename(os.path.dirname(d))
        seed = int(os.path.basename(d)[1:])
        for sc in SC:
            for f in glob.glob(os.path.join(d, sc, '*_summary.json')):
                S[cfg][sc].setdefault(seed, {})[os.path.basename(f)[:-13]] = load(f)
    return S


LEARNERS = {
    'none': ('anom', 'rl_no_ode_trained'),
    'flat': ('anom', 'rl_flat_trained'),
    'det': ('blind_det', 'rl_trained'),
    'logdet': ('blind_logdet', 'rl_trained'),
    'task': ('anom', 'rl_trained'),
    'detperm': ('blind_det_perm', 'rl_trained'),
    'logdetperm': ('blind_logdet_perm', 'rl_trained'),
    'taskperm': ('anom_perm', 'rl_trained'),
    'taskinit': ('anom', 'rl_initonly_trained'),
    'detvalid': ('blind_det', 'rl_valid_trained'),
    'logdetvalid': ('blind_logdet', 'rl_valid_trained'),
    'taskvalid': ('anom', 'rl_valid_trained'),
    'dethalf': ('blind_det_half', 'rl_valid_trained'),
    'logdethalf': ('blind_logdet_half', 'rl_valid_trained'),
    'taskhalf': ('anom_half', 'rl_valid_trained'),
    'detquarter': ('blind_det_quarter', 'rl_valid_trained'),
    'logdetquarter': ('blind_logdet_quarter', 'rl_valid_trained'),
    'taskquarter': ('anom_quarter', 'rl_valid_trained'),
    'detvalidw': ('blind_det_validw', 'rl_valid_trained'),
    'logdetvalidw': ('blind_logdet_validw', 'rl_valid_trained'),
    'taskvalidw': ('anom_validw', 'rl_valid_trained'),
    'odedet': ('blind_det', 'ode'),
    'odetask': ('anom', 'ode'),
    'rand': ('anom', 'rand'),
}


def series(H, key, sc, metric='f1_macro'):
    cfg, pol = LEARNERS[key]
    out = {}
    for seed, pols in H[cfg][sc].items():
        if pol in pols:
            s = pols[pol]
            if metric == 'miss':
                if 'mission_resolution' in s:
                    out[seed] = s['mission_resolution']['resolution_rate']
            else:
                out[seed] = s[metric]
    return out


def mean_sd(H, key, sc, metric='f1_macro'):
    v = np.array(list(series(H, key, sc, metric).values()))
    if len(v) == 0:
        return None
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)


def paired(H, a, b, sc, metric='f1_macro'):
    A, B = series(H, a, sc, metric), series(H, b, sc, metric)
    seeds = sorted(set(A) & set(B))
    if len(seeds) < 2:
        return None
    d = np.array([A[s] - B[s] for s in seeds])
    m, sd = d.mean(), d.std(ddof=1)
    h = T975.get(len(d), 1.96) * sd / np.sqrt(len(d))
    return {'n': len(d), 'mean': float(m), 'lo': float(m - h), 'hi': float(m + h),
            'pos': int((d > 0).sum()), 'neg': int((d < 0).sum()), 'p': tp(d)}


def tp(d):
    """Two-sided p-value of a one-sample t-test of mean(d) = 0."""
    d = np.asarray(d, dtype=float)
    sd = d.std(ddof=1)
    if sd == 0:
        return 1.0 if abs(d.mean()) < 1e-15 else 0.0
    t = d.mean() / (sd / np.sqrt(len(d)))
    return float(2 * st.t.sf(abs(t), len(d) - 1))


def holm(ps):
    """Holm step-down adjustment of a list of p-values (None entries are skipped)."""
    idx = [i for i, p in enumerate(ps) if p is not None]
    order = sorted(idx, key=lambda i: ps[i])
    m, adj, run = len(order), [None] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


def fmt_diff(p, lang):
    if p is None:
        return '--'
    star = '$^{\\ast}$' if p.get('padj', 1.0) < 0.05 else ''
    # \ci{mean}{low}{high} (defined in the manuscript) stacks the interval under the mean
    return (f"\\ci{{{mnum(p['mean'], 3, lang, True)}{star}}}"
            f"{{{mnum(p['lo'], 3, lang, True)}}}{{{mnum(p['hi'], 3, lang, True)}}}")


LBL = {
    'en': {
        'none': '$Q_0=0$ (no prior)', 'flat': '$Q_0=\\beta$ (constant optimism)',
        'det': '\\textsc{rl}, agnostic $\\det$', 'logdet': '\\textsc{rl}, agnostic $\\log\\det$',
        'task': '\\textsc{rl}, task-aware', 'taskinit': '\\textsc{init}, task-aware',
        'detvalid': '\\textsc{valid}, agnostic $\\det$', 'logdetvalid': '\\textsc{valid}, agnostic $\\log\\det$',
        'taskvalid': '\\textsc{valid}, task-aware',
        'detperm': '\\textsc{perm}, agnostic $\\det$', 'logdetperm': '\\textsc{perm}, agnostic $\\log\\det$',
        'taskperm': '\\textsc{perm}, task-aware',
        'c_lvl_det': ('initial values, degenerate', 'permuted $\\det$ vs.\\ \\textsc{flat}'),
        'c_lvl_logdet': ('initial values, agnostic', 'permuted $\\log\\det$ vs.\\ \\textsc{flat}'),
        'c_lvl_task': ('initial values, task-aware', 'permuted task-aware vs.\\ \\textsc{flat}'),
        'c_rk_det': ('ranking, degenerate', '$\\det$ vs.\\ permuted $\\det$'),
        'c_rk_logdet': ('ranking, agnostic', '$\\log\\det$ vs.\\ permuted $\\log\\det$'),
        'c_rk_task': ('ranking, task-aware', 'task-aware vs.\\ permuted'),
        'odedet': '\\textsc{ode}, agnostic', 'odetask': '\\textsc{ode}, task-aware', 'rand': '\\textsc{rand}',
        'c_opt': ('optimism', '$Q_0=\\beta$ vs.\\ $Q_0=0$'),
        'c_task': ('prior, task-aware', 'task-aware vs.\\ \\textsc{flat}'),
        'c_logdet': ('prior, agnostic', 'agnostic $\\log\\det$ vs.\\ \\textsc{flat}'),
        'c_det': ('prior, degenerate', 'agnostic $\\det$ vs.\\ \\textsc{flat}'),
        'c_spec': ('specification', 'task-aware vs.\\ agnostic $\\log\\det$'),
        'c_vdet': ('validation, degenerate', '\\textsc{valid} vs.\\ fixed, $\\det$'),
        'c_vlogdet': ('validation, agnostic', '\\textsc{valid} vs.\\ fixed, $\\log\\det$'),
        'c_vtask': ('validation, task-aware', '\\textsc{valid} vs.\\ fixed, task-aware'),
        'c_vdetflat': ('validated $\\det$ vs.\\ optimism', '\\textsc{valid} $\\det$ vs.\\ \\textsc{flat}'),
        'dethalf': '\\textsc{half}, agnostic $\\det$', 'logdethalf': '\\textsc{half}, agnostic $\\log\\det$',
        'taskhalf': '\\textsc{half}, task-aware',
        'c_hdet': ('weight from data, degenerate', '\\textsc{valid} vs.\\ \\textsc{half}, $\\det$'),
        'c_hlogdet': ('weight from data, agnostic', '\\textsc{valid} vs.\\ \\textsc{half}, $\\log\\det$'),
        'c_htask': ('weight from data, task-aware', '\\textsc{valid} vs.\\ \\textsc{half}, task-aware'),
        'detquarter': '\\textsc{quarter}, agnostic $\\det$', 'logdetquarter': '\\textsc{quarter}, agnostic $\\log\\det$',
        'taskquarter': '\\textsc{quarter}, task-aware',
        'c_qdet': ('weight from data, degenerate', '\\textsc{valid} vs.\\ \\textsc{quarter}, $\\det$'),
        'c_qlogdet': ('weight from data, agnostic', '\\textsc{valid} vs.\\ \\textsc{quarter}, $\\log\\det$'),
        'c_qtask': ('weight from data, task-aware', '\\textsc{valid} vs.\\ \\textsc{quarter}, task-aware'),
        'short_none': '$Q_0=0$ ($=$ \\textsc{flat}, see text)', 'full': '\\textsc{full} payload',
        'b_none': '$Q_0=0$', 'b_flat': 'constant optimism', 'b_agn': 'agnostic prior', 'b_task': 'task-aware prior',
        'b_agn_perm': 'agnostic, permuted', 'b_task_perm': 'task-aware, permuted',
        'd_rank_agn': 'ranking, agnostic', 'd_rank_task': 'ranking, task-aware',
        'd_spec': 'specification', 'd_opt': 'optimism',
        'd_level_agn': 'initial values, agnostic', 'd_level_task': 'initial values, task-aware',
        'fam_add': 'additive noise', 'fam_deg': 'sensor degradation',
        'qeps_none_long': '$\\varepsilon$-greedy from $Q_0=0$',
        'v_agn': 'agnostic', 'v_task': 'task-aware',
        'b_agn_only': 'agnostic, no learning', 'b_task_only': 'task-aware, no learning',
        'qeps': '$\\varepsilon$-greedy Q-learning', 'ucb': 'UCB', 'ts': 'Thompson sampling',
        'p_agnostic': 'agnostic', 'p_task': 'task-aware', 'p_agnostic_valid': 'agnostic, validated',
        'p_task_valid': 'task-aware, validated',
        'b_agn_shift': 'agnostic, shifted', 'b_task_shift': 'task-aware, shifted',
    },
    'pt': {
        'none': '$Q_0=0$ (sem prior)', 'flat': '$Q_0=\\beta$ (otimismo constante)',
        'det': '\\textsc{rl}, agnóstico $\\det$', 'logdet': '\\textsc{rl}, agnóstico $\\log\\det$',
        'task': '\\textsc{rl}, por tarefa', 'taskinit': '\\textsc{init}, por tarefa',
        'detvalid': '\\textsc{valid}, agnóstico $\\det$', 'logdetvalid': '\\textsc{valid}, agnóstico $\\log\\det$',
        'taskvalid': '\\textsc{valid}, por tarefa',
        'detperm': '\\textsc{perm}, agnóstico $\\det$', 'logdetperm': '\\textsc{perm}, agnóstico $\\log\\det$',
        'taskperm': '\\textsc{perm}, por tarefa',
        'c_lvl_det': ('valores iniciais, degenerado', '$\\det$ permutado vs.\\ \\textsc{flat}'),
        'c_lvl_logdet': ('valores iniciais, agnóstico', '$\\log\\det$ permutado vs.\\ \\textsc{flat}'),
        'c_lvl_task': ('valores iniciais, por tarefa', 'por tarefa permutado vs.\\ \\textsc{flat}'),
        'c_rk_det': ('ranking, degenerado', '$\\det$ vs.\\ $\\det$ permutado'),
        'c_rk_logdet': ('ranking, agnóstico', '$\\log\\det$ vs.\\ $\\log\\det$ permutado'),
        'c_rk_task': ('ranking, por tarefa', 'por tarefa vs.\\ permutado'),
        'odedet': '\\textsc{ode}, agnóstico', 'odetask': '\\textsc{ode}, por tarefa', 'rand': '\\textsc{rand}',
        'c_opt': ('otimismo', '$Q_0=\\beta$ vs.\\ $Q_0=0$'),
        'c_task': ('prior, por tarefa', 'por tarefa vs.\\ \\textsc{flat}'),
        'c_logdet': ('prior, agnóstico', 'agnóstico $\\log\\det$ vs.\\ \\textsc{flat}'),
        'c_det': ('prior, degenerado', 'agnóstico $\\det$ vs.\\ \\textsc{flat}'),
        'c_spec': ('especificação', 'por tarefa vs.\\ agnóstico $\\log\\det$'),
        'c_vdet': ('validação, degenerado', '\\textsc{valid} vs.\\ fixo, $\\det$'),
        'c_vlogdet': ('validação, agnóstico', '\\textsc{valid} vs.\\ fixo, $\\log\\det$'),
        'c_vtask': ('validação, por tarefa', '\\textsc{valid} vs.\\ fixo, por tarefa'),
        'c_vdetflat': ('$\\det$ validado vs.\\ otimismo', '\\textsc{valid} $\\det$ vs.\\ \\textsc{flat}'),
        'dethalf': '\\textsc{half}, agnóstico $\\det$', 'logdethalf': '\\textsc{half}, agnóstico $\\log\\det$',
        'taskhalf': '\\textsc{half}, por tarefa',
        'c_hdet': ('peso pelos dados, degenerado', '\\textsc{valid} vs.\\ \\textsc{half}, $\\det$'),
        'c_hlogdet': ('peso pelos dados, agnóstico', '\\textsc{valid} vs.\\ \\textsc{half}, $\\log\\det$'),
        'c_htask': ('peso pelos dados, por tarefa', '\\textsc{valid} vs.\\ \\textsc{half}, por tarefa'),
        'detquarter': '\\textsc{quarter}, agnóstico $\\det$', 'logdetquarter': '\\textsc{quarter}, agnóstico $\\log\\det$',
        'taskquarter': '\\textsc{quarter}, por tarefa',
        'c_qdet': ('peso pelos dados, degenerado', '\\textsc{valid} vs.\\ \\textsc{quarter}, $\\det$'),
        'c_qlogdet': ('peso pelos dados, agnóstico', '\\textsc{valid} vs.\\ \\textsc{quarter}, $\\log\\det$'),
        'c_qtask': ('peso pelos dados, por tarefa', '\\textsc{valid} vs.\\ \\textsc{quarter}, por tarefa'),
        'short_none': '$Q_0=0$ ($=$ \\textsc{flat}, ver texto)', 'full': 'carga \\textsc{full}',
        'b_none': '$Q_0=0$', 'b_flat': 'otimismo constante', 'b_agn': 'prior agnóstico',
        'b_agn_perm': 'agnóstico, permutado', 'b_task_perm': 'por tarefa, permutado',
        'd_rank_agn': 'ranking, agnóstico', 'd_rank_task': 'ranking, por tarefa',
        'd_spec': 'especificação', 'd_opt': 'otimismo',
        'd_level_agn': 'valores iniciais, agnóstico', 'd_level_task': 'valores iniciais, por tarefa',
        'fam_add': 'ruído aditivo', 'fam_deg': 'degradação de sensores',
        'qeps_none_long': '$\\varepsilon$-greedy a partir de $Q_0=0$',
        'v_agn': 'agnóstico', 'v_task': 'por tarefa',
        'b_task': 'prior por tarefa', 'b_agn_only': 'agnóstico, sem aprendizado',
        'b_task_only': 'por tarefa, sem aprendizado',
        'qeps': 'Q-learning $\\varepsilon$-greedy', 'ucb': 'UCB', 'ts': 'Thompson sampling',
        'p_agnostic': 'agnóstico', 'p_task': 'por tarefa', 'p_agnostic_valid': 'agnóstico, validado',
        'p_task_valid': 'por tarefa, validado',
        'b_agn_shift': 'agnóstico, deslocado', 'b_task_shift': 'por tarefa, deslocado',
    },
}

# Families of the case-study contrasts; the Holm adjustment is applied within
# each family (over its contrasts and the four regimes).
FAMILIES = [
    [('flat', 'none', 'c_opt')],
    [('detperm', 'flat', 'c_lvl_det'), ('logdetperm', 'flat', 'c_lvl_logdet'),
     ('taskperm', 'flat', 'c_lvl_task'), ('det', 'detperm', 'c_rk_det'),
     ('logdet', 'logdetperm', 'c_rk_logdet'), ('task', 'taskperm', 'c_rk_task'),
     ('task', 'logdet', 'c_spec')],
    [('det', 'flat', 'c_det'), ('logdet', 'flat', 'c_logdet'), ('task', 'flat', 'c_task')],
    [('detvalid', 'det', 'c_vdet'), ('logdetvalid', 'logdet', 'c_vlogdet'),
     ('taskvalid', 'task', 'c_vtask'), ('detvalid', 'flat', 'c_vdetflat')],
    # validated prior against data-free weights (w = 0.5 and w = 0.25)
    [('detvalid', 'dethalf', 'c_hdet'), ('logdetvalid', 'logdethalf', 'c_hlogdet'),
     ('taskvalid', 'taskhalf', 'c_htask'), ('detvalid', 'detquarter', 'c_qdet'),
     ('logdetvalid', 'logdetquarter', 'c_qlogdet'), ('taskvalid', 'taskquarter', 'c_qtask')],
]
CONTRASTS = [c for fam in FAMILIES for c in fam]


def write(path, lines):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


def tab_heldout(H, dst, lang, metric='f1_macro', name='heldout'):
    rows = ['none', 'flat', None, 'detperm', 'logdetperm', 'taskperm', None,
            'det', 'logdet', 'task', 'taskinit', None,
            'dethalf', 'logdethalf', 'taskhalf', None, 'detquarter', 'logdetquarter', 'taskquarter', None,
            'detvalid', 'logdetvalid', 'taskvalid', None, 'odedet', 'odetask', 'rand']
    nd = 3 if metric != 'miss' else 2
    rows = [k for k in rows if k is None or any(mean_sd(H, k, sc, metric) for sc in SC)]
    rows = [k for i, k in enumerate(rows) if k is not None or (i and rows[i - 1] is not None)]
    best = {sc: num(max(mean_sd(H, k, sc, metric)[0] for k in rows if k and mean_sd(H, k, sc, metric)), nd)
            for sc in SC}                                # bold: equal to the best after rounding
    L = []
    for k in rows:
        if k is None:
            L.append('\\midrule')
            continue
        cells = []
        for sc in SC:
            ms = mean_sd(H, k, sc, metric)
            if ms is None:
                cells.append('--')
                continue
            m, sd, _ = ms
            v = num(m, nd, lang)
            v = f'\\textbf{{{v}}}' if num(m, nd) == best[sc] else v
            cells.append(f'{v}\\,({num(sd, nd, lang)})')
        L.append(f'{LBL[lang][k]} & ' + ' & '.join(cells) + ' \\\\')
    write(os.path.join(dst, f'tab_{name}_{lang}.tex'), L)


def contrast_grid(H, families, metric='f1_macro'):
    """Paired contrasts; Holm-adjusted p-values within each family of contrasts."""
    G = {}
    for fam in families:
        g = {(a, b, sc): paired(H, a, b, sc, metric) for a, b, _ in fam for sc in SC}
        keys = list(g)
        adj = holm([g[k]['p'] if g[k] else None for k in keys])
        for k, pa in zip(keys, adj):
            if g[k]:
                g[k]['padj'] = pa
        G.update(g)
    return G


def tab_contrasts(H, dst, lang, metric='f1_macro', name='contrasts'):
    G = contrast_grid(H, FAMILIES, metric)
    L = []
    for fi, fam in enumerate(FAMILIES):
        for a, b, key in fam:
            what, lbl = LBL[lang][key]
            L.append(f'{what} & {lbl} & ' + ' & '.join(fmt_diff(G[(a, b, sc)], lang) for sc in SC) + ' \\\\')
        if fi < len(FAMILIES) - 1:
            L.append('\\midrule')
    write(os.path.join(dst, f'tab_{name}_{lang}.tex'), L)
    return G


def tab_beta(HB, H, dst, lang):
    """Information beyond optimism (prior - flat) for three optimism levels."""
    L, cells_p = [], []
    for key, lbl in (('flat', LBL[lang]['c_opt'][1]), ('task', LBL[lang]['c_task'][1]),
                     ('logdet', LBL[lang]['c_logdet'][1]), ('det', LBL[lang]['c_det'][1]),
                     ('spec', LBL[lang]['c_spec'][1])):
        for b, Hx in (('0.15', HB['0.15']), ('0.3', H), ('0.6', HB['0.6'])):
            a, ref = {'flat': ('flat', 'none'), 'spec': ('task', 'logdet')}.get(key, (key, 'flat'))
            ps = [paired(Hx, a, ref, sc) for sc in SC]
            cells_p += [p for p in ps if p]
            L.append((lbl, b, ps))
        L.append(None)
    for p, pa in zip(cells_p, holm([p['p'] for p in cells_p])):
        p['padj'] = pa
    out = []
    for r in L[:-1]:
        if r is None:
            out.append('\\midrule')
            continue
        lbl, b, ps = r
        out.append(f'{lbl} & {num(float(b), 2, lang)} & ' + ' & '.join(fmt_diff(p, lang) for p in ps) + ' \\\\')
    write(os.path.join(dst, f'tab_beta_{lang}.tex'), out)


def tab_short(S, dst, lang):
    rows = [('rl_no_ode', 'anom', 'short_none'), ('rl', 'blind_det', 'det'), ('rl', 'blind_logdet', 'logdet'),
            ('rl', 'anom', 'task'), None, ('ode', 'blind_det', 'odedet'), ('ode', 'anom', 'odetask'),
            ('full', 'anom', 'full'), ('rand', 'anom', 'rand')]
    L = []
    for r in rows:
        if r is None:
            L.append('\\midrule')
            continue
        pol, cfg, key = r
        cells = []
        for sc in SC:
            v = [p[pol]['f1_macro'] for p in S[cfg][sc].values() if pol in p]
            cells.append(num(float(np.mean(v)), 3, lang) if v else '--')
        L.append(f'{LBL[lang][key]} & ' + ' & '.join(cells) + ' \\\\')
    write(os.path.join(dst, f'tab_short_{lang}.tex'), L)


# ---------------------------------------------------------------- benchmark
def boot(x, n=4000, seed=0):
    """[mean, bootstrap 2.5%, 97.5%, two-sided t-test p-value of mean = 0]."""
    x = np.asarray(x, dtype=float)
    m = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(axis=1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)), tp(x)]


def bench_summary():
    out = {}
    for p in sorted(glob.glob(os.path.join(OUT, 'bench', 'instances_*.json'))):
        tag = os.path.basename(p)[len('instances_'):-5]
        D = load(p)
        rows, cfg = D['rows'], D['config']
        S = {'config': {k: cfg[k] for k in ('family', 'instances', 'J', 'K', 'T', 'train', 'short', 'betas',
                                            'learners', 'priors')},
             'n_actions': float(np.mean([r['n_actions'] for r in rows])), 'delta': {}}
        for d in sorted({r['delta'] for r in rows}):
            R = [r for r in rows if r['delta'] == d]
            g = lambda k: np.array([r[k] for r in R])
            cell = {'n': len(R)}
            for k in ('prioronly_agnostic', 'prioronly_task'):
                if k in R[0]:
                    cell[k] = boot(g(k))
            for beta in cfg['betas']:
                bs = f'{beta:g}'
                for L in cfg['learners']:
                    for pr in cfg['priors']:
                        key = f'{L}|{pr}|{bs}'
                        if f'{key}|long' not in R[0]:
                            continue
                        for h in ('short', 'long', 'cum'):
                            if f'{key}|{h}' not in R[0]:
                                continue
                            cell[f'{key}|{h}'] = boot(g(f'{key}|{h}'))
                            for suf, ref in (('vsperm', pr + '_perm'), ('vsagn', 'agnostic'),
                                             ('vshalf', pr.replace('_valid', '_half')),
                                             ('vsbase', pr.replace('_shift', ''))):
                                if suf == 'vsperm' and pr not in ('agnostic', 'task'):
                                    continue
                                if suf == 'vsbase' and not pr.endswith('_shift'):
                                    continue
                                if suf == 'vsagn' and pr != 'task':
                                    continue
                                if suf == 'vshalf' and not pr.endswith('_valid'):
                                    continue
                                rk = f'{L}|{ref}|{bs}|{h}'
                                if rk in R[0]:
                                    cell[f'{key}|{h}|{suf}'] = boot(g(f'{key}|{h}') - g(rk))
                            if pr != 'flat' and f'{L}|flat|{bs}|{h}' in R[0]:
                                diff = g(f'{key}|{h}') - g(f'{L}|flat|{bs}|{h}')
                                cell[f'{key}|{h}|vsflat'] = boot(diff)
                                cell[f'{key}|{h}|pct_worse_flat'] = float(100 * np.mean(diff > 1e-9))
                            if pr != 'none':
                                cell[f'{key}|{h}|vsnone'] = boot(g(f'{key}|{h}') - g(f'{L}|none|{bs}|{h}'))
                            if pr.endswith('_valid'):
                                base = pr.replace('_valid', '')
                                cell[f'{key}|{h}|vsfixed'] = boot(g(f'{key}|{h}') - g(f'{L}|{base}|{bs}|{h}'))
                        if pr.endswith('_valid'):
                            cell[f'{key}|w_short'] = boot(g(f'{key}|w_short'))
                            cell[f'{key}|w_long'] = boot(g(f'{key}|w_long'))
            S['delta'][f'{d:.1f}'] = cell
        out[tag] = S
    return out


def tab_bench_main(B, dst, lang, tag='add_J6K6T6', deltas=('0.0', '0.2', '0.5')):
    S = B[tag]['delta']
    L = []
    for pr, key in (('none', 'b_none'), ('flat', 'b_flat'), ('agnostic_perm', 'b_agn_perm'),
                    ('task_perm', 'b_task_perm'), ('agnostic', 'b_agn'), ('task', 'b_task')):
        if f'qeps|{pr}|0.3|short' not in S[deltas[0]]:
            continue
        cells = [num(S[d][f'qeps|{pr}|0.3|{h}'][0], 3, lang) for h in ('short', 'long') for d in deltas]
        L.append(f'{LBL[lang][key]} & ' + ' & '.join(cells) + ' \\\\')
    L.append('\\midrule')
    for pr, key in (('agnostic', 'b_agn_only'), ('task', 'b_task_only')):
        cells = ['--'] * len(deltas) + [num(S[d][f'prioronly_{pr}'][0], 3, lang) for d in deltas]
        L.append(f'{LBL[lang][key]} & ' + ' & '.join(cells) + ' \\\\')
    write(os.path.join(dst, f'tab_bench_{lang}.tex'), L)


def tab_bench_shift(B, dst, lang, tag='shift_add_J6K6T6', deltas=('0.0', '0.5')):
    """Mean regret by initialization and learner (short, training, long), with
    the shifted priors Q0 = beta*(u - 1), one block per delta; lowest value per
    column and block in bold."""
    if tag not in B:
        return
    inits = (('none', 'b_none'), ('flat', 'b_flat'), ('agnostic', 'b_agn'), ('task', 'b_task'),
             ('agnostic_shift', 'b_agn_shift'), ('task_shift', 'b_task_shift'))
    cols = [(Ln, h) for Ln in ('qeps', 'ucb', 'ts') for h in ('short', 'cum', 'long')]
    L = []
    for bi, d in enumerate(deltas):
        S = B[tag]['delta'][d]
        best = {c: min(num(S[f'{c[0]}|{pr}|0.3|{c[1]}'][0], 3, 'en') for pr, _ in inits) for c in cols}
        if bi:
            L.append('\\midrule')
        dd = '0' if float(d) == 0 else num(float(d), 1, lang)
        L.append(f'\\multicolumn{{{len(cols) + 1}}}{{@{{}}l}}{{$\\delta={dd}$}} \\\\')
        for pr, key in inits:
            cells = []
            for c in cols:
                v = num(S[f'{c[0]}|{pr}|0.3|{c[1]}'][0], 3, lang)
                cells.append(f'\\textbf{{{v}}}' if num(S[f'{c[0]}|{pr}|0.3|{c[1]}'][0], 3, 'en') == best[c] else v)
            L.append(f'\\quad {LBL[lang][key]} & ' + ' & '.join(cells) + ' \\\\')
    write(os.path.join(dst, f'tab_shift_{lang}.tex'), L)


def tab_bench_noLearn(B, dst, lang, deltas=('0.0', '0.1', '0.2', '0.3', '0.4', '0.5')):
    """Regret of the arg max of each prior without learning, both calibration-
    error families, with the long-horizon regret of epsilon-greedy Q-learning
    from Q0 = 0 as reference."""
    L = []
    for fi, (tag, fk) in enumerate((('add_J6K6T6', 'fam_add'), ('degrade_J6K6T6', 'fam_deg'))):
        if tag not in B:
            continue
        C = B[tag]['delta']
        if fi:
            L.append('\\midrule')
        L.append(f'\\multicolumn{{{len(deltas) + 1}}}{{@{{}}l}}{{{LBL[lang][fk]}}} \\\\')
        for k, key in (('prioronly_agnostic', 'b_agn_only'), ('prioronly_task', 'b_task_only'),
                       ('qeps|none|0.3|long', 'qeps_none_long')):
            L.append(f'\\quad {LBL[lang][key]} & ' + ' & '.join(num(C[d][k][0], 3, lang) for d in deltas) + ' \\\\')
    write(os.path.join(dst, f'tab_nolearn_{lang}.tex'), L)


def sigcell(v, lang, padj=None):
    """Mean difference with a star when its Holm-adjusted p-value is below 0.05."""
    star = '$^{\\ast}$' if (padj is not None and padj < 0.05) else ''
    return f'{mnum(v[0], 3, lang, True)}{star}'


def holm_cells(cells):
    """cells: list of [mean, lo, hi, p] or None; returns the Holm-adjusted p-values."""
    return holm([c[3] if c else None for c in cells])


# Components of Eq. (6): optimism (flat - none), initial values (permuted prior
# - flat), ranking (prior - permuted prior) and specification (task - agnostic).
DECOMP = (('d_opt', 'flat', 'vsnone'), ('d_level_agn', 'agnostic_perm', 'vsflat'),
          ('d_level_task', 'task_perm', 'vsflat'), ('d_rank_agn', 'agnostic', 'vsperm'),
          ('d_rank_task', 'task', 'vsperm'), ('d_spec', 'task', 'vsagn'))
HORIZONS = ('short', 'cum', 'long')
# Distinct runs only: delta = 0 is the same run in both families.
SETTINGS = (('add_J6K6T6', '0.0'), ('add_J6K6T6', '0.5'), ('degrade_J6K6T6', '0.5'))
SETTINGS_J8 = (('add_J8K8T8', '0.0'), ('add_J8K8T8', '0.5'))


def tab_bench_decomp(B, dst, lang, settings=SETTINGS, name='decomp'):
    """Components of Eq. (6) per learner, for each setting (family, delta) and
    horizon (short, training, long); Holm correction over all cells of the table."""
    if any(tag not in B for tag, _ in settings):
        return None, None
    rows = []
    for Ln in ('qeps', 'ucb', 'ts'):
        for key, pr, suf in DECOMP:
            cells = [B[tag]['delta'][d].get(f'{Ln}|{pr}|0.3|{h}|{suf}') for h in HORIZONS for tag, d in settings]
            rows.append((Ln, key, cells))
    adj = holm_cells([c for _, _, cells in rows for c in cells])
    L, i = [], 0
    ncol = 1 + len(HORIZONS) * len(settings)
    for Ln, key, cells in rows:
        if key == DECOMP[0][0]:
            if Ln != 'qeps':
                L.append('\\midrule')
            L.append(f'\\multicolumn{{{ncol}}}{{@{{}}l}}{{{LBL[lang][Ln]}}} \\\\')
        txt = []
        for c in cells:
            txt.append(sigcell(c, lang, adj[i]) if c else '--')
            i += 1
        L.append(f'\\quad {LBL[lang][key]} & ' + ' & '.join(txt) + ' \\\\')
    write(os.path.join(dst, f'tab_{name}_{lang}.tex'), L)
    return rows, adj


def tab_bench_valid(B, dst, lang, tag='add_J6K6T6', deltas=('0.0', '0.5')):
    """Validated prior minus fixed prior and minus fixed shrinkage (w = 0.5):
    short, long and whole-training (cumulative) regret."""
    C = B[tag]['delta']
    rows = []
    for Ln in ('qeps', 'ucb', 'ts'):
        for pr, key in (('agnostic', 'v_agn'), ('task', 'v_task')):
            for d in deltas:
                cells = [C[d].get(f'{Ln}|{pr}_valid|0.3|{h}|{suf}')
                         for suf in ('vsfixed', 'vshalf') for h in ('short', 'long', 'cum')]
                rows.append((Ln, pr, key, d, cells))
    adj = holm_cells([c for *_, cells in rows for c in cells])
    L, i = [], 0
    for j, (Ln, pr, key, d, cells) in enumerate(rows):
        txt = []
        for c in cells:
            txt.append(sigcell(c, lang, adj[i]) if c else '--')
            i += 1
        name = LBL[lang][Ln] if (pr == 'agnostic' and d == deltas[0]) else ''
        L.append(f'{name} & {LBL[lang][key]} & {num(float(d), 1, lang)} & ' + ' & '.join(txt) + ' \\\\')
        if pr == 'task' and d == deltas[-1] and Ln != 'ts':
            L.append('\\midrule')
    write(os.path.join(dst, f'tab_valid_{lang}.tex'), L)
    return rows, adj


def tab_bench_learners(B, dst, lang, deltas=('0.0', '0.5')):
    """Regret difference to the flat-optimism learner, per learner and prior,
    for both calibration-error families, short and long horizon."""
    fams = [t for t in ('add_J6K6T6', 'degrade_J6K6T6') if t in B]
    rows = []
    for Ln in ('qeps', 'ucb', 'ts'):
        for pr in ('agnostic', 'task', 'agnostic_valid', 'task_valid'):
            cells = []
            for tag in fams:
                for h in ('short', 'long'):
                    for d in deltas:
                        S = B[tag]['delta'].get(d, {})
                        cells.append(S.get(f'{Ln}|{pr}|0.3|{h}|vsflat'))
            rows.append((Ln, pr, cells))
    adj = holm_cells([c for *_, cells in rows for c in cells])
    L, i = [], 0
    for Ln, pr, cells in rows:
        txt = []
        for c in cells:
            txt.append(sigcell(c, lang, adj[i]) if c else '--')
            i += 1
        name = LBL[lang][Ln] if pr == 'agnostic' else ''
        L.append(f'{name} & {LBL[lang]["p_" + pr]} & ' + ' & '.join(txt) + ' \\\\')
        if pr == 'task_valid' and Ln != 'ts':
            L.append('\\midrule')
    write(os.path.join(dst, f'tab_learners_{lang}.tex'), L)
    return rows, adj


# ---------------------------------------------------------------- numbers
def numbers(H, HB, S, B, dst, extra=None):
    N = {lang: {} for lang in LANGS}

    def put(name, val, nd=3, sign=False, raw=False):
        for lang in LANGS:
            if raw:
                N[lang][name] = str(val)
            else:
                N[lang][name] = f'\\ensuremath{{{num(val, nd, lang, sign)}}}'

    for sc in SC:
        t = TAG[sc]
        for k in LEARNERS:
            ms = mean_sd(H, k, sc)
            if ms:
                put(f'ho{t}{k}', ms[0])
            ms = mean_sd(H, k, sc, 'miss')
            if ms:
                put(f'ho{t}{k}miss', ms[0], 2)
        for k in LEARNERS:
            ms = mean_sd(H, k, sc, 'reward_mean')
            if ms:
                put(f'ho{t}{k}rew', ms[0])
        for a, b, _ in CONTRASTS + [('task', 'none', ''), ('task', 'taskinit', ''), ('det', 'none', '')]:
            p = paired(H, a, b, sc)
            if p:
                put(f'd{t}{a}{b}', p['mean'], 3, True)
                put(f'd{t}{a}{b}lo', p['lo'], 3, True)
                put(f'd{t}{a}{b}hi', p['hi'], 3, True)
            p = paired(H, a, b, sc, 'reward_mean')
            if p:
                put(f'r{t}{a}{b}', p['mean'], 3, True)
                put(f'r{t}{a}{b}lo', p['lo'], 3, True)
                put(f'r{t}{a}{b}hi', p['hi'], 3, True)
        for b in ('0.15', '0.6'):
            w = 'Low' if b == '0.15' else 'High'
            for a, ref in (('task', 'flat'), ('det', 'flat'), ('logdet', 'flat'), ('flat', 'none'),
                           ('task', 'logdet')):
                p = paired(HB[b], a, ref, sc)
                if p:
                    put(f'b{w}{t}{a}{ref}', p['mean'], 3, True)
                    put(f'b{w}{t}{a}{ref}lo', p['lo'], 3, True)
                    put(f'b{w}{t}{a}{ref}hi', p['hi'], 3, True)
        v = list(series(H, 'none', sc).values())
        if v:
            put(f'none{t}min', min(v))
            put(f'none{t}max', max(v))
        for pol, cfg, name in [('ode', 'anom', 'odetask'), ('ode', 'blind_det', 'odedet'), ('rl', 'anom', 'rltask'),
                               ('rl', 'blind_logdet', 'rllogdet'), ('rl', 'blind_det', 'rldet'),
                               ('rl_no_ode', 'anom', 'none'), ('full', 'anom', 'full'), ('rand', 'anom', 'rand')]:
            vals = [p[pol]['f1_macro'] for p in S[cfg][sc].values() if pol in p]
            if vals:
                put(f'sh{t}{name}', float(np.mean(vals)))
    put('nblocks', mean_sd(H, 'task', 'ideal')[2], raw=True)
    # share of short-horizon dispatches whose reward is below a given initial value
    below = {0.3: [], 0.6: []}
    for sc in SC:
        r = []
        for f in glob.glob(os.path.join(OUT, 'short', 'anom', 's*', sc, '*_records.jsonl')):
            with open(f, encoding='utf-8') as fh:
                r += [json.loads(line)['reward'] for line in fh if line.strip()]
        if r:
            r = np.array(r)
            for thr in below:
                below[thr].append(100.0 * float(np.mean(r < thr)))
    for thr, w in ((0.3, 'Three'), (0.6, 'Six')):
        if below[thr]:
            put(f'pctBelow{w}Min', min(below[thr]), 0)
            put(f'pctBelow{w}Max', max(below[thr]), 0)

    for tag, pre in (('add_J6K6T6', 'b'), ('degrade_J6K6T6', 'g'), ('add_J8K8T8', 'bb'),
                     ('shift_add_J6K6T6', 'sh')):
        if tag not in B:
            continue
        put(f'{pre}ninst', B[tag]['config']['instances'], raw=True)
        put(f'{pre}nact', B[tag]['n_actions'], 0)
        for d, w in WORDS.items():
            C = B[tag]['delta'].get(d)
            if not C:
                continue
            for L, Lw in (('qeps', 'Q'), ('ucb', 'U'), ('ts', 'T')):
                for pr, Pw in (('none', 'None'), ('flat', 'Flat'), ('agnostic', 'Agn'), ('task', 'Task'),
                               ('agnostic_valid', 'AgnV'), ('task_valid', 'TaskV'),
                               ('agnostic_perm', 'AgnP'), ('task_perm', 'TaskP'),
                               ('agnostic_half', 'AgnH'), ('task_half', 'TaskH'),
                               ('agnostic_shift', 'AgnSh'), ('task_shift', 'TaskSh')):
                    for h, Hw in (('short', 'S'), ('long', 'L'), ('cum', 'C')):
                        k = f'{L}|{pr}|0.3|{h}'
                        if k in C:
                            put(f'{pre}{Lw}{Pw}{Hw}{w}', C[k][0])
                        for suf, Sw in (('vsflat', 'Fl'), ('vsnone', 'No'), ('vsfixed', 'Fx'),
                                        ('vsperm', 'Pm'), ('vsagn', 'Ag'), ('vshalf', 'Hf'),
                                        ('vsbase', 'Bs')):
                            if f'{k}|{suf}' in C:
                                v = C[f'{k}|{suf}']
                                put(f'{pre}{Lw}{Pw}{Hw}{Sw}{w}', v[0], 3, True)
                                put(f'{pre}{Lw}{Pw}{Hw}{Sw}{w}lo', v[1], 3, True)
                                put(f'{pre}{Lw}{Pw}{Hw}{Sw}{w}hi', v[2], 3, True)
                        if f'{k}|pct_worse_flat' in C:
                            put(f'{pre}{Lw}{Pw}{Hw}Pct{w}', C[f'{k}|pct_worse_flat'], 0)
                    k = f'{L}|{pr}|0.3|w_long'
                    if k in C:
                        put(f'{pre}{Lw}{Pw}W{w}', C[k][0], 2)
                        put(f'{pre}{Lw}{Pw}Ws{w}', C[f'{L}|{pr}|0.3|w_short'][0], 2)
            for pr, Pw in (('agnostic', 'Agn'), ('task', 'Task')):
                if f'prioronly_{pr}' in C:
                    put(f'{pre}Only{Pw}{w}', C[f'prioronly_{pr}'][0])
    if 'beta_add_J6K6T6' in B:
        for d, w in WORDS.items():
            C = B['beta_add_J6K6T6']['delta'].get(d)
            if not C:
                continue
            for beta, bw in (('0.1', 'BOne'), ('0.3', 'BThree'), ('0.6', 'BSix'), ('1', 'BTen')):
                for pr, Pw in (('flat', 'Flat'), ('agnostic', 'Agn'), ('task', 'Task')):
                    for h, Hw in (('short', 'S'), ('long', 'L'), ('cum', 'C')):
                        k = f'qeps|{pr}|{beta}|{h}|' + ('vsnone' if pr == 'flat' else 'vsflat')
                        if k in C:
                            put(f'beta{bw}{Pw}{Hw}{w}', C[k][0], 3, True)
                        k = f'qeps|task|{beta}|{h}|vsagn'
                        if pr == 'task' and k in C:
                            put(f'beta{bw}Spec{Hw}{w}', C[k][0], 3, True)
    for k, v in (extra or {}).items():
        put(k, *v) if isinstance(v, tuple) else put(k, v, raw=True)
    for lang in LANGS:
        with open(os.path.join(dst, f'numbers_{lang}.tex'), 'w', encoding='utf-8', newline='\n') as f:
            f.write('%% generated by scripts/article_v13/tables_v14.py; do not edit\n')
            for k, v in sorted(N[lang].items()):
                if re.fullmatch(r'[A-Za-z]+', k):
                    f.write(f'\\newcommand{{\\{k}}}{{{v}}}\n')
                else:
                    raise ValueError(f'macro name with non-letters: {k}')
    return N


def tab_bench_beta(B, dst, lang):
    if 'beta_add_J6K6T6' not in B:
        return
    C = B['beta_add_J6K6T6']['delta']
    rows = []
    for pr, key, ref in (('flat', 'b_flat', 'vsnone'), ('agnostic', 'b_agn', 'vsflat'), ('task', 'b_task', 'vsflat')):
        for beta in ('0.1', '0.3', '0.6', '1'):
            cells = [C[d].get(f'qeps|{pr}|{beta}|{h}|{ref}') for h in ('short', 'long')
                     for d in ('0.0', '0.5')]
            rows.append((pr, key, beta, cells))
    adj = holm_cells([c for *_, cells in rows for c in cells])
    L, i = [], 0
    for pr, key, beta, cells in rows:
        txt = []
        for c in cells:
            txt.append(sigcell(c, lang, adj[i]) if c else '--')
            i += 1
        L.append(f'{LBL[lang][key]} & {num(float(beta), 1, lang)} & ' + ' & '.join(txt) + ' \\\\')
        if beta == '1' and pr != 'task':
            L.append('\\midrule')
    write(os.path.join(dst, f'tab_bench_beta_{lang}.tex'), L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'paper', 'generated'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    H, S = heldout('heldout'), short()
    HB = {b: heldout(f'heldout_beta{b}') for b in ('0.15', '0.6')}
    # beta runs: the Q0 = 0 learner does not depend on beta
    B = bench_summary()
    with open(os.path.join(OUT, 'bench_summary.json'), 'w') as f:
        json.dump(B, f)
    extra = {}
    for lang in LANGS:
        tab_heldout(H, a.out, lang)
        G = tab_contrasts(H, a.out, lang)
        tab_contrasts(H, a.out, lang, 'reward_mean', 'contrasts_reward')
        tab_short(S, a.out, lang)
        tab_beta(HB, H, a.out, lang)
        tab_heldout(H, a.out, lang, 'miss', 'heldout_miss')
        if 'add_J6K6T6' in B:
            tab_bench_main(B, a.out, lang)
            tab_bench_learners(B, a.out, lang)
            drows, dadj = tab_bench_decomp(B, a.out, lang)
            jrows, jadj = tab_bench_decomp(B, a.out, lang, SETTINGS_J8, 'decomp_j8')
            vrows, vadj = tab_bench_valid(B, a.out, lang)
            tab_bench_noLearn(B, a.out, lang)
        tab_bench_beta(B, a.out, lang)
        tab_bench_shift(B, a.out, lang)
    # counts of Holm-significant cells, for the text
    W = {'qeps': 'Q', 'ucb': 'U', 'ts': 'T'}
    HW = {'short': 'S', 'cum': 'C', 'long': 'L'}
    for rows, adj, pre, ns in ((drows, dadj, '', len(SETTINGS)), (jrows, jadj, 'BB', len(SETTINGS_J8))):
        if rows is None:
            continue
        extra[f'nCellsDecomp{pre}'] = sum(1 for *_, cells in rows for c in cells if c)
        i = 0
        cnt = defaultdict(lambda: [0, 0, 0])           # [negative significant, positive significant, cells]
        for Ln, key, cells in rows:
            for j, c in enumerate(cells):
                h = HW[HORIZONS[j // ns]]              # cells: horizon x setting
                if c:
                    for k in ((key, h), (key, h, W[Ln])):
                        cnt[k][2] += 1
                        if adj[i] < 0.05:
                            cnt[k][0 if c[0] < 0 else 1] += 1
                i += 1
        for k, (neg, pos, n) in cnt.items():
            nm = pre + ''.join(w.capitalize() for w in k[0][2:].split('_')) + ''.join(k[1:])
            extra[f'cnt{nm}Neg'] = neg
            extra[f'cnt{nm}Pos'] = pos
            extra[f'cnt{nm}N'] = n
    extra['nCellsValid'] = sum(1 for *_, cells in vrows for c in cells if c)
    # bounds quoted in the text: UCB and Thompson sampling in the settings of the
    # decomposition table (long-horizon regret of the unshifted initializations,
    # largest absolute long-horizon component) and the largest long-horizon
    # difference between a shifted and the corresponding fixed prior (all deltas)
    unshifted = ('none', 'flat', 'agnostic', 'task', 'agnostic_perm', 'task_perm')
    extra['maxLongUT'] = (max(B[t]['delta'][d][f'{Ln}|{p}|0.3|long'][0]
                              for t, d in SETTINGS for Ln in ('ucb', 'ts') for p in unshifted), 3)
    extra['maxLongCompUT'] = (max(abs(c[0]) for Ln, _, cells in drows if Ln != 'qeps'
                                  for j, c in enumerate(cells) if c and HORIZONS[j // len(SETTINGS)] == 'long'), 3)
    if 'shift_add_J6K6T6' in B:
        C = B['shift_add_J6K6T6']['delta']
        extra['maxShiftLongUT'] = (max(abs(C[d][f'{Ln}|{p}_shift|0.3|long'][0] - C[d][f'{Ln}|{p}|0.3|long'][0])
                                       for d in C for Ln in ('ucb', 'ts') for p in ('agnostic', 'task')), 3)
    # validated minus fixed prior in the settings of the validation table
    C = B['add_J6K6T6']['delta']

    def vmax(learners, horizons):
        return max(abs(C[d][f'{Ln}|{p}_valid|0.3|{h}|vsfixed'][0]) for d in ('0.0', '0.5')
                   for Ln in learners for p in ('agnostic', 'task') for h in horizons)
    extra['maxValidQ'] = (vmax(['qeps'], HORIZONS), 3)
    extra['maxValidCumUT'] = (vmax(['ucb', 'ts'], ['cum']), 3)
    extra['maxValidLongUT'] = (vmax(['ucb', 'ts'], ['long']), 3)
    extra['pctValidUTaskSZero'] = (100.0 * C['0.0']['ucb|task_valid|0.3|short|vsfixed'][0]
                                   / C['0.0']['ucb|task|0.3|short'][0], 0)
    # final validation weight of the case-study learners (heldout/<cfg>_validw):
    # mean over the six anomalies of a block, then mean and range over blocks
    for cfg, key in (('blind_det', 'det'), ('blind_logdet', 'logdet'), ('anom', 'task')):
        for sc in SC:
            ws = []
            for f in glob.glob(os.path.join(OUT, 'heldout', f'{cfg}_validw', f'{sc}_s*', 'rl_valid_weights.json')):
                ws.append(float(np.mean([v['w'] for v in load(f).values()])))
            if ws:
                extra[f'w{TAG[sc]}{key}'] = (float(np.mean(ws)), 2)
                extra[f'w{TAG[sc]}{key}min'] = (min(ws), 2)
                extra[f'w{TAG[sc]}{key}max'] = (max(ws), 2)
    for (ca, cb, sc), p in G.items():
        if p:
            extra[f'padj{TAG[sc]}{ca}{cb}'] = (p['padj'], 3)
    # mean normalized utility of each case-study prior over the feasible payloads
    import ode_module as om
    combos = om.all_combinations(36.0)

    def norm(v):
        v = np.asarray(v, dtype=float)
        return (v - v.min()) / (v.max() - v.min())
    u_det = norm([c['phi_D'] for c in combos])
    extra['uMeanDet'] = (float(u_det.mean()), 3)
    extra['uFracDetLow'] = (100.0 * float(np.mean(u_det < 0.1)), 0)
    # mean initial value beta*[(1 - w) + w*u] of the det prior for w = 1, 0.5, 0.25
    for w, nm in ((1.0, 'Fixed'), (0.5, 'Half'), (0.25, 'Quarter')):
        extra[f'qInitDet{nm}'] = (0.3 * ((1.0 - w) + w * float(u_det.mean())), 2)
    extra['uMeanLogdet'] = (float(norm([om.criterion_logdet_global(c['fim']) for c in combos]).mean()), 3)
    ut = [float(norm([om.criterion_logdet_anom(c['fim'], a) for c in combos]).mean()) for a in om.ANOMALIES]
    extra['uMeanTaskMin'] = (min(ut), 2)
    extra['uMeanTaskMax'] = (max(ut), 2)
    numbers(H, HB, S, B, a.out, extra)
    print('blocks per held-out cell:', mean_sd(H, 'task', 'ideal')[2], '| bench tags:', sorted(B))


if __name__ == '__main__':
    main()
