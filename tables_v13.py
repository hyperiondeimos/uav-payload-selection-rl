#!/usr/bin/env python3
"""Tables and in-text numbers of the v13 manuscript, in English and Portuguese.

Reads out_v13/ (case study: held-out and short-horizon summaries; benchmark:
instances_*.json) and writes, for each language L in {en, pt}:
  numbers_L.tex              in-text values as LaTeX macros
  tab_*_L.tex                table bodies (rows only)
plus bench_summary.json with the benchmark aggregates used by the figures.
Nothing in the manuscript's tables or text is typed by hand.

    python tables_v13.py --out ../../reports/v13/generated
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out_v13')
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
    'taskinit': ('anom', 'rl_initonly_trained'),
    'detvalid': ('blind_det', 'rl_valid_trained'),
    'logdetvalid': ('blind_logdet', 'rl_valid_trained'),
    'taskvalid': ('anom', 'rl_valid_trained'),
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
            out[seed] = s['mission_resolution']['resolution_rate'] if metric == 'miss' else s[metric]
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
            'pos': int((d > 0).sum()), 'neg': int((d < 0).sum())}


def fmt_diff(p, lang):
    if p is None:
        return '--'
    star = '$^{\\ast}$' if (p['lo'] > 0 or p['hi'] < 0) else ''
    # \ci{mean}{low}{high} (defined in the manuscript) stacks the interval under the mean
    return (f"\\ci{{{mnum(p['mean'], 3, lang, True)}{star}}}"
            f"{{{mnum(p['lo'], 3, lang, True)}}}{{{mnum(p['hi'], 3, lang, True)}}}")


LBL = {
    'en': {
        'none': '$Q_0=0$ (no prior)', 'flat': '$Q_0=\\beta$ (flat optimism)',
        'det': '\\textsc{rl}, agnostic $\\det$', 'logdet': '\\textsc{rl}, agnostic $\\log\\det$',
        'task': '\\textsc{rl}, task-aware', 'taskinit': '\\textsc{init}, task-aware',
        'detvalid': '\\textsc{valid}, agnostic $\\det$', 'logdetvalid': '\\textsc{valid}, agnostic $\\log\\det$',
        'taskvalid': '\\textsc{valid}, task-aware',
        'odedet': '\\textsc{ode}, agnostic', 'odetask': '\\textsc{ode}, task-aware', 'rand': '\\textsc{rand}',
        'c_opt': ('optimism', '$Q_0=\\beta$ vs.\\ $Q_0=0$'),
        'c_task': ('information, task-aware', 'task-aware vs.\\ flat'),
        'c_logdet': ('information, agnostic', 'agnostic $\\log\\det$ vs.\\ flat'),
        'c_det': ('information, degenerate', 'agnostic $\\det$ vs.\\ flat'),
        'c_spec': ('specification', 'task-aware vs.\\ agnostic $\\log\\det$'),
        'c_vdet': ('validation, degenerate', '\\textsc{valid} vs.\\ fixed, $\\det$'),
        'c_vlogdet': ('validation, agnostic', '\\textsc{valid} vs.\\ fixed, $\\log\\det$'),
        'c_vtask': ('validation, task-aware', '\\textsc{valid} vs.\\ fixed, task-aware'),
        'c_vdetflat': ('validated $\\det$ vs.\\ optimism', '\\textsc{valid} $\\det$ vs.\\ flat'),
        'short_none': '$Q_0=0$ ($=$ flat, see text)', 'full': '\\textsc{full} payload',
        'b_none': '$Q_0=0$', 'b_flat': 'flat optimism', 'b_agn': 'agnostic prior', 'b_task': 'task-aware prior',
        'b_agn_only': 'agnostic, no learning', 'b_task_only': 'task-aware, no learning',
        'qeps': '$\\varepsilon$-greedy Q-learning', 'ucb': 'UCB', 'ts': 'Thompson sampling',
        'p_agnostic': 'agnostic', 'p_task': 'task-aware', 'p_agnostic_valid': 'agnostic, validated',
        'p_task_valid': 'task-aware, validated',
    },
    'pt': {
        'none': '$Q_0=0$ (sem prior)', 'flat': '$Q_0=\\beta$ (otimismo constante)',
        'det': '\\textsc{rl}, agnóstico $\\det$', 'logdet': '\\textsc{rl}, agnóstico $\\log\\det$',
        'task': '\\textsc{rl}, por tarefa', 'taskinit': '\\textsc{init}, por tarefa',
        'detvalid': '\\textsc{valid}, agnóstico $\\det$', 'logdetvalid': '\\textsc{valid}, agnóstico $\\log\\det$',
        'taskvalid': '\\textsc{valid}, por tarefa',
        'odedet': '\\textsc{ode}, agnóstico', 'odetask': '\\textsc{ode}, por tarefa', 'rand': '\\textsc{rand}',
        'c_opt': ('otimismo', '$Q_0=\\beta$ vs.\\ $Q_0=0$'),
        'c_task': ('informação, por tarefa', 'por tarefa vs.\\ constante'),
        'c_logdet': ('informação, agnóstico', 'agnóstico $\\log\\det$ vs.\\ constante'),
        'c_det': ('informação, degenerado', 'agnóstico $\\det$ vs.\\ constante'),
        'c_spec': ('especificação', 'por tarefa vs.\\ agnóstico $\\log\\det$'),
        'c_vdet': ('validação, degenerado', '\\textsc{valid} vs.\\ fixo, $\\det$'),
        'c_vlogdet': ('validação, agnóstico', '\\textsc{valid} vs.\\ fixo, $\\log\\det$'),
        'c_vtask': ('validação, por tarefa', '\\textsc{valid} vs.\\ fixo, por tarefa'),
        'c_vdetflat': ('$\\det$ validado vs.\\ otimismo', '\\textsc{valid} $\\det$ vs.\\ constante'),
        'short_none': '$Q_0=0$ ($=$ constante, ver texto)', 'full': 'carga \\textsc{full}',
        'b_none': '$Q_0=0$', 'b_flat': 'otimismo constante', 'b_agn': 'prior agnóstico',
        'b_task': 'prior por tarefa', 'b_agn_only': 'agnóstico, sem aprendizado',
        'b_task_only': 'por tarefa, sem aprendizado',
        'qeps': 'Q-learning $\\varepsilon$-greedy', 'ucb': 'UCB', 'ts': 'Thompson sampling',
        'p_agnostic': 'agnóstico', 'p_task': 'por tarefa', 'p_agnostic_valid': 'agnóstico, validado',
        'p_task_valid': 'por tarefa, validado',
    },
}

CONTRASTS = [('flat', 'none', 'c_opt'), ('task', 'flat', 'c_task'), ('logdet', 'flat', 'c_logdet'),
             ('det', 'flat', 'c_det'), ('task', 'logdet', 'c_spec'), ('detvalid', 'det', 'c_vdet'),
             ('logdetvalid', 'logdet', 'c_vlogdet'), ('taskvalid', 'task', 'c_vtask'),
             ('detvalid', 'flat', 'c_vdetflat')]


def write(path, lines):
    with open(path, 'w', encoding='utf-8', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')


def tab_heldout(H, dst, lang):
    rows = ['none', 'flat', None, 'det', 'logdet', 'task', 'taskinit', None,
            'detvalid', 'logdetvalid', 'taskvalid', None, 'odedet', 'odetask', 'rand']
    best = {sc: max(mean_sd(H, k, sc)[0] for k in rows if k and mean_sd(H, k, sc)) for sc in SC}
    L = []
    for k in rows:
        if k is None:
            L.append('\\midrule')
            continue
        cells = []
        for sc in SC:
            ms = mean_sd(H, k, sc)
            if ms is None:
                cells.append('--')
                continue
            m, sd, _ = ms
            v = num(m, 3, lang)
            v = f'\\textbf{{{v}}}' if abs(m - best[sc]) < 5e-4 else v
            cells.append(f'{v}\\,({num(sd, 3, lang)})')
        L.append(f'{LBL[lang][k]} & ' + ' & '.join(cells) + ' \\\\')
    write(os.path.join(dst, f'tab_heldout_{lang}.tex'), L)


def tab_contrasts(H, dst, lang):
    L = []
    for i, (a, b, key) in enumerate(CONTRASTS):
        what, lbl = LBL[lang][key]
        L.append(f'{what} & {lbl} & ' + ' & '.join(fmt_diff(paired(H, a, b, sc), lang) for sc in SC) + ' \\\\')
        if key == 'c_spec':
            L.append('\\midrule')
    write(os.path.join(dst, f'tab_contrasts_{lang}.tex'), L)


def tab_beta(HB, H, dst, lang):
    """Information beyond optimism (prior - flat) for three optimism levels."""
    L = []
    for key, lbl in (('flat', LBL[lang]['c_opt'][1]), ('task', LBL[lang]['c_task'][1]),
                     ('logdet', LBL[lang]['c_logdet'][1]), ('det', LBL[lang]['c_det'][1]),
                     ('spec', LBL[lang]['c_spec'][1])):
        for b, Hx in (('0.15', HB['0.15']), ('0.3', H), ('0.6', HB['0.6'])):
            a, ref = {'flat': ('flat', 'none'), 'spec': ('task', 'logdet')}.get(key, (key, 'flat'))
            cells = [fmt_diff(paired(Hx, a, ref, sc), lang) for sc in SC]
            L.append(f'{lbl} & {num(float(b), 2, lang)} & ' + ' & '.join(cells) + ' \\\\')
        L.append('\\midrule')
    write(os.path.join(dst, f'tab_beta_{lang}.tex'), L[:-1])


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
    x = np.asarray(x, dtype=float)
    m = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(axis=1)
    return [float(x.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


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
                        for h in ('short', 'long'):
                            cell[f'{key}|{h}'] = boot(g(f'{key}|{h}'))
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
    for pr, key in (('none', 'b_none'), ('flat', 'b_flat'), ('agnostic', 'b_agn'), ('task', 'b_task')):
        cells = [num(S[d][f'qeps|{pr}|0.3|{h}'][0], 3, lang) for h in ('short', 'long') for d in deltas]
        L.append(f'{LBL[lang][key]} & ' + ' & '.join(cells) + ' \\\\')
    L.append('\\midrule')
    for pr, key in (('agnostic', 'b_agn_only'), ('task', 'b_task_only')):
        cells = ['--'] * len(deltas) + [num(S[d][f'prioronly_{pr}'][0], 3, lang) for d in deltas]
        L.append(f'{LBL[lang][key]} & ' + ' & '.join(cells) + ' \\\\')
    write(os.path.join(dst, f'tab_bench_{lang}.tex'), L)


def sigcell(v, lang):
    """Mean difference with a star when its bootstrap interval excludes zero."""
    star = '$^{\\ast}$' if (v[1] > 0 or v[2] < 0) else ''
    return f'{mnum(v[0], 3, lang, True)}{star}'


def tab_bench_learners(B, dst, lang, deltas=('0.0', '0.5')):
    """Regret difference to the flat-optimism learner, per learner and prior,
    for both calibration-error families, short and long horizon."""
    L = []
    fams = [t for t in ('add_J6K6T6', 'degrade_J6K6T6') if t in B]
    for Ln in ('qeps', 'ucb', 'ts'):
        for pr in ('agnostic', 'task', 'agnostic_valid', 'task_valid'):
            cells = []
            for tag in fams:
                for h in ('short', 'long'):
                    for d in deltas:
                        key = f'{Ln}|{pr}|0.3|{h}|vsflat'
                        S = B[tag]['delta'].get(d, {})
                        cells.append(sigcell(S[key], lang) if key in S else '--')
            name = LBL[lang][Ln] if pr == 'agnostic' else ''
            L.append(f'{name} & {LBL[lang]["p_" + pr]} & ' + ' & '.join(cells) + ' \\\\')
        if Ln != 'ts':
            L.append('\\midrule')
    write(os.path.join(dst, f'tab_learners_{lang}.tex'), L)


# ---------------------------------------------------------------- numbers
def numbers(H, HB, S, B, dst):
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
        for a, b, _ in CONTRASTS + [('task', 'none', ''), ('task', 'taskinit', '')]:
            p = paired(H, a, b, sc)
            if p:
                put(f'd{t}{a}{b}', p['mean'], 3, True)
                put(f'd{t}{a}{b}lo', p['lo'], 3, True)
                put(f'd{t}{a}{b}hi', p['hi'], 3, True)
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

    for tag, pre in (('add_J6K6T6', 'b'), ('degrade_J6K6T6', 'g'), ('add_J8K8T8', 'bb')):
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
                               ('agnostic_valid', 'AgnV'), ('task_valid', 'TaskV')):
                    for h, Hw in (('short', 'S'), ('long', 'L')):
                        k = f'{L}|{pr}|0.3|{h}'
                        if k in C:
                            put(f'{pre}{Lw}{Pw}{Hw}{w}', C[k][0])
                        for suf, Sw in (('vsflat', 'Fl'), ('vsnone', 'No'), ('vsfixed', 'Fx')):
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
                    for h, Hw in (('short', 'S'), ('long', 'L')):
                        k = f'qeps|{pr}|{beta}|{h}|' + ('vsnone' if pr == 'flat' else 'vsflat')
                        if k in C:
                            put(f'beta{bw}{Pw}{Hw}{w}', C[k][0], 3, True)
    for lang in LANGS:
        with open(os.path.join(dst, f'numbers_{lang}.tex'), 'w', encoding='utf-8', newline='\n') as f:
            f.write('%% generated by scripts/article_v13/tables_v13.py; do not edit\n')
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
    L = []
    for pr, key, ref in (('flat', 'b_flat', 'vsnone'), ('agnostic', 'b_agn', 'vsflat'), ('task', 'b_task', 'vsflat')):
        for beta in ('0.1', '0.3', '0.6', '1'):
            cells = [sigcell(C[d][f'qeps|{pr}|{beta}|{h}|{ref}'], lang) for h in ('short', 'long')
                     for d in ('0.0', '0.5')]
            L.append(f'{LBL[lang][key]} & {num(float(beta), 1, lang)} & ' + ' & '.join(cells) + ' \\\\')
        if pr != 'task':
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
    with open(os.path.join(HERE, 'out_v13', 'bench_summary.json'), 'w') as f:
        json.dump(B, f)
    for lang in LANGS:
        tab_heldout(H, a.out, lang)
        tab_contrasts(H, a.out, lang)
        tab_short(S, a.out, lang)
        tab_beta(HB, H, a.out, lang)
        if 'add_J6K6T6' in B:
            tab_bench_main(B, a.out, lang)
            tab_bench_learners(B, a.out, lang)
        tab_bench_beta(B, a.out, lang)
    numbers(H, HB, S, B, a.out)
    print('blocks per held-out cell:', mean_sd(H, 'task', 'ideal')[2], '| bench tags:', sorted(B))


if __name__ == '__main__':
    main()
