#!/usr/bin/env python3
"""Figures of the v14 manuscript (Elsevier elsarticle, two columns), built only
from out_v14/, in English or Portuguese. Figure widths match the text width of
the two-column layout (7.2 in), so the font sizes below are the printed sizes.

    python make_figures_v14.py --out ../../reports/v14 --lang en
    python make_figures_v14.py --out ../../reports/v14 --lang pt
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from ode_module import S as S_PRIOR
from simulator import S_REAL, S_SEVERE, detection_matrix
import tables_v14 as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out_v14')
SENS = {'en': ['RGB', 'Multi', 'Hyper', 'LiDAR', 'Thermal', 'Gas'],
        'pt': ['RGB', 'Multi', 'Hiper', 'LiDAR', 'Térmico', 'Gás']}
THETA = [rf'$\theta_{i}$' for i in range(1, 7)]
COL = {'none': '#000000', 'flat': '#8c8c8c', 'agnostic': '#E69F00', 'task': '#0072B2', 'det': '#D55E00'}
TXT = {
    'en': {'prior': r'$\mathbf{S}_{\mathrm{prior}}$ (planner belief)', 'mismatch': 'mismatch',
           'leakfree': 'leakfree', 'severe': 'severe', 'delta': r'calibration error $\delta$',
           'ylab': 'regret difference',
           'rank': 'ranking (prior minus permuted)',
           'level': 'initial values (permuted minus $Q_0=\\beta$)',
           'detp': r'permuted $\det$',
           'short': 'first 60 episodes', 'long': 'after 1500 episodes',
           'qeps': r'$\varepsilon$-greedy Q-learning', 'ucb': 'UCB', 'ts': 'Thompson sampling',
           'agnostic': 'agnostic prior', 'task': 'task-aware prior', 'valid': 'validated',
           'fixed': 'fixed', 'w': 'mean validation weight $w$',
           'regimes': ['aligned', 'mismatch', 'leakfree', 'severe'], 'f1': r'held-out F$_1$ macro',
           'none': r'$Q_0=0$', 'flatl': 'constant optimism', 'detl': r'agnostic $\det$',
           'logdetl': r'agnostic $\log\det$', 'taskl': 'task-aware', 'detv': r'validated $\det$',
           'flatref': r'constant optimism ($Q_0=\beta$), reference'},
    'pt': {'prior': r'$\mathbf{S}_{\mathrm{prior}}$ (crença do planejador)', 'mismatch': 'mismatch',
           'leakfree': 'leakfree', 'severe': 'severe', 'delta': r'erro de calibração $\delta$',
           'ylab': 'diferença de regret',
           'rank': 'ranking (prior menos permutado)',
           'level': 'valores iniciais (permutado menos $Q_0=\\beta$)',
           'detp': r'$\det$ permutado',
           'short': 'primeiros 60 episódios', 'long': 'após 1500 episódios',
           'qeps': r'Q-learning $\varepsilon$-greedy', 'ucb': 'UCB', 'ts': 'Thompson sampling',
           'agnostic': 'prior agnóstico', 'task': 'prior por tarefa', 'valid': 'validado',
           'fixed': 'fixo', 'w': 'peso médio de validação $w$',
           'regimes': ['alinhado', 'mismatch', 'leakfree', 'severe'], 'f1': r'F$_1$ macro (held-out)',
           'none': r'$Q_0=0$', 'flatl': 'otimismo constante', 'detl': r'agnóstico $\det$',
           'logdetl': r'agnóstico $\log\det$', 'taskl': 'por tarefa', 'detv': r'$\det$ validado',
           'flatref': r'otimismo constante ($Q_0=\beta$), referência'},
}
plt.rcParams.update({'font.size': 8.5, 'figure.dpi': 150, 'savefig.dpi': 600,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'pdf.fonttype': 42, 'ps.fonttype': 42})


def save(dst, stem):
    """Write the current figure as vector PDF (used by the manuscript, fonts
    embedded as TrueType) and as PNG at 600 dpi (preview)."""
    for ext in ('pdf', 'png'):
        plt.savefig(os.path.join(dst, f'{stem}.{ext}'), bbox_inches='tight')


def decimal(lang):
    if lang == 'pt':
        plt.rcParams['axes.formatter.use_locale'] = False
        import matplotlib.ticker as mt
        return mt.FuncFormatter(lambda v, _: f'{v:g}'.replace('.', ','))
    return None


def fig_regimes(dst, lang):
    t = TXT[lang]
    mats = [(S_PRIOR, t['prior']), (detection_matrix('mismatch'), t['mismatch']),
            (S_REAL, t['leakfree']), (S_SEVERE, t['severe'])]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.0))
    for i, (ax, (m, ttl)) in enumerate(zip(axes.flat, mats)):
        annot = np.vectorize(lambda v: f'{v:.2f}'.replace('.', ',') if lang == 'pt' else f'{v:.2f}')(m)
        sns.heatmap(m, annot=annot, fmt='', cmap='Blues', vmin=0, vmax=1, ax=ax, cbar=False,
                    xticklabels=THETA, yticklabels=SENS[lang], linewidths=0.4, linecolor='white',
                    annot_kws={'fontsize': 10})
        ax.set_title(ttl, fontsize=11)
        ax.tick_params(axis='both', labelsize=10, length=0)
        ax.set_yticklabels(SENS[lang], rotation=0)
        if i:
            for r, c in zip(*np.nonzero(np.abs(m - S_PRIOR) > 1e-9)):
                ax.add_patch(plt.Rectangle((c, r), 1, 1, fill=False, edgecolor='#D55E00', lw=1.6))
    plt.tight_layout()
    save(dst, f'fig_regimes_{lang}')
    plt.close()


def fig_bench(dst, lang, B, tag, name):
    if tag not in B:
        return
    t = TXT[lang]
    S = B[tag]['delta']
    ds = sorted(S, key=float)
    x = np.array([float(d) for d in ds])
    fig, axes = plt.subplots(2, 3, figsize=(7.2, 4.7), sharex=True)
    fmt = decimal(lang)
    for j, L in enumerate(('qeps', 'ucb', 'ts')):
        for i, h in enumerate(('short', 'long')):
            ax = axes[i, j]
            ax.axhline(0, color='black', lw=0.8)
            for pr in ('agnostic', 'task'):
                # solid: ranking component (prior - permuted prior), with 95% band;
                # dashed: initial-values component (permuted prior - constant optimism)
                for comp, key, ls in (('rank', f'{L}|{pr}|0.3|{h}|vsperm', '-'),
                                      ('level', f'{L}|{pr}_perm|0.3|{h}|vsflat', '--')):
                    if key not in S[ds[0]]:
                        continue
                    m = np.array([S[d][key][0] for d in ds])
                    lo = np.array([S[d][key][1] for d in ds])
                    hi = np.array([S[d][key][2] for d in ds])
                    ax.plot(x, m, ls=ls, marker='o' if comp == 'rank' else None, ms=3, lw=1.5,
                            color=COL[pr], label=f'{t[pr]}: {t[comp]}')
                    if comp == 'rank':
                        ax.fill_between(x, lo, hi, color=COL[pr], alpha=0.15, lw=0)
            if i == 0:
                ax.set_title(t[L], fontsize=9)
            if j == 0:
                ax.set_ylabel(f'{t["ylab"]}\n({t[h]})', fontsize=8)
            if i == 1:
                ax.set_xlabel(t['delta'])
            ax.grid(axis='y', ls=':', alpha=0.6)
            if fmt:
                ax.xaxis.set_major_formatter(fmt)
            ax.yaxis.set_major_formatter(T_fmt(lang))
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, frameon=False, ncol=2, loc='upper center', bbox_to_anchor=(0.5, 1.12))
    plt.tight_layout()
    save(dst, f'{name}_{lang}')
    plt.close()


def T_fmt(lang):
    """Shortest exact tick label, typographic minus, decimal comma in Portuguese."""
    import matplotlib.ticker as mt

    def f(v, _):
        s = ('%g' % round(v, 6)).replace('-', '−')
        return s.replace('.', ',') if lang == 'pt' else s
    return mt.FuncFormatter(f)


def fig_weights(dst, lang, tag='add_J6K6T6'):
    p = os.path.join(OUT, 'bench', f'instances_{tag}.json')
    if not os.path.exists(p):
        return
    t = TXT[lang]
    rows = json.load(open(p))['rows']
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=True)
    for ax, L in zip(axes, ('qeps', 'ucb', 'ts')):
        pos, data, cols, ticks = [], [], [], []
        for k, d in enumerate((0.0, 0.5)):
            R = [r for r in rows if abs(r['delta'] - d) < 1e-9]
            for m, pr in enumerate(('agnostic', 'task')):
                key = f'{L}|{pr}_valid|0.3|w_long'
                if key not in R[0]:
                    continue
                data.append([r[key] for r in R])
                pos.append(k * 3 + m)
                cols.append(COL[pr])
            ticks.append((k * 3 + 0.5, (f'δ = {d:g}'.replace('.', ',') if lang == 'pt' else f'δ = {d:g}')))
        bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False)
        for patch, c in zip(bp['boxes'], cols):
            patch.set_facecolor(c)
            patch.set_alpha(0.55)
        for med in bp['medians']:
            med.set_color('black')
        ax.set_xticks([p for p, _ in ticks])
        ax.set_xticklabels([s for _, s in ticks])
        ax.set_title(t[L], fontsize=9)
        ax.grid(axis='y', ls=':', alpha=0.6)
        ax.yaxis.set_major_formatter(T_fmt(lang))
    axes[0].set_ylabel(t['w'])
    handles = [plt.Rectangle((0, 0), 1, 1, color=COL[pr], alpha=0.55) for pr in ('agnostic', 'task')]
    fig.legend(handles, [t['agnostic'], t['task']], fontsize=8, frameon=False, ncol=2,
               loc='upper center', bbox_to_anchor=(0.5, 1.08))
    plt.tight_layout()
    save(dst, f'fig_weights_{lang}')
    plt.close()


def fig_heldout(dst, lang):
    t = TXT[lang]
    H = T.heldout('heldout')
    series = [('none', t['none'], COL['none']), ('flat', t['flatl'], COL['flat']),
              ('detperm', t['detp'], '#56B4E9'),
              ('det', t['detl'], COL['det']), ('detvalid', t['detv'], '#CC79A7'),
              ('logdet', t['logdetl'], COL['agnostic']), ('task', t['taskl'], COL['task'])]
    series = [s for s in series if any(T.series(H, s[0], sc) for sc in T.SC)]
    fig, ax = plt.subplots(figsize=(7.2, 3.0))
    xs = np.arange(len(T.SC))
    w = 0.78 / len(series)
    for i, (key, lbl, col) in enumerate(series):
        off = (i - (len(series) - 1) / 2) * w
        for j, sc in enumerate(T.SC):
            vals = list(T.series(H, key, sc).values())
            if not vals:
                continue
            ax.scatter([xs[j] + off] * len(vals), vals, s=9, color=col, alpha=0.5, lw=0)
            ax.plot([xs[j] + off - 0.05, xs[j] + off + 0.05], [np.mean(vals)] * 2, color=col, lw=2.2,
                    label=lbl if j == 0 else None)
    ax.set_xticks(xs)
    ax.set_xticklabels(t['regimes'])
    ax.set_ylabel(t['f1'])
    ax.yaxis.set_major_formatter(T_fmt(lang))
    ax.grid(axis='y', ls=':', alpha=0.6)
    ax.legend(fontsize=8, frameon=False, ncol=4, loc='upper center', bbox_to_anchor=(0.5, 1.25))
    plt.tight_layout()
    save(dst, f'fig_heldout_{lang}')
    plt.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'paper'))
    ap.add_argument('--lang', choices=('en', 'pt'), default='en')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    B = json.load(open(os.path.join(OUT, 'bench_summary.json'))) if os.path.exists(
        os.path.join(OUT, 'bench_summary.json')) else {}
    fig_regimes(a.out, a.lang)
    fig_bench(a.out, a.lang, B, 'add_J6K6T6', 'fig_bench_add')
    fig_bench(a.out, a.lang, B, 'degrade_J6K6T6', 'fig_bench_degrade')
    fig_weights(a.out, a.lang)
    fig_heldout(a.out, a.lang)
    print('figures written:', a.lang)
