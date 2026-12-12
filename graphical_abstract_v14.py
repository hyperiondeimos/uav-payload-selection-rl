#!/usr/bin/env python3
"""Graphical abstract of the v14 manuscript, built only from out_v14/.

Three data panels, each derived directly from the experiment outputs:
(a) benchmark, first 60 episodes: ranking component (prior minus permuted
    prior) per learner, additive family, delta = 0;
(b) benchmark, all 1500 training episodes: regret of the task-aware prior
    (Q0 = beta*u) and of the shifted task-aware prior (Q0 = beta*(u - 1))
    minus the regret of Q0 = 0, per learner, delta = 0;
(c) case study, severe regime: held-out macro F1 per seed block and mean, for
    constant optimism, the permuted det prior, the det prior, the validated
    det prior and the det prior with the fixed weight w = 0.25.

Aspect ratio about 2.5:1 (Elsevier: at least 1328 x 531 pixels, w x h).

    python graphical_abstract_v14.py --out ../../reports/v14 --lang en
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

import tables_v14 as T

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out_v14')
COL = {'agnostic': '#E69F00', 'task': '#0072B2', 'task_shift': '#56B4E9', 'flat': '#8c8c8c',
       'detperm': '#F4A582', 'det': '#D55E00', 'detvalid': '#CC79A7',
       'detquarter': '#009E73'}
LEARNERS = ('qeps', 'ucb', 'ts')
TXT = {
    'en': {'a': '(a) Benchmark: ranking, first 60 episodes',
           'b': '(b) Benchmark: level, 1500 training episodes',
           'c': '(c) Simulated multi-UAV case, severe mismatch',
           'ya': 'regret of prior minus\nregret of permuted prior',
           'yb': r'regret minus regret of $Q_0=0$',
           'yc': r'held-out macro F$_1$',
           'learners': [r'$\varepsilon$-greedy' + '\nQ-learning', 'UCB', 'Thompson\nsampling'],
           'agnostic': 'task-agnostic FIM prior', 'task': 'task-aware FIM prior',
           'b_task': r'task-aware prior, $Q_0=\beta u$',
           'b_shift': r'shifted, $Q_0=\beta(u-1)$',
           'cases': ['constant\noptimism', r'$\det$ prior,' + '\npermuted', r'$\det$' + '\nprior',
                     r'$\det$ prior,' + '\nvalidated', r'$\det$ prior,' + '\nfixed\n' + r'$w=0.25$']},
    'pt': {'a': '(a) Benchmark: ranking, primeiros 60 episódios',
           'b': '(b) Benchmark: nível, 1500 episódios de treino',
           'c': '(c) Caso simulado com VANTs, divergência severa',
           'ya': 'regret do prior menos\nregret do prior permutado',
           'yb': r'regret menos regret de $Q_0=0$',
           'yc': r'F$_1$ macro (held-out)',
           'learners': ['Q-learning\n' + r'$\varepsilon$-greedy', 'UCB', 'Thompson\nsampling'],
           'agnostic': 'prior FIM agnóstico', 'task': 'prior FIM por tarefa',
           'b_task': r'prior por tarefa, $Q_0=\beta u$',
           'b_shift': r'deslocado, $Q_0=\beta(u-1)$',
           'cases': ['otimismo\nconstante', r'prior $\det$' + '\npermutado', r'prior' + '\n' + r'$\det$',
                     r'prior $\det$' + '\nvalidado', r'prior $\det$,' + '\npeso fixo\n' + r'$0{,}25$']},
}
plt.rcParams.update({'font.size': 9, 'savefig.dpi': 400, 'axes.spines.top': False,
                     'axes.spines.right': False, 'pdf.fonttype': 42, 'ps.fonttype': 42})


def tick(lang):
    import matplotlib.ticker as mt

    def f(v, _):
        s = ('%g' % round(v, 6)).replace('-', '−')
        return s.replace('.', ',') if lang == 'pt' else s
    return mt.FuncFormatter(f)


def bars(ax, series, x, width=0.34):
    """series: list of (values [(mean, lo, hi), ...], colour, label)."""
    n = len(series)
    for k, (vals, col, lab) in enumerate(series):
        m, lo, hi = map(np.array, zip(*vals))
        ax.bar(x + (k - (n - 1) / 2) * (width + 0.03), m, width=width, color=col, label=lab,
               yerr=[m - lo, hi - m], error_kw={'lw': 0.8, 'capsize': 2})
    ax.axhline(0, color='black', lw=0.8)


def main(dst, lang):
    t = TXT[lang]
    B = json.load(open(os.path.join(OUT, 'bench_summary.json')))
    fig, axes = plt.subplots(1, 3, figsize=(11.0, 4.3), gridspec_kw={'width_ratios': [1.0, 1.0, 1.4]})
    x = np.arange(len(LEARNERS))

    # (a) ranking component, first 60 episodes
    ax = axes[0]
    S = B['add_J6K6T6']['delta']['0.0']
    bars(ax, [([S[f'{L}|{pr}|0.3|short|vsperm'][:3] for L in LEARNERS], COL[pr], t[pr])
              for pr in ('agnostic', 'task')], x)
    ax.set_xticks(x)
    ax.set_xticklabels(t['learners'], fontsize=8.5)
    ax.set_ylabel(t['ya'])
    ax.set_title(t['a'], fontsize=9, loc='left')
    lo, hi = ax.get_ylim()
    ax.set_ylim(lo * 1.3, hi)
    ax.legend(frameon=False, fontsize=8, loc='lower right')

    # (b) level of the initial values: optimistic and shifted task-aware prior against Q0 = 0
    ax = axes[1]
    S = B['shift_add_J6K6T6']['delta']['0.0']
    bars(ax, [([S[f'{L}|task|0.3|cum|vsnone'][:3] for L in LEARNERS], COL['task'], t['b_task']),
              ([S[f'{L}|task_shift|0.3|cum|vsnone'][:3] for L in LEARNERS], COL['task_shift'], t['b_shift'])],
         x)
    ax.set_xticks(x)
    ax.set_xticklabels(t['learners'], fontsize=8.5)
    ax.set_ylabel(t['yb'])
    ax.set_title(t['b'], fontsize=9, loc='left')
    ax.legend(frameon=False, fontsize=8, loc='lower right')

    # (c) case study, severe regime, held-out F1 per seed block
    ax = axes[2]
    H = T.heldout('heldout')
    keys = ('flat', 'detperm', 'det', 'detvalid', 'detquarter')
    for j, key in enumerate(keys):
        v = np.array(list(T.series(H, key, 'severe').values()))
        jit = np.linspace(-0.12, 0.12, len(v))
        ax.scatter(j + jit, v, s=13, color=COL[key], alpha=0.6, lw=0)
        ax.plot([j - 0.24, j + 0.24], [v.mean()] * 2, color=COL[key], lw=2.6)
    ax.set_xticks(range(len(keys)))
    ax.set_xticklabels(t['cases'], fontsize=8)
    ax.set_ylabel(t['yc'])
    ax.set_title(t['c'], fontsize=9, loc='left')

    for ax in axes:
        ax.grid(axis='y', ls=':', alpha=0.6)
        ax.yaxis.set_major_formatter(tick(lang))
    plt.tight_layout()
    for ext in ('png', 'pdf'):
        plt.savefig(os.path.join(dst, f'graphical_abstract_{lang}.{ext}'), bbox_inches='tight', pad_inches=0.08)
    plt.close()


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=os.path.join(HERE, 'paper'))
    ap.add_argument('--lang', choices=('en', 'pt'), default='en')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    main(a.out, a.lang)
    print('graphical abstract written:', a.lang)
