#!/usr/bin/env python3
"""Run every experiment of the v13 manuscript, then build its tables and figures.

    python run_v13.py                  # everything (about 1 h on 16 cores)
    python run_v13.py --only-new       # only the runs added in v13
    python run_v13.py --skip-runs      # only tables, numbers and figures

Raw outputs go to out_v13/. The v12 runs (held-out over ten seed blocks, short
horizon over three) are reproduced by run_v12.jobs(); v13 adds:
  * the validated prior (rl_valid) in the held-out protocol, three priors,
    four regimes, ten seed blocks;
  * the optimism level beta in {0.15, 0.6} (Q0_BETA) for the learners whose
    initial values depend on it;
  * the random-instance benchmark with three learners, two calibration-error
    families, two instance sizes and a beta sweep (generic_bench_v13.py).
Tables and in-text numbers go to <paper>/generated and figures to <paper>,
in English and Portuguese.
"""
import argparse
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import run_v12

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out_v13')
SC = run_v12.SC
BLOCKS = run_v12.BLOCKS
CFG = run_v12.CFG
BETAS = ('0.15', '0.6')


def new_jobs():
    J = []
    ho = ['run_leakfree_eval.py', '--train', '200', '--eval', '60', '--no-baselines']
    for s0 in BLOCKS:
        for sc in SC:
            base = [*ho, '--seed0', str(s0), '--scenario', sc]
            for cfg in ('anom', 'blind_logdet', 'blind_det'):
                d = os.path.join(OUT, 'heldout', cfg, f'{sc}_s{s0}')
                J.append((d, CFG[cfg], [*base, '--out', d, '--learners', 'rl_valid'], 'rl_valid'))
            for b in BETAS:
                for cfg, learners in (('anom', ['rl', 'rl_flat']), ('blind_logdet', ['rl']),
                                      ('blind_det', ['rl'])):
                    d = os.path.join(OUT, f'heldout_beta{b}', cfg, f'{sc}_s{s0}')
                    J.append((d, {**CFG[cfg], 'Q0_BETA': b},
                              [*base, '--out', d, '--learners', *learners], 'beta'))
    return J


def run(job):
    d, env, args, _ = job
    os.makedirs(d, exist_ok=True)
    e = dict(os.environ)
    e.update(env)
    e['PYTHONIOENCODING'] = 'utf-8'
    t = time.time()
    tag = job[3] if job[3] != 'v12' else 'all'
    with open(os.path.join(d, f'run_{tag}.log'), 'w', encoding='utf-8') as f:
        rc = subprocess.call([sys.executable, *args], cwd=HERE, env=e, stdout=f, stderr=subprocess.STDOUT)
    return d, rc, time.time() - t


def bench(workers):
    py = sys.executable
    calls = [
        ['--family', 'add'],
        ['--family', 'degrade'],
        ['--family', 'add', '--J', '8', '--K', '8', '--T', '8', '--instances', '200'],
        ['--family', 'add', '--learners', 'qeps', '--priors', 'none', 'flat', 'agnostic', 'task',
         '--betas', '0.1', '0.3', '0.6', '1.0', '--deltas', '0', '0.2', '0.5', '--tag', 'beta_add_J6K6T6'],
    ]
    for extra in calls:
        subprocess.check_call([py, 'generic_bench_v13.py', '--workers', str(workers), *extra], cwd=HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--skip-runs', action='store_true')
    ap.add_argument('--only-new', action='store_true', help='skip the runs already made for v12')
    ap.add_argument('--skip-bench', action='store_true')
    ap.add_argument('--paper', default=os.path.join(HERE, 'paper'))
    a = ap.parse_args()
    if not a.skip_runs:
        jobs = [] if a.only_new else [(d, e, args, 'v12') for d, e, args in run_v12_jobs()]
        jobs += new_jobs()
        print(f'{len(jobs)} case-study jobs on {a.workers} workers', flush=True)
        with ThreadPoolExecutor(max_workers=a.workers) as ex:
            for d, rc, dt in ex.map(run, jobs):
                if rc:
                    print(f'FAILED rc={rc} {os.path.relpath(d, OUT)}', flush=True)
        share()
        if not a.skip_bench:
            bench(a.workers)
    py = sys.executable
    subprocess.check_call([py, 'tables_v13.py', '--out', os.path.join(a.paper, 'generated')], cwd=HERE)
    for lang in ('en', 'pt'):
        subprocess.check_call([py, 'make_figures_v13.py', '--out', a.paper, '--lang', lang], cwd=HERE)


def run_v12_jobs():
    """The v12 grid, written to out_v13 instead of out_v12."""
    run_v12.OUT = OUT
    return run_v12.jobs()


def share():
    """Copy the prior-free learners (which never read the prior) into every
    FIX_PHASE=1 configuration, for the default beta and for each beta level."""
    run_v12.OUT = OUT
    run_v12.share()
    for b in BETAS:
        for s0 in BLOCKS:
            for sc in SC:
                src = os.path.join(OUT, f'heldout_beta{b}', 'anom', f'{sc}_s{s0}', 'rl_flat_trained_summary.json')
                for cfg in ('blind_logdet', 'blind_det'):
                    dst = os.path.join(OUT, f'heldout_beta{b}', cfg, f'{sc}_s{s0}')
                    if os.path.exists(src) and os.path.isdir(dst):
                        shutil.copy(src, dst)
                none = os.path.join(OUT, 'heldout', 'anom', f'{sc}_s{s0}', 'rl_no_ode_trained_summary.json')
                for cfg in ('anom', 'blind_logdet', 'blind_det'):
                    dst = os.path.join(OUT, f'heldout_beta{b}', cfg, f'{sc}_s{s0}')
                    if os.path.exists(none) and os.path.isdir(dst):
                        shutil.copy(none, dst)


if __name__ == '__main__':
    main()
