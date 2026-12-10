#!/usr/bin/env python3
"""Run every experiment of the v14 manuscript into out_v14/.

The case-study grid is the v13 grid (run_v12 jobs and run_v13.new_jobs), run
with TIE_RANDOM=1: ties in the greedy step and in the ode argmax are broken at
random (rl_agents.py). The benchmark is generic_bench_v14.py, which adds random
tie-breaking, permuted priors, fixed shrinkage and the regret over all training
episodes.

    python run_v14.py                  # case study and benchmark
    python run_v14.py --skip-case      # benchmark only
    python run_v14.py --skip-bench     # case study only
    python run_v14.py --perm-only      # case-study permuted-prior control only
    python run_v14.py --shift-only     # benchmark with shifted priors only
    python run_v14.py --half-only      # case-study fixed shrinkage and validation weights

Tables, in-text numbers and figures are written by tables_v14.py and
make_figures_v14.py.
"""
import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import run_v13

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out_v14')


# Shifted priors (ranking without optimism, Q0 = beta*(u - 1)) on the same
# instances and learner seeds as the additive run; none, flat and the fixed
# priors are recomputed in the same file for paired contrasts.
SHIFT = ['--family', 'add', '--priors', 'none', 'flat', 'agnostic', 'task', 'agnostic_shift', 'task_shift',
         '--tag', 'shift_add_J6K6T6']


def bench(workers):
    py = sys.executable
    out = ['--out', os.path.join(OUT, 'bench')]
    calls = [
        ['--family', 'add'],
        ['--family', 'degrade'],
        ['--family', 'add', '--J', '8', '--K', '8', '--T', '8', '--instances', '200'],
        ['--family', 'add', '--learners', 'qeps', '--priors', 'none', 'flat', 'agnostic', 'task',
         '--betas', '0.1', '0.3', '0.6', '1.0', '--deltas', '0', '0.2', '0.5', '--tag', 'beta_add_J6K6T6'],
        SHIFT,
    ]
    for extra in calls:
        t = time.time()
        subprocess.check_call([py, 'generic_bench_v14.py', '--workers', str(workers), *out, *extra], cwd=HERE)
        print(f'bench {extra[:2]} done in {time.time() - t:.0f} s', flush=True)


def perm_jobs():
    """Permuted-prior control in the held-out protocol: each prior with its
    utility values assigned to the payloads in a random order (fixed per
    anomaly and seed block), so that the distribution of initial values is
    kept and the ranking is removed. Written to heldout/<cfg>_perm/."""
    J = []
    ho = ['run_leakfree_eval.py', '--train', '200', '--eval', '60', '--no-baselines']
    for s0 in run_v13.BLOCKS:
        for sc in run_v13.SC:
            base = [*ho, '--seed0', str(s0), '--scenario', sc]
            for cfg in ('anom', 'blind_logdet', 'blind_det'):
                d = os.path.join(OUT, 'heldout', f'{cfg}_perm', f'{sc}_s{s0}')
                env = {**run_v13.CFG[cfg], 'PERM_PRIOR': '1', 'PERM_SEED': str(s0)}
                J.append((d, env, [*base, '--out', d, '--learners', 'rl'], 'perm'))
    return J


def half_jobs():
    """Fixed shrinkage in the held-out protocol: the validated learner with the
    prior weight held at w = 0.5 (heldout/<cfg>_half/) and at w = 0.25
    (heldout/<cfg>_quarter/, close to the mean weight that validation reaches
    for the det prior under SEVERE), via VALID_FIXED_W, so that the validation
    rule is compared with data-free weights. The validated learner is rerun in
    heldout/<cfg>_validw/ to record its final weights (rl_valid_weights.json)."""
    J = []
    ho = ['run_leakfree_eval.py', '--train', '200', '--eval', '60', '--no-baselines']
    for s0 in run_v13.BLOCKS:
        for sc in run_v13.SC:
            base = [*ho, '--seed0', str(s0), '--scenario', sc]
            for cfg in ('anom', 'blind_logdet', 'blind_det'):
                for name, w in (('half', '0.5'), ('quarter', '0.25')):
                    d = os.path.join(OUT, 'heldout', f'{cfg}_{name}', f'{sc}_s{s0}')
                    env = {**run_v13.CFG[cfg], 'VALID_FIXED_W': w}
                    J.append((d, env, [*base, '--out', d, '--learners', 'rl_valid'], name))
                d = os.path.join(OUT, 'heldout', f'{cfg}_validw', f'{sc}_s{s0}')
                J.append((d, run_v13.CFG[cfg], [*base, '--out', d, '--learners', 'rl_valid'], 'validw'))
    return J


def done(job):
    """True when the job's summary file already exists (used to skip reruns)."""
    return os.path.exists(os.path.join(job[0], 'rl_valid_trained_summary.json'))


def run_jobs(jobs, workers, label):
    print(f'{len(jobs)} {label} jobs on {workers} workers', flush=True)
    t = time.time()
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for d, rc, dt in ex.map(run_v13.run, jobs):
            if rc:
                failed += 1
                print(f'FAILED rc={rc} {os.path.relpath(d, OUT)}', flush=True)
    print(f'{label} done in {time.time() - t:.0f} s, {failed} failed', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--skip-case', action='store_true')
    ap.add_argument('--skip-bench', action='store_true')
    ap.add_argument('--perm-only', action='store_true', help='only the case-study permuted-prior control')
    ap.add_argument('--shift-only', action='store_true', help='only the benchmark run with shifted priors')
    ap.add_argument('--half-only', action='store_true',
                    help='only the case-study fixed-shrinkage control and the weight log of the validated prior')
    a = ap.parse_args()
    os.environ['TIE_RANDOM'] = '1'
    run_v13.OUT = OUT
    os.makedirs(OUT, exist_ok=True)
    if a.perm_only:
        run_jobs(perm_jobs(), a.workers, 'permuted-prior')
        return
    if a.half_only:
        run_jobs([j for j in half_jobs() if not done(j)], a.workers, 'fixed-shrinkage')
        return
    if a.shift_only:
        t = time.time()
        subprocess.check_call([sys.executable, 'generic_bench_v14.py', '--workers', str(a.workers),
                               '--out', os.path.join(OUT, 'bench'), *SHIFT], cwd=HERE)
        print(f'bench shift done in {time.time() - t:.0f} s', flush=True)
        return
    if not a.skip_case:
        jobs = [(d, e, args, 'v12') for d, e, args in run_v13.run_v12_jobs()] + run_v13.new_jobs()
        run_jobs(jobs + perm_jobs() + half_jobs(), a.workers, 'case-study')
        run_v13.share()
    if not a.skip_bench:
        bench(a.workers)


if __name__ == '__main__':
    main()
