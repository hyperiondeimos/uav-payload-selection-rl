#!/usr/bin/env python3
"""Random-instance benchmark of the v14 manuscript (v13 benchmark with the
changes listed under "v14").

Task-conditioned subset selection (J sources, K characteristics, T tasks, a
weight budget, max-coverage detection) solved by three value-based learners,
each seeded in four ways and, for the two informative priors, also with the
validated prior proposed in the manuscript.

Learners
  qeps   tabular Q-learning with epsilon-greedy exploration (as in rl_agents.py);
         the prior enters as Q0 = beta*u and as softmax(u)-biased exploration
  ucb    UCB index on a running mean; the prior enters as one pseudo-observation
         of value Q0
  ts     Gaussian Thompson sampling; the prior enters as the prior mean Q0

Priors (initial values)
  none      Q0 = 0
  flat      Q0 = beta for every action (optimism without information)
  agnostic  Q0 = beta*u, u from log det(eps I + F_C) over all characteristics
  task      Q0 = beta*u_t, u_t from log det(eps I + F_C[Theta_t, Theta_t])
  agnostic_valid, task_valid
            validated prior: Q0 = beta*((1 - w_t) + w_t*u_t) for actions not yet
            tried on task t, with w_t = max(0, Spearman(u_t, observed detection
            score)) over the actions tried on t (w_t = 1 until 5 actions have
            been tried). The detection score is the observed reward minus the
            action's cost term, which the learner knows. In qeps the softmax
            share of the exploration step is also multiplied by w_t.

  agnostic_perm, task_perm
            permuted prior: the utilities u_t of the prior are permuted at random
            over the actions, independently for each task. The initial values
            and the softmax exploration keep the distribution of the prior and
            lose its ranking; prior minus permuted prior isolates the ranking.
  agnostic_half, task_half
            fixed shrinkage: Q0 = beta*(0.5 + 0.5*u_t), and the softmax share
            of the exploration step is halved; the validated prior with a
            constant weight w_t = 0.5, used as a baseline for the data-driven
            weight.
  agnostic_shift, task_shift
            shifted prior: Q0 = beta*(u_t - 1), the ranking of the prior with
            the best action at 0 and the others below it (no optimism); not in
            the default list, run with --priors.

v14
  * ties in the greedy step (qeps), in the UCB index and in the final greedy
    policy are broken uniformly at random by a separate generator; v13 took
    the first index, so learners with equal initial values tried the actions
    in enumeration order;
  * permuted and shrunk priors (above);
  * the mean regret over all training episodes is also reported ("cum");
  * shifted priors (above), run separately with --tag shift_add_J6K6T6.

Calibration error families
  add       S_real = clip(S_prior + delta*Z, 0, 1), Z ~ N(0, 1) entrywise
  degrade   each source is degraded with probability 0.5: its row of S_prior
            is multiplied by (1 - 2*delta)

Regret is exact: outcomes are thresholded Gaussians, so the expected reward of
every (task, subset) pair has a closed form. All learners of an instance share
the instance and the seed of their random stream.

    python generic_bench_v13.py --family add --deltas 0 0.1 0.2 0.3 0.4 0.5
"""
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations

import numpy as np
from scipy.special import ndtr
from scipy.stats import spearmanr

THR_TP, THR_PD, THR_FP = 0.70, 0.40, 0.20
R_TP, R_PD, R_FP, R_FN = 1.0, 0.5, -0.5, -1.0
NOISE = 0.10
W_DET, W_EFF, ALPHA_S = 0.5, 0.3, 0.35
ETA, EPS0, EPS_MIN, EPS_DECAY, MIX = 0.20, 1.0, 0.05, 0.97, 0.5
UCB_C = 0.5                 # UCB exploration constant (reward range is about 1.4)
TS_SIGMA0, TS_SIGMA_R = 0.5, 0.5
N0 = 1.0                    # pseudo-observations carried by the prior (ucb, ts)
EPS_PRIOR = 1e-2
VALID_MIN_ACTIONS = 5
LEARNERS = ('qeps', 'ucb', 'ts')
PRIORS = ('none', 'flat', 'agnostic', 'task', 'agnostic_valid', 'task_valid',
          'agnostic_perm', 'task_perm', 'agnostic_half', 'task_half')


def amax(x, rng):
    """Index of the maximum of x, with ties broken uniformly at random."""
    idx = np.flatnonzero(x >= x.max() - 1e-12)
    return int(idx[0]) if len(idx) == 1 else int(idx[rng.integers(len(idx))])


def base_kind(prior):
    for suf in ('_valid', '_perm', '_half', '_shift'):
        prior = prior.replace(suf, '')
    return prior


def make_instance(rng, J=6, K=6, T=6):
    S = np.zeros((J, K))
    for j in range(J):
        strong = rng.choice(K, size=int(rng.integers(1, 4)), replace=False)
        S[j, strong] = rng.uniform(0.6, 0.95, size=len(strong))
        weak = rng.random(K) < 0.4
        weak[strong] = False
        S[j, weak] = rng.uniform(0.0, 0.3, size=int(weak.sum()))
    for k in range(K):                       # every characteristic observable
        if S[:, k].max() < 0.6:
            S[int(rng.integers(J)), k] = rng.uniform(0.6, 0.95)
    sigma = rng.uniform(0.08, 0.20, size=J)
    w = rng.uniform(80, 480, size=J)
    budget = 0.5 * w.sum()
    tasks = [tuple(sorted(rng.choice(K, size=int(rng.integers(1, 4)), replace=False)))
             for _ in range(T)]
    actions = [c for r in range(1, J + 1) for c in combinations(range(J), r)
               if w[list(c)].sum() <= budget]
    return {'S': S, 'sigma': sigma, 'tasks': tasks, 'actions': actions, 'J': J, 'K': K}


def perturb(S, family, delta, rng):
    if family == 'add':
        return np.clip(S + delta * rng.normal(size=S.shape), 0.0, 1.0)
    if family == 'degrade':
        hit = rng.random(S.shape[0]) < 0.5
        out = S.copy()
        out[hit] *= max(0.0, 1.0 - 2.0 * delta)
        return out
    raise ValueError(family)


def coverage_table(S, tasks, actions):
    cov = np.zeros((len(tasks), len(actions)))
    for a, c in enumerate(actions):
        best = S[list(c)].max(axis=0)
        for t, th in enumerate(tasks):
            cov[t, a] = best[list(th)].mean()
    return cov


def expected_reward(cov, cost):
    p_fn = ndtr((THR_FP - cov) / NOISE)
    p_fp = ndtr((THR_PD - cov) / NOISE) - p_fn
    p_pd = ndtr((THR_TP - cov) / NOISE) - p_fn - p_fp
    p_tp = 1.0 - p_fn - p_fp - p_pd
    r_det = R_TP * p_tp + R_PD * p_pd + R_FP * p_fp + R_FN * p_fn
    return W_DET * r_det + cost[None, :], p_tp


def prior_utility(inst, kind):
    S, sigma, tasks, actions = inst['S'], inst['sigma'], inst['tasks'], inst['actions']
    info = (S ** 2) / (sigma[:, None] ** 2)            # diagonal FIM entries, J x K
    T, A = len(tasks), len(actions)
    if kind == 'none':
        return np.zeros((T, A))
    if kind == 'flat':
        return np.ones((T, A))
    u = np.zeros((T, A))
    for a, c in enumerate(actions):
        d = info[list(c)].sum(axis=0)
        if kind.startswith('agnostic'):
            u[:, a] = np.log(EPS_PRIOR + d).sum()
        else:
            for t, th in enumerate(tasks):
                u[t, a] = np.log(EPS_PRIOR + d[list(th)]).sum()
    lo, hi = u.min(axis=1, keepdims=True), u.max(axis=1, keepdims=True)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return np.where(hi - lo > 1e-12, (u - lo) / span, 1.0)


def run(learner, prior, u, beta, cov_real, er, best, cost, n_train, n_short, seed):
    """Train one learner; return short-horizon regret, greedy policy, the
    mean validation weight at the end of the short horizon and of training,
    and the mean regret over all training episodes."""
    T, A = u.shape
    rng = np.random.default_rng(seed)
    trng = np.random.default_rng([seed, 7])            # tie-breaking only
    informative = prior not in ('none', 'flat')
    validated = prior.endswith('_valid')
    shrunk = prior.endswith('_half')
    shifted = prior.endswith('_shift')
    weighted = validated or shrunk
    q0_scale = 0.0 if prior == 'none' else beta
    w = np.full(T, 0.5) if shrunk else np.ones(T)      # validation weights
    n = np.zeros((T, A))
    sum_r = np.zeros((T, A))
    sum_det = np.zeros((T, A))
    Q = np.zeros((T, A))                               # qeps estimates (visited entries)
    eps = EPS0
    online = []
    regret_all = 0.0
    w_short = None

    def prior_value(t):
        if shifted:
            return q0_scale * (u[t] - 1.0)
        if not weighted:
            return q0_scale * u[t]
        return q0_scale * ((1.0 - w[t]) + w[t] * u[t])

    for ep in range(n_train):
        t = int(rng.integers(T))
        q0 = prior_value(t)
        if learner == 'qeps':
            values = np.where(n[t] > 0, Q[t], q0)
            if rng.random() < eps:
                mix = MIX * (w[t] if weighted else 1.0) if informative else 0.0
                if mix > 0:
                    z = np.exp(u[t] - u[t].max())
                    p = (1 - mix) / A + mix * z / z.sum()
                    a = int(rng.choice(A, p=p / p.sum()))
                else:
                    a = int(rng.integers(A))
            else:
                a = amax(values, trng)
        elif learner == 'ucb':
            mean = (N0 * q0 + sum_r[t]) / (N0 + n[t])
            bonus = UCB_C * np.sqrt(np.log(1.0 + n[t].sum() + 1.0) / (N0 + n[t]))
            a = amax(mean + bonus, trng)
        else:                                          # Thompson sampling
            prec = 1.0 / TS_SIGMA0 ** 2 + n[t] / TS_SIGMA_R ** 2
            mean = (q0 / TS_SIGMA0 ** 2 + sum_r[t] / TS_SIGMA_R ** 2) / prec
            a = int(np.argmax(mean + rng.normal(size=A) / np.sqrt(prec)))

        obs = cov_real[t, a] + rng.normal(0.0, NOISE)
        r_det = R_TP if obs >= THR_TP else R_PD if obs >= THR_PD else R_FP if obs >= THR_FP else R_FN
        r = W_DET * r_det + cost[a]
        if learner == 'qeps':
            if n[t, a] == 0:
                Q[t, a] = q0[a]
            Q[t, a] += ETA * (r - Q[t, a])
            eps = max(EPS_MIN, eps * EPS_DECAY)
        n[t, a] += 1
        sum_r[t, a] += r
        sum_det[t, a] += W_DET * r_det                 # reward minus the known cost term
        if validated:
            tried = n[t] > 0
            if tried.sum() >= VALID_MIN_ACTIONS and np.ptp(u[t, tried]) > 1e-12:
                det_mean = sum_det[t, tried] / n[t, tried]
                if np.ptp(det_mean) > 1e-12:
                    rho = spearmanr(u[t, tried], det_mean).statistic
                    w[t] = max(0.0, float(rho)) if np.isfinite(rho) else 0.0
                else:
                    w[t] = 0.0
        regret_all += best[t] - er[t, a]
        if ep < n_short:
            online.append(best[t] - er[t, a])
        if ep == n_short - 1:
            w_short = float(w.mean())

    if learner == 'qeps':
        final = np.where(n > 0, Q, np.vstack([prior_value(t) for t in range(T)]))
    elif learner == 'ucb':
        q0_all = np.vstack([prior_value(t) for t in range(T)])
        final = (N0 * q0_all + sum_r) / (N0 + n)
    else:
        q0_all = np.vstack([prior_value(t) for t in range(T)])
        prec = 1.0 / TS_SIGMA0 ** 2 + n / TS_SIGMA_R ** 2
        final = (q0_all / TS_SIGMA0 ** 2 + sum_r / TS_SIGMA_R ** 2) / prec
    greedy = np.array([amax(final[t], trng) for t in range(T)])
    return float(np.mean(online)), greedy, w_short, float(w.mean()), regret_all / n_train


def solve_instance(args):
    idx, family, delta, J, K, T, n_train, n_short, seed0, betas, learners, priors = args
    rng = np.random.default_rng(seed0 + idx)
    inst = make_instance(rng, J, K, T)
    actions = inst['actions']
    size = np.array([len(c) for c in actions])
    cost = W_EFF * (1.0 - ALPHA_S * size / J)
    S_real = perturb(inst['S'], family, delta, rng)
    cov_real = coverage_table(S_real, inst['tasks'], actions)
    er, ptp = expected_reward(cov_real, cost)
    best = er.max(axis=1)
    tt = np.arange(len(inst['tasks']))
    out = {'idx': idx, 'family': family, 'delta': delta, 'n_actions': len(actions)}
    utils = {}
    for p in priors:
        u = prior_utility(inst, base_kind(p))
        if p.endswith('_perm'):
            prng = np.random.default_rng([seed0 + idx, 99, 1 if base_kind(p) == 'agnostic' else 2])
            u = np.array([row[prng.permutation(len(row))] for row in u])
        utils[p] = u
    for kind in ('agnostic', 'task'):
        if kind in utils:
            arg = utils[kind].argmax(axis=1)
            out[f'prioronly_{kind}'] = float((best - er[tt, arg]).mean())
    learn_seed = seed0 * 7 + idx
    for beta in betas:
        for L in learners:
            for p in priors:
                if p.endswith(('_valid', '_perm', '_half', '_shift')) and len(betas) > 1:
                    continue                           # the beta sweep covers fixed priors only
                on, greedy, w_s, w_l, cum = run(L, p, utils[p], beta, cov_real, er, best, cost,
                                           n_train, n_short, learn_seed)
                key = f'{L}|{p}|{beta:g}'
                out[f'{key}|short'] = on
                out[f'{key}|cum'] = cum
                out[f'{key}|long'] = float((best - er[tt, greedy]).mean())
                out[f'{key}|ptp'] = float(ptp[tt, greedy].mean())
                if p.endswith('_valid'):
                    out[f'{key}|w_short'] = w_s
                    out[f'{key}|w_long'] = w_l
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', choices=['add', 'degrade'], default='add')
    ap.add_argument('--instances', type=int, default=300)
    ap.add_argument('--deltas', type=float, nargs='+', default=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5])
    ap.add_argument('--betas', type=float, nargs='+', default=[0.3])
    ap.add_argument('--learners', nargs='+', default=list(LEARNERS))
    ap.add_argument('--priors', nargs='+', default=list(PRIORS))
    ap.add_argument('--J', type=int, default=6)
    ap.add_argument('--K', type=int, default=6)
    ap.add_argument('--T', type=int, default=6)
    ap.add_argument('--train', type=int, default=1500)
    ap.add_argument('--short', type=int, default=60)
    ap.add_argument('--seed0', type=int, default=20000)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--tag', default=None, help='output file tag (default: family and size)')
    ap.add_argument('--out', default=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  'out_v14', 'bench'))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    jobs = [(i, a.family, d, a.J, a.K, a.T, a.train, a.short, a.seed0, a.betas, a.learners, a.priors)
            for d in a.deltas for i in range(a.instances)]
    with ProcessPoolExecutor(max_workers=a.workers) as ex:
        rows = list(ex.map(solve_instance, jobs, chunksize=4))
    tag = a.tag or f'{a.family}_J{a.J}K{a.K}T{a.T}'
    with open(os.path.join(a.out, f'instances_{tag}.json'), 'w') as f:
        json.dump({'config': vars(a), 'rows': rows}, f)
    print(f'{tag}: {len(rows)} instance runs written')


if __name__ == '__main__':
    main()
