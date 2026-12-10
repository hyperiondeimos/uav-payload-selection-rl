"""Policies and reward for the payload-and-fleet selection problem.

Policies:
  rl          ODE-biased Q-Learning: optimistic init Q0 = beta*u plus
              utility-biased exploration
  rl_decay    same, with beta and the exploration mix decaying per episode
  rl_initonly optimistic init with uniform exploration
  rl_no_ode   ablation: Q0 = 0, uniform exploration
  rl_flat     control: Q0 = beta for every action (optimism without the
              prior's ranking), uniform exploration
  rl_valid    validated prior: as rl, but for each anomaly the prior is mixed
              with flat optimism by a weight w = max(0, Spearman correlation
              between the prior utility of the payloads tried for that anomaly
              and their mean observed detection score); w = 1 until five
              payloads have been tried. Q0 = beta*((1 - w) + w*u), and the
              softmax share of the exploration step is multiplied by w.
  ode         deterministic argmax of the D-optimal utility, no learning
  rand        uniform random over feasible actions
  full        full-payload baseline: most sensors, then heaviest
"""
import math
import os

import numpy as np

from ode_module import (
    ANOMALIES, N_MAX, S, autonomy_minutes, distribute_sensors, utility_vector,
)

ETA = 0.20            # learning rate
EPS_0 = 1.00
EPS_MIN = 0.05
EPS_DECAY = 0.97
BETA = float(os.environ.get('Q0_BETA', '0.30'))   # optimistic-init scale; Q0_BETA overrides it
# v14: TIE_RANDOM=1 breaks ties in the greedy step and in the ode argmax uniformly at
# random, with a generator separate from the world stream; v13 took the first action.
TIE_RANDOM = os.environ.get('TIE_RANDOM', '0') == '1'
TIE_SEED = 12345
# v14: VALID_FIXED_W=<w> turns rl_valid into fixed shrinkage: the weight is w for
# every anomaly from the first episode and is never updated from outcomes.
VALID_FIXED_W = os.environ.get('VALID_FIXED_W')
VALID_FIXED_W = None if VALID_FIXED_W in (None, '') else float(VALID_FIXED_W)


def _pick_max(actions, values, tie_rng):
    values = np.asarray(values, dtype=np.float64)
    idx = np.flatnonzero(values >= values.max() - 1e-12)
    if len(idx) == 1 or tie_rng is None:
        return actions[int(idx[0])]
    return actions[int(idx[tie_rng.integers(len(idx))])]
BIAS_DECAY = 0.95     # per-episode decay of the ODE bias (1.0 = fixed)

W_DET = 0.50
W_EFF = 0.30
W_PEN = 0.20
ALPHA_S = 0.35
ALPHA_N = 0.35
ALPHA_D = 0.30
LAMBDA_1 = 0.30
LAMBDA_2 = 0.25
LAMBDA_3 = 0.35
LAMBDA_4 = 0.10
D_REF_MAX = 6000.0
J_TOTAL = 6


def _r_detection(result):
    return {'true_positive': 1.0, 'partial_detection': 0.5,
            'false_positive': -0.5, 'false_negative': -1.0}.get(result, 0.0)


def _r_efficiency(n_sensors, n_drones, distance_m):
    return (1.0 - ALPHA_S * (n_sensors / J_TOTAL)
                - ALPHA_N * (n_drones / N_MAX)
                - ALPHA_D * (distance_m / D_REF_MAX))


def _r_penalty(sensors, anomaly_id, autonomy_min, n_attempts):
    anom_theta = [t - 1 for t in ANOMALIES.get(anomaly_id, {}).get('theta', [])]
    p1 = 1.0 if any(all(S[sid - 1, k] < 0.15 for k in anom_theta) for sid in sensors) else 0.0
    p2 = 1.0 if len(sensors) > 4 else 0.0
    p3 = 1.0 if n_attempts >= 3 else 0.0
    p4 = 1.0 if autonomy_min < 2.5 else 0.0
    return LAMBDA_1 * p1 + LAMBDA_2 * p2 + LAMBDA_3 * p3 + LAMBDA_4 * p4


def compute_reward(sensors, n_drones, distance_m, anomaly_id, detection_result,
                   autonomy_min, n_attempts=0):
    return (W_DET * _r_detection(detection_result)
            + W_EFF * _r_efficiency(len(sensors), n_drones, distance_m)
            - W_PEN * _r_penalty(sensors, anomaly_id, autonomy_min, n_attempts))


def _dist_bin(d):
    if d < 2000:
        return 0
    if d < 4000:
        return 1
    if d < 6000:
        return 2
    return 3


def _conf_bin(c):
    return min(int(c / 0.2), 4)


def _attempt_bin(n):
    return 0 if n == 0 else (1 if n == 1 else 2)


def state_key(anomaly_id, confidence, distance_m, n_attempts):
    return (anomaly_id, _conf_bin(confidence), _dist_bin(distance_m),
            _attempt_bin(n_attempts))


def build_action_space(distance_m, anomaly_id=None):
    """Every feasible (sensor subset, drone count) pair for a given distance."""
    combos, u = utility_vector(distance_m, criterion='D', anomaly_id=anomaly_id)
    actions = []
    for i, combo in enumerate(combos):
        sensors = combo['sensors']
        for n in range(1, N_MAX + 1):
            assignment = distribute_sensors(sensors, n, distance_m)
            if assignment is not None:
                auto_min = min(autonomy_minutes(d) for d in assignment if d)
                actions.append({
                    'idx': len(actions),
                    'sensors': sensors,
                    'n_drones': n,
                    'assignment': assignment,
                    'utility': float(u[i]),
                    'weight_g': combo['weight_g'],
                    'autonomy_min': auto_min,
                })
    return actions


def _softmax(x):
    x = np.asarray(x, dtype=np.float64)
    x = x - x.max()
    e = np.exp(x)
    return e / e.sum()


class QLearningAgent:
    """Tabular Q-Learning. With ode_bias the unvisited pairs start at beta*u and
    exploration is steered by softmax(u); both knobs are independent so the
    initialization can be biased without biasing the exploration."""

    VALID_MIN_PAYLOADS = 5

    def __init__(self, ode_bias=True, bias_decay=1.0, bias_explore=None, flat=False,
                 validate=False):
        self.ode_bias = ode_bias
        self.flat = flat
        self.validate = validate
        self.val = {}        # anomaly -> {payload: [sum of detection scores, visits, utility]}
        self.w = {}          # anomaly -> validation weight of the prior
        self.w_default = 1.0 if VALID_FIXED_W is None else VALID_FIXED_W
        self.bias_explore = ode_bias if bias_explore is None else bias_explore
        self.eta = ETA
        self.beta = BETA
        self.epsilon = EPS_0
        self.eps_min = EPS_MIN
        self.eps_decay = EPS_DECAY
        self.bias_decay = bias_decay
        self.bias = BETA     # current optimistic-init scale
        self.mix = 0.5       # current softmax share of the exploration step
        self.Q = {}
        self.episode = 0
        self.tie_rng = np.random.default_rng(TIE_SEED) if TIE_RANDOM else None

    def q_get(self, s_key, a):
        key = (s_key, a['idx'])
        if key in self.Q:
            return self.Q[key]
        if not self.ode_bias:
            return 0.0
        if self.flat:
            return self.bias
        if self.validate:
            w = self.w.get(s_key[0], self.w_default)
            return self.bias * ((1.0 - w) + w * a['utility'])
        return self.bias * a['utility']

    def select_action(self, s_key, actions, rng):
        if not actions:
            raise RuntimeError('no feasible action')
        if rng.random() < self.epsilon:
            mix = self.mix * (self.w.get(s_key[0], self.w_default) if self.validate else 1.0)
            if self.bias_explore and mix > 0:
                u = np.array([a['utility'] for a in actions])
                unif = np.ones(len(actions)) / len(actions)
                probs = (1.0 - mix) * unif + mix * _softmax(u)
                probs /= probs.sum()
                return actions[int(rng.choice(len(actions), p=probs))]
            return actions[int(rng.integers(len(actions)))]
        if TIE_RANDOM:
            return _pick_max(actions, [self.q_get(s_key, a) for a in actions], self.tie_rng)
        best_a, best_q = None, -math.inf
        for a in actions:
            q = self.q_get(s_key, a)
            if q > best_q:
                best_q, best_a = q, a
        return best_a

    def update(self, s_key, a, reward, done=True, det=None):
        # Each dispatch ends the episode, so the successor value vanishes and
        # the temporal-difference target reduces to the immediate reward.
        q_sa = self.q_get(s_key, a)
        self.Q[(s_key, a['idx'])] = q_sa + self.eta * (reward - q_sa)
        if self.validate and det is not None and self.eta > 0:
            self._validate(s_key[0], a, det)

    def _validate(self, anomaly, a, det):
        from scipy.stats import spearmanr
        stats = self.val.setdefault(anomaly, {})
        rec = stats.setdefault(a['sensors'], [0.0, 0, a['utility']])
        rec[0] += det
        rec[1] += 1
        if VALID_FIXED_W is not None:
            return
        if len(stats) < self.VALID_MIN_PAYLOADS:
            return
        u = np.array([v[2] for v in stats.values()])
        m = np.array([v[0] / v[1] for v in stats.values()])
        if np.ptp(u) < 1e-12:
            return
        if np.ptp(m) < 1e-12:
            self.w[anomaly] = 0.0
            return
        rho = spearmanr(u, m).statistic
        self.w[anomaly] = max(0.0, float(rho)) if np.isfinite(rho) else 0.0

    def end_episode(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)
        if self.bias_decay < 1.0:
            self.bias *= self.bias_decay
            self.mix *= self.bias_decay
        self.episode += 1

    def q_size(self):
        return len(self.Q)


class Policy:
    """Uniform select/update interface over the learning and baseline policies."""

    def __init__(self, name):
        self.name = name
        if name == 'rl':
            self.agent = QLearningAgent(ode_bias=True, bias_decay=1.0)
        elif name == 'rl_decay':
            self.agent = QLearningAgent(ode_bias=True, bias_decay=BIAS_DECAY)
        elif name == 'rl_initonly':
            self.agent = QLearningAgent(ode_bias=True, bias_decay=1.0,
                                        bias_explore=False)
        elif name == 'rl_no_ode':
            self.agent = QLearningAgent(ode_bias=False)
        elif name == 'rl_flat':
            self.agent = QLearningAgent(ode_bias=True, bias_decay=1.0,
                                        bias_explore=False, flat=True)
        elif name == 'rl_valid':
            self.agent = QLearningAgent(ode_bias=True, bias_decay=1.0, validate=True)
        else:
            self.agent = None     # 'ode', 'rand' and 'full' are stateless
        self.tie_rng = np.random.default_rng(TIE_SEED) if TIE_RANDOM else None

    @property
    def epsilon(self):
        return self.agent.epsilon if self.agent else 0.0

    @property
    def episode(self):
        return self.agent.episode if self.agent else 0

    def q_size(self):
        return self.agent.q_size() if self.agent else 0

    def select(self, s_key, actions, rng):
        if self.name in ('rl', 'rl_decay', 'rl_initonly', 'rl_no_ode', 'rl_flat', 'rl_valid'):
            return self.agent.select_action(s_key, actions, rng)
        if self.name == 'ode':
            if TIE_RANDOM:
                return _pick_max(actions, [a['utility'] for a in actions], self.tie_rng)
            return max(actions, key=lambda a: a['utility'])
        if self.name == 'rand':
            return actions[int(rng.integers(len(actions)))]
        if self.name == 'full':
            return max(actions, key=lambda a: (len(a['sensors']), a['weight_g']))
        raise ValueError(self.name)

    def update(self, s_key, a, reward, det=None):
        if self.agent:
            self.agent.update(s_key, a, reward, done=True, det=det)

    def end_episode(self):
        if self.agent:
            self.agent.end_episode()
