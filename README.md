# Optimal-design priors in value-based learning: decomposition and online validation

Code for the manuscript *Decomposing and validating optimal-design priors in
value-based learning for sensor subset selection* (v14, Knowledge-Based
Systems). The v13 and v12 manuscripts are reproduced by `run_v13.py` and
`run_v12.py`.

The study seeds a tabular Q-learner with a D-optimal (Fisher information)
ranking and separates what the seed contributes: optimism (a flat control,
`Q0 = beta`), the distribution of the initial values (a permuted control,
the same utility values in a random order), ranking information, and the
specification of the criterion (task-aware vs. task-agnostic). It has three
parts:

* a random-instance benchmark of task-conditioned subset selection with exact
  regret, three learners (epsilon-greedy Q-learning, UCB, Thompson sampling)
  and two calibration-error families (`generic_bench_v14.py`);
* a validated prior (`rl_valid`), which moves the initial values from the
  prior toward constant optimism when the Spearman correlation between the
  prior utility and the observed detection score is low;
* a case study in multi-sensor payload selection with four prior-reality
  regimes and a train/freeze/held-out protocol over ten seed blocks.

## Install

```bash
pip install -r requirements.txt
```

Python 3.10+, NumPy and SciPy run the experiments and the tables; matplotlib
and seaborn are only needed for the figures. The numbers reported in the manuscript were produced
with Python 3.12.10 and NumPy 2.4.6.

## Reproducing the paper

```bash
python run_v14.py                                         # every run of v14 into out_v14/
python run_v14.py --perm-only                             # case-study permuted-prior control only
python run_v14.py --shift-only                            # benchmark with the shifted priors only
python run_v14.py --half-only                             # case-study fixed weights (w = 0.5, 0.25) and validation weights
python tables_v14.py --out ../../reports/v14/generated    # tables and in-text numbers (EN and PT)
python make_figures_v14.py --out ../../reports/v14 --lang en   # figures (also --lang pt)
python graphical_abstract_v14.py --out ../../reports/v14 --lang en   # graphical abstract (also --lang pt)
python build_submission_v14.py --paper ../../reports/v14 --lang en   # single-file submission
```

v14 sets `TIE_RANDOM=1` (ties broken at random in `rl_agents.py`; the
benchmark always breaks ties at random), adds the permuted priors
(`PERM_PRIOR=1`, `PERM_SEED`), the fixed-shrinkage baseline (`*_half`, w = 0.5),
the shifted priors (`*_shift`, Q0 = beta*(u - 1), ranking without optimism)
and the regret over all training episodes (`cum`) to the benchmark, and marks
significance with Holm-adjusted paired t-tests. In the case study it adds the
fixed weights of the validated learner (`heldout/<cfg>_half`, w = 0.5, and
`heldout/<cfg>_quarter`, w = 0.25, via `VALID_FIXED_W`) and reruns the
validated learner in `heldout/<cfg>_validw` to record its final weight per
anomaly (`rl_valid_weights.json`); the rerun reproduces the F1 of
`heldout/<cfg>/rl_valid_trained` exactly.

Previous versions:

```bash
python run_v13.py --paper ../../reports/v13              # every run of v13, then tables and figures
python run_v13.py --skip-runs --paper ../../reports/v13  # tables, numbers and figures (EN and PT) only
python build_submission.py --paper ../../reports/v13 --lang en   # single-file submission
python check_prior.py                                     # static checks of the priors
```

`run_v13.py` reruns the v12 grid into `out_v13/` and adds the validated prior,
the optimism levels `Q0_BETA` in {0.15, 0.6} and the benchmark.

Raw outputs go to `out_v12/`. Every number in the manuscript's tables and
text is written by `tables_v12.py` into `paper/generated/` (`numbers.tex`
holds the in-text values as LaTeX macros) and the figures into `paper/`;
pass `--paper DIR` to write them elsewhere. Nothing is typed by hand.

## Layout

| File | Role |
|---|---|
| `ode_module.py` | sensor catalogue, sensitivity matrix, D-optimal criteria, feasibility |
| `rl_agents.py` | reward, state encoding, action space, learners and baselines |
| `simulator.py` | world generation, two-phase mission logic, detection, regimes |
| `metrics.py` | per-anomaly F1, binary agreement scores, bootstrap intervals |
| `run_campaign.py` | short horizon (fresh agent per world) |
| `run_leakfree_eval.py` | train / freeze / held-out protocol |
| `generic_bench_v14.py` | random-instance benchmark (three learners, two error families, permuted and shrunk priors, beta sweep) |
| `run_v14.py` | runs every experiment of the v14 manuscript |
| `tables_v14.py`, `make_figures_v14.py`, `graphical_abstract_v14.py` | tables, in-text numbers, figures and graphical abstract, in English and Portuguese |
| `build_submission_v14.py` | single-file LaTeX submission (Elsevier elsarticle) |
| `generic_bench_v13.py`, `run_v13.py`, `tables_v13.py`, `make_figures_v13.py` | v13 pipeline |
| `build_submission.py` | single-file LaTeX submission of v13 (Springer Nature template) |
| `generic_bench.py`, `run_v12.py`, `aggregate_v12.py`, `tables_v12.py`, `make_figures_v12.py` | v12 pipeline |
| `check_prior.py` | static checks of the priors: zero scores, argmax per anomaly, solvability, eps |
| `probe_leakfree.py`, `make_figures.py` | checks and figures of the previous (v11) manuscript |
| `energy_shepard.py` | Shepard battery model (optional autonomy model) |

## Prior configurations

Two environment variables select the prior and the state encoding. The
defaults are the corrected versions.

| Variable | Values | Meaning |
|---|---|---|
| `PRIOR_MODE` | `anom` (default) | `log det(eps I + F[Theta_a, Theta_a])`, task-aware |
| | `logdet` | `log det(eps I + F)` over all characteristics, task-agnostic |
| | `det` | `det F` over all characteristics (degenerate; the v11 criterion) |
| `FIX_PHASE` | `1` (default) | the mission phase is part of the state |
| | `0` | v11 behaviour: phase-1 and phase-2 actions share Q-table entries |
| `EPS_PRIOR` | `1e-2` (default) | weak-prior regulariser `eps` |
| `PERM_PRIOR` | `0` (default) / `1` | `1`: utility values permuted over the payloads (control) |
| `PERM_SEED` | `0` (default) | seed of the permutation (v14 uses the seed block) |
| `TIE_RANDOM` | `0` (default) / `1` | `1`: random tie-breaking in the greedy step and in `ode` (v14) |
| `Q0_BETA` | `0.30` (default) | optimism level `beta` of the initial values |
| `VALID_FIXED_W` | unset (default) / `w` | `rl_valid` uses the fixed weight `w` for every anomaly instead of the validation rule (v14) |

`FIX_UTIL=1/0` is accepted as an alias of `PRIOR_MODE=anom/det`.
`PRIOR_MODE=det FIX_PHASE=0` reproduces the numbers of the previous (v11)
manuscript exactly.

## Learners

| Name | Initialisation | Exploration |
|---|---|---|
| `rl_no_ode` | `Q0 = 0` | uniform |
| `rl_flat` | `Q0 = beta` (optimism, no information) | uniform |
| `rl_initonly` | `Q0 = beta * u` | uniform |
| `rl` | `Q0 = beta * u` | `(1 - m) Unif + m softmax(u)` |
| `rl_valid` | `Q0 = beta * ((1 - w) + w * u)`, `w` from online validation | as `rl`, softmax share times `w` |
| `rl_decay` | as `rl`, bias decaying per dispatch | as `rl` |
| `ode` | deterministic `argmax u`, no learning | |
| `rand`, `full` | uniform choice; heaviest feasible payload | |

## Regimes

| Name | Detection ground truth |
|---|---|
| `ideal` (aligned) | the prior matrix itself |
| `mismatch` | prior with the thermal row halved |
| `leakfree` | structural decoupling (`S_REAL` in `simulator.py`) |
| `severe` | `leakfree` with thermal at 25% and LiDAR on theta4 at 0.5 (`S_SEVERE`) |

## Notes

* In the short horizon a fresh agent faces one world, where no state is ever
  visited twice; it is a zero-shot test of the prior's ranking, and
  `rl_no_ode` and `rl_flat` coincide there by construction.
* A bootstrap interval within one held-out run measures evaluation noise only.
  The paper treats seed blocks as replicates and reports paired differences
  across blocks.
* All randomness derives from the seeds passed to `numpy.random.default_rng`,
  so a clean run reproduces the reported numbers exactly.
