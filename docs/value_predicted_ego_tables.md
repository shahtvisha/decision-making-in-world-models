# Egocentric A vs B replication: tables (5 seeds; mean [95% t-CI over seeds] (signs +/−))

## Confirmatory primary outcome

**Closed-loop success at H = 1, B-ego − A-ego: 0.116 [0.043, 0.189] (5/0) → replicated.**

| seed | A | B | B − A [layout-cluster bootstrap CI] |
|---|---|---|---|
| egocentric_seed0 | 0.145 | 0.325 | +0.180 [+0.101, +0.258] |
| egocentric_seed1 | 0.130 | 0.295 | +0.165 [+0.085, +0.251] |
| egocentric_seed2 | 0.165 | 0.255 | +0.090 [+0.041, +0.138] |
| egocentric_seed3 | 0.145 | 0.255 | +0.110 [+0.038, +0.192] |
| egocentric_seed4 | 0.180 | 0.215 | +0.035 [-0.021, +0.099] |

Top-down reference (existing runs, same episodes), B − A success: H = 1 0.121 [0.067, 0.175] (5/0)

## Secondary (descriptive)

### Closed loop (200 paired episodes per seed)

| H | outcome | A | B | B − A |
|---|---|---|---|---|
| 1 | success | 0.153 [0.129, 0.177] (5/0) | 0.269 [0.217, 0.321] (5/0) | 0.116 [0.043, 0.189] (5/0) |
| 1 | return | -0.360 [-0.398, -0.322] (0/5) | -0.181 [-0.261, -0.101] (0/5) | 0.178 [0.067, 0.290] (5/0) |
| 1 | discounted_return | -0.239 [-0.273, -0.206] (0/5) | -0.085 [-0.153, -0.016] (0/5) | 0.155 [0.058, 0.251] (5/0) |
| 1 | timeout | 0.847 [0.823, 0.871] (5/0) | 0.731 [0.679, 0.783] (5/0) | -0.116 [-0.189, -0.043] (0/5) |
| 1 | wall_bump | 0.792 [0.703, 0.881] (5/0) | 0.184 [0.068, 0.300] (5/0) | -0.608 [-0.805, -0.411] (0/5) |
| 1 | turning_loop | 0.055 [-0.012, 0.122] (5/0) | 0.533 [0.471, 0.595] (5/0) | 0.478 [0.355, 0.601] (5/0) |
| 4 | success | 0.291 [0.241, 0.341] (5/0) | 0.354 [0.302, 0.406] (5/0) | 0.063 [-0.019, 0.145] (4/1) |
| 4 | return | -0.147 [-0.224, -0.069] (0/5) | -0.050 [-0.129, 0.030] (1/4) | 0.097 [-0.030, 0.224] (4/1) |
| 4 | discounted_return | -0.054 [-0.121, 0.014] (1/4) | 0.030 [-0.039, 0.100] (4/1) | 0.084 [-0.027, 0.195] (4/1) |
| 4 | timeout | 0.709 [0.659, 0.759] (5/0) | 0.646 [0.594, 0.698] (5/0) | -0.063 [-0.145, 0.019] (1/4) |
| 4 | wall_bump | 0.148 [0.091, 0.205] (5/0) | 0.197 [0.121, 0.273] (5/0) | 0.049 [0.003, 0.095] (4/1) |
| 4 | turning_loop | 0.516 [0.445, 0.587] (5/0) | 0.395 [0.313, 0.477] (5/0) | -0.121 [-0.204, -0.038] (0/5) |
| 8 | success | 0.323 [0.248, 0.398] (5/0) | 0.428 [0.405, 0.451] (5/0) | 0.105 [0.025, 0.185] (5/0) |
| 8 | return | -0.097 [-0.214, 0.019] (0/5) | 0.063 [0.027, 0.098] (5/0) | 0.160 [0.038, 0.282] (5/0) |
| 8 | discounted_return | -0.011 [-0.112, 0.090] (3/2) | 0.126 [0.096, 0.156] (5/0) | 0.137 [0.031, 0.243] (5/0) |
| 8 | timeout | 0.677 [0.602, 0.752] (5/0) | 0.572 [0.549, 0.595] (5/0) | -0.105 [-0.185, -0.025] (0/5) |
| 8 | wall_bump | 0.141 [0.085, 0.197] (5/0) | 0.087 [0.049, 0.125] (5/0) | -0.054 [-0.091, -0.017] (0/5) |
| 8 | turning_loop | 0.489 [0.444, 0.534] (5/0) | 0.438 [0.381, 0.495] (5/0) | -0.051 [-0.126, 0.024] (1/4) |

Per seed, H = 4: 0: -0.010 [-0.063, +0.043]; 1: +0.040 [-0.016, +0.101]; 2: +0.020 [-0.044, +0.082]; 3: +0.125 [+0.073, +0.176]; 4: +0.140 [+0.057, +0.216]

Per seed, H = 8: 0: +0.120 [+0.048, +0.182]; 1: +0.035 [-0.011, +0.081]; 2: +0.095 [+0.042, +0.157]; 3: +0.205 [+0.115, +0.295]; 4: +0.070 [+0.020, +0.130]

### Fixed states, one step (held-out layouts, all eligible poses)

| input | head | greedy optimal | greedy regret | sibling d1 | sibling overall | RMSE | bias | calib. slope |
|---|---|---|---|---|---|---|---|---|
| pred | A | 0.361 [0.346, 0.376] (5/0) | 0.0193 [0.0188, 0.0198] (5/0) | 0.480 [0.473, 0.487] (5/0) | 0.475 [0.465, 0.484] (5/0) | 0.1316 [0.1166, 0.1466] (5/0) | -0.0797 [-0.0918, -0.0676] (0/5) | 0.28 [0.27, 0.30] (5/0) |
| pred | B | 0.710 [0.672, 0.748] (5/0) | 0.0088 [0.0078, 0.0097] (5/0) | 0.701 [0.664, 0.739] (5/0) | 0.749 [0.725, 0.773] (5/0) | 0.0738 [0.0731, 0.0746] (5/0) | -0.0077 [-0.0131, -0.0022] (0/5) | 0.43 [0.41, 0.45] (5/0) |
| pred | B − A | 0.349 [0.302, 0.396] (5/0) | -0.0106 [-0.0116, -0.0095] (0/5) | 0.221 [0.180, 0.262] (5/0) | | | | |
| true | A | 0.768 [0.761, 0.774] (5/0) | 0.0066 [0.0064, 0.0068] (5/0) | 0.750 [0.746, 0.754] (5/0) | 0.788 [0.781, 0.795] (5/0) | 0.0717 [0.0714, 0.0721] (5/0) | -0.0089 [-0.0117, -0.0061] (0/5) | 0.48 [0.47, 0.49] (5/0) |
| true | B | 0.733 [0.710, 0.756] (5/0) | 0.0077 [0.0071, 0.0083] (5/0) | 0.739 [0.723, 0.756] (5/0) | 0.787 [0.771, 0.802] (5/0) | 0.0786 [0.0775, 0.0797] (5/0) | 0.0029 [-0.0029, 0.0087] (4/1) | 0.49 [0.46, 0.51] (5/0) |
| true | B − A | -0.034 [-0.062, -0.006] (0/5) | 0.0011 [0.0004, 0.0019] (5/0) | -0.011 [-0.025, 0.004] (1/4) | | | | |

### Fixed states, deployed objective (1,000 held-out states, model rollouts)

| H | A optimal | B optimal | B − A optimal | A regret | B regret | B − A regret | A sibling d1 | B sibling d1 |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.355 [0.329, 0.381] (5/0) | 0.711 [0.664, 0.759] (5/0) | 0.356 [0.291, 0.421] (5/0) | 0.0194 [0.0185, 0.0202] (5/0) | 0.0087 [0.0076, 0.0098] (5/0) | -0.0106 [-0.0122, -0.0090] (0/5) | 0.462 [0.450, 0.475] (5/0) | 0.701 [0.654, 0.749] (5/0) |
| 4 | 0.642 [0.626, 0.658] (5/0) | 0.654 [0.631, 0.678] (5/0) | 0.012 [-0.011, 0.035] (4/1) | 0.0118 [0.0112, 0.0125] (5/0) | 0.0114 [0.0103, 0.0125] (5/0) | -0.0005 [-0.0012, 0.0003] (1/4) | 0.475 [0.461, 0.488] (5/0) | 0.589 [0.550, 0.629] (5/0) |
| 8 | 0.663 [0.641, 0.686] (5/0) | 0.666 [0.652, 0.680] (5/0) | 0.003 [-0.012, 0.017] (3/2) | 0.0115 [0.0108, 0.0122] (5/0) | 0.0114 [0.0108, 0.0120] (5/0) | -0.0001 [-0.0004, 0.0002] (2/3) | 0.464 [0.445, 0.483] (5/0) | 0.562 [0.522, 0.602] (5/0) |

Prediction diagnostic, one-step latent error ||f(z_s, a) − z(s')|| on held-out poses: egocentric 4.115 [4.095, 4.134] (5/0); top-down 1.143 [0.855, 1.432] (5/0) (frozen models; identical in A and B). The two modes use different encoders with different latent scales, so these values are not comparable across modes; each describes its own mode only.

## Exploratory (no criteria): observation aliasing

Aliased start states (frame shared with another pose of the layout): 247 of 1,000; mean V* range among the poses sharing such a frame: 0.518.

| H | A optimal, aliased | B optimal, aliased | B − A, aliased | A optimal, not aliased | B optimal, not aliased | B − A, not aliased |
|---|---|---|---|---|---|---|
| 1 | 0.091 [0.067, 0.115] (5/0) | 0.834 [0.711, 0.957] (5/0) | 0.743 [0.617, 0.870] (5/0) | 0.442 [0.412, 0.472] (5/0) | 0.671 [0.645, 0.698] (5/0) | 0.229 [0.179, 0.279] (5/0) |
| 4 | 0.717 [0.672, 0.763] (5/0) | 0.729 [0.657, 0.800] (5/0) | 0.011 [-0.101, 0.123] (2/3) | 0.618 [0.597, 0.638] (5/0) | 0.630 [0.607, 0.653] (5/0) | 0.012 [-0.009, 0.034] (4/1) |
| 8 | 0.782 [0.722, 0.843] (5/0) | 0.764 [0.728, 0.799] (5/0) | -0.019 [-0.094, 0.057] (1/4) | 0.624 [0.597, 0.651] (5/0) | 0.634 [0.618, 0.650] (5/0) | 0.010 [-0.009, 0.028] (4/1) |

## Training and gates

Training: {'A': {'epochs': [41, 39, 39, 21, 28], 'converged': 5, 'val_mse': {'mean': 0.005889684706926346, 'sem': 2.450193663158178e-05, 'n': 5, 'ci95': [0.0058216564248977235, 0.005957712988954968], 'p_vs_0': 1.7969442688521432e-09, 'per_seed': [0.005834986921399832, 0.00588981993496418, 0.00583542650565505, 0.005952758248895407, 0.00593543192371726], 'positive': 5, 'negative': 0}}, 'B': {'epochs': [57, 37, 70, 54, 51], 'converged': 5, 'val_mse': {'mean': 0.006140109803527594, 'sem': 3.0164158854921765e-05, 'n': 5, 'ci95': [0.0060563606723224375, 0.00622385893473275], 'p_vs_0': 3.4941512861064143e-09, 'per_seed': [0.006091649644076824, 0.00621948204934597, 0.006077930796891451, 0.00610478175804019, 0.006206704769283533], 'positive': 5, 'negative': 0}}}

Gates: {'training': {'egocentric_seed0': {'examples': 66053, 'target_vs_expert_max': 3.3306690738754696e-16, 'unavailable': ['visited-state sets (outputs/value_diagnostics/egocentric_seed0)', 'reference head A_prime (outputs/value_ranking/egocentric_seed0/w0/value.pt)', 'reference head s4 (outputs/value_startlabels/egocentric_seed0/s4/value.pt)']}, 'egocentric_seed1': {'examples': 66053, 'target_vs_expert_max': 3.3306690738754696e-16, 'unavailable': ['visited-state sets (outputs/value_diagnostics/egocentric_seed1)', 'reference head A_prime (outputs/value_ranking/egocentric_seed1/w0/value.pt)', 'reference head s4 (outputs/value_startlabels/egocentric_seed1/s4/value.pt)']}, 'egocentric_seed2': {'examples': 66053, 'target_vs_expert_max': 3.3306690738754696e-16, 'unavailable': ['visited-state sets (outputs/value_diagnostics/egocentric_seed2)', 'reference head A_prime (outputs/value_ranking/egocentric_seed2/w0/value.pt)', 'reference head s4 (outputs/value_startlabels/egocentric_seed2/s4/value.pt)']}, 'egocentric_seed3': {'examples': 66053, 'target_vs_expert_max': 3.3306690738754696e-16, 'unavailable': ['visited-state sets (outputs/value_diagnostics/egocentric_seed3)', 'reference head A_prime (outputs/value_ranking/egocentric_seed3/w0/value.pt)', 'reference head s4 (outputs/value_startlabels/egocentric_seed3/s4/value.pt)']}, 'egocentric_seed4': {'examples': 66053, 'target_vs_expert_max': 3.3306690738754696e-16, 'unavailable': ['visited-state sets (outputs/value_diagnostics/egocentric_seed4)', 'reference head A_prime (outputs/value_ranking/egocentric_seed4/w0/value.pt)', 'reference head s4 (outputs/value_startlabels/egocentric_seed4/s4/value.pt)']}}, 'evaluator': {'egocentric_seed0': {'episodes': 30, 'episode_mismatches': 0, 'steps': 1513, 'logged_steps': 1513, 'steps_to_goal_identical': True, 'max_regret_diff': 0.0, 'reproduced': True}, 'egocentric_seed1': {'episodes': 30, 'episode_mismatches': 0, 'steps': 1684, 'logged_steps': 1684, 'steps_to_goal_identical': True, 'max_regret_diff': 0.0, 'reproduced': True}, 'egocentric_seed2': {'episodes': 30, 'episode_mismatches': 0, 'steps': 1570, 'logged_steps': 1570, 'steps_to_goal_identical': True, 'max_regret_diff': 0.0, 'reproduced': True}, 'egocentric_seed3': {'episodes': 30, 'episode_mismatches': 0, 'steps': 1513, 'logged_steps': 1513, 'steps_to_goal_identical': True, 'max_regret_diff': 0.0, 'reproduced': True}, 'egocentric_seed4': {'episodes': 30, 'episode_mismatches': 0, 'steps': 1629, 'logged_steps': 1629, 'steps_to_goal_identical': True, 'max_regret_diff': 0.0, 'reproduced': True}}, 'frame_audit': {'train': {'trajectories': 60, 'frames_checked': 1058, 'mismatched': 0}, 'val': {'trajectories': 60, 'frames_checked': 966, 'mismatched': 0}, 'test': {'trajectories': 60, 'frames_checked': 1062, 'mismatched': 0}, 'passed': True}}
