# Cross-experiment synthesis (top-down S9N2, 5 seeds; mean [95% t-CI over seeds])

Prediction quality: decoded pose accuracy of autoregressive rollouts on 1,000 held-out states. Value estimation and ranking: value head on the predicted end state (model rollouts), same states. Decisions: first-action Q*-optimality and regret of the deployed objective at fixed held-out states. Success: closed loop, 200 paired held-out episodes. '–' = not measured for that condition. Privileged rows use simulator ground truth and are not achievable.

| condition | group | change | pose acc. step 1 | pose acc. step 8 | V̂ RMSE, depth 8 | sibling rank, depth 1 | sibling rank, depth 8 | optimal H=1 | optimal H=8 | regret H=8 | success H=1 | success H=4 | success H=8 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A | value head | baseline (true one-step latents) | 0.829 [0.665, 0.994] | 0.239 [0.069, 0.408] | 0.0772 [0.0689, 0.0855] | 0.664 [0.606, 0.722] | 0.526 [0.502, 0.549] | 0.676 [0.600, 0.752] | 0.594 [0.531, 0.658] | 0.0128 [0.0106, 0.0149] | 0.145 [0.078, 0.212] | 0.198 [0.096, 0.300] | 0.129 [-0.048, 0.306] |
| B | value head | head on one-step predicted latents | 0.829 [0.665, 0.994] | 0.239 [0.069, 0.408] | 0.0675 [0.0625, 0.0724] | 0.753 [0.728, 0.779] | 0.536 [0.510, 0.562] | 0.786 [0.736, 0.836] | 0.662 [0.597, 0.727] | 0.0104 [0.0081, 0.0127] | 0.266 [0.196, 0.336] | 0.307 [0.206, 0.408] | 0.341 [0.220, 0.462] |
| C | value head | head on a 50/50 mix | 0.829 [0.665, 0.994] | 0.239 [0.069, 0.408] | 0.0685 [0.0628, 0.0741] | 0.730 [0.676, 0.784] | 0.536 [0.510, 0.562] | 0.760 [0.696, 0.823] | 0.652 [0.585, 0.720] | 0.0109 [0.0083, 0.0134] | 0.278 [0.169, 0.387] | 0.324 [0.204, 0.444] | 0.349 [0.244, 0.454] |
| D | value head | head on 1-8-step predicted latents | 0.829 [0.665, 0.994] | 0.239 [0.069, 0.408] | 0.0697 [0.0625, 0.0769] | 0.644 [0.602, 0.685] | 0.533 [0.508, 0.558] | 0.633 [0.571, 0.695] | 0.656 [0.595, 0.716] | 0.0106 [0.0085, 0.0126] | 0.118 [0.063, 0.173] | 0.291 [0.226, 0.356] | 0.358 [0.254, 0.462] |
| D-true | value head | coverage control (true latents) | 0.829 [0.665, 0.994] | 0.239 [0.069, 0.408] | 0.0769 [0.0681, 0.0857] | 0.654 [0.587, 0.720] | 0.526 [0.498, 0.555] | 0.663 [0.571, 0.755] | 0.607 [0.554, 0.661] | 0.0122 [0.0102, 0.0143] | 0.144 [0.059, 0.229] | 0.157 [0.074, 0.240] | 0.147 [-0.013, 0.307] |
| V1 | dynamics | blocked windows oversampled | – | – | – | – | – | – | – | – | 0.120 [0.019, 0.221] | 0.212 [0.106, 0.318] | 0.138 [-0.002, 0.278] |
| V2 | dynamics | blocked steps up-weighted | – | – | – | – | – | – | – | – | 0.145 [0.054, 0.236] | 0.170 [0.032, 0.308] | 0.148 [0.005, 0.291] |
| K8 | dynamics | 8-step rollout loss (K4 protocol) | 0.216 [-0.163, 0.595] | 0.062 [-0.038, 0.162] | – | – | – | 0.440 [0.328, 0.553] | 0.449 [0.317, 0.582] | 0.0172 [0.0132, 0.0213] | 0.052 [0.001, 0.103] | 0.074 [-0.055, 0.203] | 0.089 [-0.069, 0.247] |
| R-blocked | privileged | oracle: blocked moves | – | – | – | – | – | 0.696 [0.619, 0.774] | 0.694 [0.629, 0.759] | 0.0104 [0.0079, 0.0129] | 0.135 [0.068, 0.202] | 0.243 [0.114, 0.372] | 0.169 [-0.028, 0.366] |
| R-all | privileged | oracle: perfect dynamics | 1.00* | 1.00* | – | – | – | 0.818 [0.755, 0.882] | 0.971 [0.958, 0.985] | 0.0008 [0.0004, 0.0012] | 0.306 [0.130, 0.482] | 0.631 [0.507, 0.755] | 0.856 [0.764, 0.948] |

\* by construction (true latents).
