# Representative matched episodes (first divergence; fav = planner first-action values L/R/F)

## H = 1, B_vs_A

| seed | env seed | outcome | step | steps to goal | A action (fav) | X action (fav) | Q* L/R/F | A optimal | X optimal | loser cycle onset / period |
|---|---|---|---|---|---|---|---|---|---|---|
| topdown_seed0 | 3639 | X succeeds, A fails | 0 | 12 | forward (0.765/0.748/0.781) | left (0.725/0.706/0.723) | 0.791/0.755/0.773 | False | True | 0 / 1 |
| topdown_seed0 | 4369 | X succeeds, A fails | 3 | 7 | forward (0.817/0.821/0.874) | left (0.859/0.839/0.855) | 0.845/0.845/0.883 | True | False | 8 / 2 |
| topdown_seed0 | 4796 | X succeeds, A fails | 0 | 5 | left (0.891/0.866/0.873) | forward (0.839/0.888/0.894) | 0.883/0.902/0.921 | False | True | 0 / 2 |
| topdown_seed0 | 2397 | X succeeds, A fails | 2 | 14 | right (0.709/0.715/0.621) | forward (0.659/0.662/0.679) | 0.720/0.720/0.755 | False | True | 3 / 2 |
| topdown_seed0 | 97 | A succeeds, X fails | 1 | 5 | right (0.872/0.923/0.897) | left (0.890/0.889/0.876) | 0.883/0.921/0.902 | True | False | 2 / 2 |
| topdown_seed0 | 2300 | A succeeds, X fails | 0 | 12 | forward (0.707/0.690/0.711) | left (0.724/0.708/0.718) | 0.755/0.755/0.791 | True | False | 2 / 1 |

## H = 1, C_vs_A

| seed | env seed | outcome | step | steps to goal | A action (fav) | X action (fav) | Q* L/R/F | A optimal | X optimal | loser cycle onset / period |
|---|---|---|---|---|---|---|---|---|---|---|
| topdown_seed0 | 663 | X succeeds, A fails | 4 | 9 | forward (0.791/0.783/0.828) | left (0.830/0.811/0.830) | 0.809/0.809/0.845 | True | False | 9 / 2 |
| topdown_seed0 | 5 | X succeeds, A fails | 1 | 9 | left (0.821/0.788/0.804) | forward (0.798/0.783/0.812) | 0.809/0.809/0.845 | False | True | 1 / 2 |
| topdown_seed0 | 864 | X succeeds, A fails | 0 | 7 | forward (0.835/0.863/0.873) | left (0.924/0.860/0.876) | 0.883/0.883/0.845 | False | True | 3 / 2 |
| topdown_seed0 | 3859 | X succeeds, A fails | 1 | 5 | forward (0.879/0.863/0.894) | left (0.921/0.880/0.913) | 0.921/0.883/0.902 | False | True | 1 / 1 |
| topdown_seed0 | 4520 | A succeeds, X fails | 1 | 2 | forward (1.003/0.949/1.016) | left (0.988/0.951/0.987) | 0.941/0.941/0.980 | True | False | 0 / 2 |
| topdown_seed0 | 97 | A succeeds, X fails | 0 | 6 | forward (0.890/0.873/0.916) | left (0.890/0.871/0.864) | 0.864/0.864/0.902 | True | False | 0 / 4 |

## H = 4, B_vs_A

| seed | env seed | outcome | step | steps to goal | A action (fav) | X action (fav) | Q* L/R/F | A optimal | X optimal | loser cycle onset / period |
|---|---|---|---|---|---|---|---|---|---|---|
| topdown_seed0 | 4520 | X succeeds, A fails | 1 | 2 | left (0.982/0.941/0.980) | forward (0.951/0.941/0.980) | 0.941/0.941/0.980 | False | True | 0 / 2 |
| topdown_seed0 | 3639 | X succeeds, A fails | 0 | 12 | forward (0.772/0.740/0.813) | left (0.780/0.713/0.776) | 0.791/0.755/0.773 | False | True | 0 / 1 |
| topdown_seed0 | 2958 | X succeeds, A fails | 2 | 1 | right (0.960/1.006/1.000) | forward (0.960/0.960/1.000) | 0.960/0.960/1.000 | False | True | 2 / 2 |
| topdown_seed0 | 3243 | X succeeds, A fails | 0 | 2 | left (1.022/0.958/0.984) | forward (0.941/0.945/0.980) | 0.941/0.941/0.980 | False | True | 0 / 2 |
| topdown_seed0 | 3859 | A succeeds, X fails | 1 | 5 | left (0.927/0.870/0.896) | forward (0.886/0.862/0.887) | 0.921/0.883/0.902 | True | False | 1 / 1 |
| topdown_seed0 | 1272 | A succeeds, X fails | 0 | 9 | forward (0.831/0.804/0.840) | left (0.838/0.821/0.836) | 0.809/0.809/0.845 | True | False | 0 / 2 |

## H = 4, C_vs_A

| seed | env seed | outcome | step | steps to goal | A action (fav) | X action (fav) | Q* L/R/F | A optimal | X optimal | loser cycle onset / period |
|---|---|---|---|---|---|---|---|---|---|---|
| topdown_seed0 | 4520 | X succeeds, A fails | 1 | 2 | left (0.982/0.941/0.980) | forward (0.953/0.941/0.980) | 0.941/0.941/0.980 | False | True | 0 / 2 |
| topdown_seed0 | 2958 | X succeeds, A fails | 2 | 1 | right (0.960/1.006/1.000) | forward (0.960/0.960/1.000) | 0.960/0.960/1.000 | False | True | 2 / 2 |
| topdown_seed0 | 3243 | X succeeds, A fails | 0 | 2 | left (1.022/0.958/0.984) | forward (0.941/0.941/0.980) | 0.941/0.941/0.980 | False | True | 0 / 2 |
| topdown_seed0 | 1480 | X succeeds, A fails | 0 | 7 | right (0.870/0.895/0.884) | left (0.905/0.876/0.884) | 0.864/0.845/0.883 | False | False | 0 / 2 |
| topdown_seed0 | 1272 | A succeeds, X fails | 1 | 8 | left (0.841/0.813/0.781) | right (0.848/0.848/0.796) | 0.864/0.827/0.845 | True | False | 6 / 1 |
| topdown_seed0 | 3539 | A succeeds, X fails | 0 | 8 | left (0.824/0.809/0.791) | right (0.825/0.844/0.813) | 0.864/0.827/0.845 | True | False | 1 / 1 |

## H = 8, B_vs_A

| seed | env seed | outcome | step | steps to goal | A action (fav) | X action (fav) | Q* L/R/F | A optimal | X optimal | loser cycle onset / period |
|---|---|---|---|---|---|---|---|---|---|---|
| topdown_seed0 | 4520 | X succeeds, A fails | 0 | 3 | forward (0.921/0.994/1.069) | right (0.921/0.960/0.941) | 0.921/0.960/0.941 | False | True | 0 / 1 |
| topdown_seed0 | 2958 | X succeeds, A fails | 0 | 3 | left (0.965/0.960/0.941) | right (0.921/0.960/0.941) | 0.921/0.960/0.941 | False | True | 0 / 2 |
| topdown_seed0 | 4546 | X succeeds, A fails | 5 | 1 | left (1.006/0.960/1.000) | forward (0.960/0.960/1.000) | 0.960/0.960/1.000 | False | True | 4 / 2 |
| topdown_seed0 | 3243 | X succeeds, A fails | 1 | 1 | left (1.066/1.018/1.000) | forward (0.960/0.960/1.000) | 0.960/0.960/1.000 | False | True | 7 / 2 |
| topdown_seed0 | 3809 | A succeeds, X fails | 0 | 8 | right (0.808/0.818/0.797) | left (0.846/0.812/0.825) | 0.827/0.864/0.845 | True | False | 0 / 2 |
| topdown_seed1 | 3264 | A succeeds, X fails | 1 | 5 | forward (0.830/0.847/0.863) | right (0.825/0.868/0.868) | 0.883/0.883/0.921 | True | False | 1 / 2 |

## H = 8, C_vs_A

| seed | env seed | outcome | step | steps to goal | A action (fav) | X action (fav) | Q* L/R/F | A optimal | X optimal | loser cycle onset / period |
|---|---|---|---|---|---|---|---|---|---|---|
| topdown_seed0 | 4520 | X succeeds, A fails | 0 | 3 | forward (0.921/0.994/1.069) | right (0.921/0.960/0.941) | 0.921/0.960/0.941 | False | True | 0 / 1 |
| topdown_seed0 | 2958 | X succeeds, A fails | 0 | 3 | left (0.965/0.960/0.941) | right (0.921/0.960/0.941) | 0.921/0.960/0.941 | False | True | 0 / 2 |
| topdown_seed0 | 4546 | X succeeds, A fails | 5 | 1 | left (1.006/0.960/1.000) | forward (0.960/0.960/1.000) | 0.960/0.960/1.000 | False | True | 4 / 2 |
| topdown_seed0 | 3243 | X succeeds, A fails | 1 | 1 | left (1.066/1.018/1.000) | forward (0.960/0.960/1.000) | 0.960/0.960/1.000 | False | True | 7 / 2 |
| topdown_seed0 | 3809 | A succeeds, X fails | 0 | 8 | right (0.808/0.818/0.797) | left (0.826/0.821/0.817) | 0.827/0.864/0.845 | True | False | 0 / 2 |
| topdown_seed1 | 3264 | A succeeds, X fails | 1 | 5 | forward (0.830/0.847/0.863) | right (0.854/0.876/0.872) | 0.883/0.883/0.921 | True | False | 1 / 2 |
