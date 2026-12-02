# Speaker notes and timing (v2)

Notes run about 4:50 at 150 words per minute; hold times total 5:07. The deck shows the same notes with N, or in the speaker view with S.

| # | State | Target | Cumulative |
|---|---|---|---|
| 1 | Title | 20 s | 0:20 |
| 2 | Why it should hold, and why it may not | 32 s | 0:52 |
| 3 | Planner and intervention | 40 s | 1:32 |
| 4 | MiniGrid: value training and exact dynamics | 30 s | 2:02 |
| 5 | Partial observability | 20 s | 2:22 |
| 6 | Synchronized H = 4 pair | 35 s | 2:57 |
| 7 | Quartile pairs | 15 s | 3:12 |
| 8 | Primary paired result | 35 s | 3:47 |
| 9 | Exploration coverage | 20 s | 4:07 |
| 10 | Failed hypotheses and the H = 1 null | 35 s | 4:42 |
| 11 | Conclusion | 25 s | 5:07 |

## 1. Title (20 s)

A world model lets an agent imagine what each action will do before it acts. We usually judge one by how accurately it predicts the next frames. I want to ask whether that is the right yardstick: if the predictions get better, do the decisions made with them get better?

## 2. Why it should hold, and why it may not (32 s)

The standard assumption is this chain. It is plausible because a model-predictive planner only acts by comparing imagined outcomes: with exact futures, only the scoring and the choice of plans could still be wrong. But a decision depends only on which plan scores highest. Errors that keep the ordering cost nothing; a small error at a decisive transition, like a wall blocking a move, can flip the choice. That divergence is known. What we add is controlled swaps, measured in closed loop.

## 3. Planner and intervention (40 s)

The planner encodes the camera image, samples 48 four-step plans, predicts where each leads, scores them with a learned hit head and value function, and takes the first action of the best one, a thousand times per episode. The intervention replaces predicted futures with true ones: we restore the simulator, play each candidate forward, render and encode with the same encoder. Everything else stays identical. One caveat: by our own pre-registered checks, this planner is weak, in both its value head and its candidate set.

## 4. MiniGrid: value training and exact dynamics (30 s)

In MiniGrid, search is exhaustive and the optimal action is known. Exact dynamics helped a lot: 0.86 success against 0.13. The top four rows share the same learned dynamics, so identical prediction error; they differ only in what the value head was trained on. Training it on the model’s own predictions raised success, our pre-registered result at horizon one. Prediction error cannot see that difference.

## 5. Partial observability (20 s)

Memory Maze is a 3D maze seen from the first person. Each episode lasts a thousand steps and pays one point per target reached. The border colour says which target to find, not where it is. The map on the right is for us; the agent never sees it.

## 6. Synchronized H = 4 pair (35 s)

This is one pair, replayed in the simulator and checked against the log at every step. Same maze, same start, same candidate plans at every step. On the left the planner scores predicted futures; on the right, true rendered ones. They split after two steps. The left agent sweeps the maze; the right one stays in a small region. I picked this pair by rule: its difference equals the median, minus one target.

## 7. Quartile pairs (15 s)

Here are the pairs at the 25th percentile, the median and the 75th percentile. The learned-futures paths are wider in all three, including the pair that tied on targets.

## 8. Primary paired result (35 s)

Across all forty pairs, true futures lowered the score from 2.075 to 1.125 targets per episode, a difference of minus 0.95 with a maze-clustered interval of minus 1.475 to minus 0.325. Twenty-seven pairs favour learned futures, two favour true ones. This was our pre-registered primary outcome. It is surprising because the swap removes prediction error entirely, and the agent gets worse. What it does not show is that accurate prediction is harmful. This is one planner whose value head and candidate set both failed our checks, on development mazes, without fresh confirmation.

## 9. Exploration coverage (20 s)

The clearest behavioural difference is coverage. With true futures the agent visits about 20 distinct cells per episode instead of 38, with the same mix of actions. More ground goes with more targets. This is exploratory and describes what changed, not why.

## 10. Failed hypotheses and the H = 1 null (35 s)

We tested three explanations at fixed states, scoring plans with a privileged reference controller. True futures did not make the best-of-48 choice more optimistic, did not push the value head off-distribution, and did not hurt the hit head. The chosen plans were equally good, so the mechanism is open. The horizon-one run was null for a different reason: a no-op leaves the image unchanged, so a memoryless one-step planner that prefers it once prefers it forever. Both conditions fell into that trap.

## 11. Conclusion (25 s)

So, in the settings we tested, better predictions did not reliably give better decisions: exact futures helped in MiniGrid and hurt in Memory Maze, under planners that differ in more than one way. Decision-level measurements caught what prediction error missed. We have not identified the mechanism or confirmed the effect on fresh mazes. The next question is when a better world model helps a planner, and how competent the planner has to be first. Thank you.
