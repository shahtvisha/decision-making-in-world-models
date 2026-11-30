# Literature integration memo: HIQL, QRL, Value-Guided JEPA

Status: 2026-11-29. Written for planning only; none of these methods is implemented.

**Sources were read on 2026-11-29 from the primary texts:**
- arXiv HTML for HIQL (v4) and Value-Guided JEPA (v1);
- the ar5iv rendering for QRL.

**Partial reads:** for HIQL and QRL, only the first part of the text was read verbatim (HIQL:
abstract through §5.1; QRL: through §3.3). Later sections came from an automatically extracted
summary. Claims resting on that summary are marked **[unverified]**.

Our setting, for contrast:
- top-down MiniGrid S9N2;
- a **fixed goal** (bottom-right corner) and a scalar value head V̂(z);
- a frozen conv-AE encoder trained by reconstruction, and `current_K4` MLP latent dynamics;
- exhaustive receding-horizon MPC on J = R̂ + γ^H Â V̂(ẑ_H);
- deterministic environment;
- exact oracles for evaluation only.

## 1. HIQL: Offline Goal-Conditioned RL with Latent States as Actions

Park, Ghosh, Eysenbach, Levine, NeurIPS 2023, arXiv:2307.11949.

- **Central contribution:**
  - One action-free, goal-conditioned value function V(s, g), from which a **high-level policy**
    (choosing a subgoal state s_{t+k}, represented in a latent space) and a **low-level policy**
    (choosing actions to reach that subgoal) are both extracted.
  - The subgoal representation is an intermediate layer of the value network ("uses an
    intermediate layer of the value function as a goal representation"; §5.2 per summary).
- **Objective:**
  - Action-free goal-conditioned IQL (Eq. 4): an expectile loss L₂^τ(r(s,g) + γ V̄(s′,g) −
    V(s,g)) on state pairs, with goals g ~ p(g | trajectory).
  - Reward 0 at the goal and −1 otherwise (stated for the toy model, §4.3).
  - Policies are extracted by advantage-weighted regression. High level:
    A^h ≈ V(s_{t+k}, g) − V(s_t, g). Low level: A^l ≈ V(s_{t+1}, s_{t+k}) − V(s_t, s_{t+k})
    **[unverified; §5.1 equations]**.
  - The authors state that the action-free value "is unbiased when the environment dynamics are
    deterministic" and may overestimate in stochastic ones (§3).
- **Problem solved:** long-horizon offline goal reaching, where a flat policy fails because
  **value differences between neighbouring actions are small compared with value noise for
  distant goals**.
  - Intro: the optimal action "may be only slightly better than suboptimal actions".
  - §4.3 toy: V̂ = V\* + σ z V\* (noise grows with distance). Proposition 4.1: the flat error
    Φ(−√2 / (σ√(T² + 1))) is reduced by splitting into a subgoal step k and a remaining T/k.
- **Relevance to our results (strong, and specific):**
  - **The same signal-to-noise problem, as a mechanism:**
    - one-step V\* differences are about 0.02, while value-head RMSE is 0.04–0.08;
    - sibling ranking at |Δd| = 1 sits near chance (diagnostics);
    - the turning loops occur with planner value margins of 0.001;
    - the value is most compressed far from the goal (calibration slope 0.45–0.7).
  - HIQL's argument predicts exactly this failure of one-step ranking for distant states.
  - **Our horizon results fit the same picture:**
    - at H = 1 the planner must rank primitive actions by V̂ of the next state, the noisiest
      comparison;
    - longer H compares states H steps apart, whose V\* differences are larger, but pays with
      compounding dynamics error (the input shift grows with H).
  - HIQL's subgoal step k plays the role that our H plays, but without rolling the dynamics
    model k steps.
- **Assumptions that differ:**
  - HIQL is goal-conditioned with hindsight goals (our value is single-goal);
  - it is model-free (no dynamics model in planning);
  - its policies are learned by AWR (we plan exhaustively);
  - subgoals are dataset states k steps ahead, with k = 25–50 in long tasks and k = 3 in Procgen
    Maze **[unverified]**.
- **A fair test in our benchmark:**
  - keep the encoder and dynamics frozen;
  - train a **goal-conditioned** value V(z, z_g) on the existing trajectories with hindsight
    goals (agent-visible: reward −1 per step until reaching z_g);
  - evaluate a two-level planner: (i) pick a subgoal among states reachable in k steps by
    maximizing V(z_sub, z_goal); (ii) plan primitive actions to the subgoal with V(·, z_sub).
  - **Primary metric:** one-step and closed-loop decision quality at distant states (d ≥ 10),
    compared with the current flat planner at matched compute.
  - The hierarchical **planner** can use the existing dynamics to roll out k-step candidates,
    or the true reachable set as a privileged upper bound. It does not require changing the
    dynamics model.
- **Do not copy or conflate:**
  - HIQL's value is goal-conditioned and model-free. Its "latent states as actions" are
    value-network representations, not our dynamics latents.
  - Its noise analysis assumes value noise proportional to distance; ours was measured but is
    not that model.
  - It should not be presented as a fix for input shift, which HIQL does not address.

## 2. QRL: Optimal Goal-Reaching Reinforcement Learning via Quasimetric Learning

Wang, Torralba, Isola, Zhang, ICML 2023, arXiv:2304.01203.

- **Central contribution:** the optimal goal-reaching cost-to-go d = −V\*(s; g) is a
  **quasimetric**: non-negative, d(x, x) = 0, triangle inequality, not necessarily symmetric
  (§2.2, Eqs. 2–4). Theorem 1: the quasimetrics on S are exactly the −V\* of MDPs on S. QRL
  learns d_θ inside a quasimetric model class (Interval Quasimetric Embeddings, IQE: an encoder
  into ℝ^d plus a latent quasimetric head, §2.3, §3.2).
- **Objective:**
  - Maximize **global separation** E_{s,g}[φ(d_θ(s, g))] over random state/goal pairs, subject
    to **local consistency** E_{transitions}[relu(d_θ(s, s′) + r)²] ≤ ε².
  - The reward r ≤ 0 is the negative transition cost, so the constraint means d(s, s′) must not
    exceed the observed cost.
  - Solved with a Lagrangian and dual ascent on λ (Eq. 12). φ is a convex, monotone squashing
    such as an affine softplus, to stop separation from dominating (§3.2).
  - Theorem 2: under exact optimization over all quasimetrics and with sufficient coverage,
    d_θ\* = −V\* (deterministic dynamics are assumed in the proof).
  - Actions: an optional latent transition model T(z, a) = g(z, a) + z, trained with a
    quasimetric-consistent loss. Q is read off as d(T(z, a), z_g), and an actor is trained on
    it **[unverified; §3.4]**.
- **Problem solved:** learning the *optimal* (not on-policy) goal-reaching value from offline or
  online data, using the geometry of the value function as an inductive bias. The authors stress
  that on-policy −V^π may violate the triangle inequality.
- **Relevance to our results:**
  - **Local ranking:**
    - our central value failure is local: sibling ranking at |Δd| = 1, and blocked "stay" vs.
      "turn";
    - QRL's local constraint fixes the scale of one-step differences directly:
      d(s, s′) ≤ c per transition, together with maximal separation;
    - a quasimetric head would represent "staying costs a step and gains nothing" structurally:
      d(s, s) = 0, so a blocked forward cannot look like progress.
  - **Root cause:** our value labels are exact V\* for a single goal. The root-cause experiment
    found label *coverage* and the *representation*, not the target, to be the limits. QRL's
    separation term is a way to get value structure at states without labels, from transitions
    alone. That speaks to the coverage problem.
  - **Could it replace or complement our head?** As a *complement*, a goal-conditioned
    quasimetric head d(z, z_g) trained on all transitions of the dataset (including random walks,
    which our value head never uses), evaluated at the fixed goal. As a *replacement*, it would
    change the planner's objective; that is a separate decision.
- **Assumptions that differ:**
  - **Varying goals:** QRL needs goals that vary across samples; its structure is about pairs of
    states. Our task has **one fixed goal per layout**, so the evaluated V(s) uses only
    d(·, goal). The triangle-inequality structure can still be *trained* with hindsight goals
    (any state of the same trajectory), but our evaluation would test only one goal.
  - **Determinism:** it assumes deterministic dynamics. Top-down MiniGrid satisfies that;
    egocentric (partially observed) does not, which the authors list as a limitation
    **[unverified, §5.2/§6]**.
  - **Cost convention:** it uses a per-step cost, with no discount in the quasimetric. Our
    planner uses γ = 0.99 and R = 1. Mapping between d and our V requires care: V\*(d) is a
    monotone function of steps-to-goal here.
- **A fair test in our benchmark:**
  - keep the encoder, dynamics, termination and planner frozen;
  - train an IQE head on top of the frozen 64-d latents with the QRL objective, on all
    train-split transitions, with hindsight goals from the same layouts;
  - convert d_θ(z, z_goal) to the planner's value scale through the known monotone map (steps to
    V\*) and plug it into J as V̂.
  - **Primary comparison:** one-step greedy optimality and sibling ranking on held-out layouts
    (true and predicted successors), then closed loop, against head A. Same latents, same
    transitions available.
- **Do not copy or conflate:**
  - QRL's latent transition model is part of its *policy* extension, not a replacement for our
    dynamics.
  - Its guarantees are for exact optimization over all quasimetrics.
  - Its "goals" are states, not our fixed task goal.
  - A quasimetric head does not by itself fix the input shift on predicted latents.

## 3. Value-Guided Action Planning with JEPA World Models

Destrade, Bounou, Le Lidec, Ponce, LeCun, arXiv:2601.00844 (Dec 2025; poster at a 2026 workshop).

- **Central contribution:**
  - It **shapes the JEPA representation space** so that the negative goal-conditioned value of a
    reaching cost is approximated by a distance or quasi-distance between representations:
    V_θ(s, g) = −‖E_θ(s) − E_θ(g)‖ (Euclidean), or a quasimetric form following Wang et al. 2023.
  - Planning then minimizes that distance between predicted and goal representations with MPPI
    inside MPC (§3, §4.2).
- **Objective:**
  - An IQL expectile loss on the representation distance with reaching cost 𝟏_{s ≠ g} (Eq. 1;
    goals are trajectory end states and random batch goals), plus the JEPA predictor loss.
  - **Separate** training ("Sep") trains the state encoder with the value loss alone, then the
    action encoder and predictor with the prediction loss.
  - **Joint** training sums both.
  - Separate training is *better*: VF_quasi (Sep) reaches 0.71 / 0.96 / 0.63 success vs.
    VF_quasi_pred (joint) 0.61 / 0.85 / 0.43 on Wall-S / Wall-B / Maze (Table 2).
  - Adding VCReg regularization also hurts.
  - The prediction loss and VCReg are named but not written out in the paper.
- **Problem solved:** in reward-free offline JEPA planning, a representation distance trained
  only for prediction is a poor planning cost. The paper makes the latent geometry
  value-consistent so that latent distance *is* the cost-to-go.
- **Relevance to our results:**
  - **Representation, value and input shift, all at once:**
    - our root-cause and representation experiments found that the value head is limited by
      the 64-d reconstruction latent (the pre-bottleneck grid generalizes much better);
    - the predicted-latent experiment found the value head sensitive to small latent
      prediction errors (input shift);
    - a representation in which value is a smooth distance would make V̂ less sensitive to
      prediction errors in value-irrelevant directions (a **hypothesis**).
  - **Supports our design choice:** the paper's finding that *separate* training beats *joint*
    training is relevant to how we would add value shaping. It supports keeping a value-shaped
    encoder separate from the predictor.
  - **Their stated limitation matches ours:** the learned value is inaccurate for distant states
    (sparse distant pairs, small gradients), and they suggest hierarchical representations.
- **Assumptions that differ:**
  - goal-conditioned, reward-free offline data from random trajectories;
  - continuous-action pixel environments (Wall, PointMaze), with MPPI planning;
  - the encoder is trained **without reconstruction**, purely for value;
  - the planning cost is the representation distance alone (no reward or termination heads);
  - no seeds or confidence intervals are reported;
  - results are sensitive to γ and τ, tuned per variant on a separate dataset.
- **A fair test in our benchmark:** this is a representation-level change.
  - It requires a new encoder (value-shaped), **retrained dynamics** in that space, and
    termination or reward heads, or replacing the objective by the distance.
  - A fair comparison would hold the data, planner and evaluation starts fixed, and compare:
    (i) the current reconstruction encoder plus separate value head, vs (ii) a value-shaped
    encoder trained separately, then dynamics on it.
  - **Primary metric:** closed-loop success at matched compute, plus the input-shift
    diagnostics (value sensitivity on predicted latents).
- **Do not copy or conflate:**
  - Our value heads are trained *on top of* a frozen encoder. The paper shapes the *encoder* itself.
  - Our "B / C" heads, trained on predicted latents, are not value-guided representation learning.
  - Their joint-vs-separate result is about encoder and predictor training, not about value
    heads on frozen features.
  - Their task is goal-conditioned, ours single-goal.
  - It would also change three components at once (encoder, dynamics, objective). The
    attribution design must account for that.

## Synthesis for our direction

The papers point at the two problems we have measured, in this order of how directly they apply:

1. **Value-ranking precision at the action level** (HIQL's signal-to-noise argument; QRL's local
   constraints). This is the dominant H = 1 failure: about half the wall bumps and all turning
   loops survive correct dynamics. It can be tested **without changing the dynamics or encoder**,
   with a quasimetric or goal-conditioned head on the frozen latents (QRL-style), or a hierarchical
   subgoal planner (HIQL-style).
2. **Value robustness to predicted latents and representation geometry** (Value-Guided JEPA). It
   is supported by our input-shift and representation findings, but needs a new encoder and
   retrained dynamics, so it is the larger and later step.

Our task's fixed goal limits what goal-conditioned structure can be *evaluated*, though not what
can be *trained*: hindsight goals exist in every trajectory.
