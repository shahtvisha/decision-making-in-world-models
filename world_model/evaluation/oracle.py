"""Oracle values from simulator rollouts. Privileged: evaluation only.

Two oracles, deliberately kept distinct:

* Fixed-continuation oracle (proposal, Sec. 2):
      Q_H^pi(s, a) = E[ sum_{k<H} gamma^k r_k ]
  for taking a, then following a fixed continuation policy pi for the
  remaining H-1 steps.

* Planning-aligned (open-loop sequence) oracle:
      G_sim(c) = E[ sum_{k<H} gamma^k r_k ] (+ terminal value)
  for executing the whole sequence c in the simulator, i.e. the MPC problem
  with the true dynamics in place of the learned ones.

When do they coincide? For a deterministic simulator,
max over c with c_0 = a of G_sim(c) = Q*_H(s, a), the optimal H-step value.
If pi is optimal for the remaining H-1 steps (under the same reward and
terminal-value convention), this equals Q_H^pi(s, a) at every state. With a
random or otherwise suboptimal pi, the two oracles can rank actions
differently, and a planner can be "wrong" under one and right under the
other.

"Planning-aligned" also requires the oracle to match the planner's horizon
and to treat discounting and terminal values in the same way as the
planner's objective. The proposal's Q_H specifies neither a discount nor a
terminal value, so both are explicit parameters here. Return beyond step H
is not counted (the H subscript is read as truncation at H).

Episode-boundary conventions (open decisions; currently):
  * after termination, rewards stop and no terminal value is added
    (absorbing state with value 0);
  * truncation (time limit) also stops the rollout without a terminal
    value, because the real episode would end there too;
  * `terminal_value(sim)`, if given, is added as gamma^H * V(s_H) only when
    the rollout reached step H without the episode ending.

Seeding: rollout r uses the same simulator seed and the same policy RNG for
every candidate (common random numbers). Paired differences between
candidates therefore have lower variance; see `regret.regret_from_estimate`.
Estimates for different candidates are correlated as a result, so they must
not be treated as independent.

Sparse rewards: if no candidate can reach a reward within H steps, every
value is equal. Regret is then 0 and rankings are undefined
(`ranking.is_degenerate`). A terminal value is the intended remedy; which
one to use is an open decision.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from world_model.envs.privileged import Simulator

ContinuationPolicy = Callable[[Simulator, np.random.Generator], int]
TerminalValue = Callable[[Simulator], float]


@dataclass(frozen=True)
class ValueEstimate:
    """Monte Carlo value estimates for K candidates from R rollouts each."""

    returns: np.ndarray  # (K, R); returns[k, r] for candidate k, rollout r (seeds shared across k)

    @property
    def mean(self) -> np.ndarray:
        return self.returns.mean(axis=1)

    @property
    def sem(self) -> np.ndarray:
        """Standard error of each mean; NaN when R == 1 (not estimable)."""
        if self.num_rollouts < 2:
            return np.full(self.returns.shape[0], np.nan)
        return self.returns.std(axis=1, ddof=1) / np.sqrt(self.num_rollouts)

    @property
    def num_rollouts(self) -> int:
        return int(self.returns.shape[1])


def _rollout_seeds(seed: int, rollout_index: int) -> tuple[int, np.random.SeedSequence]:
    """Independent streams for the simulator and the continuation policy."""
    sim_seq, policy_seq = np.random.SeedSequence([seed, rollout_index]).spawn(2)
    return int(sim_seq.generate_state(1)[0]), policy_seq


def rollout_return(
    sim: Simulator,
    prefix: Sequence[int],
    horizon: int,
    discount: float,
    rng: np.random.Generator,
    continuation_policy: ContinuationPolicy | None = None,
    terminal_value: TerminalValue | None = None,
) -> float:
    """Return of one rollout from the simulator's *current* state.

    Executes `prefix`, then `continuation_policy` until `horizon` steps in
    total. Leaves the simulator at the rollout's final state; callers are
    responsible for restoring it.
    """
    if len(prefix) > horizon:
        raise ValueError(f"prefix length {len(prefix)} exceeds horizon {horizon}")
    if len(prefix) < horizon and continuation_policy is None:
        raise ValueError("a continuation policy is required when the prefix is shorter than the horizon")
    total = 0.0
    for k in range(horizon):
        action = prefix[k] if k < len(prefix) else continuation_policy(sim, rng)
        reward, terminated, truncated = sim.step(int(action))
        total += discount**k * reward
        if terminated or truncated:
            return total
    if terminal_value is not None:
        total += discount**horizon * terminal_value(sim)
    return total


def estimate_values(
    sim: Simulator,
    state: Any,
    prefixes: Sequence[Sequence[int]],
    horizon: int,
    num_rollouts: int,
    seed: int,
    discount: float,
    continuation_policy: ContinuationPolicy | None = None,
    terminal_value: TerminalValue | None = None,
) -> ValueEstimate:
    """Estimate the value of each action prefix from simulator `state`.

    The simulator is restored to `state` (including its RNG) on return, even
    if an error occurs.
    """
    if num_rollouts < 1:
        raise ValueError(f"num_rollouts must be >= 1, got {num_rollouts}")
    if not 0.0 < discount <= 1.0:
        raise ValueError(f"discount must be in (0, 1], got {discount}")
    if not prefixes:
        raise ValueError("no prefixes to evaluate")
    returns = np.empty((len(prefixes), num_rollouts), dtype=np.float64)
    try:
        for r in range(num_rollouts):
            sim_seed, policy_seq = _rollout_seeds(seed, r)
            for k, prefix in enumerate(prefixes):
                # Same seeds for every candidate in rollout r: common random numbers.
                sim.restore(state, seed=sim_seed)
                rng = np.random.default_rng(policy_seq)
                returns[k, r] = rollout_return(
                    sim, prefix, horizon, discount, rng, continuation_policy, terminal_value
                )
    finally:
        sim.restore(state)
    return ValueEstimate(returns)


def fixed_continuation_q(
    sim: Simulator,
    state: Any,
    action_ids: Sequence[int],
    horizon: int,
    continuation_policy: ContinuationPolicy,
    num_rollouts: int,
    seed: int,
    discount: float,
    terminal_value: TerminalValue | None = None,
) -> ValueEstimate:
    """Q_H^pi(s, a) for each a in `action_ids` (rows in that order)."""
    return estimate_values(
        sim, state, [[a] for a in action_ids], horizon, num_rollouts, seed, discount,
        continuation_policy=continuation_policy, terminal_value=terminal_value,
    )


def open_loop_sequence_values(
    sim: Simulator,
    state: Any,
    sequences: np.ndarray,
    num_rollouts: int,
    seed: int,
    discount: float,
    terminal_value: TerminalValue | None = None,
) -> ValueEstimate:
    """G_sim(c) for each row c of `sequences` (N, H): the planning-aligned oracle."""
    sequences = np.asarray(sequences)
    if sequences.ndim != 2:
        raise ValueError(f"sequences must be (N, H), got {sequences.shape}")
    return estimate_values(
        sim, state, sequences.tolist(), sequences.shape[1], num_rollouts, seed, discount,
        terminal_value=terminal_value,
    )


def simulate_observations(
    sim: Simulator, state: Any, sequences: np.ndarray, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """True future observations for each open-loop sequence (one rollout each).

    Encoding these with phi and applying the planner's objective gives
    J_sim_latent: the planner's decision with perfect dynamics.

    Returns:
        observations: (N, H, *obs_shape). After an episode ends, the last real
            observation is repeated: the absorbing state is treated as static.
        valid: (N, H) bool. False for those repeated padding steps. Note that
            the learned dynamics are not trained on post-terminal transitions,
            so J_model and J_sim_latent are only directly comparable on
            fully valid sequences, unless a convention is agreed.

    For a stochastic simulator this is a single sample per sequence.
    """
    sequences = np.asarray(sequences)
    if sequences.ndim != 2:
        raise ValueError(f"sequences must be (N, H), got {sequences.shape}")
    sim_seed, _ = _rollout_seeds(seed, 0)
    observations, valid = [], []
    try:
        for sequence in sequences:
            sim.restore(state, seed=sim_seed)
            frames, flags, ended = [], [], False
            for action in sequence:
                if not ended:
                    _reward, terminated, truncated = sim.step(int(action))
                    ended = terminated or truncated
                    frames.append(np.array(sim.observe(), copy=True))
                    flags.append(True)
                else:
                    frames.append(frames[-1])
                    flags.append(False)
            observations.append(np.stack(frames))
            valid.append(flags)
    finally:
        sim.restore(state)
    return np.stack(observations), np.asarray(valid, dtype=bool)
