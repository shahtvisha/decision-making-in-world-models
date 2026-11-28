"""Evaluation at three levels: feature prediction, action ranking, closed loop.

This is the only package allowed to use `world_model.envs.privileged`.

Quantities, for a state s_t with goal image o_g and a candidate set C of
length-H action sequences:

  J_model(c)      objective on *learned-dynamics* predictions from phi(o_t)
                  (what MPC maximizes)                    -> planning.mpc
  J_sim_latent(c) same objective on phi(true future observations) from the
                  simulator: perfect dynamics, same objective
                                                          -> oracle.simulate_observations
  G_sim(c)        true discounted return of the open-loop sequence c in the
                  simulator, plus an optional terminal value: the
                  planning-aligned task oracle            -> oracle.open_loop_sequence_values
  Q_H^pi(s, a)    true return of taking a, then following a fixed
                  continuation policy pi for H-1 steps: the proposal's
                  fixed-continuation oracle               -> oracle.fixed_continuation_q

First-action values for any sequence quantity J: V_J(a) = max over c with
c_0 = a of J(c) (`planning.mpc.first_action_values`).

Comparing a_hat(J_model) with a_hat(J_sim_latent) isolates dynamics error.
Comparing a_hat(J_sim_latent) with a*(G_sim) isolates objective error.
These are different decision objectives and are never treated as
interchangeable. See research_log.md, "Research Architecture: Initial Design".
"""
