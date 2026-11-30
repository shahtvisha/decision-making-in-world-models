"""Blocked-transition diagnostic (docs/blocked_transition_spec.md): classes, simulator semantics, decoding, scoring."""

import numpy as np
import pytest
import torch

from world_model.envs.minigrid import MiniGridSim, PoseGraph, TaskReward
from world_model.evaluation.blocked_transition import (
    FORWARD, blocked_frame_unchanged, fit_probe, nearest_pose, probe_score, probe_targets, score_decision, stage1_layout,
    transition_class)
from world_model.evaluation.planning_experiment import task_objective
from world_model.models.heads import TerminationHead, ValueHead
from world_model.planning.mpc import enumerate_action_sequences

GAMMA = 0.99


@pytest.fixture(scope="module")
def layout():
    sim = MiniGridSim("MiniGrid-SimpleCrossingS9N2-v0", "topdown", 8, TaskReward(1.0, 0.01), randomize_start=True)
    sim.reset(5)
    graph = PoseGraph(sim, GAMMA)
    gen = torch.Generator().manual_seed(0)
    latents = torch.randn(len(graph.poses), 6, generator=gen)  # distinct latent per pose
    return sim, graph, latents


class LookupDynamics(torch.nn.Module):
    """Perfect dynamics on the pose table: maps z (an exact pose latent) to the latent of the true successor."""

    def __init__(self, graph, latents):
        super().__init__()
        self.graph, self.latents = graph, latents

    def forward(self, z, actions):
        idx = nearest_pose(z, self.latents)
        return self.latents[torch.as_tensor(self.graph.next_pose[idx, actions.numpy()])]


class Identity(torch.nn.Module):
    def forward(self, z, actions):
        return z.clone()


def test_classes_and_simulator_semantics(layout):
    sim, graph, _ = layout
    eligible = np.flatnonzero(np.isfinite(graph.steps_to_goal) & ~graph.is_terminal_pose)
    classes = {(p, a): transition_class(graph, p, a) for p in eligible for a in range(3)}
    blocked = [p for (p, a), c in classes.items() if c == "blocked_forward"]
    assert blocked and any(c == "clear_forward" for c in classes.values())
    assert all(c == "turn" for (p, a), c in classes.items() if a != FORWARD and c is not None)
    assert all(classes[(p, a)] is None for p in eligible for a in range(3) if graph.terminal[p, a])
    assert all(blocked_frame_unchanged(sim, 5, graph, p) for p in blocked)


def test_stage1_identity_dynamics_is_right_only_for_blocked(layout):
    _, graph, latents = layout
    term = TerminationHead(6, 3, [8])
    out, z_hat, z_next = stage1_layout(graph, latents, Identity(), term, {"h": ValueHead(6, [8])})
    b, c = out["cls"] == "blocked_forward", out["cls"] == "clear_forward"
    assert np.all(out["true_disp"][b] == 0) and np.all(out["pred_disp"] == 0)
    assert np.all(out["decoded_correct"][b]) and not np.any(out["decoded_correct"][c])
    assert np.all(out["true_position_changed"][c]) and not np.any(out["decoded_position_changed"])
    assert np.allclose(out["v_pred_h"], out["v_now_h"])


def test_stage1_perfect_dynamics_decodes_everything(layout):
    _, graph, latents = layout
    out, _, _ = stage1_layout(graph, latents, LookupDynamics(graph, latents), TerminationHead(6, 3, [8]),
                              {"h": ValueHead(6, [8])})
    assert np.all(out["decoded_correct"]) and np.allclose(out["pred_err"], 0)


def test_score_decision_true_dynamics_equals_model_when_model_is_perfect(layout):
    _, graph, latents = layout
    torch.manual_seed(1)
    term, value = TerminationHead(6, 3, [8]), ValueHead(6, [8])
    objective = task_objective({"task": {"goal_reward": 1.0, "step_cost": 0.01, "discount": GAMMA}}, term, value)
    blocked = next(p for p in range(len(graph.poses)) if transition_class(graph, p, FORWARD) == "blocked_forward")
    cand = enumerate_action_sequences([0, 1, 2], 2, 100)
    r = score_decision(latents[blocked], blocked, graph, latents, LookupDynamics(graph, latents), objective, value, cand, [0, 1, 2])
    assert np.allclose(r["model"]["fav"], r["true_dynamics"]["fav"], atol=1e-6)
    assert r["forward_decoded"] == blocked and r["forward_pred_disp"] == pytest.approx(0.0, abs=1e-6)


def test_probes_recover_a_linear_target(layout):
    _, graph, latents = layout
    idx = np.arange(len(graph.poses))
    t = probe_targets(graph, idx)
    x = np.hstack([latents.numpy(), np.eye(4)[t["direction"]]])
    w, _ = fit_probe(x, t["direction"], x, t["direction"], "direction")
    from world_model.evaluation.probes import ridge_predict
    assert probe_score(ridge_predict(x, w), t["direction"], "direction", t["direction"]) == 1.0


def test_blocked_oracle_rollout_fixes_only_blocked_steps(layout):
    from world_model.evaluation.closed_loop_eval import blocked_oracle_rollout
    from world_model.models.dynamics import rollout
    _, graph, latents = layout
    start = next(p for p in range(len(graph.poses)) if transition_class(graph, p, FORWARD) == "blocked_forward")
    cand = enumerate_action_sequences([0, 1, 2], 3, 100)
    exact = LookupDynamics(graph, latents)
    # perfect dynamics: the oracle changes nothing (blocked successors already equal the current latent)
    out, n = blocked_oracle_rollout(exact, latents[start], cand, graph, start, FORWARD)
    with torch.no_grad():
        ref = rollout(exact, latents[start].expand(len(cand), 6), cand)
    assert n > 0 and torch.allclose(out, ref)
    # identity dynamics is wrong everywhere except blocked moves; the oracle leaves its non-blocked steps alone
    out_id, _ = blocked_oracle_rollout(Identity(), latents[start], cand, graph, start, FORWARD)
    assert torch.allclose(out_id, latents[start].expand_as(out_id))
    # a dynamics that always moves: blocked steps are restored to the previous latent
    class Shift(torch.nn.Module):
        def forward(self, z, a):
            return z + 1.0
    out_s, _ = blocked_oracle_rollout(Shift(), latents[start], cand, graph, start, FORWARD)
    first_blocked = cand[:, 0] == FORWARD
    assert torch.allclose(out_s[first_blocked, 0], latents[start].expand(int(first_blocked.sum()), 6))
    assert torch.allclose(out_s[~first_blocked, 0], latents[start] + 1.0)
