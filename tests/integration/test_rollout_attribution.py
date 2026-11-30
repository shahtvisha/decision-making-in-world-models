"""Rollout attribution (docs/rollout_attribution_spec.md): exact identities of the correction semantics, metrics."""

import numpy as np
import pytest
import torch

from world_model.envs.minigrid import MiniGridSim, PoseGraph, TaskReward
from world_model.evaluation.blocked_transition import nearest_pose
from world_model.evaluation.closed_loop_eval import blocked_oracle_rollout
from world_model.evaluation.planning_experiment import task_objective
from world_model.evaluation.rollout_attribution import (
    BLOCKED, FROZEN, TURN, VALID_FWD, corrected_rollout, decision_metrics, nearest_poses, persistence, run_lengths,
    score_variant, step_semantics, true_rollout)
from world_model.models.dynamics import MLPDynamics, rollout
from world_model.models.heads import TerminationHead, ValueHead
from world_model.planning.mpc import enumerate_action_sequences

GAMMA, FWD = 0.99, 2


@pytest.fixture(scope="module")
def setup():
    sim = MiniGridSim("MiniGrid-SimpleCrossingS9N2-v0", "topdown", 8, TaskReward(1.0, 0.01), randomize_start=True)
    sim.reset(5)
    graph = PoseGraph(sim, GAMMA)
    latents = torch.randn(len(graph.poses), 6, generator=torch.Generator().manual_seed(0))
    torch.manual_seed(0)
    dyn = MLPDynamics(6, 3, [16], predict_residual=True).eval()
    eligible = np.flatnonzero(np.isfinite(graph.steps_to_goal) & ~graph.is_terminal_pose)
    start = next(p for p in eligible if graph.next_pose[p, FWD] == p)   # a state facing a wall
    cand = enumerate_action_sequences([0, 1, 2], 4, 1000)
    tr = true_rollout(graph, int(start), cand.numpy(), FWD)
    return graph, latents, dyn, int(start), cand, tr


def test_classes(setup):
    graph, _, _, start, cand, tr = setup
    c = tr["cls"]
    assert (c[:, 0][cand[:, 0].numpy() == FWD] == BLOCKED).all()          # the start faces a wall
    assert ((c == TURN) == ((cand.numpy() != FWD) & (c != FROZEN))).all()
    assert (tr["poses"][c == BLOCKED] == tr["before"][c == BLOCKED]).all()
    assert (tr["poses"][c == VALID_FWD] != tr["before"][c == VALID_FWD]).all()


def test_fix_blocked_equals_blocked_oracle_and_fix_all_equals_truth(setup):
    graph, latents, dyn, start, cand, tr = setup
    true_lat = latents[torch.as_tensor(tr["poses"])]
    fb = corrected_rollout(dyn, latents[start], cand, true_lat, tr["cls"], "fix_blocked")
    ref, _ = blocked_oracle_rollout(dyn, latents[start], cand, graph, start, FWD)
    assert torch.equal(fb, ref)
    fa = corrected_rollout(dyn, latents[start], cand, true_lat, tr["cls"], "fix_all")
    assert torch.allclose(fa, true_lat, atol=1e-6)
    with torch.no_grad():
        model = rollout(dyn, latents[start].expand(len(cand), 6), cand)
    assert torch.equal(corrected_rollout(dyn, latents[start], cand, true_lat, tr["cls"], "model"), model)


def test_teacher_forced_uses_true_previous_latent(setup):
    graph, latents, dyn, start, cand, tr = setup
    true_lat = latents[torch.as_tensor(tr["poses"])]
    tf = corrected_rollout(dyn, latents[start], cand, true_lat, tr["cls"], "teacher_forced")
    model = corrected_rollout(dyn, latents[start], cand, true_lat, tr["cls"], "model")
    assert torch.equal(tf[:, 0], model[:, 0])
    with torch.no_grad():
        assert torch.allclose(tf[:, 2], dyn(true_lat[:, 1], cand[:, 2]))


def test_correction_continues_from_corrected_latent(setup):
    graph, latents, dyn, start, cand, tr = setup
    true_lat = latents[torch.as_tensor(tr["poses"])]
    ft = corrected_rollout(dyn, latents[start], cand, true_lat, tr["cls"], "fix_turn")
    i = int(np.flatnonzero((tr["cls"][:, 0] == TURN) & (tr["cls"][:, 1] != TURN))[0])
    assert torch.allclose(ft[i, 0], true_lat[i, 0], atol=1e-6)   # first step corrected from z0 (no drift yet)
    with torch.no_grad():
        assert torch.allclose(ft[i, 1], dyn(ft[i, 0:1], cand[i, 1:2])[0])  # next step continues from it


def test_nearest_poses_matches_exact_and_semantics(setup):
    graph, latents, _, start, cand, tr = setup
    z = latents[torch.as_tensor(tr["poses"])].reshape(-1, 6) + 0.01 * torch.randn(len(cand) * 4, 6)
    assert np.array_equal(nearest_poses(z, latents), nearest_pose(z, latents))
    sem = step_semantics(latents[torch.as_tensor(tr["poses"])], tr["poses"], latents, graph)
    assert sem["pose_correct"].all() and (sem["position_error"] == 0).all() and not sem["orientation_error"].any()


def test_persistence_on_synthetic_masks():
    wrong = np.array([[0, 1, 1, 1], [0, 0, 1, 0], [0, 0, 0, 0]], bool)
    cls = np.array([[TURN, VALID_FWD, TURN, TURN], [TURN, TURN, BLOCKED, TURN], [TURN] * 4])
    p = persistence(wrong, cls)
    assert p["p_wrong_given_prev_wrong"] == pytest.approx(2 / 3)
    assert p["p_wrong_given_prev_right"] == pytest.approx(2 / 6)
    assert p["first_error_class_share"]["valid_forward"] == 0.5 and p["first_error_class_share"]["blocked_forward"] == 0.5
    assert p["share_sequences_with_error"] == pytest.approx(2 / 3)


def test_scores_and_decision_metrics(setup):
    graph, latents, dyn, start, cand, tr = setup
    term, value = TerminationHead(6, 3, [8]), ValueHead(6, [8])
    obj = task_objective({"task": {"goal_reward": 1.0, "step_cost": 0.01, "discount": GAMMA}}, term, value)
    true_lat = latents[torch.as_tensor(tr["poses"])]
    j, fav = score_variant(obj, value, latents[start], true_lat, cand, [0, 1, 2])
    m = decision_metrics(fav, fav, j, j, graph.q[start], graph.value[start])
    assert m["agrees_with_fix_all"] == 1.0 and m["pairwise_rank_agreement"] == 1.0 and m["sequence_top1_agrees"] == 1.0
    assert m["regret"] == pytest.approx(graph.value[start] - graph.q[start, m["action"]])


def test_run_lengths():
    cls = np.array([[TURN, TURN, VALID_FWD, VALID_FWD, VALID_FWD, BLOCKED]])
    assert run_lengths(cls).tolist() == [[1, 2, 1, 2, 3, 1]]
