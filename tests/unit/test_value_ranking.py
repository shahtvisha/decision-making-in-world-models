import copy

import numpy as np
import torch

from world_model.data.trajectory import Trajectory
from world_model.models.heads import ValueHead
from world_model.training.loop import fit, make_loader
from world_model.training.train_heads import StateValues
from world_model.training.value_ranking import (
    StateValuePairs, combined_loss, pair_accuracy, ranking_targets, ranknet_loss)
from world_model.utils.logging import MetricsWriter


def _trajectory(steps, start, terminated=True, dim=4, seed=0, episode=0):
    rng = np.random.default_rng(seed)
    rewards = np.full(steps, -0.01)
    if terminated:
        rewards[-1] = 1.0
    return Trajectory(observations=rng.normal(size=(steps + 1, dim)).astype(np.float32),
                      actions=np.zeros(steps, dtype=np.int64), rewards=rewards, episode_id=episode, env_seed=episode,
                      terminated=terminated, truncated=not terminated, behavior="expert", value_label_start=start)


def test_pairs_are_consecutive_within_segments_only():
    trajs = [_trajectory(5, 2, seed=0, episode=0), _trajectory(3, 0, seed=1, episode=1),
             _trajectory(4, 1, terminated=False, seed=2, episode=2)]  # truncated: excluded, as in StateValues
    data = StateValuePairs(trajs, 0.99)
    baseline = StateValues(trajs, 0.99)
    assert torch.equal(data.z, baseline.z) and torch.equal(data.g, baseline.g)  # same items, same order
    # segment 0 has 3 labelled states (t=2,3,4) -> 2 pairs; segment 1 has 3 states -> 2 pairs
    assert data.next_index.tolist() == [1, 2, -1, 4, 5, -1] and data.num_pairs == 4
    item = data[0]
    assert torch.equal(item["z_next"], data.z[1]) and bool(item["has_next"])
    assert not bool(data[2]["has_next"])


def test_later_expert_state_has_higher_label():
    data = StateValuePairs([_trajectory(6, 0)], 0.99)
    i = torch.nonzero(data.next_index >= 0).squeeze(1)
    delta = data.g[data.next_index[i]] - data.g[i]
    # V(s_{t+1}) - V(s_t) = c + (1 - gamma) V(s_{t+1}) > 0 for step cost c and gamma < 1
    expected = 0.01 + 0.01 * data.g[data.next_index[i]]
    assert torch.all(delta > 0) and torch.allclose(delta, expected, atol=1e-6)


def test_ranking_targets_and_ties():
    t = ranking_targets(torch.tensor([0.02, -0.02, 0.0, 5e-7, -5e-7]), 1e-6)
    assert t.tolist() == [1.0, 0.0, 0.5, 0.5, 0.5]


def test_ranknet_loss_behaviour():
    true = torch.tensor([0.02, 0.02])
    right, wrong = ranknet_loss(torch.tensor([0.05, 0.05]), true, 0.01, 1e-6), ranknet_loss(
        torch.tensor([-0.05, -0.05]), true, 0.01, 1e-6)
    assert right < 0.01 < wrong
    # ties: minimized at zero predicted difference, symmetric
    tie = torch.zeros(1)
    losses = [float(ranknet_loss(torch.tensor([d]), tie, 0.01, 1e-6)) for d in (-0.01, 0.0, 0.01)]
    assert losses[1] < losses[0] and np.isclose(losses[0], losses[2])
    assert float(ranknet_loss(torch.zeros(0), torch.zeros(0), 0.01, 1e-6)) == 0.0


def test_ranking_gradient_increases_compressed_difference():
    torch.manual_seed(0)
    value = ValueHead(4, [8])
    data = StateValuePairs([_trajectory(6, 0)], 0.99)
    batch = {k: torch.stack([data[i][k] for i in range(len(data))]) for k in data[0]}
    # Adam, as in `training.loop.fit`: it is invariant to the 1/sigma gradient scale. (Plain SGD at a
    # large step size kills the ReLU units on the first step, because sigma = 0.01 scales gradients by 100.)
    opt = torch.optim.Adam(value.parameters(), lr=1e-2)
    before = pair_accuracy(value, data)
    for _ in range(300):
        opt.zero_grad()
        (combined_loss(value, batch, 1.0, 0.01, 1e-6) - torch.nn.functional.mse_loss(
            value(batch["z"]), batch["returns"])).backward()  # ranking term alone
        opt.step()
    assert pair_accuracy(value, data) == 1.0 and pair_accuracy(value, data) >= before


def test_zero_weight_reproduces_baseline_training_exactly(tmp_path):
    trajs = [_trajectory(8, 2, seed=s, episode=s) for s in range(6)]
    torch.manual_seed(0)
    init = ValueHead(4, [8])
    a, b = copy.deepcopy(init), copy.deepcopy(init)
    base = StateValues(trajs, 0.99)
    fit(a, lambda batch: torch.nn.functional.mse_loss(a(batch["z"]), batch["returns"]),
        make_loader(base, 4, True, 0), make_loader(base, 4, False, 0), 5, 1e-3, MetricsWriter(tmp_path / "a.jsonl"),
        tag="a")
    pairs = StateValuePairs(trajs, 0.99)
    fit(b, lambda batch: combined_loss(b, batch, 0.0, 0.01, 1e-6), make_loader(pairs, 4, True, 0),
        make_loader(pairs, 4, False, 0), 5, 1e-3, MetricsWriter(tmp_path / "b.jsonl"), tag="b")
    for pa, pb in zip(a.parameters(), b.parameters()):
        assert torch.equal(pa, pb)


def test_select_weight_respects_mse_constraint():
    from world_model.training.value_ranking import select_weight
    runs = lambda acc, mse: [{"val_pair_accuracy": acc, "val_mse": mse}] * 2  # noqa: E731
    summaries = {0.0: runs(0.6, 1.0), 0.01: runs(0.7, 1.05), 0.1: runs(0.9, 1.5)}
    out = select_weight(summaries, 1.10)
    assert out["selected_weight"] == 0.01 and out["eligible"] == [0.01]


def test_sibling_ranking_bins_ties_and_terminals():
    from world_model.evaluation.value_ranking_eval import sibling_ranking
    succ_vhat = np.array([[0.5, 0.4, 0.9], [0.1, 0.2, 0.3]])
    succ_vstar = np.array([[0.6, 0.6, 0.8], [0.3, 0.2, 0.1]])
    succ_steps = np.array([[3, 3, 2], [1, 2, 4]])
    succ_terminal = np.array([[False, False, False], [False, False, True]])
    out = sibling_ranking(succ_vhat, succ_vstar, succ_steps, succ_terminal)
    # state 0: (0,1) tie; (0,2) and (1,2) are 1 step apart and correct. state 1: (0,1) 1 step apart, reversed;
    # pairs with the terminal successor are excluded.
    assert out["ties"] == 1 and out["pairs_d1"] == 3 and np.isclose(out["d1"], 2 / 3)


def test_consecutive_accuracy_uses_successor_index():
    from world_model.evaluation.value_ranking_eval import consecutive_accuracy
    labels = np.array([0.90, 0.92, 0.94, 0.5, 0.52])
    v_hat = np.array([0.1, 0.3, 0.2, 0.0, 0.1])
    next_index = torch.tensor([1, 2, -1, 4, -1])
    assert np.isclose(consecutive_accuracy(v_hat, labels, next_index), 2 / 3)
