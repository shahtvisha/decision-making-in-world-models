"""Value bottleneck root cause (docs/value_rootcause_spec.md). Diagnostic; uses privileged labels.

A value head with the deployed architecture is trained on one of three inputs, with one of three
label sets, always with exact V* targets:
    inputs   AE    frozen conv-AE features of the rendered observation (what the agent uses)
             AEGRID the same encoder's conv map before its linear bottleneck (C x 9 x 9 for 72-px
                   top-down frames: one feature vector per grid cell), flattened and standardized
                   on training layouts (docs/value_representation_spec.md)
             SYM   full symbolic state: wall map, goal map, agent-cell one-hot, direction one-hot
             D     steps-to-goal / d_scale (sanity: V* is a function of d)
    labels   EXP   the labelled expert states of the dataset (agent-visible labels: MC return = V*)
             UNI   per layout, as many poses as EXP has there, drawn uniformly (privileged)
             DENSE every goal-connected non-terminal pose of each EXP layout (privileged)
It lives in `evaluation` because UNI/DENSE labels and SYM/D inputs come from the simulator.

Primary metric, one-step greedy optimality: argmax_a r(s,a) + gamma (1 - term(s,a)) V_hat(s') with the
true reward, termination and successor, scored as Q*-optimal or not. This is the H = 1 planner with
perfect dynamics and termination, so only the value varies.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from world_model.data.trajectory import load_trajectories
from world_model.envs.minigrid import MiniGridSim, PoseGraph, layout_key
from world_model.evaluation.planning_experiment import LayoutCache
from world_model.evaluation.value_ranking_eval import sibling_ranking, value_metrics
from world_model.models.encoder import preprocess_images
from world_model.models.heads import ValueHead
from world_model.training.loop import fit, make_loader
from world_model.training.run import dataset_dir
from world_model.utils.logging import MetricsWriter

INPUTS = ("AE", "AEGRID", "SYM", "D")
LABELS = ("EXP", "UNI", "DENSE")
ATOL = 1e-9


@dataclass
class LayoutTable:
    """Everything about one layout, indexed by PoseGraph pose index."""
    graph: PoseGraph
    inputs: dict[str, torch.Tensor]   # name -> (P, D_in) float32
    eligible: np.ndarray              # (P,) bool: goal-connected and non-terminal


def symbolic_state(sim: MiniGridSim, graph: PoseGraph) -> np.ndarray:
    """(P, 3 W H + 4) float32: wall map, goal map, agent-cell one-hot (cell index x * H + y), direction one-hot.

    The maps are the same for every pose of a layout; together with the agent cell and direction they
    determine the state completely (the information content of the top-down image).
    """
    cells = sim.layout_cells()
    width, height = 1 + max(x for x, _ in cells), 1 + max(y for _, y in cells)
    n = width * height
    walls, goal = np.zeros(n, np.float32), np.zeros(n, np.float32)
    for (x, y), kind in cells.items():
        walls[x * height + y] = kind == "wall"
        goal[x * height + y] = kind == "goal"
    out = np.zeros((len(graph.poses), 3 * n + 4), np.float32)
    out[:, :n], out[:, n:2 * n] = walls, goal
    for i, (x, y, d) in enumerate(graph.poses):
        out[i, 2 * n + x * height + y] = 1.0
        out[i, 3 * n + d] = 1.0
    return out


def encoder_grid(encoder, frames: np.ndarray, batch_size: int = 512) -> torch.Tensor:
    """(N, H, W, 3) uint8 -> (N, C*h*w) float32: the conv map that the encoder's linear layer reads."""
    out = []
    with torch.no_grad():
        for i in range(0, len(frames), batch_size):
            x = preprocess_images(torch.from_numpy(frames[i:i + batch_size]), [0.0] * 3, [1.0] * 3)
            out.append(encoder.conv(x).flatten(start_dim=1))
    return torch.cat(out)


def standardize_input(tables: dict, name: str, keys, min_std: float = 1e-6) -> None:
    """Standardize input `name` in place with mean/std over the eligible poses of layouts `keys` (train only)."""
    x = torch.cat([tables[k].inputs[name][torch.as_tensor(np.flatnonzero(tables[k].eligible))] for k in sorted(keys)])
    mean, std = x.mean(0), x.std(0).clamp_min(min_std)
    for t in tables.values():
        t.inputs[name] = (t.inputs[name] - mean) / std


def layout_tables(sim: MiniGridSim, cache: LayoutCache, env_seeds, d_scale: float,
                  grid_encoder=None) -> tuple[dict, dict]:
    """Tables per distinct layout, and env_seed -> layout key. Each layout is built once.

    With `grid_encoder`, also the unstandardized AEGRID input (call `standardize_input` afterwards).
    """
    tables, key_of = {}, {}
    for seed in sorted(set(int(s) for s in env_seeds)):
        sim.reset(seed)
        key = layout_key(sim)
        key_of[seed] = key
        if key in tables:
            continue
        graph, latents = cache.get(sim)
        steps = graph.steps_to_goal
        d = np.where(np.isfinite(steps), steps, 0.0) / d_scale
        inputs = {"AE": latents.float(), "SYM": torch.from_numpy(symbolic_state(sim, graph)),
                  "D": torch.as_tensor(d, dtype=torch.float32).view(-1, 1)}
        if grid_encoder is not None:
            inputs["AEGRID"] = encoder_grid(grid_encoder, graph.observation_table(sim))
        tables[key] = LayoutTable(graph, inputs, np.isfinite(steps) & ~graph.is_terminal_pose)
    return tables, key_of


def expert_label_states(config, split: str, sim: MiniGridSim, cache: LayoutCache) -> list[tuple[int, int]]:
    """(env_seed, pose index) of every labelled expert state of the config's dataset, in dataset order."""
    return label_states(load_trajectories(dataset_dir(config) / f"{split}.npz")[0], sim, cache)


def label_states(trajectories, sim: MiniGridSim, cache: LayoutCache) -> list[tuple[int, int]]:
    """(env_seed, pose index) of every labelled state, by replay, in the order `StateValues` uses."""
    states = []
    for t in trajectories:
        start = t.value_label_start
        if not (t.terminated and 0 <= start < t.num_steps):
            continue
        sim.reset(t.env_seed)
        graph, _ = cache.get(sim)
        for k in range(t.num_steps):
            if k >= start:
                states.append((t.env_seed, graph.index[sim.pose()]))
            sim.step(int(t.actions[k]))
    return states


def label_set(scheme: str, expert: list[tuple[int, int]], tables: dict, key_of: dict,
              rng: np.random.Generator) -> list[tuple[str, int]]:
    """(layout key, pose index) pairs for a label scheme. All schemes use the EXP layouts only.

    UNI draws, per layout, as many poses as EXP has there, uniformly over eligible poses (without
    replacement when possible). Raises if an EXP state is not eligible (would mean a labelling error).
    """
    exp = [(key_of[s], p) for s, p in expert]
    for key, p in exp:
        if not tables[key].eligible[p]:
            raise AssertionError(f"expert state {p} of layout {key[:12]} is terminal or goal-disconnected")
    if scheme == "EXP":
        return exp
    counts: dict[str, int] = {}
    for key, _ in exp:
        counts[key] = counts.get(key, 0) + 1
    out = []
    for key in sorted(counts):
        pool = np.flatnonzero(tables[key].eligible)
        if scheme == "DENSE":
            out += [(key, int(p)) for p in pool]
        elif scheme == "UNI":
            draw = rng.choice(pool, size=counts[key], replace=counts[key] > len(pool))
            out += [(key, int(p)) for p in draw]
        else:
            raise ValueError(f"unknown label scheme {scheme!r}; expected one of {LABELS}")
    return out


class LabelledInputs(Dataset):
    """Items {"z": input (D_in,), "returns": V* ()} for a list of (layout key, pose index)."""

    def __init__(self, items: list[tuple[str, int]], tables: dict, input_name: str) -> None:
        if not items:
            raise ValueError("empty label set")
        self.z = torch.stack([tables[k].inputs[input_name][p] for k, p in items])
        self.g = torch.as_tensor([tables[k].graph.value[p] for k, p in items], dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.g)

    def __getitem__(self, i: int) -> dict[str, torch.Tensor]:
        return {"z": self.z[i], "returns": self.g[i]}


def train_head(head: ValueHead, train: LabelledInputs, val: LabelledInputs, settings: dict, seed: int,
               writer: MetricsWriter, tag: str) -> dict:
    """MSE to V*, the baseline value objective, with the core-suite head settings."""
    loss = lambda batch: torch.nn.functional.mse_loss(head(batch["z"]), batch["returns"])  # noqa: E731
    best = fit(head, loss, make_loader(train, settings["batch_size"], True, seed),
               make_loader(val, settings["batch_size"], False, seed), settings["epochs"], settings["learning_rate"],
               writer, tag=tag, patience=settings.get("patience"))
    head.eval()
    with torch.no_grad():
        best["train_mse"] = float(torch.nn.functional.mse_loss(head(train.z), train.g))
        best["val_mse"] = float(torch.nn.functional.mse_loss(head(val.z), val.g))
    return {**best, "num_train": len(train), "num_val": len(val)}


# ---- evaluation ---------------------------------------------------------------------
def predict_layouts(head, tables: dict, input_name: str) -> dict[str, np.ndarray]:
    """V_hat at every pose of every layout: key -> (P,) float64."""
    with torch.no_grad():
        return {k: head(t.inputs[input_name]).double().numpy() for k, t in tables.items()}


def state_arrays(states: list[tuple[str, int]], tables: dict, v_hat: dict[str, np.ndarray],
                 discount: float) -> dict[str, np.ndarray]:
    """Per-state arrays for the metrics: V_hat, V*, steps, successor values, and the greedy choice."""
    n = len(states)
    out = {k: np.zeros(n) for k in ("v_hat", "v_star", "steps", "greedy_optimal", "greedy_regret")}
    out.update({k: np.zeros((n, 3)) for k in ("succ_vhat", "succ_vstar", "succ_steps")})
    out["succ_terminal"] = np.zeros((n, 3), dtype=bool)
    for i, (key, p) in enumerate(states):
        g, vh = tables[key].graph, v_hat[key]
        succ = g.next_pose[p]
        out["v_hat"][i], out["v_star"][i], out["steps"][i] = vh[p], g.value[p], g.steps_to_goal[p]
        out["succ_vhat"][i], out["succ_vstar"][i] = vh[succ], g.value[succ]
        out["succ_steps"][i], out["succ_terminal"][i] = g.steps_to_goal[succ], g.is_terminal_pose[succ]
        # the true one-step backup with V_hat at the successor; terminal transitions use reward only
        q_hat = g.reward[p] + discount * np.where(g.terminal[p], 0.0, vh[succ])
        a = int(np.argmax(q_hat))  # first-index tie-breaking, as the planner
        out["greedy_optimal"][i] = float(g.q[p, a] >= g.value[p] - ATOL)
        out["greedy_regret"][i] = float(g.value[p] - g.q[p, a])
    return out


def metrics(arrays: dict[str, np.ndarray], max_steps: int = 20) -> dict[str, Any]:
    """Greedy optimality and regret, sibling ranking, value error, and MAE by steps-to-goal."""
    by_d = {}
    for d in range(1, max_steps + 1):
        m = arrays["steps"] == d
        if m.any():
            by_d[d] = float(np.mean(np.abs(arrays["v_hat"][m] - arrays["v_star"][m])))
    return {"num_states": len(arrays["v_hat"]),
            "greedy_optimal": float(np.mean(arrays["greedy_optimal"])),
            "greedy_regret": float(np.mean(arrays["greedy_regret"])),
            "sibling": sibling_ranking(arrays["succ_vhat"], arrays["succ_vstar"], arrays["succ_steps"],
                                       arrays["succ_terminal"]),
            "value": value_metrics(arrays["v_hat"], arrays["v_star"]),
            "mae_by_steps": by_d}


def all_eligible(tables: dict, keys) -> list[tuple[str, int]]:
    return [(k, int(p)) for k in sorted(keys) for p in np.flatnonzero(tables[k].eligible)]
