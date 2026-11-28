"""Tiny gridworld implementing `world_model.envs.privileged.Simulator`, for tests.

It is not a research environment. It exists so that oracle, regret, and
closed-loop logic can be checked against hand-computed values without
MiniGrid or pretrained models.

Layout: a size x size grid, (row, col) cells, optional walls, a goal cell.
Actions: 0 up, 1 down, 2 left, 3 right. Moving into a wall or the border
leaves the agent in place. Reward is 1.0 on reaching the goal (which
terminates the episode) and 0 otherwise. With probability `slip_prob` the
action is replaced by a uniformly random one.
Observation: (size, size, 3) uint8 with channel 0 = agent, 1 = goal, 2 = walls.
"""

from __future__ import annotations

from collections import deque

import numpy as np
import torch
from torch import nn

MOVES = ((-1, 0), (1, 0), (0, -1), (0, 1))
Cell = tuple[int, int]


class GridSim:
    num_actions = 4

    def __init__(
        self,
        size: int = 3,
        goal: Cell | None = None,
        start: Cell | None = None,
        walls: tuple[Cell, ...] = (),
        slip_prob: float = 0.0,
        max_steps: int = 50,
    ) -> None:
        self.size = size
        self.goal = goal if goal is not None else (size - 1, size - 1)
        self.start = start
        self.walls = frozenset(walls)
        self.slip_prob = slip_prob
        self.max_steps = max_steps
        self.distance = self._distances_to_goal()
        self._rng = np.random.default_rng(0)
        self.position: Cell = (0, 0)
        self.steps = 0
        self.done = False

    def next_cell(self, cell: Cell, action: int) -> Cell:
        dr, dc = MOVES[action]
        r, c = cell[0] + dr, cell[1] + dc
        if 0 <= r < self.size and 0 <= c < self.size and (r, c) not in self.walls:
            return (r, c)
        return cell

    def _distances_to_goal(self) -> dict[Cell, int]:
        distance = {self.goal: 0}
        queue = deque([self.goal])
        while queue:
            cell = queue.popleft()
            for action in range(4):  # moves are reversible, so BFS from the goal works
                neighbour = self.next_cell(cell, action)
                if neighbour not in distance:
                    distance[neighbour] = distance[cell] + 1
                    queue.append(neighbour)
        return distance

    # Simulator protocol
    def reset(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)
        if self.start is not None:
            self.position = self.start
        else:
            free = [
                (r, c)
                for r in range(self.size)
                for c in range(self.size)
                if (r, c) not in self.walls and (r, c) != self.goal
            ]
            self.position = free[int(self._rng.integers(len(free)))]
        self.steps = 0
        self.done = False

    def _render(self, agent: Cell) -> np.ndarray:
        image = np.zeros((self.size, self.size, 3), dtype=np.uint8)
        image[agent[0], agent[1], 0] = 255
        image[self.goal[0], self.goal[1], 1] = 255
        for r, c in self.walls:
            image[r, c, 2] = 255
        return image

    def observe(self) -> np.ndarray:
        return self._render(self.position)

    def step(self, action: int) -> tuple[float, bool, bool]:
        if self.done:
            raise RuntimeError("episode is over")
        if self.slip_prob > 0 and self._rng.random() < self.slip_prob:
            action = int(self._rng.integers(4))
        self.position = self.next_cell(self.position, action)
        self.steps += 1
        terminated = self.position == self.goal
        truncated = not terminated and self.steps >= self.max_steps
        self.done = terminated or truncated
        return (1.0 if terminated else 0.0), terminated, truncated

    def snapshot(self):
        return (self.position, self.steps, self.done, self._rng.bit_generator.state)

    def restore(self, snapshot, seed: int | None = None) -> None:
        self.position, self.steps, self.done, rng_state = snapshot
        if seed is None:
            self._rng = np.random.default_rng()
            self._rng.bit_generator.state = rng_state
        else:
            self._rng = np.random.default_rng(seed)

    def is_success(self) -> bool:
        return self.position == self.goal

    def goal_observation(self) -> np.ndarray:
        return self._render(self.goal)


def shortest_path_policy(sim: GridSim, _rng: np.random.Generator) -> int:
    """Greedy on true distance-to-goal (ties broken by lowest action index)."""
    return min(range(4), key=lambda a: sim.distance[sim.next_cell(sim.position, a)])


def negative_distance_terminal_value(sim: GridSim) -> float:
    return -float(sim.distance[sim.position])


class OneHotPositionEncoder(nn.Module):
    """phi(o) = one-hot agent position, read from channel 0: (B, size*size)."""

    def __init__(self, size: int) -> None:
        super().__init__()
        self.feature_shape = (size * size,)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return images[..., 0].flatten(start_dim=1).to(torch.float32) / 255.0


class TrueGridDynamics(nn.Module):
    """Perfect (slip-free) dynamics in the one-hot position latent."""

    def __init__(self, sim: GridSim) -> None:
        super().__init__()
        n = sim.size
        table = torch.empty(n * n, 4, dtype=torch.int64)
        for r in range(n):
            for c in range(n):
                for a in range(4):
                    nr, nc = sim.next_cell((r, c), a)
                    table[r * n + c, a] = nr * n + nc
        self.register_buffer("table", table)

    def forward(self, z: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        cells = z.argmax(dim=1)
        return torch.nn.functional.one_hot(self.table[cells, actions], z.shape[1]).to(z.dtype)
