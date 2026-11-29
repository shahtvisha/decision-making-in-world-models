"""Observation-constrained reference agent: perfect perception, perfect memory, optimistic planning.

The agent receives only `MiniGridSim.symbolic_view()`, the cells visible in
its egocentric window (the same information as the RGB observation). From it
the agent:
  * builds a map in its own reference frame. It never learns its absolute
    pose or heading. Odometry is exact because the cell directly ahead is
    always visible, so the agent knows whether "forward" will move it;
  * plans shortest paths over (cell, heading) states, treating unknown cells
    as free (optimism under uncertainty). The target is the goal once seen,
    otherwise the nearest unknown cell (frontier exploration);
  * replans at every step.

It is a *reference*, not an optimal partially observed policy. The gaps are:
    state-informed oracle -> reference: cost of partial observability (with this exploration rule);
    reference -> learned MPC:           cost of learned representation, dynamics, objective, and memory.
Unlike open-loop MPC, it acts on new information as it arrives, which open-loop
sequence evaluation cannot value.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from minigrid.core.constants import DIR_TO_VEC

from world_model.envs.minigrid import EMPTY, FORWARD, GOAL, LEFT, RIGHT, UNSEEN, WALL

Cell = tuple[int, int]
State = tuple[int, int, int]


def _vec(direction: int) -> tuple[int, int]:
    return int(DIR_TO_VEC[direction][0]), int(DIR_TO_VEC[direction][1])


class OptimisticMappingAgent:
    def __init__(self, view_size: int = 7, search_margin: int = 2) -> None:
        self.view_size = view_size
        self.search_margin = search_margin
        self.reset()

    def reset(self, goal_observation: np.ndarray | None = None) -> None:
        # Own frame: start at the origin with an arbitrary heading. Every map
        # is then the true map rotated and translated by an unknown rigid transform.
        self.known: dict[Cell, int] = {}
        self.x, self.y, self.d = 0, 0, 3
        self.goal: Cell | None = None

    # ---- perception and memory ------------------------------------------------
    def observe(self, view: np.ndarray) -> None:
        forward, right = _vec(self.d), _vec((self.d + 1) % 4)
        centre, back = self.view_size // 2, self.view_size - 1
        for i in range(view.shape[0]):
            for j in range(view.shape[1]):
                code = int(view[i, j])
                if code == UNSEEN:
                    continue
                f, r = back - j, i - centre  # cells ahead and to the right of the agent
                cell = (self.x + f * forward[0] + r * right[0], self.y + f * forward[1] + r * right[1])
                self.known[cell] = code
                if code == GOAL:
                    self.goal = cell

    def update(self, action: int) -> None:
        """Odometry for the action actually executed (exact: the cell ahead is always observed)."""
        if action == LEFT:
            self.d = (self.d - 1) % 4
        elif action == RIGHT:
            self.d = (self.d + 1) % 4
        elif action == FORWARD:
            dx, dy = _vec(self.d)
            ahead = (self.x + dx, self.y + dy)
            if self.known.get(ahead, UNSEEN) != WALL:
                self.x, self.y = ahead
        else:
            raise ValueError(f"unknown action {action}")

    # ---- planning --------------------------------------------------------------
    def _passable(self, cell: Cell) -> bool:
        return self.known.get(cell, UNSEEN) in (EMPTY, GOAL, UNSEEN)

    def _is_target(self, cell: Cell) -> bool:
        if self.goal is not None:
            return cell == self.goal
        return cell not in self.known

    def choose(self) -> int:
        """First action of a shortest (cell, heading) path to a target; LEFT if none is reachable."""
        xs = [c[0] for c in self.known] + [self.x]
        ys = [c[1] for c in self.known] + [self.y]
        lo_x, hi_x = min(xs) - self.search_margin, max(xs) + self.search_margin
        lo_y, hi_y = min(ys) - self.search_margin, max(ys) + self.search_margin
        start: State = (self.x, self.y, self.d)
        first: dict[State, int] = {start: -1}
        queue = deque([start])
        while queue:
            x, y, d = queue.popleft()
            for action in (LEFT, RIGHT, FORWARD):
                if action == LEFT:
                    nxt = (x, y, (d - 1) % 4)
                elif action == RIGHT:
                    nxt = (x, y, (d + 1) % 4)
                else:
                    dx, dy = _vec(d)
                    cell = (x + dx, y + dy)
                    if not (lo_x <= cell[0] <= hi_x and lo_y <= cell[1] <= hi_y) or not self._passable(cell):
                        continue
                    nxt = (cell[0], cell[1], d)
                if nxt in first:
                    continue
                first[nxt] = action if first[(x, y, d)] == -1 else first[(x, y, d)]
                if action == FORWARD and self._is_target((nxt[0], nxt[1])):
                    return first[nxt]
                queue.append(nxt)
        return LEFT

    def act(self, view: np.ndarray) -> int:
        self.observe(view)
        action = self.choose()
        self.update(action)
        return action


def transform_to_world(agent: OptimisticMappingAgent, start_pose: tuple[int, int, int]) -> dict[Cell, int]:
    """Map the agent's own-frame map into world coordinates, given the true start pose.

    Test helper only: it needs the privileged start pose.
    """
    sx, sy, sd = start_pose
    rotations = (sd - 3) % 4  # own frame started facing direction 3

    def rotate(dx: int, dy: int) -> tuple[int, int]:
        for _ in range(rotations):  # rotate by +90 degrees (clockwise in screen coordinates) per step
            dx, dy = -dy, dx
        return dx, dy

    return {(sx + rotate(cx, cy)[0], sy + rotate(cx, cy)[1]): code for (cx, cy), code in agent.known.items()}
