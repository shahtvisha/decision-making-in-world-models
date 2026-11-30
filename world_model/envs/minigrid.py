"""MiniGrid adapter (privileged) and an exact tabular model of a layout.

Navigation only: the agent uses MiniGrid's actions 0 = turn left,
1 = turn right, 2 = move forward. These are the same indices MiniGrid uses,
so no remapping happens.

Observation modes
-----------------
* "topdown": full-grid RGB render, with the agent drawn as a triangle. Used
  for debugging. A single frame determines the state (Markov).
* "egocentric": the agent's 7x7 forward-facing view, with occluded cells
  rendered black. MiniGrid itself empties occluded cells (`Grid.process_vis`
  sets them to None), so its POV render does not leak hidden objects. But it
  draws them as ordinary floor and marks visibility only with highlight
  shading. We render without highlighting and paint unseen cells black, so
  "unseen" and "seen and empty" stay distinct regardless of shading. No
  compass/direction input is given (images only).

Task reward
-----------
MiniGrid's native reward (1 - 0.9 * step_count / max_steps on success) is
replaced by an explicit, shared task reward (`TaskReward`):
    goal_reward on the transition that reaches the goal (terminal),
    lava_reward on entering lava (terminal),
    -step_cost on every other transition.

`PoseGraph` gives exact V*, Q*, the shortest-path expert, and vectorized
open-loop rollouts, for oracles and goal-directed data. Its correctness is
checked against the simulator in tests/integration/test_minigrid_env.py.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import minigrid  # noqa: F401  (registers MiniGrid-* environment ids)
import numpy as np
from minigrid.core.constants import DIR_TO_VEC

from world_model.data.dataset import split_by_group
from world_model.utils.config import get, require

NUM_ACTIONS = 3  # left, right, forward
LEFT, RIGHT, FORWARD = 0, 1, 2
# Symbolic egocentric view codes (`MiniGridSim.symbolic_view`).
UNSEEN, EMPTY, WALL, GOAL, LAVA = 0, 1, 2, 3, 4
_CELL_CODES = {"wall": WALL, "goal": GOAL, "lava": LAVA}
OBSERVATION_MODES = ("topdown", "egocentric")

Pose = tuple[int, int, int]  # (x, y, direction); direction 0=east, 1=south, 2=west, 3=north


@dataclass(frozen=True)
class TaskReward:
    goal_reward: float
    step_cost: float
    lava_reward: float | None = None  # None: entering lava is an error (task has no lava)


@dataclass(frozen=True)
class MiniGridSnapshot:
    grid: Any
    agent_pos: tuple[int, int]
    agent_dir: int
    step_count: int
    done: bool
    rng_state: dict


class MiniGridSim:
    """MiniGrid wrapped as a `world_model.envs.privileged.Simulator`."""

    def __init__(
        self,
        env_id: str,
        observation_mode: str,
        tile_size: int,
        reward: TaskReward,
        max_steps: int | None = None,
        randomize_start: bool = False,
    ) -> None:
        if observation_mode not in OBSERVATION_MODES:
            raise ValueError(f"observation_mode must be one of {OBSERVATION_MODES}, got {observation_mode!r}")
        kwargs = {} if max_steps is None else {"max_steps": max_steps}
        self._env = gym.make(env_id, **kwargs).unwrapped
        self.env_id = env_id
        self.observation_mode = observation_mode
        self.tile_size = tile_size
        self.reward = reward
        self.randomize_start = randomize_start
        self._done = True

    # ---- Simulator protocol -------------------------------------------------
    @property
    def num_actions(self) -> int:
        return NUM_ACTIONS

    def reset(self, seed: int) -> None:
        """Generate the layout for `seed`. With `randomize_start`, the start
        pose is then drawn from the same seeded RNG, so it is deterministic too.

        Random starts are restricted to empty cells *connected to the goal*.
        SimpleCrossing opens only the gaps on one generated path, so some rooms
        are sealed off. Uniform starts would make about 15% of S9N2 episodes
        unsolvable (measured 2026-11-28).
        """
        self._env.reset(seed=seed)
        if self.randomize_start:
            rng = self._env.np_random
            reachable = self._cells_connected_to_goal()
            free = [(x, y) for x, y in self._cells() if self._env.grid.get(x, y) is None and (x, y) in reachable]
            x, y = free[int(rng.integers(len(free)))]
            self._env.agent_pos = (x, y)
            self._env.agent_dir = int(rng.integers(4))
        self._done = False

    def place_agent(self, pose: Pose) -> None:
        """Move the agent to `pose` in the current layout (after `reset`). Privileged: data collection only.

        Raises if the cell is not empty floor, so the agent can never be placed in a wall or on the goal.
        """
        x, y, direction = pose
        if not 0 <= direction < 4:
            raise ValueError(f"direction must be in 0..3, got {direction}")
        if self._env.grid.get(x, y) is not None:
            raise ValueError(f"cell {(x, y)} is not empty floor: {self._env.grid.get(x, y).type}")
        self._env.agent_pos = (x, y)
        self._env.agent_dir = direction
        self._done = False

    def observe(self) -> np.ndarray:
        if self.observation_mode == "topdown":
            return self._env.get_full_render(highlight=False, tile_size=self.tile_size)
        return self._egocentric_render()

    def step(self, action: int) -> tuple[float, bool, bool]:
        if self._done:
            raise RuntimeError("episode is over; call reset()")
        if action not in (LEFT, RIGHT, FORWARD):
            raise ValueError(f"action must be 0, 1 or 2, got {action}")
        _obs, _native_reward, terminated, truncated, _info = self._env.step(action)
        cell = self._env.grid.get(*self._env.agent_pos)
        if terminated and cell is not None and cell.type == "goal":
            reward = self.reward.goal_reward
        elif terminated and cell is not None and cell.type == "lava":
            if self.reward.lava_reward is None:
                raise RuntimeError("agent entered lava but TaskReward.lava_reward is not configured")
            reward = self.reward.lava_reward
        elif terminated:
            raise RuntimeError(f"unexpected termination on cell {cell!r}")
        else:
            reward = -self.reward.step_cost
        self._done = bool(terminated or truncated)
        return float(reward), bool(terminated), bool(truncated)

    def snapshot(self) -> MiniGridSnapshot:
        return MiniGridSnapshot(
            grid=copy.deepcopy(self._env.grid),
            agent_pos=(int(self._env.agent_pos[0]), int(self._env.agent_pos[1])),
            agent_dir=int(self._env.agent_dir),
            step_count=int(self._env.step_count),
            done=self._done,
            rng_state=copy.deepcopy(self._env.np_random.bit_generator.state),
        )

    def restore(self, snapshot: MiniGridSnapshot, seed: int | None = None) -> None:
        env = self._env
        env.grid = copy.deepcopy(snapshot.grid)  # copy: rollouts must not mutate the snapshot
        env.agent_pos = snapshot.agent_pos
        env.agent_dir = snapshot.agent_dir
        env.step_count = snapshot.step_count
        env.carrying = None
        self._done = snapshot.done
        if seed is None:
            generator = np.random.Generator(np.random.PCG64())
            generator.bit_generator.state = copy.deepcopy(snapshot.rng_state)
        else:
            generator = np.random.default_rng(seed)
        env.np_random = generator

    def is_success(self) -> bool:
        cell = self._env.grid.get(*self._env.agent_pos)
        return cell is not None and cell.type == "goal"

    def goal_observation(self) -> np.ndarray:
        """Top-down only: the render with the agent on the goal, facing east.

        Egocentric goal images are not defined: the goal is part of the scene
        (the green tile), and the view from the goal cell depends on
        orientation and occlusion.
        """
        if self.observation_mode != "topdown":
            raise NotImplementedError("goal images are undefined for egocentric observations")
        goal = self.goal_position()
        return self.render_pose((goal[0], goal[1], 0))

    # ---- privileged helpers (evaluation / oracle / expert only) -------------
    def pose(self) -> Pose:
        return (int(self._env.agent_pos[0]), int(self._env.agent_pos[1]), int(self._env.agent_dir))

    def goal_position(self) -> tuple[int, int]:
        for x, y in self._cells():
            cell = self._env.grid.get(x, y)
            if cell is not None and cell.type == "goal":
                return (x, y)
        raise RuntimeError("layout has no goal")

    def render_pose(self, pose: Pose) -> np.ndarray:
        """Observation the agent would receive at `pose` (simulator state is restored)."""
        saved_pos, saved_dir = self._env.agent_pos, self._env.agent_dir
        try:
            self._env.agent_pos = (pose[0], pose[1])
            self._env.agent_dir = pose[2]
            return self.observe()
        finally:
            self._env.agent_pos, self._env.agent_dir = saved_pos, saved_dir

    def goal_visible(self) -> bool:
        """Whether the goal cell is inside the agent's unoccluded view (egocentric semantics)."""
        grid, visible = self._env.gen_obs_grid()
        for i in range(grid.width):
            for j in range(grid.height):
                cell = grid.get(i, j)
                if visible[i, j] and cell is not None and cell.type == "goal":
                    return True
        return False

    def symbolic_view(self) -> np.ndarray:
        """Egocentric view as cell codes: (V, V) int8 indexed [i, j], agent at (V//2, V-1) facing -j.

        It carries the same information as the egocentric RGB observation
        (that image is a deterministic rendering of exactly these visible
        cells), so it is the "perfect perception" input of the
        observation-constrained reference agent. It exposes no pose.
        """
        grid, visible = self._env.gen_obs_grid()
        view = np.full((grid.width, grid.height), UNSEEN, dtype=np.int8)
        for i in range(grid.width):
            for j in range(grid.height):
                if visible[i, j]:
                    cell = grid.get(i, j)
                    view[i, j] = EMPTY if cell is None else _CELL_CODES.get(cell.type, WALL)
        return view

    def step_count(self) -> int:
        return int(self._env.step_count)

    def layout_cells(self) -> dict[tuple[int, int], str]:
        """Cell type for every grid cell ("empty", "wall", "goal", "lava", ...)."""
        return {
            (x, y): "empty" if self._env.grid.get(x, y) is None else self._env.grid.get(x, y).type
            for x, y in self._cells()
        }

    def raw_pov_render(self) -> np.ndarray:
        """MiniGrid's own POV render (highlighted). Used in tests to compare occlusion handling."""
        return self._env.get_pov_render(self.tile_size)

    def _cells(self):
        return ((x, y) for x in range(self._env.width) for y in range(self._env.height))

    def _cells_connected_to_goal(self) -> set[tuple[int, int]]:
        """Cells from which the goal is reachable without crossing walls or lava (4-connectivity)."""
        goal = self.goal_position()
        reachable, frontier = {goal}, [goal]
        while frontier:
            x, y = frontier.pop()
            for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nxt = (x + dx, y + dy)
                inside = 0 <= nxt[0] < self._env.width and 0 <= nxt[1] < self._env.height
                cell = self._env.grid.get(*nxt) if inside else None
                blocked = not inside or (cell is not None and cell.type in ("wall", "lava"))
                if nxt not in reachable and not blocked:
                    reachable.add(nxt)
                    frontier.append(nxt)
        return reachable

    def _egocentric_render(self) -> np.ndarray:
        grid, visible = self._env.gen_obs_grid()
        view = self._env.agent_view_size
        image = grid.render(self.tile_size, agent_pos=(view // 2, view - 1), agent_dir=3, highlight_mask=None)
        ts = self.tile_size
        for i in range(grid.width):
            for j in range(grid.height):
                if not visible[i, j]:
                    image[j * ts : (j + 1) * ts, i * ts : (i + 1) * ts] = 0
        return image


class PoseGraph:
    """Exact deterministic model of a static navigation layout over poses.

    Poses are (x, y, dir) on every non-wall cell. Poses on goal or lava cells
    exist so terminal observations can be rendered; they are absorbing with
    value 0. Built from the simulator's current layout (privileged).

    Attributes:
        next_pose: (P, 3) int, the pose index after each action.
        reward: (P, 3) float, the task reward of each transition.
        terminal: (P, 3) bool, whether the transition ends the episode.
        value: (P,) V*, and q: (P, 3) Q*, under `discount`, ignoring the
            time limit (episodes are much longer than shortest paths).
        steps_to_goal: (P,) minimum number of actions to reach the goal (inf if unreachable).
    """

    def __init__(self, sim: MiniGridSim, discount: float, tol: float = 1e-12, max_iterations: int = 100_000) -> None:
        if not 0.0 < discount <= 1.0:
            raise ValueError(f"discount must be in (0, 1], got {discount}")
        self.discount = discount
        cells = sim.layout_cells()
        self.poses: list[Pose] = [
            (x, y, d) for (x, y), kind in sorted(cells.items()) if kind != "wall" for d in range(4)
        ]
        self.index = {pose: i for i, pose in enumerate(self.poses)}
        num_poses = len(self.poses)
        self.next_pose = np.empty((num_poses, NUM_ACTIONS), dtype=np.int64)
        self.reward = np.empty((num_poses, NUM_ACTIONS), dtype=np.float64)
        self.terminal = np.zeros((num_poses, NUM_ACTIONS), dtype=bool)
        reaches_goal = np.zeros((num_poses, NUM_ACTIONS), dtype=bool)
        self.is_terminal_pose = np.array([cells[(x, y)] in ("goal", "lava") for x, y, _ in self.poses])
        for i, (x, y, d) in enumerate(self.poses):
            for action in range(NUM_ACTIONS):
                if action == LEFT:
                    nxt, kind = (x, y, (d - 1) % 4), None
                elif action == RIGHT:
                    nxt, kind = (x, y, (d + 1) % 4), None
                else:
                    fx, fy = x + int(DIR_TO_VEC[d][0]), y + int(DIR_TO_VEC[d][1])
                    kind = cells.get((fx, fy), "wall")
                    # MiniGrid moves onto cells that are empty or can be overlapped
                    # (goal, lava); walls block the move.
                    nxt = (x, y, d) if kind == "wall" else (fx, fy, d)
                self.next_pose[i, action] = self.index[nxt]
                if kind == "goal":
                    self.reward[i, action], self.terminal[i, action] = sim.reward.goal_reward, True
                    reaches_goal[i, action] = True
                elif kind == "lava":
                    if sim.reward.lava_reward is None:
                        raise ValueError("layout contains lava but TaskReward.lava_reward is not configured")
                    self.reward[i, action], self.terminal[i, action] = sim.reward.lava_reward, True
                else:
                    self.reward[i, action] = -sim.reward.step_cost
        self.value = self._value_iteration(tol, max_iterations)
        self.steps_to_goal = self._shortest_steps(reaches_goal)
        self.q = self.reward + discount * np.where(self.terminal, 0.0, self.value[self.next_pose])

    def _value_iteration(self, tol: float, max_iterations: int) -> np.ndarray:
        value = np.zeros(len(self.poses))
        for _ in range(max_iterations):
            q = self.reward + self.discount * np.where(self.terminal, 0.0, value[self.next_pose])
            new_value = np.where(self.is_terminal_pose, 0.0, q.max(axis=1))
            if np.max(np.abs(new_value - value)) < tol:
                return new_value
            value = new_value
        raise RuntimeError("value iteration did not converge (unreachable goal with discount 1?)")

    def _shortest_steps(self, reaches_goal: np.ndarray) -> np.ndarray:
        """Bellman-Ford style relaxation with unit action costs (terminal transitions end the path)."""
        steps = np.where(self.is_terminal_pose, 0.0, np.inf)
        for _ in range(len(self.poses) + 1):
            via = np.where(reaches_goal, 1.0, np.where(self.terminal, np.inf, 1.0 + steps[self.next_pose]))
            new = np.where(self.is_terminal_pose, 0.0, via.min(axis=1))
            if np.array_equal(new, steps):
                return new
            steps = new
        return steps

    def expert_action(self, pose_index: int) -> int:
        """Optimal action; ties broken by lowest action index (deterministic)."""
        return int(np.argmax(self.q[pose_index]))

    def rollout(self, start: int, sequences: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Execute open-loop sequences (N, H) from pose index `start`.

        Returns:
            poses: (N, H) pose index after each step (frozen after termination),
            rewards: (N, H) reward per step (0 after termination),
            valid: (N, H) True where the step was actually executed,
            alive: (N,) True if the episode had not terminated after step H.
        """
        sequences = np.asarray(sequences, dtype=np.int64)
        num, horizon = sequences.shape
        current = np.full(num, start, dtype=np.int64)
        alive = np.ones(num, dtype=bool)
        poses = np.empty((num, horizon), dtype=np.int64)
        rewards = np.zeros((num, horizon))
        valid = np.zeros((num, horizon), dtype=bool)
        for k in range(horizon):
            action = sequences[:, k]
            valid[:, k] = alive
            rewards[:, k] = np.where(alive, self.reward[current, action], 0.0)
            ended = alive & self.terminal[current, action]
            current = np.where(alive, self.next_pose[current, action], current)
            poses[:, k] = current
            alive = alive & ~ended
        return poses, rewards, valid, alive

    def sequence_values(self, start: int, sequences: np.ndarray, terminal_value: bool = True) -> np.ndarray:
        """G_sim(c) = sum_k gamma^k r_k (+ gamma^H V*(s_H) if not terminated): (N,)."""
        poses, rewards, _valid, alive = self.rollout(start, sequences)
        returns = (rewards * self.discount ** np.arange(rewards.shape[1])).sum(axis=1)
        if terminal_value:
            returns = returns + np.where(alive, self.discount ** rewards.shape[1] * self.value[poses[:, -1]], 0.0)
        return returns

    def observation_table(self, sim: MiniGridSim) -> np.ndarray:
        """Observation at every pose: (P, H, W, C) uint8."""
        return np.stack([sim.render_pose(pose) for pose in self.poses])


def expert_policy(sim: MiniGridSim, graph: PoseGraph):
    """Shortest-path behavior/continuation policy. Reads privileged pose; ignores its input."""
    return lambda *_args: graph.expert_action(graph.index[sim.pose()])


class PrefixedExpertPolicy:
    """Goal-directed behavior policy: `prefix_length` uniformly random actions, then the expert.

    The random prefix moves expert segments off the shortest path from
    the (already random) start pose. Value labels therefore cover states the
    planner may actually visit, not only optimal paths.
    `value_label_start = prefix_length` marks where Monte Carlo returns
    become V* labels.
    """

    def __init__(self, sim: MiniGridSim, graph: PoseGraph, prefix_length: int, rng: np.random.Generator) -> None:
        self.sim, self.graph, self.rng = sim, graph, rng
        self.value_label_start = prefix_length
        self._t = 0

    def __call__(self, _observation: np.ndarray) -> int:
        self._t += 1
        if self._t <= self.value_label_start:
            return int(self.rng.integers(NUM_ACTIONS))
        return self.graph.expert_action(self.graph.index[self.sim.pose()])


def make_minigrid_sim(config: dict[str, Any]) -> MiniGridSim:
    """Build the simulator from the `environment` and `task` config sections."""
    reward = TaskReward(
        goal_reward=float(require(config, "task.goal_reward")),
        step_cost=float(require(config, "task.step_cost")),
        lava_reward=get(config, "task.lava_reward"),
    )
    return MiniGridSim(
        env_id=require(config, "environment.name"),
        observation_mode=require(config, "environment.observation_mode"),
        tile_size=int(require(config, "environment.tile_size")),
        reward=reward,
        max_steps=get(config, "environment.max_episode_steps"),
        randomize_start=bool(require(config, "environment.randomize_start")),
    )


def layout_key(sim: MiniGridSim) -> str:
    """Content identifier of the current layout (walls, goal, lava), not of the seed."""
    cells = sorted((xy, kind) for xy, kind in sim.layout_cells().items() if kind != "empty")
    return repr(cells)


def allocate_layout_seeds(
    sim: MiniGridSim, seed_range: tuple[int, int], fractions: dict[str, float], split_seed: int
) -> dict[str, list[int]]:
    """Assign seeds to splits so that no layout *content* appears in two splits.

    Different seeds can generate identical layouts (SimpleCrossingS9N1 has
    only 42 distinct layouts), so splitting by seed would leak test layouts
    into training. Seeds are grouped by `layout_key`, and the groups are split.
    Within a layout, different seeds give different start poses.
    """
    seeds = list(range(*seed_range))
    keys = []
    for seed in seeds:
        sim.reset(seed)
        keys.append(layout_key(sim))
    key_ids = {key: i for i, key in enumerate(sorted(set(keys)))}
    splits = split_by_group([key_ids[k] for k in keys], fractions, split_seed)
    return {name: [seeds[i] for i in indices] for name, indices in splits.items()}


def replay_poses(sim: MiniGridSim, env_seed: int, actions: np.ndarray) -> list[Pose]:
    """Privileged annotation: poses visited by an action sequence from `reset(env_seed)`.

    Datasets store no privileged data. Evaluation recovers poses by replaying,
    which is exact because MiniGrid navigation is deterministic.
    """
    sim.reset(env_seed)
    poses = [sim.pose()]
    for action in actions:
        sim.step(int(action))
        poses.append(sim.pose())
    return poses
