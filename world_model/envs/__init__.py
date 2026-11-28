"""Environments.

- `interface`: what the agent (and data collection) may see: observations,
  termination flags, and the action count.
- `privileged`: the full simulator contract (state snapshots, rewards,
  success, goal rendering). Only evaluation and oracle code may use it.

Simulator-specific adapters (e.g. MiniGrid) will live in their own modules and
implement `privileged.Simulator`. None exist yet.
"""

from world_model.envs.interface import AgentEnv, AgentStep

__all__ = ["AgentEnv", "AgentStep"]
