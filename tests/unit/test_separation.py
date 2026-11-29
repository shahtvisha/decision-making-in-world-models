"""The agent pipeline must not have access to privileged simulator information."""

import ast
import dataclasses
from pathlib import Path

import numpy as np
import pytest

from tests.toy_env import GridSim
from world_model.envs.interface import AgentEnv, AgentStep

PACKAGE = Path(__file__).resolve().parents[2] / "world_model"
AGENT_SIDE = ["models", "planning", "data", "training", "utils", "envs/interface.py", "envs/__init__.py"]
FORBIDDEN = ("world_model.envs.privileged", "world_model.evaluation")


def _runtime_imports(path: Path) -> set[str]:
    """Module names imported at runtime (imports under `if TYPE_CHECKING:` are skipped)."""
    tree = ast.parse(path.read_text())
    type_checking_nodes = {
        id(child)
        for node in ast.walk(tree)
        if isinstance(node, ast.If) and getattr(node.test, "id", None) == "TYPE_CHECKING"
        for child in ast.walk(node)
    }
    names = set()
    for node in ast.walk(tree):
        if id(node) in type_checking_nodes:
            continue
        if isinstance(node, ast.Import):
            names |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module:
            names.add(node.module)
    return names


@pytest.mark.parametrize("target", AGENT_SIDE)
def test_agent_side_never_imports_privileged_code(target):
    root = PACKAGE / target
    files = [root] if root.is_file() else sorted(root.rglob("*.py"))
    assert files
    for path in files:
        bad = {m for m in _runtime_imports(path) if m.startswith(FORBIDDEN)}
        assert not bad, f"{path.relative_to(PACKAGE)} imports {bad}"


def test_agent_step_exposes_no_simulator_state():
    assert {f.name for f in dataclasses.fields(AgentStep)} == {"observation", "reward", "terminated", "truncated"}
    public = {name for name in dir(AgentEnv) if not name.startswith("_")}
    assert public == {"num_actions", "reset", "step"}


def test_agent_env_returns_copies_and_validates_actions():
    sim = GridSim(size=3, start=(0, 0))
    env = AgentEnv(sim)
    observation = env.reset(seed=0)
    observation[:] = 0  # mutating the agent's copy must not touch the simulator
    assert sim.observe().any()
    step = env.step(1)
    assert isinstance(step.observation, np.ndarray) and not step.terminated
    with pytest.raises(ValueError):
        env.step(4)
