"""The core-suite log reproduction gate of the closed-loop evaluator (docs/value_predicted_ego_spec.md, gate 4)."""

import json

import numpy as np

from scripts.run_closed_loop_eval import compare_to_core_log


def fake_run(tmp_path, regret_shift: float = 0.0, length_shift: int = 0):
    v = np.array([0.9, 0.95, 0.97])
    q = np.array([[0.9, 0.85, 0.88], [0.93, 0.95, 0.9], [0.97, 0.96, 0.9]])
    action = np.array([0, 1, 0])
    steps = {"v_star": v, "action": action, "steps_to_goal": np.array([3.0, 2.0, 1.0]),
             **{f"q{a}": q[:, a] for a in range(3)}}
    episodes = [{"env_seed": 7, "success": 1.0, "length": 3, "return": 0.98}]
    regret = v - q[np.arange(3), action]
    (tmp_path / "H1_episodes.json").write_text(json.dumps(
        [{"env_seed": 7, "success": 1.0, "length": 3 + length_shift, "return": 0.98}]))
    (tmp_path / "H1_steps.jsonl").write_text("\n".join(
        json.dumps({"env_seed": 7, "t": t, "regret": float(regret[t] + (regret_shift if t == 1 else 0.0)),
                    "steps_to_goal": float(s)}) for t, s in enumerate([3.0, 2.0, 1.0])))
    return episodes, steps


def test_identical_run_is_reproduced(tmp_path):
    episodes, steps = fake_run(tmp_path)
    r = compare_to_core_log(episodes, steps, tmp_path, 1)
    assert r["reproduced"] and r["max_regret_diff"] == 0.0 and r["steps_to_goal_identical"]


def test_a_different_action_value_or_length_fails(tmp_path):
    episodes, steps = fake_run(tmp_path, regret_shift=0.02)
    assert not compare_to_core_log(episodes, steps, tmp_path, 1)["reproduced"]
    episodes, steps = fake_run(tmp_path, length_shift=1)
    assert not compare_to_core_log(episodes, steps, tmp_path, 1)["reproduced"]
