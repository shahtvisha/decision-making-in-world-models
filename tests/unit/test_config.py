import pytest

from world_model.utils.config import (
    DEFAULT_CONFIG_PATH,
    get,
    load_config,
    load_yaml,
    merge_strict,
    parse_override,
    require,
)

EXPECTED_SECTIONS = {
    "environment", "task", "encoder", "dynamics", "heads", "data", "training",
    "planning", "evaluation", "reproducibility", "logging", "value_ranking", "value_rootcause", "value_labels", "value_startlabels", "value_representation", "value_predicted", "closed_loop_eval", "blocked_transition", "dynamics_blocked", "rollout_attribution", "dynamics_k8", "value_multistep",
}


def test_default_config_is_valid_yaml_with_all_sections():
    config = load_yaml(DEFAULT_CONFIG_PATH)
    assert set(config) == EXPECTED_SECTIONS


def test_merge_overrides_nested_values_without_mutating_base():
    base = {"a": {"b": 1, "c": None}, "d": 2}
    merged = merge_strict(base, {"a": {"c": {"x": 3}}})
    assert merged == {"a": {"b": 1, "c": {"x": 3}}, "d": 2}
    assert base["a"]["c"] is None


def test_merge_rejects_unknown_keys_and_section_replacement():
    with pytest.raises(KeyError, match="a.typo"):
        merge_strict({"a": {"b": 1}}, {"a": {"typo": 2}})
    with pytest.raises(TypeError):
        merge_strict({"a": {"b": 1}}, {"a": 5})


def test_parse_override_parses_yaml_values():
    assert parse_override("planning.horizon=4") == {"planning": {"horizon": 4}}
    assert parse_override("environment.action_ids=[0, 1, 2]") == {"environment": {"action_ids": [0, 1, 2]}}
    with pytest.raises(ValueError):
        parse_override("planning.horizon")


def test_load_config_applies_experiment_then_cli(tmp_path):
    experiment = tmp_path / "exp.yaml"
    experiment.write_text("planning:\n  horizon: 3\n  objective: neg_terminal_sq_l2\n")
    config = load_config(experiment, ["planning.horizon=5"])
    assert get(config, "planning.horizon") == 5
    assert get(config, "planning.objective") == "neg_terminal_sq_l2"


def test_require_rejects_unset_placeholders():
    config = load_config()
    with pytest.raises(ValueError, match="data.dataset_id"):
        require(config, "data.dataset_id")
    with pytest.raises(KeyError):
        get(config, "planning.nonexistent")
