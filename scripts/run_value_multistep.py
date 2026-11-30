"""Train value heads D (multi-step predicted latents) and D-true (true latents, coverage control), one seed.

docs/value_multistep_spec.md. Frozen: encoder, current_K4 dynamics, termination head, planner. B's one-step examples
are rebuilt exactly as in scripts.run_value_predicted and retrained once as `B_check`, which must equal the existing
B checkpoint bit for bit (so D's depth-1 subset is B's actual training data, and the training setup is identical).
D and D-true are then trained on the same multi-step examples, differing only in the input.

Usage (from the repository root):
    python -m scripts.run_value_multistep --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <value_multistep.output_root>/<run_name>/{results.json, config.yaml, D|D_true/{value.pt, summary.json, ...}}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from scripts.run_value_predicted import audit_parents, verify_targets_by_rollout
from scripts.train_start_labels import ValueExamples
from world_model.envs.minigrid import make_minigrid_sim
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches
from world_model.evaluation.value_multistep import build_multistep_examples, check_examples
from world_model.evaluation.value_predicted import ACTIONS, build_examples
from world_model.evaluation.value_rootcause import expert_label_states, layout_tables, train_head
from world_model.models.dynamics import rollout
from world_model.models.heads import ValueHead
from world_model.training.run import BASE_SECTIONS, load_trained, model_dir
from world_model.utils.checkpoint import load_checkpoint, save_checkpoint
from world_model.utils.config import load_config, require, save_config
from world_model.utils.logging import MetricsWriter
from world_model.utils.reproducibility import collect_run_metadata, seed_everything


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def state_sha256(module: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def train_one(name: str, z_train, y_train, z_val, y_val, config, seed: int, out: Path) -> tuple[ValueHead, dict]:
    """The core-suite head protocol, exactly as B: seed_everything(seed) before building; same loader seed."""
    settings = require(config, "training.heads")
    cell = out / name
    cell.mkdir(parents=True, exist_ok=True)
    train_set = ValueExamples(z_train, torch.as_tensor(y_train, dtype=torch.float32))
    val_set = ValueExamples(z_val, torch.as_tensor(y_val, dtype=torch.float32))
    seed_everything(seed)
    head = ValueHead(train_set.z.shape[1], require(config, "heads.hidden_dims"))
    summary = train_head(head, train_set, val_set, settings, seed, MetricsWriter(cell / "train_metrics.jsonl"),
                         tag=f"value_multistep_{name}")
    summary["trainable_parameters"] = sum(p.numel() for p in head.parameters() if p.requires_grad)
    summary["settings"] = {**settings, "hidden_dims": list(require(config, "heads.hidden_dims"))}
    save_checkpoint(cell / "value.pt", head, step=summary["epochs_run"], config=config, metadata=collect_run_metadata())
    (cell / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"{name}: epochs {summary['epochs_run']} converged={summary['converged']} val MSE {summary['val_mse']:.5f}", flush=True)
    return head.eval(), summary


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    if list(require(config, "environment.action_ids")) != list(ACTIONS):
        raise ValueError(f"action ids {require(config, 'environment.action_ids')} != {ACTIONS}")
    vm, vp = require(config, "value_multistep"), require(config, "value_predicted")
    seed, run = int(require(config, "reproducibility.seed")), require(config, "logging.run_name")
    discount = float(require(config, "task.discount"))
    out = Path(vm["output_root"]) / run
    out.mkdir(parents=True, exist_ok=True)
    save_config(config, out / "config.yaml")
    dynamics = trained["world_model"].dynamics.eval()
    checks = {"dynamics_checkpoint_sha256": file_sha256(model_dir(config) / "dynamics.pt"),
              "dynamics_state_sha256": state_sha256(dynamics)}

    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    expert = {s: expert_label_states(config, s, sim, cache) for s in ("train", "val", "test")}
    data_dir = Path(require(config, "data.root")) / require(config, "value_startlabels.dataset_id")
    raw_parents = {s: audit_parents(data_dir / f"{s}_audit.npz") for s in ("train", "val")}
    visited_root = Path(require(config, "value_rootcause.visited_root"))
    visited = {h: np.load(visited_root / run / f"H{h}.npz") for h in (1, 4, 8)}
    # the same seed list as scripts.run_value_predicted, so tables and parent indices are identical
    seeds = ([s for st in expert.values() for s, _ in st] + [s for ps in raw_parents.values() for s, _ in ps]
             + [int(x) for v in visited.values() for x in v["env_seed"]])
    tables, key_of = layout_tables(sim, cache, seeds, float(require(config, "value_rootcause.d_scale")))
    key_seed = {}
    for s, k in key_of.items():
        key_seed.setdefault(k, s)
    parents = {s: [(key_of[e], tables[key_of[e]].graph.index[p]) for e, p in ps] for s, ps in raw_parents.items()}
    test_keys = {key_of[e] for e, _ in expert["test"]}
    for s in ("train", "val"):
        if {k for k, _ in parents[s]} & test_keys:
            raise AssertionError(f"{s} parents inside the test layouts")

    base = {s: build_examples(parents[s], tables, dynamics) for s in ("train", "val")}
    # B_check: retrain B on the rebuilt examples; it must equal the existing B checkpoint bit for bit
    b_head, _ = train_one("B_check", base["train"].z_pred, base["train"].target, base["val"].z_pred, base["val"].target,
                          config, seed, out)
    b_ref = load_checkpoint(Path(vp["output_root"]) / run / "B" / "value.pt")["model"]
    checks["B_check_equals_B"] = all(torch.equal(b_ref[k], v) for k, v in b_head.state_dict().items())
    if not checks["B_check_equals_B"]:
        raise AssertionError("rebuilt one-step examples do not reproduce the existing B head")

    examples = {}
    for s, offset in (("train", 0), ("val", 1)):
        rng = np.random.default_rng(int(vm["example_seed"]) + offset)
        examples[s] = build_multistep_examples(parents[s], tables, dynamics, base[s], rng)
        checks[f"{s}_invariants"] = check_examples(examples[s], base[s], parents[s], tables, dynamics, rollout)
    rng = np.random.default_rng(int(vp["verify_seed"]))
    for s in ("train", "val"):
        checks[f"{s}_target_vs_expert_rollout_max_abs_diff"] = verify_targets_by_rollout(
            sim, tables, key_seed, examples[s], discount, int(vp["verify_samples"]), rng)
    if max(v for k, v in checks.items() if k.endswith("expert_rollout_max_abs_diff")) > 1e-9:
        raise AssertionError(f"targets differ from expert Monte Carlo returns: {checks}")
    for s in ("train", "val"):  # D and D-true: one example list; only the input differs (64-d latents)
        if examples[s].z_pred.shape != examples[s].z_true.shape or examples[s].z_pred.shape[1] != trained["encoder"].feature_shape[0]:
            raise AssertionError("head inputs are not latents of the encoder's dimension")

    training = {}
    for name, field in (("D", "z_pred"), ("D_true", "z_true")):
        _, training[name] = train_one(name, getattr(examples["train"], field), examples["train"].target,
                                      getattr(examples["val"], field), examples["val"].target, config, seed, out)
    checks["dynamics_state_sha256_after"] = state_sha256(dynamics)
    if checks["dynamics_state_sha256_after"] != checks["dynamics_state_sha256"]:
        raise AssertionError("the dynamics model changed during the run")
    results = {"seed": seed, "checks": checks, "training": training,
               "examples": {s: ex.counts for s, ex in examples.items()},
               "base_examples": {s: ex.counts for s, ex in base.items()}}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({"examples": results["examples"]["train"], "checks": {k: v for k, v in checks.items() if "sha" not in k}}))


if __name__ == "__main__":
    main()
