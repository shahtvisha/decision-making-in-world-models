"""Value heads trained on true vs dynamics-predicted successor latents, one seed (docs/value_predicted_spec.md).

A: true successor latents; B: one-step predicted successor latents; C: a fixed 50/50 mix. All three use
identical (parent, action) examples, targets V*(s'), initialization, batch order and settings.
Parents are the distinct start states (train: training layouts; val: validation layouts, early stopping only).
Then evaluates every head on fixed states (predicted and true successor latents) and the deployed planner's
first action at the visited states. Closed loop runs separately (README).

Usage (from the repository root):
    python -m scripts.run_value_predicted --experiment configs/experiments/value_labels_topdown.yaml \
        reproducibility.seed=0 logging.run_name=topdown_seed0
Writes <value_predicted.output_root>/<run_name>/{results.json, arrays.npz, examples.json, A|B|C/{value.pt,...}}.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch

from scripts.collect_start_labels import expert_return
from scripts.eval_value_ranking import load_head
from scripts.train_start_labels import ValueExamples
from world_model.envs.minigrid import make_minigrid_sim
from world_model.evaluation.planning_experiment import LayoutCache, _check_matches, task_objective
from world_model.evaluation.value_predicted import (
    build_examples, head_metrics, head_values, mixed_inputs, set_counts, successor_table)
from world_model.evaluation.value_ranking_eval import evaluate_states
from world_model.evaluation.value_rootcause import all_eligible, expert_label_states, layout_tables, train_head
from world_model.models.heads import ValueHead
from world_model.planning.mpc import enumerate_action_sequences
from world_model.training.run import BASE_SECTIONS, load_trained
from world_model.utils.checkpoint import save_checkpoint
from world_model.utils.config import load_config, require, save_config
from world_model.utils.logging import MetricsWriter
from world_model.utils.reproducibility import collect_run_metadata, seed_everything


def state_sha256(module: torch.nn.Module) -> str:
    """SHA-256 of a module's parameters and buffers in state-dict order."""
    h = hashlib.sha256()
    for name, value in module.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()

CONDITIONS = ("A", "B", "C")


def audit_parents(audit_path: Path) -> list[tuple[int, tuple]]:
    """(env_seed, pose) of the start states, in collection order (privileged audit; parents only)."""
    audit = np.load(audit_path)
    return [(int(s), tuple(int(x) for x in p)) for s, p in zip(audit["env_seed"], audit["pose"])]


def verify_targets_by_rollout(sim, tables, key_seed: dict, examples, discount: float, num: int, rng) -> float:
    """Max |MC return of the expert from s' - V*(s')| over a random sample of examples (independent of value iteration)."""
    worst = 0.0
    for n in rng.choice(len(examples.target), size=min(num, len(examples.target)), replace=False):
        key, pose_index = examples.successor[n]
        graph = tables[key].graph
        sim.reset(key_seed[key])
        sim.place_agent(graph.poses[pose_index])
        g, _ = expert_return(sim, graph, discount, 64)
        worst = max(worst, abs(g - examples.target[n]))
    return worst


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", type=Path, default=None)
    parser.add_argument("--conditions", default=",".join(CONDITIONS),
                        help="heads to train, a subset of A,B,C (docs/value_predicted_ego_spec.md trains A,B)")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    config = load_config(args.experiment, args.overrides)
    trained = load_trained(config)
    _check_matches(config, trained["config"], (*BASE_SECTIONS, "dynamics"))
    vp, settings = require(config, "value_predicted"), require(config, "training.heads")
    seed, run = int(require(config, "reproducibility.seed")), require(config, "logging.run_name")
    discount = float(require(config, "task.discount"))
    out = Path(vp["output_root"]) / run
    out.mkdir(parents=True, exist_ok=True)
    save_config(config, out / "config.yaml")
    dynamics = trained["world_model"].dynamics.eval()
    conditions = args.conditions.split(",")
    if not conditions or not set(conditions) <= set(CONDITIONS):
        raise ValueError(f"--conditions must be a subset of {CONDITIONS}, got {conditions}")
    frozen = {"encoder": trained["encoder"], "dynamics": dynamics, "termination": trained["termination"],
              "core_value": trained["value"]}
    hashes_before = {k: state_sha256(m) for k, m in frozen.items()}

    sim = make_minigrid_sim(config)
    cache = LayoutCache(trained["encoder"], discount)
    expert = {s: expert_label_states(config, s, sim, cache) for s in ("train", "val", "test")}
    data_dir = Path(require(config, "data.root")) / require(config, "value_startlabels.dataset_id")
    raw_parents = {s: audit_parents(data_dir / f"{s}_audit.npz") for s in ("train", "val")}
    visited_root = Path(require(config, "value_rootcause.visited_root"))
    # visited-state sets exist only where the value diagnostics were run (top-down); otherwise recorded as unavailable
    visited = {h: np.load(visited_root / run / f"H{h}.npz") for h in (1, 4, 8) if (visited_root / run / f"H{h}.npz").exists()}
    unavailable = [] if visited else [f"visited-state sets ({visited_root / run})"]
    seeds = ([s for st in expert.values() for s, _ in st] + [s for ps in raw_parents.values() for s, _ in ps]
             + [int(x) for v in visited.values() for x in v["env_seed"]])
    tables, key_of = layout_tables(sim, cache, seeds, float(require(config, "value_rootcause.d_scale")))
    key_seed = {}
    for s, k in key_of.items():
        key_seed.setdefault(k, s)
    parents = {s: [(key_of[e], tables[key_of[e]].graph.index[p]) for e, p in ps] for s, ps in raw_parents.items()}
    layout_keys = {s: {key_of[e] for e, _ in expert[s]} for s in expert}
    for s in ("train", "val"):
        used = {k for k, _ in parents[s]}
        if not used <= layout_keys[s] or used & layout_keys["test"]:
            raise AssertionError(f"{s} parents outside the {s} layouts or inside the test layouts")

    examples = {s: build_examples(parents[s], tables, dynamics) for s in ("train", "val")}
    rng = np.random.default_rng(int(vp["verify_seed"]))
    checks = {f"{s}_target_vs_expert_rollout_max_abs_diff":
              verify_targets_by_rollout(sim, tables, key_seed, examples[s], discount, int(vp["verify_samples"]), rng)
              for s in ("train", "val")}
    if max(checks.values()) > 1e-9:
        raise AssertionError(f"targets differ from expert Monte Carlo returns: {checks}")

    inputs = {}
    for s, ex in examples.items():
        inputs[s] = {"A": ex.z_true, "B": ex.z_pred}  # one example list: identical parents, actions, targets, order
        if "C" in conditions:
            mixed, use_pred = mixed_inputs(ex, int(vp["mixed_seed"]) + (s == "val"))
            inputs[s]["C"] = mixed
            checks[f"{s}_mixed_share_predicted"] = float(use_pred.mean())
        if ex.z_true.shape != ex.z_pred.shape or len(ex.z_true) != len(ex.target):
            raise AssertionError(f"{s}: A and B inputs or targets differ in shape")
    checks["examples_identical_between_conditions"] = True  # by construction: one SuccessorExamples per split
    heads, training = {}, {}
    for cond in conditions:
        cell = out / cond
        cell.mkdir(exist_ok=True)
        train_set = ValueExamples(inputs["train"][cond], torch.as_tensor(examples["train"].target, dtype=torch.float32))
        val_set = ValueExamples(inputs["val"][cond], torch.as_tensor(examples["val"].target, dtype=torch.float32))
        seed_everything(seed)  # identical initialization and batch order for A, B and C
        head = ValueHead(train_set.z.shape[1], require(config, "heads.hidden_dims"))
        summary = train_head(head, train_set, val_set, settings, seed, MetricsWriter(cell / "train_metrics.jsonl"),
                             tag=f"value_predicted_{cond}")
        summary["trainable_parameters"] = sum(p.numel() for p in head.parameters() if p.requires_grad)
        summary["settings"] = {**settings, "hidden_dims": list(require(config, "heads.hidden_dims"))}
        save_checkpoint(cell / "value.pt", head, step=summary["epochs_run"], config=config, metadata=collect_run_metadata())
        (cell / "summary.json").write_text(json.dumps(summary, indent=2))
        heads[cond], training[cond] = head.eval(), summary
        print(f"{cond}: epochs {summary['epochs_run']} converged={summary['converged']} val MSE {summary['val_mse']:.5f}",
              flush=True)
    for name, ref in (("A_prime", Path(require(config, "value_ranking.output_root")) / run / "w0" / "value.pt"),
                      ("s4", Path(require(config, "value_startlabels.output_root")) / run / "s4" / "value.pt")):
        if ref.exists():
            heads[name] = load_head(config, trained, ref)
        else:
            unavailable.append(f"reference head {name} ({ref})")
            print(f"unavailable: reference head {name} ({ref})", flush=True)

    train_parent_set = set(parents["train"])
    train_all = all_eligible(tables, layout_keys["train"])
    sets = {"held_out": all_eligible(tables, layout_keys["test"]),
            "train_parents": sorted(train_parent_set),
            "train_unseen_poses": [s for s in train_all if s not in train_parent_set]}
    for h, v in visited.items():
        sets[f"visited_H{h}"] = sorted({(key_of[int(e)], int(p)) for e, p in zip(v["env_seed"], v["pose_index"])})
    hashes_after = {k: state_sha256(m) for k, m in frozen.items()}
    if hashes_after != hashes_before:
        raise AssertionError("a frozen model changed during the run")
    checks["frozen_model_sha256"] = hashes_before
    results = {"seed": seed, "checks": checks, "training": training, "conditions": conditions, "unavailable": unavailable,
               "examples": {s: ex.counts for s, ex in examples.items()}, "sets": {}, "heads": {h: {} for h in heads}}
    arrays = {}
    for name, states in sets.items():
        table = successor_table(states, tables, dynamics)
        results["sets"][name] = set_counts(states, table)
        for h, head in heads.items():
            values = head_values(head, table)
            results["heads"][h][name] = head_metrics(values, table, discount)
            if name in ("held_out", "visited_H1"):
                arrays[f"{name}/{h}/v_pred"], arrays[f"{name}/{h}/v_true"] = values["pred"], values["true"]
        if name in ("held_out", "visited_H1"):
            arrays[f"{name}/succ_vstar"] = table["succ_vstar"]
            arrays[f"{name}/succ_steps"] = table["succ_steps"]
            arrays[f"{name}/pose_index"] = np.array([p for _, p in states])
            arrays[f"{name}/layout_seed"] = np.array([key_seed[k] for k, _ in states])
    # the deployed planner's first action at fixed visited states (learned reward, termination, dynamics)
    objective = task_objective(config, trained["termination"], trained["value"])  # parts only; heads swapped in
    results["planner_first_action_optimal"], results["planner_first_action_regret"] = {}, {}
    for h in sorted(visited):
        states = sorted(set(zip(visited[h]["env_seed"].tolist(), visited[h]["pose_index"].tolist())))
        candidates = enumerate_action_sequences(require(config, "environment.action_ids"), h,
                                                int(require(config, "planning.max_candidates")))
        res = evaluate_states(states, heads, sim, cache, trained["world_model"], objective, candidates)
        results["planner_first_action_optimal"][str(h)] = {k: float(np.mean(res[k]["optimal"])) for k in heads}
        results["planner_first_action_regret"][str(h)] = {k: float(np.mean(res[k]["regret"])) for k in heads}
    (out / "results.json").write_text(json.dumps(results, indent=2))
    np.savez_compressed(out / "arrays.npz", **arrays)
    print(json.dumps({"examples": results["examples"]["train"], "checks": checks,
                      "held_out_pred_greedy": {h: round(results["heads"][h]["held_out"]["pred"]["greedy_optimal"], 3)
                                               for h in heads}}))


if __name__ == "__main__":
    main()
