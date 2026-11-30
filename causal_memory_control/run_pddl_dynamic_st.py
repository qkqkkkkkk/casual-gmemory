"""PDDL pilot: frozen-memory ST versus evolving-memory ST in dynamic deployment."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import random
import sys
import traceback

from .interactive_data import (digest, locked, make_split, pddl_cross_validation,
                               pddl_inventory, save, sha, validate_split)

SCHEMA = "pddl-dynamic-st-progress-v1"
STAGES = ("support", "collect_static", "collect_dynamic", "train", "evaluate", "report")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--output-dir", type=Path, default=Path("causal_memory_control/results/pddl_dynamic_st_v1"))
    p.add_argument("--stage", choices=("all", *STAGES), default="all")
    p.add_argument("--plan-only", action="store_true")
    p.add_argument("--folds", type=int, choices=(1, 5), default=1)
    p.add_argument("--endpoint", default="http://127.0.0.1:11434/v1")
    p.add_argument("--model", default="qwen2.5:7b")
    p.add_argument("--embedding-model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--support-source", choices=("llm", "verified_expert"), default="llm",
                   help="Seed the initial library with model runs or verified PDDL plans from support tasks")
    p.add_argument("--max-steps", type=int, default=30)
    p.add_argument("--few-shots", type=int, default=1)
    p.add_argument("--temperature", type=float, default=.7)
    p.add_argument("--successful-topk", type=int, default=3)
    p.add_argument("--insights-topk", type=int, default=3)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--split-seed", type=int, default=71)
    p.add_argument("--order-seed", type=int, default=71)
    p.add_argument("--diagnostic-seed", type=int, default=0)
    p.add_argument("--evaluation-seed", type=int, default=2000)
    p.add_argument("--train-seed", type=int, default=23)
    p.add_argument("--ensemble-size", type=int, default=12)
    p.add_argument("--train-device", default="cpu")
    p.add_argument("--st-epochs", type=int, default=10)
    p.add_argument("--st-beta", type=float, default=.01)
    a = p.parse_args(argv)
    if (min(a.max_steps, a.repeats, a.st_epochs) < 1 or a.ensemble_size < 2 or a.few_shots < 0
            or min(a.successful_topk, a.insights_topk) < 0 or a.successful_topk + a.insights_topk < 1
            or not math.isfinite(a.temperature) or not 0 <= a.temperature <= 2
            or not math.isfinite(a.st_beta) or a.st_beta < 0
            or any(not 0 <= seed < 2**32 for seed in (a.split_seed, a.order_seed, a.diagnostic_seed,
                                                       a.evaluation_seed, a.train_seed))
            or a.diagnostic_seed + a.repeats > 2**32):
        p.error("invalid episode/retrieval/training settings or RNG seed")
    a.repo, a.output_dir = a.repo.resolve(), a.output_dir.resolve()
    return a


def configuration(args):
    """Read local sources only: no writes, model imports, or service calls."""
    tasks, sources = pddl_inventory(args.repo)
    splits = (pddl_cross_validation(tasks, args.split_seed) if args.folds == 5
              else [make_split(tasks, "pddl", args.split_seed)])
    options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
               if k not in ("stage", "plan_only")}
    files = set((args.repo / "causal_memory_control").glob("*.py"))
    for directory in ("mas", "tasks/mas_workflow/macnet", "tasks/prompts", "tasks/envs/pddl_env"):
        files.update((args.repo / directory).rglob("*.py"))
    code = {str(path.relative_to(args.repo)): sha(path) for path in sorted(files)}
    packages = {}
    for package in ("numpy", "torch", "sentence-transformers", "transformers", "chromadb", "gym", "openai",
                    "fast-downward-textworld"):
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None
    configs = []
    for fold, split in enumerate(splits):
        validate_split(tasks, split)
        order = {}
        for partition, ids in split.items():
            order[partition] = list(ids)
            random.Random(int(digest([args.order_seed, fold, partition]), 16)).shuffle(order[partition])
        configs.append({**options, "schema": SCHEMA, "tasks": tasks, "source_sha256": sources,
            "code_sha256": code, "installed_versions": packages, "split": split, "order": order, "fold": fold,
            "output_dir": str(args.output_dir / f"fold_{fold:02d}"),
            "st_options": {"hidden_sizes": [128, 64], "epochs": args.st_epochs, "beta": args.st_beta},
            "protocol": {"label_metric": "progress", "utility": "mean_KEEP-minus-mean_SINGLE_DROP",
                "behavior_policy": "always_use; repeat0 supplies the sole normal update",
                "dynamic_fit": "pre_task_snapshot_labels_then_one_committed_normal_update",
                "dynamic_dev": "separate_continuation_from_end_fit; never_return_to_fit",
                "static_fit_dev": "frozen_M0_no_updates",
                "evaluation": "all_arms_start_at_M0_then_independent_native_updates",
                "policy": "dev_calibrated_KEEP_or_at_most_one_DROP; same_rule_both_STs",
                "test_used_for_tuning": False}})
    return {"schema": SCHEMA, "options": options, "configs": configs}


def plan(manifest):
    configs = manifest["configs"]
    k = configs[0]["successful_topk"] + configs[0]["insights_topk"]
    folds = []
    for config in configs:
        counts = {part: len(ids) for part, ids in config["split"].items()}
        expert_support = config["support_source"] == "verified_expert"
        schedules = {"support": 0 if expert_support else counts["support"],
            "static_collection_upper_bound": (counts["fit"] + counts["dev"]) * config["repeats"] * (k+1),
            "dynamic_collection_upper_bound": (counts["fit"] + counts["dev"]) * config["repeats"] * (k+1),
            "dynamic_evaluation": 3 * counts["test"]}
        folds.append({"fold": config["fold"], "partition_counts": counts, "team_schedules": schedules,
                      "verified_support_plans": counts["support"] if expert_support else 0,
                      "total_team_schedules_upper_bound": sum(schedules.values())})
    return {"schema": SCHEMA, "folds": folds, "primary_metric": "progress", "secondary_metric": "success",
        "test_tasks": sum(f["partition_counts"]["test"] for f in folds),
        "total_team_schedules_upper_bound": sum(f["total_team_schedules_upper_bound"] for f in folds),
        "schedule_note": "Each schedule contains up to max_steps of multiple-agent LLM calls; not API-call counts.",
        "initial_memory": "new_support_only; test tasks never enter training libraries",
        "support_source": configs[0]["support_source"],
        "training": "offline_frozen_MiniLM_features_plus_existing_single_U_MLP_and_InfoNCE",
        "writes_or_model_loads_or_service_calls": 0}


@contextmanager
def output_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as handle:
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError("another launcher is writing this experiment directory") from exc
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def offline_models():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] in ("--worker-request", "--train-manifest"):
        p = argparse.ArgumentParser()
        p.add_argument("--worker-request", type=Path)
        p.add_argument("--train-manifest", type=Path)
        internal = p.parse_args(argv)
        offline_models()
        from . import pddl_dynamic_st as experiment
        if internal.worker_request:
            return experiment.worker(internal.worker_request)
        return experiment.train(experiment.read(internal.train_manifest))
    args = parse_args(argv)
    manifest = configuration(args)
    if args.plan_only:
        result = plan(manifest)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return result
    offline_models()
    from . import pddl_dynamic_st as experiment
    from .interactive_progress import run_logged
    from .interactive_runtime import model_identity

    stages = STAGES if args.stage == "all" else (args.stage,)
    with output_lock(args.output_dir):
        manifest_path = args.output_dir / "experiment_manifest.json"
        saved = experiment.read(manifest_path) if manifest_path.exists() else None
        needs_rollouts = any(stage in ("support", "collect_static", "collect_dynamic", "evaluate") for stage in stages)
        identity = model_identity(args.endpoint, args.model) if needs_rollouts else (saved or {}).get("model_identity")
        if identity is None:
            raise ValueError("run support before offline training/reporting")
        manifest["model_identity"] = identity
        for config in manifest["configs"]:
            config["model_identity"] = identity
        locked(manifest_path, manifest)
        for config in manifest["configs"]:
            locked(Path(config["output_dir"]) / "manifest.json", config)
        for stage in stages:
            state = {"stage": stage, "status": "running"}
            try:
                if stage == "report":
                    experiment.report(manifest["configs"], args.output_dir)
                else:
                    for config in manifest["configs"]:
                        state["fold"] = config["fold"]
                        save(args.output_dir / "progress.json", state)
                        if stage == "support":
                            experiment.support(config)
                        elif stage.startswith("collect_"):
                            experiment.collect(config, stage.removeprefix("collect_"))
                        elif stage == "train":
                            root = Path(config["output_dir"])
                            run_logged([sys.executable, "-u", "-m", "causal_memory_control.run_pddl_dynamic_st",
                                        "--train-manifest", str(root / "manifest.json")],
                                       root / "logs/train.log", cwd=args.repo)
                        elif stage == "evaluate":
                            experiment.evaluate(config)
                save(args.output_dir / "progress.json", {**state, "status": "completed"})
            except BaseException as exc:
                save(args.output_dir / "progress.json", {**state, "status": "failed",
                    "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc()})
                raise
    return args.output_dir


if __name__ == "__main__":
    main()
