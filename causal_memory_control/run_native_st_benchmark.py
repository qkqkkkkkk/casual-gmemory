"""Evaluate the original Semantic ST plug-in on a G-Memory task pipeline."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import random
import statistics

from .interactive_data import digest, files_identity, locked, save, sha
from .native_st_gate import load_semantic_st_gate, st_policy_settings
from .st_policy import RULES, resolve_rule, validate_st_checkpoint


SCHEMA = "native-gmemory-semantic-st-pair-v1"
TASK_LIST = Path("data/alfworld/alfworld_tasks_suffix.json")
ENV_CONFIG = Path("tasks/env_configs/alfworld_config.yaml")
RESULTS = Path("causal_memory_control/results")
DEFAULT_SOURCES = {"alfworld": RESULTS / "alfworld_partial845_v1",
    "pddl": RESULTS / "pddl_alfworld_gate_expanded_v10_formatwarn_no_ce",
    "fever": RESULTS / "all_trained_gates_with_old_st_retest_v2",
    "hotpotqa": RESULTS / "all_trained_gates_with_old_st_retest_v2"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", choices=DEFAULT_SOURCES, required=True)
    parser.add_argument("--source-dir", type=Path, help="Source result root containing the original ST artifacts")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", help="Ollama endpoint, defaults to the source run's endpoint")
    parser.add_argument("--model", help="Ollama model, defaults to the source run's model")
    parser.add_argument("--node-num", type=int, help="ALFWorld/PDDL only. Native default: 3.")
    parser.add_argument("--graph-type", choices=("Random", "Chain"), help="ALFWorld/PDDL only. Native default: Random.")
    parser.add_argument("--seed", type=int, help="ALFWorld/PDDL rollout seed")
    parser.add_argument("--task-limit", type=int, help="Seeded pilot sample on valid_unseen or per PDDL fold")
    parser.add_argument("--st-deletion-rule", choices=RULES, default="dataset_default")
    parser.add_argument("--stage", choices=("plan", "evaluate", "report"), default="plan")
    args = parser.parse_args(argv)
    args.source_dir = (args.source_dir or DEFAULT_SOURCES[args.dataset]).resolve()
    args.output_dir = args.output_dir.resolve()
    if args.dataset in ("fever", "hotpotqa") and any(value is not None for value in
            (args.graph_type, args.node_num, args.seed, args.task_limit, args.model)):
        parser.error("QA uses the original registered team, generator, seed and test slice")
    args.graph_type = args.graph_type or "Random"
    args.node_num = 3 if args.node_num is None else args.node_num
    args.seed = 2000 if args.seed is None else args.seed
    if args.node_num < 1 or not 0 <= args.seed < 2**32 or (args.task_limit is not None and args.task_limit < 1):
        parser.error("positive node/task counts and a seed in [0, 2**32) are required")
    if (args.source_dir == args.output_dir or args.source_dir in args.output_dir.parents
            or args.output_dir in args.source_dir.parents):
        parser.error("use a separate output directory beside the source run")
    return args


def prepare_fold(args, directory):
    name = args.dataset
    source = directory / "benchmark_manifest.json"
    config = read(source)
    data = config["experiments"][name]
    root = directory / name
    snapshot_path = root / "snapshot.json"
    snapshot = read(snapshot_path)
    memory = (root / snapshot["memory_dir"]).resolve()
    if (root not in memory.parents or not memory.is_dir()
            or snapshot["config_digest"] != digest(config)
            or snapshot["support_ids"] != data["split"]["support"]):
        raise ValueError("the frozen support snapshot does not belong to the source experiment")

    checkpoint = root / "semantic_st/checkpoint.json"
    encoder = encoder_identity = None
    artifact_paths = []
    policy = {"rule": "untrained_empty_only"}
    if checkpoint.is_file():
        payload = validate_st_checkpoint(checkpoint)
        metadata = payload["training_metadata"]
        encoder = payload["feature_builder"]["encoder"]
        encoder_path = root / "frozen_semantic_identity.json"
        encoder_identity = read(encoder_path)
        artifact_paths.extend([checkpoint, encoder_path])
        if (metadata.get("dataset") != name or metadata.get("config_digest") != digest(config)
                or metadata.get("metric") != "success" or encoder["model"] != config["embedding_model"]
                or set(metadata["training_task_ids"]) != set(data["split"]["fit"] + data["split"]["dev"])
                or any(encoder_identity.get(k) != encoder[k] for k in ("model", "revision", "chunk_tokens"))):
            raise ValueError(f"expected the original {name} Semantic ST checkpoint and encoder identity")
        policy = st_policy_settings(payload, args.st_deletion_rule, name)
    else:
        from .interactive_empty_memory import validated_skip

        if name != "pddl" or not validated_skip(config, name, "semantic_st"):
            raise FileNotFoundError(f"trained Semantic ST checkpoint required: {checkpoint}")
        artifact_paths.append(checkpoint.with_name("training_status.json"))

    unseen = set(data.get("primary_test_ids", data["split"]["test"]))
    if (not unseen <= set(data["split"]["test"])
            or unseen & set(data["split"]["support"] + data["split"]["fit"] + data["split"]["dev"])):
        raise ValueError("unseen test tasks overlap the source support or training split")
    if name == "alfworld":
        by_path = {item["config"]["env_kwargs"]["gamefile"]: item
                   for item in data["tasks"] if item["id"] in unseen}
        registered = read(TASK_LIST)
        games = [row["gamefile"] for row in registered]
        if not games or len(games) != len(unseen) or set(games) != set(by_path):
            raise ValueError("the native task list and the registered valid_unseen games differ")
        tasks = [{**by_path[row["gamefile"]], "native_task": row} for row in registered]
        artifact_paths.extend([TASK_LIST, ENV_CONFIG, Path("tasks/envs/alfworld_env.py")])
    else:
        by_id = {item["id"]: item for item in data["tasks"]}
        tasks = [by_id[task_id] for task_id in data["split"]["test"]]
        artifact_paths.append(Path("tasks/envs/pddl_env/pddl_env.py"))
    if args.task_limit is not None:
        chosen = random.Random(args.seed).sample(range(len(tasks)), min(args.task_limit, len(tasks)))
        tasks = [tasks[i] for i in sorted(chosen)]
    for task in tasks:
        for path, expected in task["files"].items():
            if sha(path) != expected:
                raise ValueError(f"registered {name} game changed: {path}")

    host = {"graph_type": args.graph_type, "node_num": args.node_num,
        "successful_topk": config["successful_topk"], "failed_topk": 0, "insights_topk": config["insights_topk"]}
    manifest = {"schema": SCHEMA, "dataset": name, "task_ids": [task["id"] for task in tasks], "seed": args.seed,
        "endpoint": args.endpoint or config["endpoint"], "model": args.model or config["model"],
        "host": host, "episode_max_steps": config["max_steps"], "few_shots": config["few_shots"],
        "memory_dir": str(memory), "memory_mode": "shared_frozen_support",
        "checkpoint": str(checkpoint) if encoder else None, "embedding_model": config["embedding_model"],
        "encoder": encoder, "policy": policy,
        "source_sha256": {str(path): sha(path) for path in (source, snapshot_path, *artifact_paths,
            Path(__file__), Path(__file__).with_name("native_st_gate.py"))}}
    return tasks, manifest, snapshot, encoder_identity


class MatchedRetrieval:
    """Capture the host's pre-gate input or align it with the matched control."""

    def __init__(self, gate, task_id, manifest, output, reference=None):
        self.gate, self.task_id, self.seed = gate, task_id, manifest["seed"]
        self.reference, self.output, self.observed = reference, output, None

    def filter_retrieval(self, result, *, query_task, task_state):
        from .interactive_runtime import candidate_rows, retrieval_check

        if self.observed is not None or result[1]:
            raise ValueError("native ST comparison requires one retrieval with no failed trajectories")
        result = retrieval_check(self.gate.adapter, result, self.reference, query_task=query_task,
            task_state=task_state, root=self.output, task_id=self.task_id, seed=self.seed, drops=())
        self.observed = {"query": query_task, "state": task_state,
                         "candidates": candidate_rows(self.gate.adapter.adapt(result))}
        return self.gate.filter_retrieval(result, query_task=query_task, task_state=task_state)


def native_env(name, max_steps):
    from .interactive_envs import native_pddl_type, quiet_native_imports

    if name == "pddl":
        PDDLEnv = native_pddl_type(Path.cwd())

        class ScoredPDDL(PDDLEnv):
            def set_env(self, configs):
                self.close()
                self.last_obs = None
                return super().set_env(configs)

            def reset(self):
                self.executed_steps = 0
                return super().reset()

            def step(self, action):
                self.executed_steps += 1
                return super().step(action)

            def close(self):
                if getattr(self, "env", None) is not None:
                    self.env.close()
                    self.env = None

            def metrics(self):
                return {"success": float(self.won), "progress": float(self.reward),
                        "environment_done": bool(self.done), "steps": self.executed_steps}

        return ScoredPDDL({}, max_steps)

    import yaml
    quiet_native_imports()
    from tasks.envs.alfworld_env import AlfworldEnv

    class SuccessEnv(AlfworldEnv):
        def reset(self):
            self.close()
            self.won, self.executed_steps = False, 0
            return super().reset()

        def step(self, action):
            observation, reward, done = super().step(action)
            # The native step emits 1 only when TextWorld info['won'] is true.
            self.won = self.won or reward == 1
            self.executed_steps += 1
            return observation, reward, done

        def feedback(self):
            return float(self.won), self.won, ("You successfully finished this task!" if self.won else "You failed the task.")

        def close(self):
            if getattr(self, "env", None) is not None:
                self.env.close()
                self.env = None

        def metrics(self):
            return {"success": float(self.won), "environment_done": bool(self.done), "steps": self.executed_steps}

    return SuccessEnv(yaml.safe_load(ENV_CONFIG.read_text()), max_steps)


def run_episode(task, env, memory, client, gate, manifest, output, reference=None):
    import numpy as np
    from mas.reasoning import ReasoningIO
    from tasks.mas_workflow.macnet.graph_mas import MacNet
    from tasks.prompts import get_dataset_system_prompt, get_task_few_shots

    random.seed(manifest["seed"])
    np.random.seed(manifest["seed"])
    name = manifest["dataset"]
    task_config = dict(task["config"])
    if name == "alfworld":
        from tasks.envs.alfworld_env import get_env_name_from_gamefile

        row = task["native_task"]
        task_config.update(task=row["goal"], env_name=get_env_name_from_gamefile(row["gamefile"]))
    task_config["task_main"], task_config["task_description"] = env.set_env(task_config)
    task_config["few_shots"] = get_task_few_shots(name, task_config, manifest["few_shots"])

    mas = MacNet()
    mas.build_system(ReasoningIO(llm_model=client), memory, env, manifest["host"])
    instruction = get_dataset_system_prompt(name, task_config)
    for agent in mas.agents_team.values():
        agent.add_task_instruction(instruction)
    gate.set_exposure_agent_ids([*mas.agents_team, mas._decision_node.id])
    gate.begin_task(task["id"], task_config)
    hook = MatchedRetrieval(gate, task["id"], manifest, output, reference)
    memory.set_retrieval_gate(hook)
    try:
        reward, success = mas.schedule(task_config)
        if hook.observed is None:
            raise ValueError(f"native MacNet did not reach the retrieval hook: {task['id']}")
        return gate.end_task(reward, success, outcome_metadata=env.metrics()), hook.observed
    finally:
        memory.set_retrieval_gate(None)


def check_pair(task_id, baseline, learned):
    if (baseline["task_id"] != task_id or learned["task_id"] != task_id or baseline["dropped_count"]
            or not baseline["retrieval_fingerprint"]
            or baseline["retrieval_fingerprint"] != learned["retrieval_fingerprint"]):
        raise ValueError(f"invalid matched native retrieval: {task_id}")
    if not learned["dropped_count"] and baseline["outcome"] != learned["outcome"]:
        raise ValueError(f"native episodes with identical exposure diverged: {task_id}")


def read_pair(output, task, manifest):
    pair = read(output / "pairs" / (digest(task["id"]) + ".json"))
    if pair["manifest_digest"] != digest(manifest):
        raise ValueError(f"stale native pair: {task['id']}")
    baseline, learned = pair["always_use"], pair["semantic_st"]
    check_pair(task["id"], baseline, learned)
    return baseline, learned


def summarize_pairs(jobs):
    from .interactive_report import interval

    pairs, groups, policies = [], [], {}
    for output, tasks, manifest, _, _ in jobs:
        policies[output.name] = manifest["policy"]
        groups.extend(task["group"] for task in tasks)
        pairs.extend(read_pair(output, task, manifest) for task in tasks)
    metrics = {}
    for field in ("success", "progress") if jobs[0][2]["dataset"] == "pddl" else ("success",):
        baseline = [left["outcome"][field] for left, _ in pairs]
        learned = [right["outcome"][field] for _, right in pairs]
        effects = [right - left for left, right in zip(baseline, learned)]
        metrics[field] = {"always_use": statistics.mean(baseline), "semantic_st": statistics.mean(learned),
            "delta": statistics.mean(effects), "ci": interval(effects, groups=groups),
            "improved_tasks": sum(delta > 0 for delta in effects), "harmed_tasks": sum(delta < 0 for delta in effects)}
    drops = [right["dropped_count"] for _, right in pairs]
    return {"n": len(pairs), "metrics": metrics, "tasks_with_drop": sum(bool(n) for n in drops),
        "mean_drops": statistics.mean(drops), "fold_policies": policies,
        "untrained_empty_tasks": sum(right["mode"] == "untrained_empty" for _, right in pairs)}


def evaluate(output, tasks, manifest, snapshot, encoder_identity):
    from tempfile import TemporaryDirectory
    from .csm_st_worker import dedup_identity
    from .interactive_progress import show_progress
    from .interactive_runtime import clone_memory
    from .runtime_gate import GMemoryExposureGate
    from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat

    if files_identity(manifest["memory_dir"]) != snapshot["files_sha256"]:
        raise ValueError("the registered frozen G-Memory files changed")
    from .interactive_envs import quiet_native_imports
    quiet_native_imports()
    from mas.memory.mas_memory.GMemory import GMemory
    from mas.utils import EmbeddingFunc

    # Load and verify the recorded encoder before running any episodes.
    output.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        private = Path(stack.enter_context(TemporaryDirectory(prefix="native-memory-", dir=output))) / "g-memory"
        clone_memory(manifest["memory_dir"], private)
        client = SeededCachedChat(manifest["model"], output / "responses.sqlite", api_base=manifest["endpoint"],
                                  experiment_seed=manifest["seed"])
        stack.callback(client.close)
        memory = GMemory(namespace="g-memory", global_config={"working_dir": str(private.parent),
            "persist_dir": str(private), "read_only": True, "hop": 1},
            llm_model=client, embedding_func=EmbeddingFunc(manifest["embedding_model"]))
        env = native_env(manifest["dataset"], manifest["episode_max_steps"])
        stack.callback(env.close)
        baseline_gate = GMemoryExposureGate(mode="always_keep", memory_dir=private)
        learned_gate = None
        if manifest["checkpoint"]:
            learned_gate = load_semantic_st_gate(manifest["checkpoint"], memory_dir=private,
                semantic_cache_path=output / "semantic.sqlite", deletion_rule=manifest["policy"]["rule"])
            stack.callback(learned_gate.close)
            spec = {k: manifest["encoder"][k] for k in ("model", "revision", "chunk_tokens")}
            if dedup_identity(learned_gate.feature_builder.embedder, spec) != encoder_identity:
                raise ValueError("the cached semantic encoder differs from the original fitted run")
        initial_memory_size = memory.memory_size
        for i, task in enumerate(tasks, start=1):
            part = output / "pairs" / (digest(task["id"]) + ".json")
            if not part.exists():
                baseline, observed = run_episode(task, env, memory, client, baseline_gate, manifest, output)
                if learned_gate is None:
                    if baseline["retrieved_count"]:
                        raise ValueError(f"untrained fold retrieved candidates: {task['id']}")
                    learned = {**baseline, "mode": "untrained_empty"}
                else:
                    learned, _ = run_episode(task, env, memory, client, learned_gate, manifest, output, observed)
                if memory.memory_size != initial_memory_size:
                    raise ValueError("a native episode changed the frozen memory size")
                check_pair(task["id"], baseline, learned)
                save(part, {"manifest_digest": digest(manifest), "always_use": baseline, "semantic_st": learned})
            show_progress(f"原生 {manifest['dataset']} ST 对照", i, len(tasks), task["id"])


def interactive_jobs(args):
    from .run_interactive_gate_benchmark import dataset_jobs

    if args.dataset == "alfworld":
        sources = [(args.output_dir, args.source_dir)]
    else:
        config = read(args.source_dir / "benchmark_manifest.json")
        if Path(config["output_dir"]).resolve() != args.source_dir:
            raise ValueError("PDDL source path differs from the registered experiment")
        sources = []
        for label, expected in dataset_jobs(config, "pddl"):
            directory = Path(expected["output_dir"])
            if read(directory / "benchmark_manifest.json") != expected:
                raise ValueError(f"PDDL fold manifest differs from its parent: {directory}")
            sources.append((args.output_dir / label, directory))
    return [(output, *prepare_fold(args, directory)) for output, directory in sources]


def prepare_qa(args):
    from types import SimpleNamespace
    from .reevaluate_st_policy import prepare_qa as prepare_source

    identity = {}
    suite = SimpleNamespace(qa_root=args.source_dir, output_dir=args.output_dir, st_deletion_rule="calibrated")
    item = prepare_source(suite, args.dataset, identity)
    host = item["args"]
    host.endpoint = args.endpoint or host.endpoint
    policy = st_policy_settings(validate_st_checkpoint(host.checkpoint), args.st_deletion_rule, args.dataset)
    host.kappa, host.delta = policy["kappa"], policy["delta"]
    host.max_drops = -1 if policy["max_drops"] is None else policy["max_drops"]
    host.baseline_cache_seed_from = None
    host.output_dir = args.output_dir
    host.semantic_cache = args.output_dir / "semantic.sqlite"
    manifest = {"schema": SCHEMA, "dataset": args.dataset, "n": item["plan"]["test_tasks"],
        "endpoint": host.endpoint, "model": host.model, "seed": host.gate_evaluation_seed,
        "checkpoint": str(host.checkpoint), "policy": policy, "memory_mode": "shared_frozen_support",
        "source_sha256": identity}
    return item, manifest


def evaluate_qa(args, item, manifest):
    from .compare_gate_runs import compare
    from .interactive_progress import run_logged
    from .reevaluate_st_policy import private_memory

    host, adapter = item["args"], item["adapter"]
    host.memory_dir = private_memory(item["source_memory"], args.output_dir / "frozen_memory/g-memory")
    baseline = args.output_dir / "native_gmemory"
    learned = args.output_dir / "semantic_st"
    for mode, output in (("always_keep", baseline), ("learned", learned)):
        command = adapter.evaluation_command(host, mode=mode, output=output,
            resume=(output / "run_manifest.json").is_file())
        if not adapter.evaluation_complete(host, output, mode=mode, command=command):
            worker = command if mode == "always_keep" else [*command[:3], "causal_memory_control.st_policy_evaluate",
                "--dataset", args.dataset, "--st-deletion-rule", manifest["policy"]["rule"], *command[4:]]
            run_logged(worker, args.output_dir / "logs" / f"{mode}.log", cwd=Path.cwd())
        if not adapter.evaluation_complete(host, output, mode=mode, command=command):
            raise ValueError(f"incomplete {args.dataset}/{mode} evaluation")
    comparison = compare(baseline / "memory_gate.jsonl", learned / "memory_gate.jsonl", bootstrap_samples=2000)
    save(args.output_dir / "comparison.json", comparison)
    if not comparison["paired_control_valid"] or not comparison["policy_valid"]:
        raise ValueError("QA retrieval or no-drop audit failed; inspect comparison.json")
    metrics = {}
    columns = [("Accuracy" if args.dataset == "fever" else "Answer F1", "mean_reward", "reward")]
    if args.dataset == "hotpotqa":
        columns.append(("Answer EM", "completion_rate", "completion_rate"))
    for name, score, delta in columns:
        metrics[name] = {"always_use": comparison["baseline_" + score], "semantic_st": comparison["gate_" + score],
            "delta": comparison[delta + "_delta"], "ci": comparison[delta + "_delta_95ci"]}
    return {"n": comparison["paired_tasks"], "metrics": metrics, "tasks_with_drop": comparison["tasks_with_drop"],
            "policy": manifest["policy"]}


def write_report(args, result):
    result = {"schema": SCHEMA, "dataset": args.dataset, "memory_mode": "shared_frozen_support", **result}
    save(args.output_dir / "results.json", result)
    lines = [f"# {args.dataset} · G-Memory with Semantic ST", "",
        "| Metric | N | Always Use (%) | Semantic ST (%) | Delta (pp) | Paired 95% CI (pp) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for name, metric in result["metrics"].items():
        low, high = metric["ci"]
        lines.append(f"| {name} | {result['n']} | {100*metric['always_use']:.2f} | {100*metric['semantic_st']:.2f} | "
                     f"{100*metric['delta']:+.2f} | [{100*low:+.2f}, {100*high:+.2f}] |")
    lines += ["", f"Tasks with a drop: {result['tasks_with_drop']}/{result['n']}."]
    if result.get("untrained_empty_tasks"):
        lines.append(f"Tasks in untrained folds with no candidates: {result['untrained_empty_tasks']}.")
    text = "\n".join(lines) + "\n"
    (args.output_dir / "results.md").write_text(text, encoding="utf-8")
    print(text, end="")
    return result


def main(argv=None):
    from .resume_interactive_dataset import experiment_lock
    from .run_st_encoder_benchmark import offline_models

    args = parse_args(argv)
    output = args.output_dir
    if args.stage == "report":
        result = read(output / "results.json")
        if result.get("schema") != SCHEMA or result["dataset"] != args.dataset:
            raise ValueError("expected a report from the selected native ST experiment")
        print((output / "results.md").read_text(), end="")
        return result
    qa = args.dataset in ("fever", "hotpotqa")
    if qa:
        item, manifest = prepare_qa(args)
    else:
        jobs = interactive_jobs(args)
        manifests = {p.name: m for p, _, m, _, _ in jobs}
        ids = [task["id"] for _, tasks, _, _, _ in jobs for task in tasks]
        if not ids or len(ids) != len(set(ids)):
            raise ValueError("test tasks must appear in exactly one fold")
        manifest = {"schema": SCHEMA, "dataset": args.dataset, "n": len(ids), "folds": manifests}
    implementation = [Path(__file__), *[Path("causal_memory_control") / name for name in
        ("native_st_gate.py", "runtime_gate.py", "st_estimator.py", "semantic_features.py", "st_policy.py")],
        Path("mas/memory/mas_memory/GMemory.py"), *sorted(Path("tasks/mas_workflow/macnet").glob("*.py"))]
    if qa:
        implementation += [Path("causal_memory_control/st_policy_evaluate.py"),
                           Path(f"causal_memory_control/{args.dataset}_experiment.py")]
    manifest["implementation_sha256"] = {str(path): sha(path) for path in implementation}
    if args.stage == "plan":
        def compact(record):
            return {k: (len(v) if k in ("task_ids", "source_sha256") else v) for k, v in record.items()}

        plan = compact(manifest)
        if "folds" in plan:
            plan["folds"] = {name: compact(value) for name, value in plan["folds"].items()}
        print(json.dumps(plan, ensure_ascii=False, indent=2))
        return manifest
    output.parent.mkdir(parents=True, exist_ok=True)
    with experiment_lock(output), offline_models():
        if output.is_dir() and any(output.iterdir()) and not (output / "manifest.json").is_file():
            raise ValueError("a separate native experiment output directory is required")
        locked(output / "manifest.json", manifest)
        if qa:
            result = evaluate_qa(args, item, manifest)
        else:
            pending = [job for job in jobs if any(not (job[0] / "pairs" / (digest(task["id"]) + ".json")).is_file()
                                                   for task in job[1])]
            if pending:
                from .interactive_runtime import model_identity

                hosts = {(fold["endpoint"], fold["model"]) for _, _, fold, _, _ in jobs}
                if len(hosts) != 1:
                    raise ValueError("interactive test folds must use the same Ollama endpoint/model")
                endpoint, model = hosts.pop()
                locked(output / "generator.json", model_identity(endpoint, model))
                for job in pending:
                    evaluate(*job)
            result = summarize_pairs(jobs)
        return write_report(args, result)


if __name__ == "__main__":
    main()
