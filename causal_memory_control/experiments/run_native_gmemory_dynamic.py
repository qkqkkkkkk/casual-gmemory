"""Evaluate native G-Memory policies with MacNet or AutoGen on registered test streams."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, closing
import json
import os
from pathlib import Path
import random
import shutil
import statistics
import sys
from tempfile import TemporaryDirectory

from .. import dynamic_st_stream as stream
from .. import pddl_dynamic_st as pddl
from .. import run_dynamic_st_benchmark as benchmark
from ..interactive_data import digest, files_identity, locked, save, sha
from ..interactive_runtime import ACTION_OUTPUT_INSTRUCTION, clone_memory, model_identity
from ..resume_pddl_dynamic_st_only import registered_run, verify_runtime
from ..run_pddl_dynamic_st import offline_models, output_lock


ARM = "native_gmemory"
POLICIES = ("always_use", ARM, "dynamic_st")
DEFAULT_DATASETS = "pddl,alfworld,hotpotqa,fever"
METRICS = {"pddl": ("Progress", "Success"), **stream.METRICS}
ST_RULE = {"pddl": "calibrated", "alfworld": "calibrated", "hotpotqa": "negative_unlimited",
           "fever": "calibrated", "2wiki": "negative_unlimited"}
# These runners use the same episode and commit format for an identical policy.
MACNET_PROJECTION_SHA256 = "4ef20f69508f129a6b40cc77925d00d183405725307a5be9927814006869eb3b"
PREVIOUS_RUNNER_SHA256 = "bea5eb3c41abac19e0cab79a5de8e397ed119c4e7c5966af0e6c9ef6a00a7a9d"
ORIGINAL_POLICY_RUNNER_SHA256 = "4be01023af5b7e52ddc3d4e0d95dfc9a5950513108866bfd75da0b7362170bda"
RESULTS = Path("causal_memory_control/results")
DEFAULT_QA_SOURCE = RESULTS / "dynamic_st_three_full_v1"
DEFAULT_PDDL_SOURCE = RESULTS / "pddl_dynamic_st_gpu2_expert_v1"


def registered_stream(spec, manifest, initial, model, *, fold=None):
    ids = spec["split"]["test"]
    if not ids or len(ids) != len(set(ids)):
        raise ValueError(f"empty or duplicate test IDs in {manifest}")
    return {"method": ARM, "fold": fold,
        "source_manifest": str(manifest), "source_manifest_sha256": sha(manifest),
        "initial_memory": str(initial), "initial_memory_sha256": files_identity(initial),
        "model_identity": model, "runner_sha256": sha(__file__),
        "spec": {**spec, "host": {**spec["host"], "use_projector": True}}}


def qa_stream(source, output, dataset, *, judge_smoke=False):
    manifest = source / "manifest.json"
    spec = stream.read(manifest)
    if spec["schema"] != benchmark.SCHEMA or spec["dataset"] != dataset or Path(spec["repo"]) != benchmark.ROOT:
        raise ValueError(f"use the registered {dataset} checkout and result directory")
    benchmark.separate(output, Path(spec["source_memory"]))
    current = benchmark.implementation_identity(dataset)
    # The 2Wiki flag only changes snapshot creation when --ordered-2wiki is set.
    # This reader reuses the sealed HotpotQA snapshot, never rebuilding it.
    builder = "causal_diagnostic/hotpotqa_oracle_recipient/build_snapshot.py"
    if (dataset == "hotpotqa"
            and spec["implementation_sha256"].get(builder) == "12d83111ad038ecd0eca98694266479a1478a8fc96be9a3a8a939e97f7e61970"
            and current.get(builder) == "e49842a888e3648cba0a8c99e32ee65f9fd62830e527181fdf5cbcbec479eeff"):
        current[builder] = spec["implementation_sha256"][builder]
    if dataset == "2wiki" and judge_smoke:
        from .judge_smoke import verify_2wiki_source

        verify_2wiki_source(spec["implementation_sha256"], current)
        current = spec["implementation_sha256"]
    benchmark.registered_spec(manifest, {**spec, "implementation_sha256": current})
    if dataset == "alfworld":
        test_files = {benchmark.ROOT / path: checksum for task_id in spec["split"]["test"]
                      for path, checksum in spec["tasks"][task_id]["files"].items()}
    else:
        test_files = {Path(spec["data"]): spec["source_sha256"][spec["data"]]}
    for path, checksum in test_files.items():
        if sha(path) != checksum:
            raise ValueError(f"registered test data changed: {path}")
    initial = benchmark.initial_memory(source, spec, create=False)
    return registered_stream(spec, manifest, initial, stream.read(source / "model_identity.json"))


def pddl_streams(source):
    _, manifest = registered_run(source)
    configs = manifest["configs"]
    verify_runtime(configs)
    seen = set()
    for config in configs:
        ids = config["order"]["test"]
        if set(ids) != set(config["split"]["test"]) or seen.intersection(ids):
            raise ValueError("PDDL folds must use their registered, disjoint test orders")
        seen.update(ids)
        task_by_id = {task["id"]: task for task in config["tasks"]}
        spec = {key: config[key] for key in ("repo", "model", "endpoint", "embedding_model", "max_steps", "few_shots",
                                           "temperature", "order_seed", "evaluation_seed")}
        spec.update(dataset="pddl", tasks={key: task_by_id[key] for key in ids}, split={"test": ids},
                    commit_every=1, support_records=len(config["split"]["support"]), gpu=None,
                    host={"graph_type": "Chain", "node_num": 3, "use_critic": False, "failed_topk": 0,
                          "successful_topk": config["successful_topk"], "insights_topk": config["insights_topk"],
                          "threshold": 0.})
        yield registered_stream(spec, Path(config["output_dir"]) / "manifest.json", pddl.initial_memory(config),
                                manifest["model_identity"], fold=config["fold"])


def configure_policy(registered, mas_type, policy, st_rule, *, legacy=False):
    if legacy:
        return registered

    spec = registered["spec"]
    result = {**registered, "method": policy, "mas_type": mas_type,
              "spec": {**spec, "host": {**spec["host"], "use_projector": policy == ARM}}}
    workflow = benchmark.ROOT / "tasks/mas_workflow"
    files = [*(workflow / mas_type).glob("*.py"), workflow / "format.py", workflow / "__init__.py"]
    result["workflow_sha256"] = {str(path.relative_to(workflow)): sha(path) for path in sorted(files)}
    if policy == "dynamic_st":
        from ..native_st_gate import st_policy_settings

        dataset = spec["dataset"]
        source = Path(registered["source_manifest"])
        checkpoint = source.parent / "dynamic_st/checkpoint.json"
        payload = benchmark.checkpoint_payload(checkpoint)
        metadata = payload["training_metadata"]
        digest_key = "config_digest" if dataset == "pddl" else "spec_digest"
        if (metadata[digest_key] != digest(stream.read(source))
                or metadata["dataset"] != dataset or metadata["memory_mode"] != "dynamic"
                or set(metadata["test_task_ids"]) != set(spec["split"]["test"])):
            raise ValueError(f"Dynamic ST checkpoint does not belong to the registered {dataset} stream")
        rule = st_rule or ST_RULE[dataset]
        settings = ({"rule": rule, "kappa": 0., "delta": 0., "max_drops": None}
                    if rule == "negative_unlimited" else st_policy_settings(payload, rule, dataset))
        result["st"] = {**settings, "checkpoint": str(checkpoint), "sha256": sha(checkpoint),
                        "encoder_identity": metadata["encoder_identity"]}
    return result


def registered_output(root, run):
    """Reuse unchanged arms, and give a different ST rule its own state."""
    manifest = root / "manifest.json"
    if manifest.is_file():
        previous = stream.read(manifest)
        if "st" in run and previous.get("st", {}).get("rule") != run["st"]["rule"]:
            root = root.with_name(f"{root.name}_{run['st']['rule']}")
            manifest = root / "manifest.json"
            previous = stream.read(manifest) if manifest.is_file() else {}
        checksum = previous.get("runner_sha256")
        if checksum in (MACNET_PROJECTION_SHA256, PREVIOUS_RUNNER_SHA256, ORIGINAL_POLICY_RUNNER_SHA256):
            compatible = {**run, "runner_sha256": checksum}
            if previous == compatible:
                run = compatible
    return root, run


def episode(spec, mas_type, task, memory, client, seed, gate, *, module=None, log_policy_scores=False):
    import numpy as np
    from mas.reasoning import ReasoningIO
    from tasks.mas_workflow import get_mas
    from tasks.prompts import get_dataset_system_prompt, get_task_few_shots
    from ..interactive_envs import Episode
    from ..interactive_runtime import configure_action_nodes
    from ..task_state import reset_task_execution_state

    random.seed(seed)
    np.random.seed(seed)
    dataset, task_id = spec["dataset"], str(task["id"])
    if dataset == "pddl":
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    client.experiment_seed = seed
    memory.insights_cache = []
    memory.current_task_context = None
    with ExitStack() as stack:
        if module:
            env = (module.OfflineFeverEnv if dataset == "fever" else module.OfflineHotpotQAEnv)()
            env.set_env(task)
            task_config = task
            initial = digest([task_id, task["task_main"], task["task_description"]])
            instruction = module.FEVER_SYSTEM_PROMPT if dataset == "fever" else module.HOTPOTQA_SYSTEM_PROMPT
        else:
            env = stack.enter_context(closing(Episode(task, spec["repo"], spec["max_steps"])))
            task_config = {**task["config"], "task_main": env.task_main, "task_description": env.task_description,
                           "few_shots": get_task_few_shots(dataset, task["config"], spec["few_shots"])}
            initial = env.initial_fingerprint
            instruction = get_dataset_system_prompt(dataset, task["config"])

        mas = get_mas(mas_type)
        mas.build_system(ReasoningIO(llm_model=client), memory, env, spec["host"])
        recipients = list(mas.agents_team)
        if mas_type == "macnet":
            reset_task_execution_state(mas)
            recipients.append(mas._decision_node.id)
            if module:
                sampling = module.configure_fever_sampling if dataset == "fever" else module.configure_hotpotqa_sampling
                sampling(mas, spec["temperature"])
                for agent in (*mas.agents_team.values(), mas._decision_node._agent):
                    agent.add_task_instruction(instruction)
            else:
                configure_action_nodes(mas, instruction, spec["temperature"])
        else:
            mas.reasoning_config.temperature = spec["temperature"]
            if module:
                mas.reasoning_config.stop_strs = None
            else:
                instruction += "\n" + ACTION_OUTPUT_INSTRUCTION
            for agent in mas.agents_team.values():
                agent.add_task_instruction(instruction)
        if module:
            module.seed_everything((seed + int(task_id)) % 2**32)
        if gate is not None:
            gate.set_exposure_agent_ids(recipients)
            gate.begin_task(task_id, task_config)
            memory.set_retrieval_gate(gate)
        try:
            reward, success = mas.schedule(task_config)
        finally:
            memory.set_retrieval_gate(None)

        if dataset == "pddl":
            measured = env.result()
            if reward != measured["success"] or bool(success) != measured["won"]:
                raise ValueError("native MAS changed the registered PDDL success metric")
            outcome = {"Progress": measured["progress"], "Success": measured["success"],
                       "steps": measured["steps"], "invalid_actions": measured["invalid_actions"]}
        elif dataset == "alfworld":
            outcome = {"Success": float(env.won), "steps": env.steps, "invalid_actions": env.invalid_actions}
        elif dataset == "fever":
            outcome = {"Accuracy": float(success), "prediction": env.last_prediction}
        else:
            outcome = {"Answer F1": float(reward), "Answer EM": float(success), "prediction": env.last_prediction}
        row = {"task_id": task_id, "initial_fingerprint": initial, "outcome": outcome}
        if gate is not None:
            decisions = gate.end_task(reward, success, outcome_metadata=outcome)["decisions"]
            row["decisions"] = [{key: d[key] for key in ("memory_id", "memory_type", "retrieval_rank", "reason",
                                                        "upper_utility_bound")} |
                {"action": d["action"].upper(),
                 "predicted_u": d["prediction"]["utility"] if d["prediction"]["calibrated"] else None,
                 "uncertainty": d["prediction"]["uncertainty"] if d["prediction"]["calibrated"] else None}
                for d in decisions]
            if log_policy_scores:
                for recorded, decision in zip(row["decisions"], decisions, strict=True):
                    if decision.get("policy_scores"):
                        recorded["policy_scores"] = decision["policy_scores"]
        return row


def batch_worker(path):
    request = stream.read(path)
    manifest_path, pending = Path(request["manifest"]), path.parent
    registered = stream.read(manifest_path)
    if digest(registered) != request["identity"]:
        raise ValueError("native evaluation manifest changed")
    spec = registered["spec"]
    if spec["gpu"] is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if spec["gpu"] == "cpu" else spec["gpu"]
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")

    from ..interactive_envs import quiet_native_imports
    quiet_native_imports()
    from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat
    from mas.memory.mas_memory.GMemory import GMemory
    from mas.utils import EmbeddingFunc
    from ..gmemory_adapter import GMemoryRetrievalAdapter
    from ..insight_metadata import load_insight_catalog
    from ..interactive_progress import show_progress

    dataset, seed = spec["dataset"], spec["evaluation_seed"]
    policy, mas_type = registered["method"], registered.get("mas_type", "macnet")
    progress_name = f"{mas_type}/{policy}" if "mas_type" in registered else policy
    if dataset == "pddl":
        module = None
        tasks = [spec["tasks"][key] for key in request["ids"]]
    else:
        module, tasks = stream.batch_tasks(spec, request["ids"])
    if [str(task["id"]) for task in tasks] != request["ids"]:
        raise ValueError("native worker task order changed")

    projections = []
    retrievals = []
    exposure = registered.get("exposure_policy")

    class ProjectedMemory(GMemory):
        def apply_retrieval_gate(self, result, **context):
            filtered = super().apply_retrieval_gate(result, **context)
            if exposure is not None:
                if result[1] or filtered[1]:
                    raise ValueError("exposure-policy accounting requires failed_topk=0")
                retrievals.append((len(result[0]), len(result[2]), len(filtered[0]), len(filtered[2])))
            return filtered

        def project_insights(self, raw_insights, role=None, task_traj=None):
            projected = super().project_insights(raw_insights, role, task_traj)
            projections.append({"role": role, "retrieved": len(raw_insights),
                                "injected": min(len(projected), spec["host"]["insights_topk"])})
            return projected

    class TrackedChat(SeededCachedChat):
        branch_errors = 0
        last_branch_error = None

        def __call__(self, *args, **kwargs):
            try:
                answer = super().__call__(*args, **kwargs)
                if not answer.strip():
                    raise ValueError("empty model answer")
                return answer
            except Exception as exc:
                self.branch_errors += 1
                self.last_branch_error = exc
                raise

    rows = []
    cache = manifest_path.parent / "responses.sqlite"
    with ExitStack() as stack:
        client = stack.enter_context(closing(TrackedChat(spec["model"], cache, api_base=request["endpoint"],
                                                         experiment_seed=seed)))
        gate = None
        if policy == "dynamic_st":
            from ..csm_st_worker import dedup_identity
            from ..reevaluate_dynamic_st import load_gate

            st = registered["st"]
            checkpoint = Path(st["checkpoint"])
            if sha(checkpoint) != st["sha256"]:
                raise ValueError("Dynamic ST checkpoint changed")
            gate = stack.enter_context(closing(load_gate(checkpoint, manifest_path.parent / "semantic.sqlite",
                                                          st["rule"], dataset)))
            expected = st["encoder_identity"]
            settings = {key: expected[key] for key in ("model", "revision", "chunk_tokens")}
            if dedup_identity(gate.feature_builder.embedder, settings) != expected:
                raise ValueError("deployment encoder differs from the Dynamic ST training encoder")
        embedding = EmbeddingFunc(spec["embedding_model"])
        if exposure is not None and gate is None:
            from .exposure_baselines import BASELINES, BaselineGate

            if policy in BASELINES:
                gate = BaselineGate(policy, exposure, client, embedding)
        path_memory = pending / policy / "g-memory"
        memory = ProjectedMemory(namespace="g-memory", global_config={"working_dir": str(path_memory.parent),
            "persist_dir": str(path_memory), "read_only": False, "hop": 1}, llm_model=client,
            embedding_func=embedding)
        if memory.memory_size != spec["support_records"] + request["start"]:
            raise ValueError("native library size does not match the committed task prefix")
        for index, task in enumerate(tasks, start=request["start"]):
            projections.clear()
            retrievals.clear()
            before, errors = memory.memory_size, client.branch_errors
            if gate is not None:
                gate.adapter = GMemoryRetrievalAdapter(insight_catalog=load_insight_catalog(path_memory))
            row = episode(spec, mas_type, task, memory, client, seed, gate, module=module,
                          log_policy_scores=exposure is not None)
            if client.branch_errors != errors:
                raise RuntimeError(f"an LLM request failed during {dataset}/{task['id']}") from client.last_branch_error
            if memory.memory_size != before + 1 or bool(projections) != (policy == ARM):
                raise ValueError("unexpected role projection or memory update during evaluation")
            if exposure is not None:
                (retrieved_traj, retrieved_insights, kept_traj, kept_insights), = retrievals
                recipients = 2 if mas_type == "autogen" else spec["host"]["node_num"] + 1
                injected_insights = kept_insights * recipients
                if policy == ARM:
                    expected_roles = 2 if mas_type == "autogen" else 1
                    if len(projections) != expected_roles:
                        raise ValueError("unexpected role projection count")
                    slots = [min(kept_insights, p["injected"]) for p in projections]
                    injected_insights = sum(slots) if mas_type == "autogen" else slots[0] * recipients
                row["exposures"] = {"scheduled": recipients * (retrieved_traj + retrieved_insights),
                                    "delivered": recipients * kept_traj + injected_insights}
                if policy == "random_matched":
                    reference = exposure["reference"][row["task_id"]]
                    if reference["initial_fingerprint"] != row["initial_fingerprint"]:
                        raise ValueError("matched MemU and Random start from different task states")
                    row["requested_drops"] = reference["drops"]
            row.update(projections=list(projections), memory_records_before=before, memory_records_after=memory.memory_size)
            rows.append(row)
            show_progress(f"{dataset} {progress_name}", index + 1, request["total"], str(task["id"]))
    save(pending / "rows.json", rows)


def evaluate(root, registered, endpoint, *, execute):
    from ..interactive_progress import run_logged

    spec = registered["spec"]
    policy = registered["method"]
    ids = spec["split"]["test"]
    path, identity = root / "evaluate", digest(registered)
    initial = Path(registered["initial_memory"])
    initial_hashes = {policy: registered["initial_memory_sha256"]}
    rows, batches, previous = stream.read_batches(path, ids, identity, initial_hashes, (policy,))
    if execute and len(rows) < len(ids):
        if model_identity(endpoint, spec["model"]) != registered["model_identity"]:
            raise ValueError(f"{endpoint} serves a different Ollama model or template for {spec['dataset']}")
        path.mkdir(exist_ok=True)
        os.environ["PYTHONHASHSEED"] = str(spec["order_seed"])
        for start in range(len(rows), len(ids), spec["commit_every"]):
            part = ids[start:start + spec["commit_every"]]
            with TemporaryDirectory(prefix=".pending-", dir=path) as directory:
                pending = Path(directory)
                memory = pending / policy / "g-memory"
                clone_memory(batches[-1] / policy / "g-memory" if batches else initial, memory)
                request = pending / "request.json"
                save(request, {"manifest": str(root / "manifest.json"), "identity": identity,
                    "ids": part, "start": start, "total": len(ids), "endpoint": endpoint})
                command = [sys.executable, "-u", "-m", "causal_memory_control.experiments.run_native_gmemory_dynamic",
                           "--worker-request", str(request)]
                run_logged(command, root / "evaluate.log", cwd=spec["repo"])
                completed = stream.read(pending / "rows.json")
                if [row["task_id"] for row in completed] != part:
                    raise ValueError("native worker omitted or reordered a test task")
                stable = memory.with_name("stable")
                clone_memory(memory, stable)
                shutil.rmtree(memory)
                stable.rename(memory)
                hashes = {policy: files_identity(memory)}
                if not hashes[policy]:
                    raise ValueError("empty native evaluation memory checkpoint")
                save(pending / "commit.json", {"identity": identity, "parent_memory_sha256": previous,
                    "memory_sha256": hashes, "rows_sha256": sha(pending / "rows.json"), "rollout_endpoint": endpoint})
                target = path / f"batch-{start + len(part):06d}"
                pending.rename(target)
                previous = hashes
                batches.append(target)
        for batch in batches[:-1]:
            old = batch / policy
            if old.is_dir():
                shutil.rmtree(old)
        rows = stream.read_batches(path, ids, identity, initial_hashes, (policy,))[0]
    if len(rows) != len(ids):
        raise ValueError(f"{spec['dataset']} evaluation incomplete: {len(rows)}/{len(ids)}")
    return rows


def report(output, results):
    summary = {"method": ARM, "datasets": {}}
    lines = ["# Dynamic G-Memory with Role Projection", "",
             "| Dataset | Test tasks | Metric | Score (%) |", "| --- | ---: | --- | ---: |"]
    for dataset, rows in results.items():
        metrics = {metric: statistics.mean(stream.score(r, metric) for r in rows) for metric in METRICS[dataset]}
        summary["datasets"][dataset] = {"n": len(rows), "metrics": metrics,
            "test_task_order": [row["task_id"] for row in rows],
            "projection_invocations": sum(len(row["projections"]) for row in rows),
            "tasks_with_projected_insights": sum(any(p["injected"] for p in row["projections"]) for row in rows)}
        for metric, value in metrics.items():
            lines.append(f"| {dataset} | {len(rows)} | {metric} | {100 * value:.2f} |")
    save(output / "results.json", summary)
    table = "\n".join([*lines, ""])
    (output / "results.md").write_text(table)
    print(table, flush=True)
    return summary


def report_comparison(output, mas_type, results, rules):
    summary = {"mas_type": mas_type, "st_training_mas_type": "macnet", "datasets": {}}
    lines = [f"# Dynamic G-Memory with {mas_type}", "",
             "Dynamic ST uses checkpoints trained with MacNet.", "",
             "| Dataset | Test tasks | Metric | Always Use (%) | Native Role Projection (%) | Dynamic ST (%) |",
             "| --- | ---: | --- | ---: | ---: | ---: |"]
    for dataset, by_policy in results.items():
        baseline = by_policy["always_use"]
        order = [(r["task_id"], r["initial_fingerprint"]) for r in baseline]
        policies = {}
        for policy, rows in by_policy.items():
            if [(r["task_id"], r["initial_fingerprint"]) for r in rows] != order:
                raise ValueError(f"{dataset}/{policy} test order or initial environment differs from Always Use")
            values = {metric: statistics.mean(stream.score(r, metric) for r in rows) for metric in METRICS[dataset]}
            scored = [d for row in rows for d in row.get("decisions", ()) if d["predicted_u"] is not None]
            policies[policy] = {"metrics": values,
                "delta_pp": {metric: 100 * (value - policies["always_use"]["metrics"][metric])
                             if policy != "always_use" else 0. for metric, value in values.items()},
                "tasks_with_drop": sum(any(d["action"] == "DROP" for d in row.get("decisions", ())) for row in rows),
                "total_drops": sum(d["action"] == "DROP" for d in scored), "candidates_scored": len(scored),
                "projection_invocations": sum(len(r["projections"]) for r in rows)}
        summary["datasets"][dataset] = {"n": len(order), "test_task_order": [task_id for task_id, _ in order],
                                        "st_rule": rules[dataset], "policies": policies}
        for metric in METRICS[dataset]:
            scores = " | ".join(f"{100 * policies[arm]['metrics'][metric]:.2f}" for arm in POLICIES)
            lines.append(f"| {dataset} | {len(order)} | {metric} | {scores} |")
    save(output / "results.json", summary)
    table = "\n".join([*lines, ""])
    (output / "results.md").write_text(table)
    print(table, flush=True)
    return summary


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--worker-request":
        offline_models()
        return batch_worker(Path(argv[1]))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--datasets", default=DEFAULT_DATASETS)
    parser.add_argument("--dynamic-source", type=Path, default=DEFAULT_QA_SOURCE)
    parser.add_argument("--pddl-source", type=Path, default=DEFAULT_PDDL_SOURCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--mas-type", choices=("macnet", "autogen"),
                        help="Compare Always Use, native role projection and trained ST with this workflow")
    parser.add_argument("--st-rule", choices=("calibrated", "positive_unlimited", "negative_unlimited"),
                        help="Override the previous deployment rule for each dataset's Dynamic ST checkpoint")
    parser.add_argument("--endpoint", help="Use an identical Ollama model replica for all selected datasets")
    parser.add_argument("--stage", choices=("plan", "all", "report"), default="all")
    args = parser.parse_args(argv)
    datasets = tuple(dict.fromkeys(args.datasets.split(",")))
    if set(datasets) - METRICS.keys():
        parser.error("--datasets accepts pddl,alfworld,hotpotqa,fever,2wiki")
    if args.st_rule and args.mas_type is None:
        parser.error("--st-rule requires --mas-type")
    legacy = args.mas_type is None
    policies = (ARM,) if legacy else POLICIES
    output, qa_source, pddl_source = (p.resolve() for p in (args.output_dir, args.dynamic_source, args.pddl_source))
    benchmark.separate(output, qa_source, pddl_source)
    if not legacy:
        output /= args.mas_type
    prepared = {name: list(pddl_streams(pddl_source)) if name == "pddl"
                else [qa_stream(qa_source / name, output, name)] for name in datasets}
    jobs = {}
    for name, runs in prepared.items():
        jobs[name] = {policy: [] for policy in policies}
        for policy in policies:
            for run in runs:
                root = output / name
                if run["fold"] is not None:
                    root /= f"fold_{run['fold']:02d}"
                if not legacy:
                    root /= policy
                configured = configure_policy(run, args.mas_type, policy, args.st_rule, legacy=legacy)
                jobs[name][policy].append(registered_output(root, configured))
    rules = {name: args.st_rule or ST_RULE[name] for name in datasets}
    if args.stage == "plan":
        plan = {name: {"test_tasks": sum(len(run["spec"]["split"]["test"]) for run in runs),
                       "endpoints": list(dict.fromkeys(args.endpoint or run["spec"]["endpoint"] for run in runs))}
                for name, runs in prepared.items()}
        if not legacy:
            for name, entry in plan.items():
                entry.update(episodes=len(policies) * entry["test_tasks"], st_rule=rules[name])
        details = {"method": ARM} if legacy else {"mas_type": args.mas_type, "policies": policies}
        print(json.dumps({**details, "datasets": plan}, indent=2), flush=True)
        return plan

    offline_models()
    results = {}
    execute = args.stage == "all"
    with output_lock(output):
        for name, by_policy in jobs.items():
            results[name] = {}
            for policy, runs in by_policy.items():
                rows = results[name][policy] = []
                for root, run in runs:
                    locked(root / "manifest.json", run)
                    rows.extend(evaluate(root, run, args.endpoint or run["spec"]["endpoint"], execute=execute))
        if legacy:
            return report(output, {name: by_policy[ARM] for name, by_policy in results.items()})
        return report_comparison(output, args.mas_type, results, rules)


if __name__ == "__main__":
    main()
