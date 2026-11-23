"""Compare two independently updating native G-Memory libraries with and without ST."""

from __future__ import annotations

import argparse
from contextlib import closing, ExitStack
import importlib
import json
from pathlib import Path
import shutil
import sqlite3
import statistics
import sys
from tempfile import TemporaryDirectory

from . import run_native_st_benchmark as frozen
from .interactive_data import digest, files_identity, locked, save, sha


SCHEMA = "online-gmemory-semantic-st-pair-v1"
ARMS = ("always_use", "semantic_st")
QA = ("fever", "hotpotqa")
METRICS = {"fever": ("Accuracy",), "hotpotqa": ("Answer F1", "Answer EM"),
           "pddl": ("Success", "Progress"), "alfworld": ("Success",)}


def active_arms(spec):
    return ARMS if spec["checkpoint"] else ARMS[:1]


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False, allow_abbrev=False)
    parser.add_argument("--initial-memory", choices=("support", "empty"), default="support",
                        help="Initial state of both independent libraries (default: support)")
    parser.add_argument("--commit-every", type=int, default=25,
                        help="Number of tasks per committed pair of library snapshots (default: 25)")
    parser.add_argument("--task-limit", type=int,
                        help="Pilot only. First N registered QA tasks or N tasks per interactive stream.")
    if "--help" in argv or "-h" in argv:
        parser.print_help()
    options, remaining = parser.parse_known_args(argv)
    args = frozen.parse_args(remaining)
    if options.commit_every < 1 or (options.task_limit is not None and options.task_limit < 1):
        parser.error("--commit-every and --task-limit must be positive")
    vars(args).update(vars(options))
    return args


def prepare_jobs(args):
    from .st_policy import validate_st_checkpoint

    name = args.dataset
    if name in QA:
        item, spec = frozen.prepare_qa(args)
        source = item["source_memory"]
        host = item["args"]
        snapshot = frozen.read(source / "causal_snapshot_manifest.json")
        ids = snapshot["evaluation_ids"][host.training_claims:host.evaluation_count]
        if len(ids) != spec["n"]:
            raise ValueError("the online QA slice differs from the registered test tasks")
        ids = ids[:args.task_limit]
        spec["n"] = len(ids)
        payload = validate_st_checkpoint(host.checkpoint)
        spec.update(memory_dir=str(source), embedding_model=host.embedding_model,
            encoder=payload["feature_builder"].get("encoder"), data=str(host.data.resolve()),
            temperature=host.temperature,
            host={k: getattr(host, k) for k in ("graph_type", "node_num", "successful_topk", "failed_topk",
                                               "insights_topk", "threshold")} | {"use_critic": False})
        spec["source_sha256"][spec["data"]] = sha(spec["data"])
        tasks = [{"id": int(t), "group": int(t)} for t in ids]
        jobs = [(args.output_dir / "stream", tasks, spec, None)]
    else:
        jobs = []
        for path, tasks, spec, snapshot, encoder_identity in frozen.interactive_jobs(args):
            if args.initial_memory == "support" and files_identity(spec["memory_dir"]) != snapshot["files_sha256"]:
                raise ValueError(f"registered support library changed: {spec['memory_dir']}")
            jobs.append((args.output_dir / "stream" if name == "alfworld" else path, tasks, spec, encoder_identity))
    ids = [task["id"] for _, tasks, _, _ in jobs for task in tasks]
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("the online task order must contain each evaluation ID exactly once")
    for path, tasks, spec, identity in jobs:
        spec.update(schema=SCHEMA, initial_memory=args.initial_memory, memory_mode="independent_online",
            task_ids=[t["id"] for t in tasks], encoder_identity=identity,
            initial_library_sha256=files_identity(spec["memory_dir"]) if args.initial_memory == "support" else {})
    code_paths = [Path(__file__), Path(frozen.__file__), Path("mas/memory/mas_memory/GMemory.py"),
        Path("mas/memory/mas_memory/memory_base.py"), *sorted(Path("tasks/mas_workflow/macnet").glob("*.py"))]
    code_paths.extend(Path("causal_memory_control") / file_name for file_name in (
        "native_st_gate.py", "runtime_gate.py", "semantic_features.py", "st_estimator.py", "st_policy.py"))
    manifest = {"schema": SCHEMA, "dataset": name, "n": len(ids), "initial_memory": args.initial_memory,
        "commit_every": args.commit_every, "streams": {p.name: spec for p, _, spec, _ in jobs},
        "implementation_sha256": {str(path): sha(path) for path in code_paths}}
    return jobs, manifest


def qa_tasks(spec, batch):
    name = spec["dataset"]
    module = importlib.import_module(f"causal_memory_control.{name}_experiment")
    load = module.load_binary_fever if name == "fever" else module.load_hotpotqa
    raw = module.resolve_registered_examples(load(Path(spec["data"])), [t["id"] for t in batch])
    return module, [module.prepare_example(example) for example in raw]


def run_qa_episode(task, module, env, memory, client, gate, spec, output, reference):
    from mas.reasoning import ReasoningIO
    from tasks.mas_workflow.macnet.graph_mas import MacNet

    name = spec["dataset"]
    module.seed_everything(spec["seed"])
    env.set_env(task)
    mas = MacNet()
    mas.build_system(ReasoningIO(llm_model=client), memory, env, spec["host"])
    if name == "fever":
        module.configure_fever_sampling(mas, spec["temperature"])
        instruction = module.FEVER_SYSTEM_PROMPT
    else:
        module.configure_hotpotqa_sampling(mas, spec["temperature"])
        instruction = module.HOTPOTQA_SYSTEM_PROMPT
    for agent in (*mas.agents_team.values(), mas._decision_node._agent):
        agent.add_task_instruction(instruction)
    module.seed_everything((spec["seed"] + task["id"]) % (2**32))
    gate.set_exposure_agent_ids([*mas.agents_team, mas._decision_node.id])
    gate.begin_task(task["id"], task)
    hook = frozen.MatchedRetrieval(gate, task["id"], spec, output, reference)
    memory.set_retrieval_gate(hook)
    try:
        reward, success = mas.schedule(task)
        if hook.observed is None:
            raise ValueError(f"QA task did not reach the native retrieval hook: {task['id']}")
        outcome = ({"Accuracy": float(success)} if name == "fever" else
                   {"Answer F1": float(reward), "Answer EM": float(success)})
        outcome["prediction"] = env.last_prediction
        return gate.end_task(reward, success, outcome_metadata=outcome), hook.observed
    finally:
        memory.set_retrieval_gate(None)


def worker(request_path):
    """Own both mutable Chroma instances until the subprocess exits."""
    from .interactive_envs import quiet_native_imports
    quiet_native_imports()
    from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat
    from mas.memory.mas_memory.GMemory import GMemory
    from mas.utils import EmbeddingFunc
    from .csm_st_worker import dedup_identity
    from .gmemory_adapter import GMemoryRetrievalAdapter
    from .insight_metadata import load_insight_catalog
    from .interactive_progress import show_progress
    from .native_st_gate import load_semantic_st_gate
    from .runtime_gate import GMemoryExposureGate

    request = frozen.read(request_path)
    pending, output, spec = request_path.parent, Path(request["stream"]), request["spec"]
    dataset, batch = spec["dataset"], request["batch"]
    module, prepared = qa_tasks(spec, batch) if dataset in QA else (None, batch)
    pairs = []
    with ExitStack() as stack:
        client = SeededCachedChat(spec["model"], output / "responses.sqlite", api_base=spec["endpoint"],
                                 experiment_seed=spec["seed"])
        stack.callback(client.close)
        embedding = EmbeddingFunc(spec["embedding_model"])
        states = {}
        for arm in active_arms(spec):
            path = pending / arm / "g-memory"
            memory = GMemory(namespace="g-memory", global_config={"working_dir": str(path.parent),
                "persist_dir": str(path), "read_only": False, "hop": 1}, llm_model=client, embedding_func=embedding)
            if arm == "semantic_st" and spec["checkpoint"]:
                gate = load_semantic_st_gate(spec["checkpoint"], memory_dir=path,
                    semantic_cache_path=output / "semantic.sqlite", deletion_rule=spec["policy"]["rule"])
                stack.callback(gate.close)
                if spec["encoder_identity"] is not None:
                    keys = ("model", "revision", "chunk_tokens")
                    identity = dedup_identity(gate.feature_builder.embedder, {k: spec["encoder"][k] for k in keys})
                    if identity != spec["encoder_identity"]:
                        raise ValueError("loaded semantic encoder differs from the original ST encoder")
            else:
                gate = GMemoryExposureGate(mode="always_keep", memory_dir=path)
            states[arm] = (memory, gate, path)
        if dataset == "fever":
            env = module.OfflineFeverEnv()
        elif dataset == "hotpotqa":
            env = module.OfflineHotpotQAEnv()
        else:
            env = frozen.native_env(dataset, spec["episode_max_steps"])
            stack.callback(env.close)

        for index, task in enumerate(prepared, start=request["start"]):
            task_id = batch[index - request["start"]]["id"]
            pair = {"task_id": task_id}
            reference = None
            for arm, (memory, gate, path) in states.items():
                before = memory.memory_size
                gate.adapter = GMemoryRetrievalAdapter(insight_catalog=load_insight_catalog(path))
                if dataset in QA:
                    row, observed = run_qa_episode(task, module, env, memory, client, gate, spec, output, reference)
                else:
                    row, observed = frozen.run_episode(task, env, memory, client, gate, spec, output, reference)
                after = memory.memory_size
                if after != before + 1:
                    raise ValueError(f"native G-Memory did not save exactly one new experience: {arm}/{task_id}")
                row.update(memory_records_before=before, memory_records_after=after)
                pair[arm] = row
                if index == 0 and arm == "always_use":
                    reference = observed
            if spec["checkpoint"] is None:
                pair["semantic_st"] = {**pair["always_use"], "mode": "fallback_always_keep"}
            if index == 0:
                frozen.check_pair(task_id, pair["always_use"], pair["semantic_st"])
                if pair["always_use"]["memory_records_before"] != pair["semantic_st"]["memory_records_before"]:
                    raise ValueError("the two online libraries did not start from the same memory size")
            pairs.append(pair)
            show_progress(f"动态 G-Memory {dataset}", index + 1, len(spec["task_ids"]), str(task_id))
    save(pending / "pairs.json", {"spec_digest": digest(spec), "pairs": pairs})


def stream_state(root, tasks, spec):
    """Read only atomically published batches and verify an unbroken task order."""
    rows, committed = [], []
    for batch in sorted(root.glob("batch-*")):
        if not batch.is_dir():
            continue
        saved = frozen.read(batch / "pairs.json")
        pairs = saved["pairs"]
        ids = [row["task_id"] for row in pairs]
        end = len(rows) + len(ids)
        if (saved["spec_digest"] != digest(spec) or not ids or batch.name != f"batch-{end:06d}"
                or ids != [t["id"] for t in tasks[len(rows):end]]):
            raise ValueError(f"invalid online commit order: {batch}")
        for row in pairs:
            for arm in ARMS:
                previous_size = rows[-1][arm]["memory_records_after"] if rows else row[arm]["memory_records_before"]
                if (row[arm]["task_id"] != row["task_id"] or row[arm]["memory_records_before"] != previous_size
                        or row[arm]["memory_records_after"] != previous_size + 1):
                    raise ValueError(f"online memory record history changed: {batch}")
            rows.append(row)
        committed.append(batch)
    latest = committed[-1] if committed else None
    if latest is not None:
        memory_hashes = frozen.read(latest / "memory.json")
        for arm in ARMS:
            if not memory_hashes[arm] or files_identity(latest / arm / "g-memory") != memory_hashes[arm]:
                raise ValueError(f"latest online memory checkpoint changed: {latest}/{arm}")
    return rows, committed


def run_stream(root, tasks, spec, commit_every):
    from .interactive_progress import run_logged
    from .interactive_runtime import clone_memory

    root.mkdir(parents=True, exist_ok=True)
    completed, batches = stream_state(root, tasks, spec)
    for start in range(len(completed), len(tasks), commit_every):
        last = batches[-1] if batches else None
        part = tasks[start:start + commit_every]
        with TemporaryDirectory(prefix=".pending-", dir=root) as directory:
            pending = Path(directory)
            for arm in active_arms(spec):
                if last is not None or spec["initial_memory"] == "support":
                    source = last / arm / "g-memory" if last is not None else Path(spec["memory_dir"])
                    clone_memory(source, pending / arm / "g-memory")
            request = pending / "request.json"
            save(request, {"stream": str(root), "start": start, "spec": spec, "batch": part})
            command = [sys.executable, "-u", "-m", "causal_memory_control.run_online_st_benchmark",
                       "--worker", str(request)]
            run_logged(command, root / "evaluate.log", cwd=Path.cwd())
            result = frozen.read(pending / "pairs.json")
            if result["spec_digest"] != digest(spec) or [r["task_id"] for r in result["pairs"]] != [t["id"] for t in part]:
                raise ValueError("worker did not finish the full online batch")
            if spec["checkpoint"] is None:
                clone_memory(pending / "always_use/g-memory", pending / "semantic_st/g-memory")
            identity = {}
            for arm in ARMS:
                memory = pending / arm / "g-memory"
                for database in memory.rglob("*.sqlite3"):
                    with closing(sqlite3.connect(database)) as connection:
                        busy, _, _ = connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
                        if busy:
                            raise ValueError(f"cannot checkpoint the online SQLite library: {database}")
                identity[arm] = files_identity(memory)
            if not all(identity.values()):
                raise ValueError("worker did not save both dynamic libraries")
            save(pending / "memory.json", identity)
            request.unlink()
            target = root / f"batch-{start + len(part):06d}"
            pending.rename(target)
            batches.append(target)
        # Older committed result rows are retained. Only the latest pair of
        # working libraries is needed to continue or deploy the experiment.
        for old in batches[:-1]:
            for arm in ARMS:
                retired = old / arm
                if retired.is_dir():
                    shutil.rmtree(retired)
    return stream_state(root, tasks, spec)


def build_report(args, streams):
    from .interactive_report import interval

    records, groups, memories, fallback_tasks = [], [], {}, 0
    for root, tasks, spec, (rows, batches) in streams:
        groups.extend(task["group"] for task in tasks)
        records.extend(rows)
        memories[root.name] = {arm: {"path": str(batches[-1] / arm / "g-memory"),
            "initial_records": rows[0][arm]["memory_records_before"],
            "final_records": rows[-1][arm]["memory_records_after"]} for arm in ARMS}
        fallback_tasks += len(rows) if spec["checkpoint"] is None else 0
    metrics = {}
    for name in METRICS[args.dataset]:
        field = name if args.dataset in QA else name.lower()
        left = [row["always_use"]["outcome"][field] for row in records]
        right = [row["semantic_st"]["outcome"][field] for row in records]
        effects = [b - a for a, b in zip(left, right)]
        metrics[name] = {"always_use": statistics.mean(left), "semantic_st": statistics.mean(right),
                         "delta": statistics.mean(effects), "ci": interval(effects, groups=groups)}
    return {"schema": SCHEMA, "dataset": args.dataset, "n": len(records), "initial_memory": args.initial_memory,
        "memory_mode": "independent_online", "feedback": "available_after_each_scored_task",
        "metrics": metrics, "fallback_tasks": fallback_tasks, "final_libraries": memories,
        "tasks_with_drop": sum(r["semantic_st"]["dropped_count"] > 0 for r in records),
        "different_retrieval_tasks": sum(r["semantic_st"]["retrieval_fingerprint"] !=
                                         r["always_use"]["retrieval_fingerprint"] for r in records)}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 2 and argv[0] == "--worker":
        return worker(Path(argv[1]))
    from .interactive_runtime import model_identity
    from .resume_interactive_dataset import experiment_lock
    from .run_st_encoder_benchmark import offline_models

    args = parse_args(argv)
    output = args.output_dir
    if args.stage == "report":
        result = frozen.read(output / "results.json")
        if result.get("schema") != SCHEMA or result["dataset"] != args.dataset:
            raise ValueError("expected an online results file for the selected dataset")
        print((output / "results.md").read_text(encoding="utf-8"), end="")
        return result
    jobs, manifest = prepare_jobs(args)
    if args.stage == "plan":
        print(json.dumps({"dataset": args.dataset, "n": manifest["n"], "memory_mode": "independent_online",
            "initial_memory": args.initial_memory, "commit_every": args.commit_every,
            "streams": {p.name: {"tasks": len(t), "checkpoint": s["checkpoint"], "policy": s["policy"],
                "endpoint": s["endpoint"], "model": s["model"]} for p, t, s, _ in jobs}}, ensure_ascii=False, indent=2))
        return manifest
    output.parent.mkdir(parents=True, exist_ok=True)
    with experiment_lock(output), offline_models():
        if output.is_dir() and any(output.iterdir()) and not (output / "manifest.json").is_file():
            raise ValueError("choose a separate output directory for the online run")
        locked(output / "manifest.json", manifest)
        generators = {(s["endpoint"], s["model"]) for _, _, s, _ in jobs}
        if len(generators) != 1:
            raise ValueError("all streams for a dataset must use the same Ollama endpoint/model")
        if any(not (p / f"batch-{len(t):06d}" / "pairs.json").is_file() for p, t, _, _ in jobs):
            endpoint, model = generators.pop()
            locked(output / "generator.json", model_identity(endpoint, model))
        streams = [(p, t, s, run_stream(p, t, s, args.commit_every)) for p, t, s, _ in jobs]
        result = build_report(args, streams)
        frozen.write_report(args, result)
        return result


if __name__ == "__main__":
    main()
