"""Parallel dynamic ST collection, training and paired deployment for ALFWorld and QA."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from . import dynamic_st_stream as stream
from .interactive_data import digest, files_identity, locked, save, sha, validate_split
from .run_pddl_dynamic_st import offline_models, output_lock

SCHEMA = "gmemory-dynamic-st-benchmark-v1"
ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path("causal_memory_control/results")
STAGES = ("collect", "train", "evaluate", "report")
HOST_KEYS = ("graph_type", "node_num", "successful_topk", "insights_topk", "threshold")
# The seed-fixed runner used for existing full collections has the same
# measurement and batch schema. Its endpoint used to be tied to its manifest.
PRE_ENDPOINT_RESUME_SHA256 = {
    "causal_memory_control/run_dynamic_st_benchmark.py": "b0b2861d4432aa7aada925774fcca8f12d601a06b6fedff5ac8d4c65276eeb73",
    "causal_memory_control/dynamic_st_stream.py": "2eb6cc5a24bb19c383799dcdb90e8e507ff3e462c0b2bc5e8d5ceeffabaa17e0",
}


def assignment(values, parser, name):
    result = {}
    for item in values:
        dataset, equal, value = item.partition("=")
        if not equal or not value or dataset not in stream.METRICS or dataset in result:
            parser.error(f"--{name} expects one dataset=value per dataset")
        result[dataset] = value
    return result


def parse_args(argv):
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--datasets", default="alfworld,hotpotqa,fever")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--stage", default="all", choices=("all", "plan", *STAGES))
    p.add_argument("--parallel", type=int, default=3)
    p.add_argument("--alfworld-source", type=Path, default=RESULTS / "alfworld_partial845_v1")
    p.add_argument("--qa-source", type=Path, default=RESULTS / "full_gate_benchmark_v1")
    p.add_argument("--qa-retest", type=Path, default=RESULTS / "all_trained_gates_with_old_st_retest_v2")
    p.add_argument("--endpoint", action="append", default=[], metavar="DATASET=URL")
    p.add_argument("--resume-endpoint", action="append", default=[], metavar="DATASET=URL",
                   help="Route an already-started dataset to an Ollama service with exactly the same model identity")
    p.add_argument("--gpu", action="append", default=[], metavar="DATASET=INDEX_OR_UUID",
                   help="Set the Python child's CUDA visibility. GPU placement of Ollama is set when Ollama starts.")
    p.add_argument("--train-device", default="cpu")
    p.add_argument("--fit-tasks", type=int, default=40)
    p.add_argument("--dev-tasks", type=int, default=12)
    p.add_argument("--test-tasks", type=int, default=24)
    p.add_argument("--full", action="store_true", help="Use all registered fit, dev and primary test tasks")
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--commit-every", type=int, default=5)
    p.add_argument("--order-seed", type=int, default=71)
    p.add_argument("--diagnostic-seed", type=int, default=0)
    p.add_argument("--train-seed", type=int, default=23)
    p.add_argument("--evaluation-seed", type=int, default=2000)
    p.add_argument("--successful-topk", type=int)
    p.add_argument("--insights-topk", type=int)
    a = p.parse_args(argv)
    a.datasets = tuple(dict.fromkeys(a.datasets.split(",")))
    if set(a.datasets) - stream.METRICS.keys():
        p.error("--datasets accepts alfworld,hotpotqa,fever")
    if min(a.parallel, a.fit_tasks, a.dev_tasks, a.test_tasks, a.repeats, a.commit_every) < 1:
        p.error("parallel, split caps, repeats and commit-every must be positive")
    if any(v is not None and v < 0 for v in (a.successful_topk, a.insights_topk)):
        p.error("retrieval caps must be nonnegative")
    if (any(not 0 <= v < 2**32 for v in (a.order_seed, a.diagnostic_seed, a.train_seed, a.evaluation_seed))
            or a.diagnostic_seed + a.repeats > 2**32):
        p.error("seeds and repeat seeds must fit in uint32")
    a.endpoints = assignment(a.endpoint, p, "endpoint")
    a.resume_endpoints = assignment(a.resume_endpoint, p, "resume-endpoint")
    if set(a.resume_endpoints) - set(a.datasets):
        p.error("--resume-endpoint must name a selected dataset")
    a.gpus = assignment(a.gpu, p, "gpu")
    return a


def normalize_split(split):
    result, seen = {}, set()
    for part in ("support", "fit", "dev", "test"):
        ids = list(map(str, split[part]))
        if not ids or len(ids) != len(set(ids)) or seen.intersection(ids):
            raise ValueError(f"empty, duplicate or overlapping registered tasks in {part}")
        result[part] = ids
        seen.update(ids)
    return result


def separate(output, *sources):
    for source in sources:
        if output == source or output in source.parents or source in output.parents:
            raise ValueError(f"output must be separate from registered source {source}")


def checkpoint_payload(path):
    from .st_policy import validate_st_checkpoint

    return validate_st_checkpoint(path)


def qa_source(args, name):
    base = args.qa_source.resolve() / "benchmark_manifest.json"
    original = stream.read(base)["experiments"][name]
    evaluation = args.qa_retest.resolve() / name / "semantic_st/run_manifest.json"
    old = stream.read(evaluation)["run"]
    checkpoint = Path(old["checkpoint"]).resolve()
    if sha(checkpoint) != old["checkpoint_sha256"]:
        raise ValueError(f"{name}: old ST checkpoint changed since the registered evaluation")
    payload = checkpoint_payload(checkpoint)
    metadata = payload["training_metadata"]
    memory, data = Path(original["memory_dir"]).resolve(), Path(original["data"]).resolve()
    snapshot_path = memory / "causal_snapshot_manifest.json"
    snapshot = stream.read(snapshot_path)
    design_hash = snapshot["design_hash"]
    contexts = metadata.get("training_contexts", [])
    if (not contexts or any(c.get("snapshot_design_hash") != design_hash for c in contexts)
            or hashlib.md5(data.read_bytes()).hexdigest() != snapshot["source_md5"]):
        raise ValueError(f"{name}: source data or support library differs from the old training context")
    offset, stop = original["training_claims"], original["evaluation_count"]
    test_ids = snapshot["evaluation_ids"][offset:stop]
    if list(map(str, test_ids)) != list(map(str, old["evaluation_ids"])):
        raise ValueError(f"{name}: old runtime and snapshot disagree on held-out tasks")
    split = normalize_split({"support": snapshot["support_ids"], "fit": metadata["fit_task_ids"],
        "dev": metadata["policy_calibration"]["calibration_task_ids"], "test": test_ids})
    training = set(split["fit"] + split["dev"])
    if (training != set(map(str, metadata["training_task_ids"]))
            or not training <= set(map(str, snapshot["evaluation_ids"][:offset]))):
        raise ValueError(f"{name}: checkpoint fit/dev IDs differ from the registered diagnostic pool")
    identity = {str(p): sha(p) for p in (base, evaluation, checkpoint, snapshot_path, data)}
    return {"split": split, "memory": str(memory), "source_sha256": identity, "tasks": {}, "data": str(data),
        "support_records": snapshot.get("memory_records", len(split["support"])),
        "model": old["model"], "endpoint": old["endpoint"], "temperature": old["temperature"],
        "embedding_model": old["embedding_model"], "encoder": payload["feature_builder"]["encoder"],
        "host": {key: old[key] for key in HOST_KEYS}}


def alfworld_source(args):
    root = args.alfworld_source.resolve()
    path, snapshot_path = root / "benchmark_manifest.json", root / "alfworld/snapshot.json"
    original, snapshot = stream.read(path), stream.read(snapshot_path)
    data = original["experiments"]["alfworld"]
    validate_split(data["tasks"], data["split"])
    split = normalize_split({**data["split"], "test": data.get("primary_test_ids", data["split"]["test"])})
    if not set(split["test"]) <= set(data["split"]["test"]):
        raise ValueError("ALFWorld primary test IDs are outside the registered test split")
    memory = (snapshot_path.parent / snapshot["memory_dir"]).resolve()
    if (snapshot_path.parent not in memory.parents or snapshot["config_digest"] != digest(original)
            or snapshot["support_ids"] != data["split"]["support"] or files_identity(memory) != snapshot["files_sha256"]):
        raise ValueError("ALFWorld registered frozen support snapshot changed")
    return {"split": split, "memory": str(memory), "source_sha256": {str(p): sha(p) for p in (path, snapshot_path)},
        "support_records": len(split["support"]),
        "tasks": {r["id"]: r for r in data["tasks"]}, "episode_config": {k: original[k] for k in ("max_steps", "few_shots")},
        "model": original["model"], "endpoint": original["endpoint"], "temperature": original["temperature"],
        "embedding_model": original["embedding_model"], "encoder": {"model": original["embedding_model"],
            "revision": None, "chunk_tokens": 192}, "host": {"graph_type": "Chain", "node_num": 3,
            "successful_topk": original["successful_topk"], "insights_topk": original["insights_topk"], "threshold": 0.}}


def select_tasks(pool, name, args):
    split = {"support": pool["support"]}
    for part in ("fit", "dev", "test"):
        ids = list(pool[part])
        random.Random(int(digest([args.order_seed, name, part]), 16)).shuffle(ids)
        split[part] = ids if args.full else ids[:getattr(args, f"{part}_tasks")]
    return split


def implementation_identity(name):
    if name == "2wiki":
        entries = implementation_identity("hotpotqa")
        for file in ("run_2wiki", "twowiki_experiment", "experiments/run_exposure_policies", "experiments/run_native_gmemory_dynamic",
                     "experiments/run_autogen_retrained_st", "experiments/exposure_baselines"):
            key = f"causal_memory_control/{file}.py"
            entries[key] = sha(ROOT / key)
        return entries
    directories = ("tasks/mas_workflow/macnet", "mas", "tasks/prompts", "causal_diagnostic/oracle_recipient")
    files = {p for directory in directories for p in (ROOT / directory).rglob("*.py")}
    if name != "alfworld":
        files.update((ROOT / "causal_diagnostic" / f"{name}_oracle_recipient").glob("*.py"))
    common = ("run_dynamic_st_benchmark", "dynamic_st_stream", "run_pddl_dynamic_st", "interactive_data",
        "interactive_envs", "interactive_runtime", "interactive_progress", "runtime_gate", "native_st_gate",
        "interactive_report", "semantic_features", "features", "team_structure", "types", "st_estimator",
        "st_data", "st_policy", "train_gate", "csm_st_worker",
        "estimator", "task_state", "gmemory_adapter", "insight_metadata", f"{name}_experiment")
    files.update(ROOT / "causal_memory_control" / f"{key}.py" for key in common
                 if (ROOT / "causal_memory_control" / f"{key}.py").is_file())
    files.add(ROOT / "causal_diagnostic/memory.py")
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(files)}


def prepare(args, name):
    source = alfworld_source(args) if name == "alfworld" else qa_source(args, name)
    output = args.output_dir.resolve()
    separate(output, Path(source["memory"]), args.alfworld_source.resolve() if name == "alfworld" else args.qa_source.resolve())
    if name != "alfworld":
        separate(output, args.qa_retest.resolve())
    split = select_tasks(source["split"], name, args)
    tasks = {key: source["tasks"][key] for part in ("fit", "dev", "test") for key in split[part]} if name == "alfworld" else {}
    for task in tasks.values():
        for relative, expected in task["files"].items():
            if sha(ROOT / relative) != expected:
                raise ValueError(f"registered ALFWorld game changed: {relative}")
    host = {**source["host"], "use_critic": False, "failed_topk": 0, "use_projector": False}
    for attr in ("successful_topk", "insights_topk"):
        value = getattr(args, attr)
        if value is not None:
            host[attr] = value
    if host["successful_topk"] + host["insights_topk"] == 0:
        raise ValueError(f"{name}: label collection needs at least one candidate slot")
    hashes = files_identity(source["memory"])
    if not hashes:
        raise ValueError(f"{name}: missing frozen support library at {source['memory']}")
    encoder = source["encoder"]
    return {"schema": SCHEMA, "repo": str(ROOT), "dataset": name, "split": split, "tasks": tasks,
        "registered_counts": {part: len(ids) for part, ids in source["split"].items()},
        "host": host, "model": source["model"], "endpoint": args.endpoints.get(name, source["endpoint"]),
        "embedding_model": source["embedding_model"], "temperature": source["temperature"],
        "semantic_model": encoder["model"], "semantic_revision": encoder.get("revision"),
        "semantic_chunk_tokens": encoder.get("chunk_tokens", 192),
        "source_memory": source["memory"], "source_memory_sha256": hashes, "source_sha256": source["source_sha256"],
        "support_records": source["support_records"],
        "implementation_sha256": implementation_identity(name), "data": source.get("data"),
        "repeats": args.repeats, "commit_every": args.commit_every, "order_seed": args.order_seed,
        "diagnostic_seed": args.diagnostic_seed, "evaluation_seed": args.evaluation_seed,
        "train_seed": args.train_seed, "train_device": args.train_device, "gpu": args.gpus.get(name),
        **source.get("episode_config", {})}


def describe(spec):
    parts = {p: len(ids) for p, ids in spec["split"].items()}
    topk = spec["host"]["successful_topk"] + spec["host"]["insights_topk"]
    collect = (parts["fit"] + parts["dev"]) * spec["repeats"] * (1 + topk)
    return {"selected_counts": parts, "registered_counts": spec["registered_counts"], "endpoint": spec["endpoint"],
        "model": spec["model"], "gpu": spec["gpu"], "label_metric": stream.METRICS[spec["dataset"]][0],
        "label_episode_upper_bound": collect, "evaluation_episodes": 2*parts["test"],
        "fit_task_order": spec["split"]["fit"], "dev_task_order": spec["split"]["dev"],
        "test_task_order": spec["split"]["test"]}


def initial_memory(root, spec, *, create):
    from .interactive_runtime import clone_memory

    directory = root / "initial"
    if create and not directory.exists():
        source = Path(spec["source_memory"])
        if files_identity(source) != spec["source_memory_sha256"]:
            raise ValueError(f"registered support library changed: {source}")
        with TemporaryDirectory(prefix=".initial-", dir=root) as temp:
            pending = Path(temp)
            clone_memory(source, pending / "g-memory")
            if files_identity(source) != spec["source_memory_sha256"]:
                raise ValueError(f"support library changed during copy: {source}")
            save(pending / "identity.json", {"spec_digest": digest(spec), "files": files_identity(pending / "g-memory")})
            pending.rename(directory)
    record = stream.read(directory / "identity.json")
    memory = directory / "g-memory"
    if record["spec_digest"] != digest(spec) or not record["files"] or record["files"] != files_identity(memory):
        raise ValueError(f"copied initial library is missing or changed: {directory}")
    return memory


def dataset_job(manifest, stage, endpoint=None):
    from .interactive_runtime import model_identity

    root, spec = manifest.parent, stream.read(manifest)
    offline_models()
    with output_lock(root):
        initial = initial_memory(root, spec, create=stage in ("all", "collect"))
        stages = STAGES if stage == "all" else (stage,)
        if any(s in ("collect", "evaluate") for s in stages):
            lock_path = root / "model_identity.json"
            if endpoint is not None and not lock_path.is_file():
                raise ValueError("--resume-endpoint requires a previously registered Ollama model identity")
            identity = model_identity(endpoint or spec["endpoint"], spec["model"])
            if endpoint is not None and stream.read(lock_path) != identity:
                raise ValueError(f"{endpoint} serves a different Ollama model digest or configuration; use the original model")
            locked(lock_path, identity)
        for step in stages:
            progress = root / "progress.json"
            save(progress, {"stage": step, "status": "running"})
            try:
                if step == "collect":
                    rows = stream.stream(root, spec, step, initial, endpoint=endpoint)
                    coverage = stream.label_coverage(rows, spec)
                    save(root / "coverage.json", coverage)
                    print(json.dumps(coverage, ensure_ascii=False), flush=True)
                elif step == "train":
                    stream.train(root, spec, stream.stream(root, spec, "collect", initial, execute=False))
                elif step == "evaluate":
                    # Check that deployment consumes the checkpoint fitted to these labels.
                    meta = checkpoint_payload(root / "dynamic_st/checkpoint.json")["training_metadata"]
                    if (meta["spec_digest"] != digest(spec) or meta["labels_digest"] !=
                            digest(stream.stream(root, spec, "collect", initial, execute=False))):
                        raise ValueError("Dynamic ST checkpoint does not match the registered collection")
                    stream.stream(root, spec, step, initial, endpoint=endpoint)
                else:
                    stream.report(root, spec, stream.stream(root, spec, "evaluate", initial, execute=False))
            except BaseException as exc:
                save(progress, {"stage": step, "status": "failed", "error": str(exc)})
                raise
            save(progress, {"stage": step, "status": "completed"})


def run_parallel(root, specs, stage, jobs, *, endpoints):
    queue, running, status = deque(specs), {}, {}
    (root / "logs").mkdir(exist_ok=True)

    def terminate(_signum, _frame):
        raise KeyboardInterrupt

    previous = signal.signal(signal.SIGTERM, terminate)
    try:
        while queue or running:
            while queue and len(running) < jobs:
                name = queue.popleft()
                env = os.environ.copy()
                # Native task graph expansion returns a set of neighbors. Keep
                # its tie order stable when a worker is restarted or resumed.
                env["PYTHONHASHSEED"] = str(specs[name]["order_seed"])
                if specs[name]["gpu"] is not None:
                    env["CUDA_VISIBLE_DEVICES"] = "" if specs[name]["gpu"] == "cpu" else specs[name]["gpu"]
                    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
                log = root / "logs" / f"{name}.log"
                command = [sys.executable, "-u", "-m", "causal_memory_control.run_dynamic_st_benchmark",
                           "--dataset-job", str(root / name / "manifest.json"), stage]
                if name in endpoints:
                    command.append(endpoints[name])
                with log.open("ab") as handle:
                    child = subprocess.Popen(command, cwd=ROOT,
                        env=env, stdout=handle, stderr=subprocess.STDOUT, start_new_session=True)
                running[name] = child
                print(f"{name}: PID {child.pid}, log {log}", flush=True)
            for name, child in tuple(running.items()):
                if (code := child.poll()) is not None:
                    status[name] = code
                    del running[name]
                    print(f"{name}: {'completed' if code == 0 else 'failed'} ({code})", flush=True)
            if running:
                time.sleep(.25)
    finally:
        for child in running.values():
            if child.poll() is None:
                try:
                    os.killpg(child.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
        for child in running.values():
            child.wait()
        signal.signal(signal.SIGTERM, previous)
    return status


def registered_spec(path, proposed):
    if not path.exists():
        return proposed
    original = stream.read(path)
    if original == proposed:
        return original
    old_code, new_code = original["implementation_sha256"], proposed["implementation_sha256"]
    compatible = dict(new_code)
    for key, legacy in PRE_ENDPOINT_RESUME_SHA256.items():
        if old_code.get(key) == legacy:
            compatible[key] = legacy
    if original != {**proposed, "implementation_sha256": compatible}:
        raise ValueError(f"registered input/configuration changed: {path}; keep the original --endpoint settings")
    # The original digest still identifies all completed rows and snapshots.
    return original


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--worker-request":
        offline_models()
        return stream.batch_worker(argv[1])
    if argv and argv[0] == "--dataset-job":
        return dataset_job(Path(argv[1]), *argv[2:])
    args = parse_args(argv)
    root = args.output_dir.resolve()
    specs = {name: prepare(args, name) for name in args.datasets}
    plan = {name: describe(spec) for name, spec in specs.items()}
    if args.stage == "plan":
        for name, url in args.resume_endpoints.items():
            plan[name]["resume_endpoint"] = url
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return plan
    with output_lock(root):
        for name in args.resume_endpoints:
            if not (root / name / "model_identity.json").is_file():
                raise ValueError(f"{name}: --resume-endpoint requires an existing started run at {root}")
        for name, spec in specs.items():
            path = root / name / "manifest.json"
            specs[name] = registered_spec(path, spec)
            locked(path, specs[name])
        status = run_parallel(root, specs, args.stage, args.parallel, endpoints=args.resume_endpoints)
        save(root / "last_run.json", {"stage": args.stage, "exit_codes": status,
             "endpoints": {name: args.resume_endpoints.get(name, spec["endpoint"]) for name, spec in specs.items()}})
        if args.stage in ("all", "report"):
            results = {name: stream.read(root / name / "comparison.json")
                       for name in stream.METRICS if (root / name / "comparison.json").is_file()}
            save(root / "comparison.json", results)
            for name in results:
                print((root / name / "comparison.md").read_text(), flush=True)
        if any(status.values()):
            raise SystemExit("One or more datasets failed. See per-dataset logs for the first error.")
    return status


if __name__ == "__main__":
    main()
