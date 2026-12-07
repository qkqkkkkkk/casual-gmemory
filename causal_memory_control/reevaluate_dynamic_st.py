"""Evaluate a trained Dynamic ST with an unlimited, zero-threshold deletion rule."""

from __future__ import annotations

import argparse
from contextlib import closing
import json
import os
from pathlib import Path
import shutil
import sqlite3
import statistics
import sys
from tempfile import TemporaryDirectory

from . import dynamic_st_stream as stream
from . import run_dynamic_st_benchmark as original
from .interactive_data import digest, files_identity, locked, save, sha
from .interactive_runtime import clone_memory
from .run_pddl_dynamic_st import offline_models, output_lock
from .st_policy import policy_spec, validate_st_checkpoint

RULE = "positive_unlimited"
NEGATIVE_RULE = "negative_unlimited"
ARM = "dynamic_st"
# Keep the registered identity of existing positive_unlimited evaluation batches.
LEGACY_RUNNER_SHA256 = "a94694f8fa4e6dcf2f42618591e7bf5ec00c18ab915feae1ecfb1880a96fdee5"


def copy_cache(source, destination):
    if destination.exists() or not source.is_file():
        return
    with TemporaryDirectory(prefix=".cache-", dir=destination.parent) as directory:
        pending = Path(directory) / destination.name
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as read_db, \
             closing(sqlite3.connect(pending)) as write_db:
            read_db.backup(write_db)
        pending.rename(destination)


def prepare(source, output, *, rule=RULE):
    original.separate(output, source)
    manifest = source / "manifest.json"
    spec = stream.read(manifest)
    if spec["schema"] != original.SCHEMA or Path(spec["repo"]) != original.ROOT:
        raise ValueError("use the original checkout of the completed Dynamic ST evaluation")
    dataset = spec["dataset"]
    original.separate(output, Path(spec["source_memory"]))
    original.registered_spec(manifest, {**spec, "implementation_sha256": original.implementation_identity(dataset)})
    if dataset == "alfworld":
        test_files = {original.ROOT / name: checksum for task_id in spec["split"]["test"]
                      for name, checksum in spec["tasks"][task_id]["files"].items()}
    else:
        test_files = {Path(spec["data"]): spec["source_sha256"][spec["data"]]}
    for path, checksum in test_files.items():
        if sha(path) != checksum:
            raise ValueError(f"registered test data changed: {path}")
    initial = original.initial_memory(source, spec, create=False)
    baseline = stream.stream(source, spec, "evaluate", initial, execute=False)
    checkpoint = source / "dynamic_st/checkpoint.json"
    payload = original.checkpoint_payload(checkpoint)
    metadata = payload["training_metadata"]
    if metadata["spec_digest"] != digest(spec) or metadata["test_task_ids"] != spec["split"]["test"]:
        raise ValueError("Dynamic ST checkpoint does not match the original evaluation")
    baseline_commits = sorted((source / "evaluate").glob("batch-*/commit.json"))
    policy = policy_spec(RULE, dataset)
    if rule == NEGATIVE_RULE:
        policy.update(rule=rule, keep_condition="predicted_U >= 0", drop_condition="predicted_U < 0")
    runner_sha = sha(__file__)
    output_manifest = output / "manifest.json"
    if (rule == RULE and output_manifest.is_file()
            and stream.read(output_manifest).get("runner_sha256") == LEGACY_RUNNER_SHA256):
        runner_sha = LEGACY_RUNNER_SHA256
    identity = {"source": str(source), "source_manifest_sha256": sha(manifest), "checkpoint_sha256": sha(checkpoint),
        "model_identity": stream.read(source / "model_identity.json"), "initial_memory_sha256": files_identity(initial),
        "baseline_commits": {p.parent.name: sha(p) for p in baseline_commits},
        "policy": policy, "runner_sha256": runner_sha}
    recorded_endpoint = stream.read(baseline_commits[-1]).get("rollout_endpoint", spec["endpoint"])
    return spec, initial, baseline, identity, recorded_endpoint


def load_gate(checkpoint, cache, rule, dataset):
    if rule == NEGATIVE_RULE:
        from .runtime_gate import GMemoryExposureGate

        validate_st_checkpoint(checkpoint)
        return GMemoryExposureGate.from_checkpoint(checkpoint, mode="learned", semantic_cache_path=cache,
                                                    kappa=0., delta=0., max_drops=None)
    from .native_st_gate import load_semantic_st_gate

    return load_semantic_st_gate(checkpoint, semantic_cache_path=cache, deletion_rule=rule, dataset=dataset)


def batch_worker(path):
    from .interactive_envs import quiet_native_imports
    quiet_native_imports()
    from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat
    from mas.memory.mas_memory.GMemory import GMemory
    from mas.utils import EmbeddingFunc
    from .csm_st_worker import dedup_identity
    from .gmemory_adapter import GMemoryRetrievalAdapter
    from .insight_metadata import load_insight_catalog
    from .interactive_progress import show_progress

    request = stream.read(path)
    output, source, pending = Path(request["output"]), Path(request["source"]), path.parent
    spec = stream.read(source / "manifest.json")
    rule = stream.read(output / "manifest.json")["policy"]["rule"]
    checkpoint = source / "dynamic_st/checkpoint.json"
    if digest(spec) != request["spec_digest"] or sha(checkpoint) != request["checkpoint_sha256"]:
        raise ValueError("source configuration or Dynamic ST checkpoint changed")
    module, tasks = stream.batch_tasks(spec, request["ids"])
    if [str(task["id"]) for task in tasks] != request["ids"]:
        raise ValueError("worker task order changed")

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

    seed = spec["evaluation_seed"]
    rows = []
    with closing(TrackedChat(spec["model"], output / "responses.sqlite", api_base=request["endpoint"],
                             experiment_seed=seed)) as client, \
         closing(load_gate(checkpoint, output / "semantic.sqlite", rule, spec["dataset"])) as gate:
        actual_encoder = dedup_identity(gate.feature_builder.embedder, stream.encoder_spec(spec))
        if actual_encoder != stream.read(checkpoint)["training_metadata"]["encoder_identity"]:
            raise ValueError("deployment encoder differs from the training encoder")
        memory_path = pending / ARM / "g-memory"
        memory = GMemory(namespace="g-memory", global_config={"working_dir": str(memory_path.parent),
            "persist_dir": str(memory_path), "read_only": False, "hop": 1}, llm_model=client,
            embedding_func=EmbeddingFunc(spec["embedding_model"]))
        if memory.memory_size != spec["support_records"] + request["start"]:
            raise ValueError("evaluation library does not match the saved stream length")
        for index, task in enumerate(tasks, start=request["start"]):
            reference = request.get("first_reference") if index == 0 else None
            gate.adapter = GMemoryRetrievalAdapter(insight_catalog=load_insight_catalog(memory_path))
            before = memory.memory_size
            row, _ = stream.episode(spec, task, memory, client, gate, seed, pending, module=module, reference=reference)
            if memory.memory_size != before + 1:
                raise ValueError("the deployed policy must save one executed trajectory")
            if reference:
                stream.matched(row, reference, row["drop_ids"])
                if not row["drop_ids"] and row["outcome"] != reference["outcome"]:
                    raise ValueError("first test outcome diverged under identical exposure")
            row.update(memory_records_before=before, memory_records_after=memory.memory_size)
            rows.append(row)
            show_progress(f"{spec['dataset']} {rule}", index + 1, request["total"], str(task["id"]))
    save(pending / "rows.json", rows)


def evaluate(output, spec, initial, baseline, identity, endpoint, *, execute=True):
    from .interactive_progress import run_logged

    path = output / "evaluate"
    ids = spec["split"]["test"]
    input_hash = digest(identity)
    initial_hashes = {ARM: identity["initial_memory_sha256"]}
    rows, batches, previous = stream.read_batches(path, ids, input_hash, initial_hashes, (ARM,))
    if execute:
        path.mkdir(exist_ok=True)
        for start in range(len(rows), len(ids), spec["commit_every"]):
            part = ids[start:start + spec["commit_every"]]
            with TemporaryDirectory(prefix=".pending-", dir=path) as directory:
                pending = Path(directory)
                memory = pending / ARM / "g-memory"
                clone_memory(batches[-1] / ARM / "g-memory" if batches else initial, memory)
                request = pending / "request.json"
                save(request, {"source": identity["source"], "output": str(output), "spec_digest": digest(spec),
                    "ids": part, "start": start, "total": len(ids), "checkpoint_sha256": identity["checkpoint_sha256"],
                    "endpoint": endpoint, "first_reference": baseline[0]["always_use"] if start == 0 else None})
                run_logged([sys.executable, "-u", "-m", "causal_memory_control.reevaluate_dynamic_st",
                            "--worker-request", str(request)], output / "evaluate.log", cwd=spec["repo"])
                completed = stream.read(pending / "rows.json")
                if [r["task_id"] for r in completed] != part:
                    raise ValueError("worker omitted or reordered test tasks")
                for row, pair in zip(completed, baseline[start:start + len(part)], strict=True):
                    if row["initial_fingerprint"] != pair["always_use"]["initial_fingerprint"]:
                        raise ValueError("test initial state differs from the original Always Use rollout")
                stable = memory.with_name("stable")
                clone_memory(memory, stable)
                shutil.rmtree(memory)
                stable.rename(memory)
                hashes = {ARM: files_identity(memory)}
                if not hashes[ARM]:
                    raise ValueError("empty Dynamic ST memory checkpoint")
                save(pending / "commit.json", {"identity": input_hash, "parent_memory_sha256": previous,
                    "memory_sha256": hashes, "rows_sha256": sha(pending / "rows.json"), "rollout_endpoint": endpoint})
                target = path / f"batch-{start + len(part):06d}"
                pending.rename(target)
                batches.append(target)
                previous = hashes
            for batch in batches[:-1]:
                if (old := batch / ARM).is_dir():
                    shutil.rmtree(old)
        rows = stream.read_batches(path, ids, input_hash, initial_hashes, (ARM,))[0]
    if len(rows) != len(ids):
        raise ValueError(f"evaluation incomplete: {len(rows)}/{len(ids)}")
    return rows


def report(output, spec, baseline, rows, policy):
    from .interactive_report import interval

    control = [p["always_use"] for p in baseline]
    groups = [spec["tasks"][r["task_id"]]["group"] if spec["dataset"] == "alfworld" else r["task_id"] for r in rows]
    metrics = {}
    for metric in stream.METRICS[spec["dataset"]]:
        keep = [stream.score(r, metric) for r in control]
        policy_values = [stream.score(r, metric) for r in rows]
        delta = [b - a for a, b in zip(keep, policy_values, strict=True)]
        metrics[metric] = {"always_use": statistics.mean(keep), "dynamic_st": statistics.mean(policy_values),
            "delta_pp": 100 * statistics.mean(delta), "delta_ci95_pp": [100 * x for x in interval(delta, groups=groups)],
            "improved": sum(d > 0 for d in delta), "harmed": sum(d < 0 for d in delta), "tied": sum(d == 0 for d in delta)}
    drops = [len(r["drop_ids"]) for r in rows]
    result = {"dataset": spec["dataset"], "n": len(rows), "policy": policy, "metrics": metrics,
        "always_use_source": "original completed dynamic evaluation", "tasks_with_drop": sum(bool(n) for n in drops),
        "total_drops": sum(drops), "max_drops_per_task": max(drops), "test_task_order": spec["split"]["test"]}
    save(output / "comparison.json", result)
    lines = [f"# {spec['dataset']} Dynamic ST with {policy['rule']}", "",
             f"Test tasks: {len(rows)}. Tasks with a DROP: {result['tasks_with_drop']}. Total drops: {sum(drops)}.", "",
             "| Metric | Always Use (%) | Dynamic ST (%) | Delta (pp) |", "| --- | ---: | ---: | ---: |"]
    for name, metric in metrics.items():
        lines.append(f"| {name} | {100*metric['always_use']:.2f} | {100*metric['dynamic_st']:.2f} | {metric['delta_pp']:+.2f} |")
    text = "\n".join([*lines, ""])
    (output / "comparison.md").write_text(text)
    print(text, flush=True)
    return result


def main(argv=None):
    from .interactive_runtime import model_identity

    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--worker-request":
        offline_models()
        return batch_worker(Path(argv[1]))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--source-dir", type=Path, required=True, help="Completed dataset directory, e.g. full_v1/hotpotqa")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", help="Override the original evaluation endpoint with an identical model replica")
    parser.add_argument("--deletion-rule", choices=(RULE, NEGATIVE_RULE), default=RULE,
                        help="Drop all candidates with predicted U <= 0 (default) or strictly U < 0")
    parser.add_argument("--stage", choices=("all", "plan", "evaluate", "report"), default="all")
    args = parser.parse_args(argv)
    source, output = args.source_dir.resolve(), args.output_dir.resolve()
    spec, initial, baseline, identity, recorded_endpoint = prepare(source, output, rule=args.deletion_rule)
    endpoint = args.endpoint or recorded_endpoint
    if args.stage == "plan":
        plan = {"dataset": spec["dataset"], "test_tasks": len(baseline), "new_team_episodes_at_most": len(baseline),
                "rule": args.deletion_rule, "endpoint": endpoint, "always_use": "reuse completed paired evaluation"}
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return plan

    offline_models()
    os.environ["PYTHONHASHSEED"] = str(spec["order_seed"])
    if spec["gpu"] is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = "" if spec["gpu"] == "cpu" else spec["gpu"]
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    execute = args.stage != "report"
    with output_lock(output):
        locked(output / "manifest.json", identity)
        if execute:
            if model_identity(endpoint, spec["model"]) != identity["model_identity"]:
                raise ValueError("Ollama model digest or configuration differs from the original evaluation")
            for name in ("responses.sqlite", "semantic.sqlite"):
                copy_cache(source / name, output / name)
        rows = evaluate(output, spec, initial, baseline, identity, endpoint, execute=execute)
        if args.stage != "evaluate":
            return report(output, spec, baseline, rows, identity["policy"])
    return output


if __name__ == "__main__":
    main()
