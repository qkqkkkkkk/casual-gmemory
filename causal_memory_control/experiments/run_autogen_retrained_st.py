"""Collect AutoGen Team U, fit Dynamic ST, and evaluate four dynamic policies."""

from __future__ import annotations

import argparse
from contextlib import closing
from dataclasses import replace
import json
import os
from pathlib import Path
import shutil
import statistics
import sys
from tempfile import TemporaryDirectory

from .. import dynamic_st_stream as stream
from ..interactive_data import digest, files_identity, locked, save, sha
from ..interactive_runtime import candidate_rows, clone_memory, model_identity, retrieval_check
from ..run_pddl_dynamic_st import offline_models, output_lock
from ..types import ExposureAction
from . import run_native_gmemory_dynamic as native


POLICIES = (*native.POLICIES, "oracle")
ORACLE_ACTIONS = "KEEP ALL, each SINGLE DROP, and DROP ALL"
# The exposure-table additions do not change the original AutoGen run protocol.
ORIGINAL_RUNNER_SHA256 = "c1c94eddf30a57f9aca0dcc4e8098fb6c2ad0a3ac77a4e7b1747d447079b3fe5"


def configure(source, *, repeats=None, commit_every=None, train_device=None):
    manifest = Path(source["source_manifest"])
    original = stream.read(manifest)
    spec = {**original, **source["spec"], "mas_type": "autogen"}
    dataset = spec["dataset"]
    split = native.benchmark.normalize_split(original["split"])
    if dataset == "pddl":
        for name, ids in split.items():
            order = original["order"][name]
            if set(order) != set(ids) or len(order) != len(ids):
                raise ValueError(f"invalid registered PDDL {name} order")
            split[name] = order
        spec["tasks"] = {task["id"]: task for task in original["tasks"]}
        spec.update(semantic_model=original["embedding_model"], semantic_revision=None, semantic_chunk_tokens=192)
    elif dataset == "alfworld":
        for task_id in split["fit"] + split["dev"]:
            for relative, checksum in spec["tasks"][task_id]["files"].items():
                if sha(Path(spec["repo"]) / relative) != checksum:
                    raise ValueError(f"registered ALFWorld input changed: {relative}")
    spec.update(split=split, host={**spec["host"], "use_projector": False})
    for key, value in {"repeats": repeats, "commit_every": commit_every, "train_device": train_device}.items():
        if value is not None:
            spec[key] = value
    if spec["diagnostic_seed"] + spec["repeats"] > 2**32:
        raise ValueError("diagnostic repeat seeds must fit in uint32")
    workflow = Path(spec["repo"]) / "tasks/mas_workflow"
    files = [*(workflow / "autogen").glob("*.py"), workflow / "__init__.py", workflow / "format.py"]
    return {**source, "spec": spec, "mas_type": "autogen", "runner_sha256": ORIGINAL_RUNNER_SHA256,
            "native_runner_sha256": native.ORIGINAL_POLICY_RUNNER_SHA256,
            "workflow_sha256": {str(path.relative_to(workflow)): sha(path) for path in sorted(files)}}


class BranchGate(stream.FixedGate):
    def __init__(self, adapter, path, task_id, seed, *, drops=(), reference=None, capture=False):
        super().__init__()
        self.adapter, self.path, self.task_id, self.seed = adapter, path, task_id, seed
        self.drops, self.reference, self.capture = tuple(drops), reference, capture
        self.observed = self.frozen = None

    def _decide(self, event):
        decision = super()._decide(event)
        if event.memory.memory_id in self.drops:
            return replace(decision, action=ExposureAction.DROP, reason="measured_drop")
        return decision

    def filter_retrieval(self, result, *, query_task, task_state):
        if self.observed is not None or result[1]:
            raise ValueError("expected one native retrieval with no failed-trajectory exposure")
        result = retrieval_check(self.adapter, result, self.reference, query_task=query_task,
            task_state=task_state, root=self.path, task_id=self.task_id, seed=self.seed, drops=self.drops)
        self.observed = {"query": query_task, "state": task_state,
                         "candidates": candidate_rows(self.adapter.adapt(result))}
        if self.capture:
            from causal_diagnostic.memory import FrozenRetrieval

            self.frozen = FrozenRetrieval.from_result(result)
        return super().filter_retrieval(result, query_task=query_task, task_state=task_state)


def measure(spec, task, memory, client, module, gate):
    from ..features import task_context_metadata

    row = native.episode(spec, "autogen", task, memory, client, gate.seed, gate, module=module)
    if gate.observed is None:
        raise ValueError("AutoGen did not retrieve memory for the measured episode")
    actual = [d["memory_id"] for d in row.pop("decisions") if d["action"] == "DROP"]
    if set(actual) != set(gate.drops):
        raise ValueError("the measured episode did not execute the full registered drop set")
    row.update(gate.observed, drop_ids=actual, task_config=task_context_metadata(gate._task_config),
               retrieval_fingerprint=gate._retrieval_fingerprint, exposure_count=len(gate.exposure_agent_ids))
    if gate.reference is not None:
        stream.matched(row, gate.reference, actual)
    return row


def counterfactual_task(spec, task, memory, client, module, path, adapter, *, oracle):
    from causal_diagnostic.memory import FrozenBranchMemory

    class ReplayMemory(FrozenBranchMemory):
        def retrieve_memory(self, **kwargs):
            return self.apply_retrieval_gate(super().retrieve_memory(**kwargs),
                query_task=kwargs["query_task"], task_state=self.current_task_context.task_description)

    task_id, before = str(task["id"]), memory.memory_size
    seed = spec["evaluation_seed" if oracle else "diagnostic_seed"]
    gate = BranchGate(adapter, path, task_id, seed, capture=True)
    # The Oracle KEEP probe uses live native retrieval but cannot publish a trajectory.
    if oracle:
        previous = memory._read_only
        memory._read_only = True
        try:
            baseline = measure(spec, task, memory, client, module, gate)
        finally:
            memory._read_only = previous
    else:
        baseline = measure(spec, task, memory, client, module, gate)
    if memory.memory_size != before + (not oracle):
        raise ValueError("the KEEP rollout changed the live library unexpectedly")
    candidates = [item["memory_id"] for item in baseline["candidates"]]
    metrics = native.METRICS[spec["dataset"]]
    metric = metrics[0]

    def replay(at_seed, drops=()):
        fixed = ReplayMemory(frozen_retrieval=gate.frozen, memory_records=before)
        selector = BranchGate(adapter, path, task_id, at_seed, reference=baseline, drops=drops)
        return measure(spec, task, fixed, client, module, selector)

    if oracle:
        measured = [baseline, *(replay(seed, (key,)) for key in candidates)]
        if len(candidates) > 1:
            measured.append(replay(seed, candidates))
        winner = max(measured, key=lambda row: (*[stream.score(row, name) for name in metrics], -len(row["drop_ids"])))
        selector = BranchGate(adapter, path, task_id, seed, reference=baseline, drops=winner["drop_ids"])
        committed = measure(spec, task, memory, client, module, selector)
        if committed["outcome"] != winner["outcome"]:
            raise ValueError("the committed Oracle replay differs from its measured outcome")
        return {"task_id": task_id, "initial_fingerprint": committed["initial_fingerprint"],
                "outcome": committed["outcome"], "drop_ids": committed["drop_ids"],
                "actions": [{"drop_ids": row["drop_ids"], "outcome": row["outcome"]} for row in measured]}

    repeats = []
    for at_seed in range(seed, seed + spec["repeats"]):
        keep = baseline if at_seed == seed else replay(at_seed)
        repeats.append({"seed": at_seed, "keep": keep["outcome"],
                        "single_drop": {key: replay(at_seed, (key,))["outcome"] for key in candidates}})
    q_use = statistics.mean(stream.score({**baseline, "outcome": r["keep"]}, metric) for r in repeats)
    q_drop = [statistics.mean(stream.score({**baseline, "outcome": r["single_drop"][key]}, metric) for r in repeats)
              for key in candidates]
    return {**baseline, "metric": metric, "q_use": q_use, "q_drop": q_drop,
            "team_utility": [q_use - score for score in q_drop], "repeats": repeats}


def batch_worker(path):
    request = stream.read(path)
    manifest = Path(request["manifest"])
    registered = stream.read(manifest)
    if digest(registered) != request["identity"]:
        raise ValueError("AutoGen worker manifest changed")
    spec, method = registered["spec"], registered["method"]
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

    class TrackedChat(SeededCachedChat):
        def __call__(self, *args, **kwargs):
            try:
                answer = super().__call__(*args, **kwargs)
                if not answer.strip():
                    raise ValueError("empty model answer")
                return answer
            except Exception as error:
                self.branch_error = error
                raise

    dataset, oracle = spec["dataset"], method == "oracle"
    if dataset == "pddl":
        module, tasks = None, [spec["tasks"][key] for key in request["ids"]]
    else:
        module, tasks = stream.batch_tasks(spec, request["ids"])
    if [str(task["id"]) for task in tasks] != request["ids"]:
        raise ValueError("AutoGen worker changed the registered task order")
    rows = []
    memory_path = path.parent / method / "g-memory"
    with closing(TrackedChat(spec["model"], manifest.parent / "responses.sqlite", api_base=request["endpoint"],
                             experiment_seed=spec["evaluation_seed"])) as client:
        memory = GMemory(namespace="g-memory", global_config={"working_dir": str(memory_path.parent),
                         "persist_dir": str(memory_path), "read_only": False, "hop": 1}, llm_model=client,
                         embedding_func=EmbeddingFunc(spec["embedding_model"]))
        if memory.memory_size != spec["support_records"] + request["start"]:
            raise ValueError("AutoGen library size does not match the registered prefix")
        for index, task in enumerate(tasks, start=request["start"]):
            before = memory.memory_size
            client.branch_error = None
            adapter = GMemoryRetrievalAdapter(insight_catalog=load_insight_catalog(memory_path))
            row = counterfactual_task(spec, task, memory, client, module, path.parent, adapter, oracle=oracle)
            if client.branch_error is not None:
                raise RuntimeError(f"an LLM request failed during {dataset}/{task['id']}") from client.branch_error
            if memory.memory_size != before + 1:
                raise ValueError("a measured task must commit exactly one trajectory")
            row.update(memory_records_before=before, memory_records_after=memory.memory_size)
            if not oracle:
                row["partition"] = "fit" if index < len(spec["split"]["fit"]) else "dev"
            rows.append(row)
            show_progress(f"{dataset} autogen/{method}", index + 1, request["total"], str(task["id"]))
    save(path.parent / "rows.json", rows)


def run_measured(root, registered, endpoint, *, execute):
    from ..interactive_progress import run_logged

    spec, method = registered["spec"], registered["method"]
    split = spec["split"]
    ids = split["test"] if method == "oracle" else split["fit"] + split["dev"]
    initial = Path(registered["initial_memory"])
    initial_hashes = {method: registered["initial_memory_sha256"]}
    manifest = root / "manifest.json"
    identity = digest(registered)
    path = root / "evaluate"
    if execute:
        locked(manifest, registered)
    elif stream.read(manifest) != registered:
        raise ValueError(f"recorded {method} manifest changed: {manifest}")
    rows, batches, previous = stream.read_batches(path, ids, identity, initial_hashes, (method,))
    if execute and len(rows) < len(ids):
        if model_identity(endpoint, spec["model"]) != registered["model_identity"]:
            raise ValueError(f"{endpoint} serves a different Ollama model or template for {spec['dataset']}")
        os.environ["PYTHONHASHSEED"] = str(spec["order_seed"])
        path.mkdir(exist_ok=True)
        for start in range(len(rows), len(ids), spec["commit_every"]):
            part = ids[start:start + spec["commit_every"]]
            with TemporaryDirectory(prefix=".pending-", dir=path) as directory:
                pending = Path(directory)
                memory = pending / method / "g-memory"
                clone_memory(batches[-1] / method / "g-memory" if batches else initial, memory)
                request = pending / "request.json"
                save(request, {"manifest": str(manifest), "identity": identity, "ids": part, "start": start,
                               "total": len(ids), "endpoint": endpoint})
                run_logged([sys.executable, "-u", "-m", __spec__.name, "--worker-request", str(request)],
                           root / "evaluate.log", cwd=spec["repo"])
                if [row["task_id"] for row in stream.read(pending / "rows.json")] != part:
                    raise ValueError("AutoGen worker omitted or reordered a task")
                stable = memory.with_name("stable")
                clone_memory(memory, stable)
                shutil.rmtree(memory)
                stable.rename(memory)
                hashes = {method: files_identity(memory)}
                if not hashes[method]:
                    raise ValueError("empty AutoGen memory checkpoint")
                save(pending / "commit.json", {"identity": identity, "parent_memory_sha256": previous,
                    "memory_sha256": hashes, "rows_sha256": sha(pending / "rows.json"), "rollout_endpoint": endpoint})
                target = path / f"batch-{start + len(part):06d}"
                pending.rename(target)
                batches.append(target)
                previous = hashes
            for batch in batches[:-1]:
                if (old := batch / method).is_dir():
                    shutil.rmtree(old)
        rows = stream.read_batches(path, ids, identity, initial_hashes, (method,))[0]
    if len(rows) != len(ids):
        raise ValueError(f"{spec['dataset']}/{method} incomplete: {len(rows)}/{len(ids)}")
    return rows


def train(root, registered, rows, *, execute):
    spec = registered["spec"]
    dataset = spec["dataset"]
    metric = native.METRICS[dataset][0]
    split = spec["split"]
    provenance = {"training_mas_type": "autogen", "spec_digest": digest(spec), "labels_digest": digest(rows)}
    target = root / "dynamic_st"
    checkpoint = target / "checkpoint.json"
    if checkpoint.is_file() or not execute:
        metadata = native.benchmark.checkpoint_payload(checkpoint)["training_metadata"]
        if any(metadata.get(key) != value for key, value in provenance.items()):
            raise ValueError("the checkpoint was trained on different AutoGen labels or settings")
        return checkpoint, metadata

    from ..csm_st_worker import dedup_identity
    from ..estimator import PotentialOutcomeExample
    from ..interactive_runtime import event_from_row
    from ..runtime_gate import save_gate_checkpoint
    from ..semantic_features import SemanticTeamFeatureBuilder, SentenceTransformerEmbedder
    from ..st_estimator import STUtilityEstimator
    from ..train_gate import _calibrate_policy

    selected = {part: [row for row in rows if row["partition"] == part] for part in ("fit", "dev")}
    coverage = {}
    for part, subset in selected.items():
        if [row["task_id"] for row in subset] != split[part] or any(row["metric"] != metric for row in subset):
            raise ValueError(f"AutoGen {part} labels changed task order or metric")
        coverage[part] = {"tasks": len(subset), "candidates": sum(len(row["candidates"]) for row in subset),
                          "nonzero_utility": sum(value != 0 for row in subset for value in row["team_utility"])}
    save(root / "coverage.json", coverage)
    if coverage["fit"]["candidates"] < stream.MIN_FIT or not coverage["dev"]["candidates"]:
        raise ValueError(f"{dataset} AutoGen ST requires {stream.MIN_FIT} fit candidates and at least one dev candidate")
    settings = stream.encoder_spec(spec)
    with closing(SentenceTransformerEmbedder(**settings, cache_path=root / "semantic.sqlite")) as encoder:
        builder = SemanticTeamFeatureBuilder(encoder)
        examples = {part: [] for part in selected}
        for part, subset in selected.items():
            for row in subset:
                for index, value in enumerate(row["q_drop"]):
                    event = event_from_row(row, index)
                    examples[part].append(PotentialOutcomeExample(builder.build(event), row["q_use"], value,
                                                                  event.event_id, row["task_id"]))
        options = spec.get("st_options", {"hidden_sizes": [128, 64], "epochs": 10, "beta": .01})
        estimator = STUtilityEstimator(**options, ensemble_size=spec.get("ensemble_size", 12),
            min_samples=stream.MIN_FIT, seed=spec["train_seed"], residual_noise_scale=0., device=spec["train_device"])
        if not estimator.fit(examples["fit"], progress=True):
            raise ValueError("insufficient measured AutoGen fit samples")
        calibration = _calibrate_policy(estimator, examples["dev"], kappas=(0., .5, 1., 1.96), max_drops=1)
        metadata = {**provenance, "dataset": dataset, "metric": metric, "memory_mode": "dynamic",
            "fit_task_ids": split["fit"], "dev_task_ids": split["dev"], "test_task_ids": split["test"],
            "encoder_identity": dedup_identity(encoder, settings), "policy_calibration": calibration,
            "coverage": coverage, "candidate_kinds": sorted({c["memory_type"] for row in rows for c in row["candidates"]})}
        save(target / "training_summary.json", {"metadata": metadata, "estimator_config": estimator.config,
            "diagnostics": estimator.training_diagnostics, "contrastive_pairs": estimator.contrastive_pairs,
            "loss_history": estimator.loss_history})
        save_gate_checkpoint(checkpoint, estimator, feature_version=3,
                             feature_config={"encoder": encoder.config()}, training_metadata=metadata)
    return checkpoint, metadata


def evaluate(root, registered, checkpoint, metadata, endpoint, *, execute):
    from ..native_st_gate import saved_st_policy

    dataset = registered["spec"]["dataset"]
    outputs = {}
    for method in POLICIES:
        config = {**registered, "method": method}
        spec = registered["spec"]
        config["spec"] = {**spec, "host": {**spec["host"], "use_projector": method == native.ARM}}
        if method == "dynamic_st":
            rule = native.ST_RULE[dataset]
            settings = saved_st_policy({"training_metadata": metadata}) if rule == "calibrated" else {
                "kappa": 0., "delta": 0., "max_drops": None}
            config["st"] = {**settings, "rule": rule, "checkpoint": str(checkpoint), "sha256": sha(checkpoint),
                            "encoder_identity": metadata["encoder_identity"]}
        policy_root = root / method
        if method == "oracle":
            config["action_space"] = ORACLE_ACTIONS
            outputs[method] = run_measured(policy_root, config, endpoint, execute=execute)
        else:
            manifest = policy_root / "manifest.json"
            if execute:
                locked(manifest, config)
            elif stream.read(manifest) != config:
                raise ValueError(f"recorded {method} manifest changed: {manifest}")
            outputs[method] = native.evaluate(policy_root, config, endpoint, execute=execute)
    return outputs


def report(root, dataset, by_method):
    baseline = by_method["always_use"]
    identities = [(row["task_id"], row["initial_fingerprint"]) for row in baseline]
    if len({task_id for task_id, _ in identities}) != len(identities):
        raise ValueError("test task repeated across folds")
    metrics = native.METRICS[dataset]
    policies = {}
    for method, rows in by_method.items():
        if [(row["task_id"], row["initial_fingerprint"]) for row in rows] != identities:
            raise ValueError(f"{dataset}/{method} test order or initial environment changed")
        drops = [len(row["drop_ids"]) if method == "oracle" else
                 sum(d["action"] == "DROP" for d in row.get("decisions", ())) for row in rows]
        policies[method] = {"metrics": {m: statistics.mean(stream.score(row, m) for row in rows) for m in metrics},
            "delta_pp_vs_always_use": {m: 100 * statistics.mean(stream.score(row, m) - stream.score(base, m)
                for row, base in zip(rows, baseline, strict=True)) for m in metrics},
            "tasks_with_drop": sum(bool(n) for n in drops), "total_drops": sum(drops)}
    summary = {"dataset": dataset, "mas_type": "autogen", "st_training_mas_type": "autogen",
        "st_rule": native.ST_RULE[dataset], "n": len(baseline), "policies": policies,
        "test_task_order": [task_id for task_id, _ in identities], "oracle_action_space": ORACLE_ACTIONS,
        "oracle_protocol": "post-hoc selection on the Oracle stream with one selected trajectory committed per task"}
    save(root / "results.json", summary)
    lines = [f"# {dataset} dynamic AutoGen with retrained ST", "", f"Test tasks: {len(baseline)}.", "",
             "| Metric | Always Use (%) | Role Projection (%) | Dynamic ST (%) | Oracle (%) |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for metric in metrics:
        scores = " | ".join(f"{100 * policies[method]['metrics'][metric]:.2f}" for method in POLICIES)
        lines.append(f"| {metric} | {scores} |")
    lines += ["", f"ST rule: {native.ST_RULE[dataset]}.",
              f"Oracle is a post-hoc comparison on its own evolving memory. Actions: {ORACLE_ACTIONS}.", ""]
    table = "\n".join(lines)
    (root / "results.md").write_text(table)
    print(table, flush=True)
    return summary


def plan(runs):
    tasks = {part: sum(len(run["spec"]["split"][part]) for run in runs) for part in ("fit", "dev", "test")}
    labels = oracle = 0
    for run in runs:
        spec = run["spec"]
        k = spec["host"]["successful_topk"] + spec["host"]["insights_topk"]
        labels += (len(spec["split"]["fit"]) + len(spec["split"]["dev"])) * spec["repeats"] * (k + 1)
        oracle += len(spec["split"]["test"]) * (k + 2 + (k > 1))
    return {"tasks": tasks, "collection_episode_upper_bound": labels,
            "evaluation_episode_upper_bound": 3 * tasks["test"] + oracle, "policies": POLICIES,
            "oracle_action_space": ORACLE_ACTIONS}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "--worker-request":
        offline_models()
        return batch_worker(Path(argv[1]))
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--datasets", default=native.DEFAULT_DATASETS)
    parser.add_argument("--dynamic-source", type=Path, default=native.DEFAULT_QA_SOURCE)
    parser.add_argument("--pddl-source", type=Path, default=native.DEFAULT_PDDL_SOURCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--endpoint", help="Use a matching Ollama replica for the selected datasets")
    parser.add_argument("--repeats", type=int, help="Override the registered paired diagnostic repeats")
    parser.add_argument("--commit-every", type=int, help="Override the registered batch size")
    parser.add_argument("--train-device", help="Override the ST training device")
    parser.add_argument("--stage", default="all", choices=("plan", "collect", "train", "evaluate", "report", "all"))
    args = parser.parse_args(argv)
    datasets = tuple(dict.fromkeys(args.datasets.split(",")))
    if set(datasets) - native.METRICS.keys():
        parser.error("--datasets accepts pddl,alfworld,hotpotqa,fever,2wiki")
    if any(value is not None and value < 1 for value in (args.repeats, args.commit_every)):
        parser.error("repeats and commit-every must be positive")
    output, dynamic_source, pddl_source = (path.resolve() for path in (args.output_dir, args.dynamic_source, args.pddl_source))
    native.benchmark.separate(output, dynamic_source, pddl_source)
    output /= "autogen_retrained"
    prepared = {}
    for dataset in datasets:
        sources = native.pddl_streams(pddl_source) if dataset == "pddl" else [
            native.qa_stream(dynamic_source / dataset, output, dataset)]
        prepared[dataset] = [configure(source, repeats=args.repeats, commit_every=args.commit_every,
                                       train_device=args.train_device) for source in sources]
    if args.stage == "plan":
        result = {dataset: plan(runs) for dataset, runs in prepared.items()}
        print(json.dumps(result, indent=2), flush=True)
        return result

    offline_models()
    results = {}
    for dataset, runs in prepared.items():
        root = output / dataset
        with output_lock(root):
            measured = {method: [] for method in POLICIES}
            for run in runs:
                fold = run["fold"]
                destination = root if fold is None else root / f"fold_{fold:02d}"
                endpoint = args.endpoint or run["spec"]["endpoint"]
                rows = run_measured(destination / "collect", {**run, "method": "collect"}, endpoint,
                                    execute=args.stage in ("collect", "all"))
                if args.stage == "collect":
                    continue
                checkpoint, metadata = train(destination, run, rows, execute=args.stage in ("train", "all"))
                if args.stage == "train":
                    continue
                groups = evaluate(destination, run, checkpoint, metadata, endpoint, execute=args.stage != "report")
                for method, group in groups.items():
                    measured[method].extend(group)
            if args.stage in ("all", "evaluate", "report"):
                results[dataset] = report(root, dataset, measured)
    return results


if __name__ == "__main__":
    main()
