"""Collect Team Utility on a live stream and deploy two independent policies."""
from __future__ import annotations

from contextlib import ExitStack, closing
from dataclasses import replace
import importlib
import json
import math
from pathlib import Path
import random
import shutil
import statistics
import sys
from tempfile import TemporaryDirectory

from .interactive_data import digest, files_identity, locked, save, sha
from .interactive_runtime import candidate_rows, clone_memory, event_from_row, retrieval_check
from .runtime_gate import GMemoryExposureGate
from .types import ExposureAction

ARMS = ("always_use", "dynamic_st")
METRICS = {"alfworld": ("Success",), "hotpotqa": ("Answer F1", "Answer EM"), "fever": ("Accuracy",)}
METRICS["2wiki"] = METRICS["hotpotqa"]
MIN_FIT = 8


def read(path):
    return json.loads(Path(path).read_text())


def score(row, metric):
    value = row["outcome"][metric]
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"invalid {metric}: {row['task_id']} / {value!r}")
    return float(value)


class FixedGate(GMemoryExposureGate):
    def __init__(self, drop=None):
        super().__init__(mode="always_keep")
        self.drop = drop

    def _decide(self, event):
        decision = super()._decide(event)
        if event.memory.memory_id == self.drop:
            return replace(decision, action=ExposureAction.DROP, reason="diagnostic_single_drop")
        return decision


class RetrievalCapture:
    """Capture the native list before prompt exposure or a memory update."""

    def __init__(self, gate, path, task_id, seed, *, reference=None, freeze=False):
        self.gate, self.path, self.task_id, self.seed = gate, path, task_id, seed
        self.reference, self.freeze = reference, freeze
        self.raw = self.observed = None

    def filter_retrieval(self, result, *, query_task, task_state):
        if self.observed is not None or result[1]:
            raise ValueError("expected a single retrieval without failed trajectories")
        result = retrieval_check(self.gate.adapter, result, self.reference, query_task=query_task,
            task_state=task_state, root=self.path, task_id=self.task_id, seed=self.seed,
            drops=[self.gate.drop] if getattr(self.gate, "drop", None) else [])
        self.observed = {"query": query_task, "state": task_state,
                         "candidates": candidate_rows(self.gate.adapter.adapt(result))}
        if self.freeze:
            from causal_diagnostic.memory import FrozenRetrieval

            self.raw = FrozenRetrieval.from_result(result)
        return self.gate.filter_retrieval(result, query_task=query_task, task_state=task_state)


def episode(spec, task, memory, client, gate, seed, path, *, module=None, reference=None, freeze=False):
    """Run the repository's MacNet with fresh task state for every branch."""
    import numpy as np
    from mas.reasoning import ReasoningIO
    from tasks.mas_workflow.macnet.graph_mas import MacNet
    from .features import task_context_metadata
    from .interactive_envs import Episode
    from .interactive_runtime import configure_action_nodes
    from .task_state import reset_task_execution_state

    dataset, task_id = spec["dataset"], str(task["id"])
    random.seed(seed)
    np.random.seed(seed)
    client.experiment_seed = seed
    errors = client.branch_errors
    if hasattr(memory, "insights_cache"):
        memory.insights_cache = []
    memory.current_task_context = None
    with ExitStack() as stack:
        if module:
            env = (module.OfflineFeverEnv if dataset == "fever" else module.OfflineHotpotQAEnv)()
            env.set_env(task)
            task_config = task
            initial = digest([task_id, task["task_main"], task["task_description"]])
        else:
            env = stack.enter_context(closing(Episode(task, spec["repo"], spec["max_steps"])))
            from tasks.prompts import get_dataset_system_prompt, get_task_few_shots

            task_config = {**task["config"], "task_main": env.task_main, "task_description": env.task_description,
                           "few_shots": get_task_few_shots(dataset, task["config"], spec["few_shots"])}
            initial = env.initial_fingerprint

        mas = MacNet()
        mas.build_system(ReasoningIO(llm_model=client), memory, env, spec["host"])
        reset_task_execution_state(mas)
        if module:
            configure = module.configure_fever_sampling if dataset == "fever" else module.configure_hotpotqa_sampling
            instruction = module.FEVER_SYSTEM_PROMPT if dataset == "fever" else module.HOTPOTQA_SYSTEM_PROMPT
            configure(mas, spec["temperature"])
            for agent in (*mas.agents_team.values(), mas._decision_node._agent):
                agent.add_task_instruction(instruction)
            module.seed_everything((seed + int(task_id)) % 2**32)
        else:
            configure_action_nodes(mas, get_dataset_system_prompt(dataset, task["config"]), spec["temperature"])

        gate.set_exposure_agent_ids([*mas.agents_team, mas._decision_node.id])
        gate.begin_task(task_id, task_config)
        hook = RetrievalCapture(gate, path, task_id, seed, reference=reference, freeze=freeze)
        memory.set_retrieval_gate(hook)
        try:
            reward, success = mas.schedule(task_config)
        finally:
            memory.set_retrieval_gate(None)
        if client.branch_errors != errors:
            raise RuntimeError(f"an LLM request failed during {dataset}/{task_id}") from client.last_branch_error
        if hook.observed is None:
            raise ValueError(f"MacNet did not retrieve memory for {dataset}/{task_id}")
        if dataset == "alfworld":
            outcome = {"Success": float(env.won), "steps": env.steps, "invalid_actions": env.invalid_actions}
        elif dataset == "fever":
            outcome = {"Accuracy": float(success), "prediction": env.last_prediction}
        else:
            outcome = {"Answer F1": float(reward), "Answer EM": float(success), "prediction": env.last_prediction}
        logged = gate.end_task(reward, success, outcome_metadata=outcome)
        row = {key: logged[key] for key in ("task_id", "outcome", "exposure_count", "retrieval_fingerprint", "retrieved_count")}
        row.update(hook.observed, seed=seed, initial_fingerprint=initial,
                   task_config=task_context_metadata(task_config),
                   drop_ids=[d["memory_id"] for d in logged["decisions"] if d["action"].upper() == "DROP"])
        return row, hook.raw


def matched(row, baseline, drops):
    keys = ("task_id", "initial_fingerprint", "retrieval_fingerprint", "candidates", "query", "state")
    if any(row[k] != baseline[k] for k in keys) or row["drop_ids"] != drops:
        raise ValueError(f"counterfactual changed retrieval, task state or intervention: {row['task_id']}")


def collect_one(spec, task, memory, client, module, path, adapter):
    from causal_diagnostic.memory import FrozenBranchMemory

    class ReplayMemory(FrozenBranchMemory):
        def retrieve_memory(self, **kwargs):
            return self.apply_retrieval_gate(super().retrieve_memory(**kwargs),
                query_task=kwargs["query_task"], task_state=self.current_task_context.task_description)

    metric, seed = METRICS[spec["dataset"]][0], spec["diagnostic_seed"]
    before = memory.memory_size
    keep = FixedGate()
    keep.adapter = adapter
    baseline, frozen = episode(spec, task, memory, client, keep, seed, path, module=module, freeze=True)
    after = memory.memory_size
    if after != before + 1:
        raise ValueError("the normal KEEP rollout must add exactly one G-Memory record")

    def branch(repeat_seed, candidate=None):
        replay = ReplayMemory(frozen_retrieval=frozen, memory_records=before)
        gate = FixedGate(candidate)
        gate.adapter = adapter
        row, _ = episode(spec, task, replay, client, gate, repeat_seed, path, module=module, reference=baseline)
        matched(row, baseline, [] if candidate is None else [candidate])
        if row["seed"] != repeat_seed or replay.memory_size != before:
            raise ValueError("diagnostic branch changed seed or wrote online memory")
        return row["outcome"]

    candidates = baseline["candidates"]
    uses, dropped, outcomes = [], [[] for _ in candidates], []
    for repeat in range(spec["repeats"]):
        repeat_seed = seed + repeat
        use = baseline["outcome"] if repeat == 0 else branch(repeat_seed)
        uses.append(score({**baseline, "outcome": use}, metric))
        drops = {}
        for index, candidate in enumerate(candidates):
            key = candidate["memory_id"]
            drops[key] = branch(repeat_seed, key)
            dropped[index].append(score({**baseline, "outcome": drops[key]}, metric))
        outcomes.append({"seed": repeat_seed, "keep": use, "single_drop": drops})
    if memory.memory_size != after:
        raise ValueError("diagnostic branches changed the writable library")
    q_use, q_drop = statistics.mean(uses), [statistics.mean(values) for values in dropped]
    return {k: baseline[k] for k in ("task_id", "query", "state", "task_config", "candidates",
        "exposure_count", "initial_fingerprint", "retrieval_fingerprint")} | {
        "metric": metric, "q_use": q_use, "q_drop": q_drop, "team_utility": [q_use - value for value in q_drop],
        "repeats": outcomes, "memory_records_before": before, "memory_records_after": after}


def batch_tasks(spec, ids):
    name = spec["dataset"]
    if name == "alfworld":
        return None, [spec["tasks"][key] for key in ids]
    adapter = "twowiki" if name == "2wiki" else name
    module = importlib.import_module(f"causal_memory_control.{adapter}_experiment")
    loader = module.load_binary_fever if name == "fever" else module.load_hotpotqa
    records = module.resolve_registered_examples(loader(Path(spec["data"])), list(map(int, ids)))
    return module, [module.prepare_example(task) for task in records]


def batch_worker(request_path):
    from .interactive_envs import quiet_native_imports
    quiet_native_imports()
    from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat
    from mas.memory.mas_memory.GMemory import GMemory
    from mas.utils import EmbeddingFunc
    from .gmemory_adapter import GMemoryRetrievalAdapter
    from .insight_metadata import load_insight_catalog
    from .interactive_progress import show_progress
    from .native_st_gate import load_semantic_st_gate
    from .csm_st_worker import dedup_identity

    request_path = Path(request_path)
    pending, request = request_path.parent, read(request_path)
    manifest = Path(request["manifest"])
    spec = read(manifest)
    if digest(spec) != request["spec_digest"]:
        raise ValueError("worker manifest changed")
    root, stage = manifest.parent, request["stage"]
    collecting = stage == "collect"
    arms = ("always_use",) if collecting else ARMS
    module, tasks = batch_tasks(spec, request["ids"])
    if [str(t["id"]) for t in tasks] != request["ids"]:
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

    rows = []
    with ExitStack() as stack:
        seed = spec["diagnostic_seed"] if collecting else spec["evaluation_seed"]
        client = stack.enter_context(closing(TrackedChat(spec["model"], root / "responses.sqlite",
            api_base=request.get("endpoint", spec["endpoint"]), experiment_seed=seed)))
        embedding = EmbeddingFunc(spec["embedding_model"])
        paths = {arm: pending / arm / "g-memory" for arm in arms}
        memories = {arm: GMemory(namespace="g-memory", global_config={"working_dir": str(path.parent),
                    "persist_dir": str(path), "read_only": False, "hop": 1}, llm_model=client,
                    embedding_func=embedding) for arm, path in paths.items()}
        expected_records = spec["support_records"] + request["start"]
        if any(memory.memory_size != expected_records for memory in memories.values()):
            raise ValueError("online library does not match the registered support and committed stream length")
        if not collecting:
            checkpoint = root / "dynamic_st/checkpoint.json"
            if sha(checkpoint) != request["checkpoint_sha256"]:
                raise ValueError("deployment checkpoint changed")
            learned = stack.enter_context(closing(load_semantic_st_gate(checkpoint,
                semantic_cache_path=root / "semantic.sqlite")))
            identity = dedup_identity(learned.feature_builder.embedder, encoder_spec(spec))
            if identity != read(checkpoint)["training_metadata"]["encoder_identity"]:
                raise ValueError("deployment encoder differs from the training encoder")
        for index, task in enumerate(tasks, start=request["start"]):
            if collecting:
                adapter = GMemoryRetrievalAdapter(insight_catalog=load_insight_catalog(paths["always_use"]))
                row = collect_one(spec, task, memories["always_use"], client, module, pending, adapter)
                row["partition"] = "fit" if index < len(spec["split"]["fit"]) else "dev"
            else:
                row, reference = {"task_id": str(task["id"])}, None
                for arm in arms:
                    memory = memories[arm]
                    gate = FixedGate() if arm == "always_use" else learned
                    gate.adapter = GMemoryRetrievalAdapter(insight_catalog=load_insight_catalog(paths[arm]))
                    before = memory.memory_size
                    result, _ = episode(spec, task, memory, client, gate, spec["evaluation_seed"],
                                         pending, module=module, reference=reference)
                    if memory.memory_size != before + 1:
                        raise ValueError(f"{arm} did not save one executed test experience")
                    result.update(memory_records_before=before, memory_records_after=before+1)
                    row[arm] = result
                    if index == 0 and arm == "always_use":
                        reference = result
                if index == 0:
                    left, right = (row[arm] for arm in ARMS)
                    matched(right, left, right["drop_ids"])
                    if (left["memory_records_before"] != right["memory_records_before"] or
                            (not right["drop_ids"] and left["outcome"] != right["outcome"])):
                        raise ValueError("test arms did not start from the same library and matched outcome")
            rows.append(row)
            show_progress(f"{spec['dataset']} {stage}", index+1, request["total"], str(task["id"]))
    save(pending / "rows.json", rows)


def read_batches(path, ids, identity, initial_hashes, arms):
    """Read the committed prefix. Older rows remain auditable after memory pruning."""
    rows, batches, previous = [], [], initial_hashes
    sizes = {}
    for batch in sorted(path.glob("batch-*")):
        record = read(batch / "commit.json")
        part = read(batch / "rows.json")
        end = len(rows) + len(part)
        if (record["identity"] != identity or record["parent_memory_sha256"] != previous
                or record["rows_sha256"] != sha(batch / "rows.json") or not part
                or batch.name != f"batch-{end:06d}" or [r["task_id"] for r in part] != ids[len(rows):end]):
            raise ValueError(f"invalid committed stream prefix: {batch}")
        for row in part:
            for arm in arms:
                current = row if len(arms) == 1 else row[arm]
                if (current["task_id"] != row["task_id"] or
                        (arm in sizes and current["memory_records_before"] != sizes[arm]) or
                        current["memory_records_after"] != current["memory_records_before"] + 1):
                    raise ValueError(f"invalid memory transition: {batch} / {arm}")
                sizes[arm] = current["memory_records_after"]
            rows.append(row)
        previous = record["memory_sha256"]
        batches.append(batch)
    if batches and any(files_identity(batches[-1] / arm / "g-memory") != previous[arm] for arm in arms):
        raise ValueError(f"latest committed memory changed: {batches[-1]}")
    return rows, batches, previous


def stream(root, spec, stage, initial, *, execute=True, endpoint=None):
    from .interactive_progress import run_logged

    collecting = stage == "collect"
    arms = ("always_use",) if collecting else ARMS
    ids = spec["split"]["fit"] + spec["split"]["dev"] if collecting else spec["split"]["test"]
    checkpoint = None if collecting else sha(root / "dynamic_st/checkpoint.json")
    model = read(root / "model_identity.json")
    input_hash = digest({"spec": spec, "model_identity": model, "stage": stage, "checkpoint_sha256": checkpoint})
    initial_hashes = {arm: files_identity(initial) for arm in arms}
    path = root / stage
    rows, batches, previous = read_batches(path, ids, input_hash, initial_hashes, arms)
    if not execute:
        if len(rows) != len(ids):
            raise ValueError(f"{spec['dataset']} {stage} is incomplete: {len(rows)}/{len(ids)}")
        return rows
    path.mkdir(exist_ok=True)
    for start in range(len(rows), len(ids), spec["commit_every"]):
        part = ids[start:start + spec["commit_every"]]
        with TemporaryDirectory(prefix=".pending-", dir=path) as directory:
            pending = Path(directory)
            for arm in arms:
                source = batches[-1] / arm / "g-memory" if batches else initial
                clone_memory(source, pending / arm / "g-memory")
            request = pending / "request.json"
            save(request, {"manifest": str(root / "manifest.json"), "spec_digest": digest(spec),
                "stage": stage, "ids": part, "start": start, "total": len(ids), "checkpoint_sha256": checkpoint,
                "endpoint": endpoint or spec["endpoint"]})
            run_logged([sys.executable, "-u", "-m", "causal_memory_control.run_dynamic_st_benchmark",
                        "--worker-request", str(request)], root / "logs" / f"{stage}.log", cwd=spec["repo"])
            completed = read(pending / "rows.json")
            if [r["task_id"] for r in completed] != part:
                raise ValueError("worker omitted or reordered a task")
            # Backup after the worker closes SQLite so committed WAL data is included.
            memory_hashes = {}
            for arm in arms:
                memory = pending / arm / "g-memory"
                stable = memory.with_name("stable")
                clone_memory(memory, stable)
                shutil.rmtree(memory)
                stable.rename(memory)
                memory_hashes[arm] = files_identity(memory)
                if not memory_hashes[arm]:
                    raise ValueError(f"empty memory checkpoint for {arm}")
            save(pending / "commit.json", {"identity": input_hash, "parent_memory_sha256": previous,
                "memory_sha256": memory_hashes, "rows_sha256": sha(pending / "rows.json"),
                "rollout_endpoint": endpoint or spec["endpoint"]})
            target = path / f"batch-{start+len(part):06d}"
            pending.rename(target)
            previous = memory_hashes
            batches.append(target)
        for batch in batches[:-1]:
            for arm in arms:
                old = batch / arm
                if old.is_dir():
                    shutil.rmtree(old)
    return read_batches(path, ids, input_hash, initial_hashes, arms)[0]


def label_coverage(rows, spec):
    expected = spec["split"]
    coverage = {}
    for part in ("fit", "dev"):
        selected = [r for r in rows if r["partition"] == part]
        if [r["task_id"] for r in selected] != expected[part]:
            raise ValueError(f"invalid {part} collection order")
        for row in selected:
            ids = [c["memory_id"] for c in row["candidates"]]
            seeds = list(range(spec["diagnostic_seed"], spec["diagnostic_seed"] + spec["repeats"]))
            if (len(row["q_drop"]) != len(ids) or len(ids) != len(set(ids))
                    or [r["seed"] for r in row["repeats"]] != seeds
                    or any(set(repeat["single_drop"]) != set(ids) for repeat in row["repeats"])
                    or row["metric"] != METRICS[spec["dataset"]][0]
                    or row["team_utility"] != [row["q_use"] - q for q in row["q_drop"]]):
                raise ValueError(f"invalid measured labels for {row['task_id']}")
        coverage[part] = {"tasks": len(selected), "tasks_with_candidates": sum(bool(r["candidates"]) for r in selected),
                          "candidates": sum(len(r["candidates"]) for r in selected),
                          "nonzero_utility": sum(value != 0 for r in selected for value in r["team_utility"])}
    return coverage


def encoder_spec(spec):
    return {"model": spec["semantic_model"], "revision": spec["semantic_revision"],
            "chunk_tokens": spec["semantic_chunk_tokens"]}


def train(root, spec, rows):
    from .csm_st_worker import dedup_identity
    from .estimator import PotentialOutcomeExample
    from .runtime_gate import save_gate_checkpoint
    from .semantic_features import SentenceTransformerEmbedder, SemanticTeamFeatureBuilder
    from .st_estimator import STUtilityEstimator
    from .train_gate import _calibrate_policy

    coverage = label_coverage(rows, spec)
    save(root / "coverage.json", coverage)
    print(json.dumps(coverage, ensure_ascii=False), flush=True)
    if coverage["fit"]["candidates"] < MIN_FIT or coverage["dev"]["candidates"] == 0:
        raise ValueError(f"{spec['dataset']}: need at least {MIN_FIT} fit candidates and one dev candidate")
    fit_ids, dev_ids = set(spec["split"]["fit"]), set(spec["split"]["dev"])
    target = root / "dynamic_st"
    checkpoint = target / "checkpoint.json"
    provenance = {"spec_digest": digest(spec), "labels_digest": digest(rows), "coverage": coverage}
    locked(target / "inputs.json", provenance)
    if checkpoint.exists():
        if not (target / "training_summary.json").is_file() or any(
                read(checkpoint)["training_metadata"].get(key) != val for key, val in provenance.items()):
            raise ValueError("training artifacts are incomplete or changed")
        return
    settings = encoder_spec(spec)
    with closing(SentenceTransformerEmbedder(**settings, cache_path=root / "semantic.sqlite")) as encoder:
        identity = dedup_identity(encoder, settings)
        builder = SemanticTeamFeatureBuilder(encoder)
        fit, dev = [], []
        for row in rows:
            examples = fit if row["task_id"] in fit_ids else dev
            for index, q_drop in enumerate(row["q_drop"]):
                event = event_from_row(row, index)
                examples.append(PotentialOutcomeExample(builder.build(event), row["q_use"], q_drop,
                                                         event.event_id, row["task_id"]))
        estimator = STUtilityEstimator(ensemble_size=12, min_samples=MIN_FIT, hidden_sizes=(128, 64),
            epochs=10, beta=.01, seed=spec["train_seed"], residual_noise_scale=0., device=spec["train_device"])
        if not estimator.fit(fit, progress=True):
            raise ValueError("insufficient measured dynamic fit samples")
        calibration = _calibrate_policy(estimator, dev, kappas=(0., .5, 1., 1.96), max_drops=1)
        metadata = {**provenance, "dataset": spec["dataset"], "metric": METRICS[spec["dataset"]][0],
            "memory_mode": "dynamic", "fit_task_ids": sorted(fit_ids), "dev_task_ids": sorted(dev_ids),
            "training_task_ids": sorted(fit_ids | dev_ids), "test_task_ids": spec["split"]["test"],
            "encoder_identity": identity, "policy_calibration": calibration,
            "candidate_kinds": sorted({candidate["memory_type"] for row in rows for candidate in row["candidates"]})}
        save(target / "training_summary.json", {"metadata": metadata, "estimator_config": estimator.config,
            "diagnostics": estimator.training_diagnostics, "contrastive_pairs": estimator.contrastive_pairs,
            "loss_history": estimator.loss_history})
        save_gate_checkpoint(checkpoint, estimator, feature_version=3,
            feature_config={"encoder": encoder.config()}, training_metadata=metadata)


def report(root, spec, rows):
    from .interactive_report import interval

    groups = [spec["tasks"][r["task_id"]]["group"] for r in rows] if spec["dataset"] == "alfworld" else [r["task_id"] for r in rows]
    metrics = {}
    for metric in METRICS[spec["dataset"]]:
        keep = [score(r["always_use"], metric) for r in rows]
        learned = [score(r["dynamic_st"], metric) for r in rows]
        deltas = [b-a for a, b in zip(keep, learned, strict=True)]
        metrics[metric] = {"always_use": statistics.mean(keep), "dynamic_st": statistics.mean(learned),
            "delta_pp": 100*statistics.mean(deltas), "delta_ci95_pp": [100*x for x in interval(deltas, groups=groups)],
            "improved": sum(d > 0 for d in deltas), "harmed": sum(d < 0 for d in deltas), "tied": sum(d == 0 for d in deltas)}
    result = {"dataset": spec["dataset"], "n": len(rows), "test_task_order": spec["split"]["test"],
        "training_coverage": read(root / "coverage.json"), "metrics": metrics,
        "policy_calibration": read(root / "dynamic_st/checkpoint.json")["training_metadata"]["policy_calibration"]["selected"],
        "tasks_with_drop": sum(bool(r["dynamic_st"]["drop_ids"]) for r in rows),
        "different_retrieval_tasks": sum(r["dynamic_st"]["retrieval_fingerprint"] !=
            r["always_use"]["retrieval_fingerprint"] for r in rows),
        "design": "same frozen support at start; independent native G-Memory updates after each test task",
        "interval_note": "Paired task/scene bootstrap describes the registered stream order."}
    save(root / "comparison.json", result)
    lines = [f"# {spec['dataset']} dynamic ST", "", f"Test tasks: {len(rows)}. Tasks with a DROP: {result['tasks_with_drop']}.", "",
             "| Metric | Always Use (%) | Dynamic ST (%) | Delta (pp) |", "| --- | ---: | ---: | ---: |"]
    for name, v in metrics.items():
        lines.append(f"| {name} | {100*v['always_use']:.2f} | {100*v['dynamic_st']:.2f} | {v['delta_pp']:+.2f} |")
    (root / "comparison.md").write_text("\n".join([*lines, ""]))
    print("\n".join(lines), flush=True)
    return result
