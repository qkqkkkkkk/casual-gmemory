"""Run the dynamic G-Memory baselines, log audit, and shared-snapshot interventions."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing, ExitStack
from copy import deepcopy
from dataclasses import replace
import importlib
import json
from pathlib import Path
import random
import shutil
import sqlite3
import statistics
import sys
from tempfile import TemporaryDirectory

from . import run_online_st_benchmark as online
from .interactive_data import alf_inventory, digest, files_identity, locked, save, sha
from .runtime_gate import GMemoryExposureGate
from .types import ExposureAction

SCHEMA = "dynamic-gmemory-experiments-v1"
BASELINES = ("always_use", "semantic_st", "always_global_drop", "random_matched",
             "random_single", "similarity_matched")
KINDS = ("trajectory", "insight")
WORKER = "causal_memory_control.run_dynamic_memory_experiments"


def drops(row):
    return tuple(d["memory_id"] for d in row["decisions"] if d["action"].lower() == "drop")


def stable_rng(*parts):
    return random.Random(int(digest(parts), 16))


def in_scope(gate, candidate):
    if gate is None or candidate.memory_type not in gate.candidate_kinds:
        return False
    ranks = (gate.candidate_kind_ranks.get(candidate.memory_type, ())
             if gate.candidate_kind_ranks is not None else gate.candidate_ranks)
    return ranks is None or candidate.metadata["retrieval_index"] + 1 in ranks


def budget_of(row, chosen=None):
    selected = set(drops(row) if chosen is None else chosen)
    return Counter(d["memory_type"] for d in row["decisions"] if d["memory_id"] in selected)


def select_matched(candidates, budget, *, rng=None, score=None):
    """Match the ST arm's per-type budget up to the eligible supply in this arm."""
    selected = []
    for kind in KINDS:
        pool = [c for c in candidates if c.memory_type == kind]
        count = min(budget.get(kind, 0), len(pool))
        if not count:
            continue
        if score is None:
            chosen = rng.sample(pool, count)
        else:
            chosen = sorted(pool, key=lambda c: (score(c), c.memory_id))[:count]
        selected.extend(c.memory_id for c in chosen)
    return tuple(selected)


class SelectionGate(GMemoryExposureGate):
    """Apply a fixed or score-free selector at the same prompt boundary as ST."""

    def __init__(self, selector=None, *, method="always_use", capture=False):
        super().__init__(mode="always_keep")
        self.selector = selector
        self.method = method
        self.capture = capture

    def begin_task(self, task_id, task_config):
        super().begin_task(task_id, task_config)
        self.raw_retrieval = None
        self.budget = {}

    def filter_retrieval(self, result, *, query_task, task_state="", **kwargs):
        if self.capture:
            self.raw_retrieval = deepcopy(result)
        super().filter_retrieval(result, query_task=query_task, task_state=task_state, **kwargs)
        if self.selector is None:
            return result
        retrieval = self.adapter.adapt(result)
        selected, budget = self.selector(retrieval, query_task)
        selected = set(selected)
        if not selected <= retrieval.raw_by_id.keys():
            raise ValueError(f"planned drops are absent from retrieval: {self._task_id}")
        self.budget = dict(budget)
        self._task_decisions = [
            replace(d, action=ExposureAction.DROP, reason=self.method)
            if d.memory_id in selected else d for d in self._task_decisions
        ]
        kept = lambda ids: [retrieval.raw_by_id[key] for key in ids if key not in selected]
        return kept(retrieval.successful_ids), list(result[1]), kept(retrieval.insight_ids)

    def end_task(self, *args, **kwargs):
        return {**super().end_task(*args, **kwargs), "mode": self.method,
                "requested_drop_budget": self.budget}


def baseline_gate(arm, scorer, st_row, embedding, rng):
    budget = budget_of(st_row)

    def select(retrieval, query):
        if arm == "always_global_drop":
            return tuple(c.memory_id for c in retrieval.candidates), Counter(c.memory_type for c in retrieval.candidates)
        eligible = [c for c in retrieval.candidates if in_scope(scorer, c)]
        if arm == "random_single":
            return tuple(c.memory_id for c in rng.sample(eligible, min(len(eligible), 1))), {"all": 1}
        score = None
        if arm == "similarity_matched" and budget:
            from numpy.linalg import norm
            import numpy as np

            query_vector = np.asarray(embedding.embed_query(query), dtype=float)

            def score(candidate):
                raw = retrieval.raw_by_id[candidate.memory_id]
                text = raw.task_main if candidate.memory_type == "trajectory" else candidate.content
                vector = np.asarray(embedding.embed_query(text), dtype=float)
                scale = norm(query_vector) * norm(vector)
                return float(np.dot(query_vector, vector) / scale) if scale else 0.

        return select_matched(eligible, budget, rng=rng, score=score), budget

    return SelectionGate(select, method=arm)


def development_tasks(args, spec):
    """Reserve development IDs without reading any evaluation outcomes."""
    from .st_policy import validate_st_checkpoint

    meta = validate_st_checkpoint(spec["checkpoint"])["training_metadata"]
    excluded = {str(i) for key in ("training_task_ids", "fit_task_ids", "dev_task_ids", "test_task_ids")
                for i in meta.get(key, ())}
    excluded.update(map(str, spec["task_ids"]))
    rng = stable_rng(args.development_seed, args.dataset)
    if args.dataset in online.QA:
        directory = "fever_oracle_recipient" if args.dataset == "fever" else "hotpotqa_oracle_recipient"
        data = importlib.import_module(f"causal_diagnostic.{directory}.data")
        loader = data.load_binary_fever if args.dataset == "fever" else data.load_hotpotqa
        snapshot = online.frozen.read(Path(spec["memory_dir"]) / "causal_snapshot_manifest.json")
        excluded.update(map(str, snapshot["support_ids"]))
        registered = loader(Path(spec["data"]))
        key = "claim" if args.dataset == "fever" else "question"

        def normalized(row):
            return " ".join(row[key].casefold().split())

        blocked = [row for row in registered if str(row["id"]) in excluded]
        if {str(row["id"]) for row in blocked} != excluded:
            raise ValueError("cannot verify the registered QA partitions against their source")
        blocked_questions = {normalized(row) for row in blocked}
        if args.development_data is None:
            # The QA manifest reserves a nominal training pool larger than the
            # tasks actually used by some heads. The explicit fit/dev IDs above
            # and the entire registered test slice remain excluded.
            pool = [{"id": row["id"], "group": row["id"]} for row in registered
                    if str(row["id"]) not in excluded and normalized(row) not in blocked_questions]
        else:
            path = args.development_data.resolve()
            identifier = "id" if args.dataset == "fever" else "hotpot_id"
            blocked_ids = {row[identifier] for row in blocked}
            pool = [{"id": row["id"], "group": row["id"]} for row in loader(path)
                    if row[identifier] not in blocked_ids and normalized(row) not in blocked_questions]
            spec["data"] = str(path)
            spec["source_sha256"][str(path)] = sha(path)
    else:
        config = online.frozen.read(args.source_dir / "benchmark_manifest.json")
        sources = [config]
        original = args.source_dir / "partial_diagnostic/source_manifest.json"
        if original.is_file():
            sources.append(online.frozen.read(original))
            spec["source_sha256"][str(original)] = sha(original)
        blocked_scenes = set()
        for source in sources:
            data = source["experiments"]["alfworld"]
            excluded.update(i for ids in data["split"].values() for i in ids)
            blocked_ids = (set(data["split"]["test"]) if args.alfworld_dev_scope == "task"
                           else set(excluded))
            blocked_scenes.update(t["group"] for t in data["tasks"] if t["id"] in blocked_ids)
        inventory, _ = alf_inventory(Path.cwd())
        pool = [t for t in inventory if t["official_split"] == "train"
                and t["id"] not in excluded and t["group"] not in blocked_scenes]
    pool.sort(key=lambda task: task["id"])
    if len(pool) < args.development_count:
        raise ValueError(f"only {len(pool)} unused development tasks for {args.dataset}; "
                         f"requested {args.development_count}")
    return rng.sample(pool, args.development_count)


def prepare(args):
    jobs, manifest = online.prepare_jobs(args)
    if args.experiment == "snapshots":
        if len(jobs) != 1:
            raise ValueError("snapshot experiments require a single independent development stream")
        root, _, spec, identity = jobs[0]
        jobs = [(root, development_tasks(args, spec), spec, identity)]
    for root, tasks, spec, _ in jobs:
        if args.order_seed is not None:
            stable_rng(args.order_seed, root.name).shuffle(tasks)
        if args.rollout_seed is not None:
            spec["seed"] = args.rollout_seed
        spec.update(task_ids=[task["id"] for task in tasks], n=len(tasks), experiment=args.experiment,
                    random_seed=args.random_seed, stream=root.name)
        if args.experiment == "snapshots":
            spec.update(repeats=args.repeats, exploration_candidates=args.exploration_candidates,
                        development_seed=args.development_seed,
                        development_scope=args.alfworld_dev_scope if args.dataset == "alfworld" else "task",
                        memory_mode="shared_dynamic_retrieval_snapshot")
    files = (Path(__file__), Path(__file__).with_name("online_memory_audit.py"))
    manifest["implementation_sha256"].update({str(path): sha(path) for path in files})
    manifest.update(schema=SCHEMA, experiment=args.experiment, n=sum(len(t) for _, t, _, _ in jobs),
                    streams={root.name: spec for root, _, spec, _ in jobs},
                    stream_paths={root.name: str(root.relative_to(args.output_dir)) for root, _, _, _ in jobs},
                    order_seed=args.order_seed)
    return jobs, manifest


def snapshot_branches(task, task_id, reference_row, observed, reference_gate, scorer, spec, run, client_for):
    from causal_diagnostic.memory import FrozenBranchMemory, FrozenRetrieval

    class ReplayMemory(FrozenBranchMemory):
        def retrieve_memory(self, **kwargs):
            return self.apply_retrieval_gate(
                super().retrieve_memory(**kwargs), query_task=kwargs["query_task"],
                task_state=self.current_task_context.task_description,
            )

    frozen = FrozenRetrieval.from_result(reference_gate.raw_retrieval)
    before = reference_row["memory_records_before"]
    retrieval = reference_gate.adapter.adapt(reference_gate.raw_retrieval)
    eligible = [c for c in retrieval.candidates if in_scope(scorer, c)]

    def measure(gate, repeat):
        memory = ReplayMemory(frozen_retrieval=frozen, memory_records=before)
        gate.adapter = reference_gate.adapter
        seed = (spec["seed"] + repeat) % 2**32
        row, actual = run(task, memory, gate, client_for(seed), {**spec, "seed": seed}, observed)
        if memory.memory_size != before or actual != observed:
            raise ValueError(f"snapshot candidates changed or were written: {task_id}")
        return row

    scored = measure(scorer, 0)
    selected = drops(scored)
    rng = stable_rng(spec["random_seed"], spec["stream"], task_id, "snapshot")
    random_ids = select_matched(eligible, budget_of(scored), rng=rng)
    remaining = [c.memory_id for c in eligible if c.memory_id not in selected]
    exploring = rng.sample(remaining, min(spec["exploration_candidates"], len(remaining)))
    probes = (*selected, *exploring)
    repeats = []

    for repeat in range(spec["repeats"]):
        keep = reference_row if repeat == 0 else measure(SelectionGate(), repeat)
        measured = {frozenset(): keep}
        if repeat == 0:
            measured[frozenset(selected)] = scored if selected else keep
            if not selected and scored["outcome"] != keep["outcome"]:
                raise ValueError(f"same snapshot and exposure diverged: {task_id}")

        def branch(ids):
            key = frozenset(ids)
            if key not in measured:
                gate = SelectionGate(lambda *_: (ids, {}), method="snapshot_intervention")
                measured[key] = measure(gate, repeat)
            result = measured[key]
            if set(drops(result)) != set(ids):
                raise ValueError(f"wrong snapshot intervention: {task_id}")
            return result["outcome"]

        repeats.append({"seed": (spec["seed"] + repeat) % 2**32, "always_use": branch(()),
                        "semantic_st": branch(selected), "random_matched": branch(random_ids),
                        "single_drop": {candidate: branch((candidate,)) for candidate in probes}})
    return {"task_id": task_id, "snapshot": observed, "snapshot_digest": digest(observed),
            "memory_records_before": before, "memory_records_after": before + 1,
            "reference": reference_row["outcome"], "semantic_st_decisions": scored["decisions"],
            "st_drop_ids": selected, "random_drop_ids": random_ids, "exploration_ids": exploring,
            "eligible_ids": [c.memory_id for c in eligible], "repeats": repeats}


def worker(request_path):
    from .interactive_envs import Episode, quiet_native_imports
    quiet_native_imports()
    from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat
    from mas.memory.mas_memory.GMemory import GMemory
    from mas.utils import EmbeddingFunc
    from .csm_st_worker import dedup_identity
    from .gmemory_adapter import GMemoryRetrievalAdapter
    from .insight_metadata import load_insight_catalog
    from .interactive_progress import show_progress
    from .native_st_gate import load_semantic_st_gate

    request = online.frozen.read(request_path)
    pending, output, spec = request_path.parent, Path(request["stream"]), request["spec"]
    name, batch = spec["dataset"], request["batch"]
    snapshot = spec["experiment"] == "snapshots"
    arms = ("always_use",) if snapshot else BASELINES
    module, tasks = online.qa_tasks(spec, batch) if name in online.QA else (None, batch)

    with ExitStack() as stack:
        clients = {}

        def client_for(seed):
            if seed not in clients:
                client = SeededCachedChat(spec["model"], output / "responses.sqlite",
                                          api_base=spec["endpoint"], experiment_seed=seed)
                stack.callback(client.close)
                clients[seed] = client
            return clients[seed]

        client = client_for(spec["seed"])
        embedding = EmbeddingFunc(spec["embedding_model"])
        paths = {arm: pending / arm / "g-memory" for arm in arms}
        memories = {arm: GMemory(namespace="g-memory", global_config={"working_dir": str(path.parent),
                  "persist_dir": str(path), "read_only": False, "hop": 1}, llm_model=client,
                  embedding_func=embedding) for arm, path in paths.items()}
        scorer = None
        if spec["checkpoint"]:
            scorer = load_semantic_st_gate(spec["checkpoint"], memory_dir=paths["always_use"],
                                            semantic_cache_path=output / "semantic.sqlite",
                                            deletion_rule=spec["policy"]["rule"])
            stack.callback(scorer.close)
            expected = spec["encoder_identity"]
            if expected is not None:
                keys = ("model", "revision", "chunk_tokens")
                if dedup_identity(scorer.feature_builder.embedder, {k: spec["encoder"][k] for k in keys}) != expected:
                    raise ValueError("loaded semantic encoder differs from the fitted encoder")
        env = (getattr(module, "OfflineFeverEnv" if name == "fever" else "OfflineHotpotQAEnv")()
               if module else online.frozen.native_env(name, spec["episode_max_steps"]))
        if module is None:
            stack.callback(env.close)

        def run(task, memory, gate, branch_client, branch_spec, reference):
            if module:
                return online.run_qa_episode(task, module, env, memory, branch_client, gate,
                                             branch_spec, output, reference)
            return online.frozen.run_episode(task, env, memory, branch_client, gate, branch_spec, output, reference)

        rows = []
        for index, (entry, task) in enumerate(zip(batch, tasks, strict=True), start=request["start"]):
            task_id = entry["id"]
            if snapshot and name == "alfworld":
                for path, expected in task["files"].items():
                    if sha(path) != expected:
                        raise ValueError(f"registered ALFWorld development game changed: {path}")
                initial = Episode(task, Path.cwd(), spec["episode_max_steps"])
                try:
                    goal = initial.task_description
                finally:
                    initial.close()
                task = {**task, "native_task": {"gamefile": task["config"]["env_kwargs"]["gamefile"], "goal": goal}}
            pair = {"task_id": task_id}
            reference = None
            for arm in arms:
                memory = memories[arm]
                before = memory.memory_size
                if arm == "always_use":
                    gate = SelectionGate(capture=snapshot)
                elif arm == "semantic_st":
                    gate = scorer or SelectionGate(method="fallback_always_keep")
                else:
                    gate = baseline_gate(arm, scorer, pair["semantic_st"], embedding,
                                         stable_rng(spec["random_seed"], spec["stream"], task_id, arm))
                gate.adapter = GMemoryRetrievalAdapter(insight_catalog=load_insight_catalog(paths[arm]))
                row, observed = run(task, memory, gate, client, spec, reference if index == 0 else None)
                if memory.memory_size != before + 1:
                    raise ValueError(f"reference or policy did not save one experience: {arm}/{task_id}")
                row.update(memory_records_before=before, memory_records_after=memory.memory_size)
                pair[arm] = row
                if arm == "always_use":
                    reference = observed
            if snapshot:
                pair = snapshot_branches(task, task_id, pair["always_use"], reference, gate, scorer,
                                         spec, run, client_for)
            elif index == 0:
                online.frozen.check_pair(task_id, pair["always_use"], pair["semantic_st"])
            rows.append(pair)
            show_progress(f"动态记忆 {spec['experiment']}", index + 1, len(spec["task_ids"]), str(task_id))
    save(pending / "rows.json", {"spec_digest": digest(spec), "rows": rows})


def run_stream(root, tasks, spec, commit_every):
    from .interactive_progress import run_logged
    from .interactive_runtime import clone_memory

    root.mkdir(parents=True, exist_ok=True)
    arms = ("always_use",) if spec["experiment"] == "snapshots" else BASELINES
    rows, batches = read_stream(root, spec)
    if batches:
        fingerprints = online.frozen.read(batches[-1] / "memory.json")
        if any(files_identity(batches[-1] / arm / "g-memory") != fingerprints[arm] for arm in arms):
            raise ValueError(f"committed memory changed: {batches[-1]}")
    for start in range(len(rows), len(tasks), commit_every):
        batch = tasks[start:start + commit_every]
        with TemporaryDirectory(prefix=".pending-", dir=root) as directory:
            pending = Path(directory)
            for arm in arms:
                if batches or spec["initial_memory"] == "support":
                    source = batches[-1] / arm / "g-memory" if batches else Path(spec["memory_dir"])
                    if not source.is_dir():
                        raise ValueError(f"missing memory snapshot: {source}")
                    clone_memory(source, pending / arm / "g-memory")
            request = pending / "request.json"
            save(request, {"stream": str(root), "start": start, "spec": spec, "batch": batch})
            command = [sys.executable, "-u", "-m", WORKER, "--worker", str(request)]
            run_logged(command, root / "evaluate.log", cwd=Path.cwd())
            result = online.frozen.read(pending / "rows.json")
            if result["spec_digest"] != digest(spec) or [row["task_id"] for row in result["rows"]] != [
                    task["id"] for task in batch]:
                raise ValueError("incomplete or mismatched worker batch")
            fingerprints = {}
            for arm in arms:
                path = pending / arm / "g-memory"
                for database in path.rglob("*.sqlite3"):
                    with closing(sqlite3.connect(database)) as connection:
                        if connection.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()[0]:
                            raise ValueError(f"cannot checkpoint {database}")
                fingerprints[arm] = files_identity(path)
                if not fingerprints[arm]:
                    raise ValueError(f"worker did not save memory: {path}")
            save(pending / "memory.json", fingerprints)
            request.unlink()
            target = root / f"batch-{start + len(batch):06d}"
            pending.rename(target)
            batches.append(target)
            rows.extend(result["rows"])
        if len(batches) > 1:
            for arm in arms:
                obsolete = batches[-2] / arm
                if obsolete.exists():
                    shutil.rmtree(obsolete)
    return rows


def read_stream(root, spec, *, legacy=False):
    rows, batches = [], []
    latest_sizes = {}
    for path in sorted(root.glob("batch-*")):
        if not path.is_dir():
            continue
        block = online.frozen.read(path / ("pairs.json" if legacy else "rows.json"))
        part = block["pairs" if legacy else "rows"]
        end = len(rows) + len(part)
        if (block["spec_digest"] != digest(spec) or not part or path.name != f"batch-{end:06d}"
                or [row["task_id"] for row in part] != spec["task_ids"][len(rows):end]):
            raise ValueError(f"invalid committed task batch: {path}")
        arms = online.ARMS if legacy else BASELINES
        for row in part:
            records = (("reference", row),) if spec.get("experiment") == "snapshots" else (
                (arm, row[arm]) for arm in arms)
            for arm, record in records:
                before, after = record["memory_records_before"], record["memory_records_after"]
                if before != latest_sizes.get(arm, before) or after != before + 1:
                    raise ValueError(f"committed library history is inconsistent: {path}/{arm}")
                latest_sizes[arm] = after
        rows.extend(part)
        batches.append(path)
    return rows, batches


def metric_fields(name):
    return {metric: metric if name in online.QA else metric.lower() for metric in online.METRICS[name]}


def paired_metric(baseline, values, groups):
    from .interactive_report import interval

    delta = [b - a for a, b in zip(baseline, values, strict=True)]
    return {"score": statistics.mean(values), "delta": statistics.mean(delta),
            "paired_95ci": interval(delta, groups=groups),
            "improved": sum(d > 0 for d in delta), "harmed": sum(d < 0 for d in delta)}


def baseline_report(name, rows, groups):
    reports = {}
    for arm in BASELINES:
        trials = [row[arm] for row in rows]
        coverage = sum(bool(drops(trial)) for trial in trials) / len(trials)
        shortfalls = []
        for trial in trials:
            requested = trial["requested_drop_budget"] if "requested_drop_budget" in trial else {}
            observed = budget_of(trial)
            shortfalls.append(sum(requested.values()) - len(drops(trial)) if "all" in requested
                              else sum(max(0, n - observed[k]) for k, n in requested.items()))
        reports[arm] = {"coverage": coverage,
                        "mean_drops": statistics.mean(len(drops(trial)) for trial in trials),
                        "budget_shortfall_tasks": sum(s > 0 for s in shortfalls), "missing_drops": sum(shortfalls),
                        "metrics": {metric: paired_metric([r["always_use"]["outcome"][field] for r in rows],
                            [t["outcome"][field] for t in trials], groups)
                            for metric, field in metric_fields(name).items()}}
        if arm not in ("always_use", "semantic_st"):
            reports[arm]["semantic_st_vs_control"] = {
                metric: paired_metric([t["outcome"][field] for t in trials],
                                      [row["semantic_st"]["outcome"][field] for row in rows], groups)
                for metric, field in metric_fields(name).items()
            }
    return reports


def snapshot_report(name, rows, groups):
    from .online_memory_audit import describe

    policies = ("always_use", "semantic_st", "random_matched")
    result = {"coverage": {
        "semantic_st": sum(bool(row["st_drop_ids"]) for row in rows) / len(rows),
        "random_matched": sum(bool(row["random_drop_ids"]) for row in rows) / len(rows),
    }, "eligible_candidates": sum(len(row["eligible_ids"]) for row in rows), "metrics": {}}
    labels = []
    for metric, field in metric_fields(name).items():
        values = {arm: [statistics.mean(rep[arm][field] for rep in row["repeats"]) for row in rows]
                  for arm in policies}
        groups_of_gains = {"selected": [], "exploration": [], "exploration_on_keep_all": []}
        for row in rows:
            decisions = {d["memory_id"]: d for d in row["semantic_st_decisions"]}
            for key in row["repeats"][0]["single_drop"]:
                gain = statistics.mean(rep["single_drop"][key][field] - rep["always_use"][field]
                                       for rep in row["repeats"])
                selected = key in row["st_drop_ids"]
                groups_of_gains["selected" if selected else "exploration"].append(gain)
                if not row["st_drop_ids"]:
                    groups_of_gains["exploration_on_keep_all"].append(gain)
                decision = decisions[key]
                labels.append({"task_id": row["task_id"], "snapshot_digest": row["snapshot_digest"],
                               "memory_id": key, "memory_type": decision["memory_type"], "metric": metric,
                               "prediction": decision["prediction"], "st_selected": selected,
                               "repeats": len(row["repeats"]), "drop_gain": gain, "team_utility": -gain})
        summaries = {}
        for group, gains in groups_of_gains.items():
            summaries[group] = {**describe(gains), "harmful_memory_fraction": (
                sum(g > 1e-12 for g in gains) / len(gains) if gains else None),
                "beneficial_memory_fraction": (sum(g < -1e-12 for g in gains) / len(gains) if gains else None),
                "zero_utility_fraction": (sum(abs(g) <= 1e-12 for g in gains) / len(gains) if gains else None)}
        result["metrics"][metric] = {
            "policies": {arm: paired_metric(values["always_use"], values[arm], groups) for arm in policies},
            "semantic_st_vs_random_matched": paired_metric(values["random_matched"], values["semantic_st"], groups),
            "candidate_drop_gain": summaries,
        }
    return result, labels


def report(args, jobs, rows):
    groups = [(root.name, task["group"]) for root, tasks, _, _ in jobs for task in tasks]
    name = args.dataset
    if args.experiment == "baselines":
        values = baseline_report(name, rows, groups)
        metrics = {metric: {arm: value["metrics"][metric] for arm, value in values.items()}
                   for metric in metric_fields(name)}
        coverage = {arm: value["coverage"] for arm, value in values.items()}
    else:
        values, labels = snapshot_report(name, rows, groups)
        save(args.output_dir / "dynamic_team_utility.json", labels)
        metrics = {metric: result["policies"] for metric, result in values["metrics"].items()}
        coverage = values["coverage"]
    result = {"schema": SCHEMA, "experiment": args.experiment, "dataset": name, "n": len(rows),
              "paired_ci": "descriptive grouped task bootstrap within one run", "results": values,
              "seed_by_stream": {root.name: spec["seed"] for root, _, spec, _ in jobs}}
    table = [f"# {name} · {args.experiment}", "",
             "| Metric | Policy | N | Score (%) | Delta vs Always Use (pp) | Paired 95% CI (pp) | Drop coverage |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for metric, arms in metrics.items():
        for arm, value in arms.items():
            low, high = value["paired_95ci"]
            table.append(f"| {metric} | {arm} | {len(rows)} | {100*value['score']:.2f} | "
                         f"{100*value['delta']:+.2f} | [{100*low:+.2f}, {100*high:+.2f}] | "
                         f"{100*coverage.get(arm, 0):.1f}% |")
    if args.experiment == "baselines":
        table += ["", "| Policy | Mean drops | Budget shortfall tasks | Missing drops |",
                  "| --- | ---: | ---: | ---: |"]
        for arm, stats in values.items():
            table.append(f"| {arm} | {stats['mean_drops']:.3f} | {stats['budget_shortfall_tasks']} | "
                         f"{stats['missing_drops']} |")
    else:
        table += ["", "| Metric | Candidate group | N | Mean drop gain (pp) | Harmful | Beneficial | Zero |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: |"]
        for metric, value in values["metrics"].items():
            for group, stats in value["candidate_drop_gain"].items():
                mean = "—" if stats["mean"] is None else f"{100*stats['mean']:+.2f}"
                fractions = [stats[f"{kind}_fraction"] for kind in (
                    "harmful_memory", "beneficial_memory", "zero_utility")]
                cells = " | ".join("—" if value is None else f"{100*value:.1f}%" for value in fractions)
                table.append(f"| {metric} | {group} | {stats['n']} | {mean} | {cells} |")
    save(args.output_dir / "results.json", result)
    text = "\n".join(table) + "\n"
    (args.output_dir / "results.md").write_text(text, encoding="utf-8")
    print(text, end="")
    return result


def parse_args(experiment, argv):
    parser = argparse.ArgumentParser(prog=f"{WORKER} {experiment}", add_help=False, allow_abbrev=False)
    parser.add_argument("--random-seed", type=int, default=71)
    parser.add_argument("--rollout-seed", type=int)
    parser.add_argument("--order-seed", type=int)
    if experiment == "snapshots":
        parser.add_argument("--development-count", type=int, default=40)
        parser.add_argument("--development-seed", type=int, default=71)
        parser.add_argument("--development-data", type=Path, help="Additional independent QA development file")
        parser.add_argument("--alfworld-dev-scope", choices=("task", "scene"), default="task")
        parser.add_argument("--repeats", type=int, default=2)
        parser.add_argument("--exploration-candidates", type=int, default=1)
    if "-h" in argv or "--help" in argv:
        parser.print_help()
    options, remaining = parser.parse_known_args(argv)
    args = online.parse_args(remaining)
    vars(args).update(vars(options), experiment=experiment)
    if args.rollout_seed is not None and not 0 <= args.rollout_seed < 2**32:
        parser.error("--rollout-seed must be in [0, 2**32)")
    if experiment == "snapshots":
        if args.dataset == "pddl":
            parser.error("PDDL's 60 registered tasks are used by outer test folds; snapshots require an independent dev set")
        if args.dataset not in online.QA and args.development_data is not None:
            parser.error("--development-data is only for QA")
        if args.task_limit is not None:
            parser.error("use --development-count to limit snapshot tasks")
        if min(args.development_count, args.repeats, args.exploration_candidates) < 1:
            parser.error("development count, repeats and exploration candidates must be positive")
    return args


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) == 2 and argv[0] == "--worker":
        return worker(Path(argv[1]))
    if argv and argv[0] == "audit":
        from .online_memory_audit import main as audit_main

        return audit_main(argv[1:])
    if not argv or argv[0] not in ("baselines", "snapshots"):
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("experiment", choices=("baselines", "audit", "snapshots"))
        parser.parse_args(argv)
        return
    args = parse_args(argv[0], argv[1:])
    root = args.output_dir
    if args.stage == "report":
        result = online.frozen.read(root / "results.json")
        if (result["schema"], result["experiment"], result["dataset"]) != (SCHEMA, args.experiment, args.dataset):
            raise ValueError("result belongs to a different experiment")
        print((root / "results.md").read_text(encoding="utf-8"), end="")
        return result

    jobs, manifest = prepare(args)
    if args.stage == "plan":
        fields = ("n", "task_ids", "policy", "checkpoint", "seed", "memory_mode",
                  "repeats", "exploration_candidates", "development_scope")
        plan = {k: v for k, v in manifest.items() if k not in ("implementation_sha256", "streams")}
        plan["streams"] = {p.name: {k: s[k] for k in fields if k in s} for p, _, s, _ in jobs}
        print(json.dumps(plan, indent=2))
        return manifest

    from .interactive_runtime import model_identity
    from .resume_interactive_dataset import experiment_lock
    from .run_st_encoder_benchmark import offline_models

    root.parent.mkdir(parents=True, exist_ok=True)
    with experiment_lock(root), offline_models():
        if root.is_dir() and any(root.iterdir()) and not (root / "manifest.json").is_file():
            raise ValueError("choose a separate output directory for this experiment")
        locked(root / "manifest.json", manifest)
        if any(not (p / f"batch-{len(t):06d}" / "rows.json").is_file() for p, t, _, _ in jobs):
            hosts = {(s["endpoint"], s["model"]) for _, _, s, _ in jobs}
            if len(hosts) != 1:
                raise ValueError("all streams must use the same Ollama model and endpoint")
            locked(root / "generator.json", model_identity(*hosts.pop()))
        rows = [row for path, tasks, spec, _ in jobs for row in run_stream(path, tasks, spec, args.commit_every)]
        return report(args, jobs, rows)


if __name__ == "__main__":
    main()
