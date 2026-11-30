"""Snapshot-isolated Progress labels, offline ST fitting, and dynamic deployment.

The launcher owns the ordered commit log; each worker owns one task's Chroma
handles. A DROP branch can never publish the next stream state.
"""
from __future__ import annotations

from contextlib import closing
import json
import math
from pathlib import Path
import random
import shutil
import statistics

from .interactive_data import digest, files_identity, locked, save, sha
from .interactive_runtime import (ActionStore, NativeRunner, audit, baseline_for,
                                  clone_memory, event_from_row, execute)

ARMS = ("always_use", "static_st", "dynamic_st")


def read(path):
    return json.loads(Path(path).read_text())


def progress_value(row):
    value = row["outcome"]["progress"]
    if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("PDDL Progress must be finite in [0,1]; invalid-action -1 is not an outcome")
    return float(value)


def check_source(request):
    source = request["source"]
    actual = files_identity(source) if source is not None else {}
    if actual != request["source_sha256"]:
        raise ValueError("pre-task memory snapshot changed")


def verified_support_episode(runner, config, task, seed):
    """Insert a native replay that won a registered support problem."""
    from .interactive_envs import make_expert

    if task["dataset"] != "pddl" or task["id"] not in config["split"]["support"]:
        raise ValueError("only registered PDDL support tasks can seed expert memory")
    plan = make_expert(task, config["repo"], timeout=300, pddl_expert="barman_tyreworld_constructive")
    random.seed(seed)
    client = runner.client
    client.experiment_seed = seed
    calls, hits = client.calls, client.cache_hits
    memory = runner.memory
    memory.init_task_context(plan["query"], plan["state"])
    for step in plan["trajectory"]:
        memory.move_memory_state(step["action"], step["observation"], reward=step["step_reward"])
    context = memory.save_task_context(label=True, feedback="You successfully finished this task!")
    memory.backward(True)
    return {"schema": "pddl-verified-support-v1", "task_id": task["id"], "seed": seed,
        "query": plan["query"], "state": plan["state"], "outcome": plan["validation"],
        "initial_fingerprint": plan["initial_fingerprint"], "trajectory": plan["trajectory"],
        "planner_source": plan["source"], "planner_input_normalization": plan["planner_input_normalization"],
        "message_graph": type(context).to_dict(context), "drop_ids": [],
        "llm_calls": client.calls - calls, "cache_hits": client.cache_hits - hits}


def normal_episode(request, root):
    """Commit exactly one real policy trajectory, never a diagnostic DROP.

    The normal marker allows recovery after any later counterfactual branch
    fails. The copied post-state is not opened by any diagnostic runner.
    """
    config, task = request["config"], request["task"]
    marker = root / "normal_state.json"
    post = root / "post_memory/g-memory"
    if marker.exists():
        saved = read(marker)
        if (saved["input_digest"] != digest(request)
                or saved["post_sha256"] != files_identity(post)
                or saved["row_sha256"] != sha(root / "normal.json")):
            raise ValueError("normal trajectory/checkpoint changed")
        return read(root / "normal.json")
    mutable = root / "mutable/g-memory"
    for path in (mutable.parent, post.parent):
        if path.exists():
            shutil.rmtree(path)
    if request["source"] is not None:
        clone_memory(request["source"], mutable)
    gate, decisions = None, []
    expert_support = request["partition"] == "support" and config.get("support_source") == "verified_expert"
    try:
        if request.get("checkpoint"):
            from .native_st_gate import load_semantic_st_gate
            from .interactive_training import select

            gate = load_semantic_st_gate(request["checkpoint"],
                semantic_cache_path=root / "semantic.sqlite", memory_dir=request["source"])

            def selector(row):
                chosen, scored = select(gate, row)
                decisions.extend(scored)
                return chosen
        else:
            selector = None
        with closing(NativeRunner(config, root, mutable, writable=True)) as runner:
            before = runner.memory.memory_size
            if expert_support:
                row = verified_support_episode(runner, config, task, request["seed"])
            else:
                row = runner.run(task, request["seed"], select_drops=selector)
            after = runner.memory.memory_size
            if after != before + 1:
                raise ValueError("normal episode must add exactly one native G-Memory record")
            row.update(memory_records_before=before, memory_records_after=after,
                       policy_decisions=decisions,
                       policy="verified_expert" if expert_support else request.get("arm", "always_use"))
    finally:
        if gate is not None:
            gate.close()
    clone_memory(mutable, post)
    save(root / "normal.json", row)
    save(marker, {"input_digest": digest(request), "post_sha256": files_identity(post),
                  "row_sha256": sha(root / "normal.json")})
    return row


def collect_task(request, root):
    config, task = request["config"], request["task"]
    dynamic = request["mode"] == "dynamic"
    # This is the behavioral KEEP for repeat zero; it also produces M_(t+1).
    normal = normal_episode(request, root) if dynamic else None
    store = ActionStore(root / "actions", {"input_digest": digest(request),
        "memory_state": request["source_sha256"], "label_metric": "progress"})
    with closing(NativeRunner(config, root, request["source"])) as runner:
        first, uses, drop_samples, branches = None, [], None, []
        for repeat in range(config["repeats"]):
            seed = request["seed"] + repeat
            if dynamic and repeat == 0:
                baseline = store.put(normal)
                runner.remember_retrieval(baseline)
            else:
                baseline = baseline_for(runner, store, task, seed)
            if first is None:
                first = baseline
                drop_samples = [[] for _ in first["candidates"]]
            if any(first[k] != baseline[k] for k in ("initial_fingerprint", "retrieval_fingerprint",
                                                     "candidates", "query", "state")):
                raise ValueError("repeat changed pre-task candidates or public context")
            uses.append(progress_value(baseline))
            for index, candidate in enumerate(first["candidates"]):
                branch = execute(runner, store, task, seed, [candidate["memory_id"]], baseline)
                audit(branch, baseline, [candidate["memory_id"]])
                drop_samples[index].append(progress_value(branch))
                branches.append({"repeat": repeat, "seed": seed, "candidate_id": candidate["memory_id"],
                    "keep_key": baseline["action_key"], "drop_key": branch["action_key"]})
    row = {k: first[k] for k in ("task_id", "query", "state", "task_config", "candidates",
                                "exposure_count", "initial_fingerprint", "retrieval_fingerprint")}
    row.update(label_metric="progress", label_definition="mean_progress_KEEP-minus-mean_progress_SINGLE_DROP",
        memory_mode=request["mode"], partition=request["partition"], stream_index=request["index"],
        memory_state_digest=digest(request["source_sha256"]),
        repeats=config["repeats"], use_samples=uses, drop_samples=drop_samples,
        q_use=statistics.mean(uses), q_drop=[statistics.mean(v) for v in drop_samples], branches=branches,
        config_digest=digest(config), input_digest=digest(request),
        candidate_status="available" if first["candidates"] else "empty")
    row["team_utility"] = [row["q_use"] - value for value in row["q_drop"]]
    if dynamic:
        row.update(memory_records_before=normal["memory_records_before"],
                   memory_records_after=normal["memory_records_after"])
    return row


def worker(request_path):
    request_path = Path(request_path)
    root, request = request_path.parent, read(request_path)
    check_source(request)
    if request.get("checkpoint") and sha(request["checkpoint"]) != request["checkpoint_sha256"]:
        raise ValueError("deployment checkpoint changed")
    row = (collect_task(request, root) if request["job"] == "labels"
           else normal_episode(request, root))
    check_source(request)
    save(root / "row.json", row)
    # Raw actions and labels are auditable even when the response cache changes.
    artifacts = [root / "row.json", *sorted((root / "actions").rglob("*.json"))]
    artifacts += [p for p in (root / "normal.json", root / "normal_state.json") if p.exists()]
    save(root / "complete.json", {"input_digest": digest(request),
        "artifact_sha256": {str(p.relative_to(root)): sha(p) for p in artifacts},
        "post_sha256": files_identity(root / "post_memory/g-memory")})


def validate_commit(root, request):
    root = Path(root)
    saved = read(root / "complete.json")
    if saved["input_digest"] != digest(request) or read(root / "request.json") != request:
        raise ValueError(f"committed task input/order changed: {root}")
    if saved["post_sha256"] != files_identity(root / "post_memory/g-memory"):
        raise ValueError(f"committed memory snapshot changed: {root}")
    for relative, expected in saved["artifact_sha256"].items():
        if sha(root / relative) != expected:
            raise ValueError(f"committed label/action changed: {root / relative}")
    return read(root / "row.json")


def transaction(config, path, *, task, source, job, mode, partition, index, seed, arm=None, checkpoint=None):
    """Publish a task atomically only after its subprocess and checks finish."""
    from .interactive_progress import run_logged
    import sys

    path = Path(path)
    request = {"config": config, "task": task, "source": str(source) if source is not None else None,
        "source_sha256": files_identity(source) if source is not None else {},
        "job": job, "mode": mode, "partition": partition, "index": index, "seed": seed, "arm": arm,
        "checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_sha256": sha(checkpoint) if checkpoint else None}
    if path.exists():
        return validate_commit(path, request)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_name(".pending-" + path.name)
    locked(pending / "request.json", request)
    # A worker may have finished just before an interrupted parent commit.
    if not (pending / "complete.json").exists():
        run_logged([sys.executable, "-u", "-m", "causal_memory_control.run_pddl_dynamic_st",
                    "--worker-request", str(pending / "request.json")],
                   path.parent / "logs" / (path.name + ".log"), cwd=config["repo"])
    validate_commit(pending, request)
    for relative in ("mutable", "runtime_memory"):
        if (pending / relative).exists():
            shutil.rmtree(pending / relative)
    pending.rename(path)
    return validate_commit(path, request)


def stream(config, root, ids, source, *, job, mode, partition, seed, arm=None, checkpoint=None):
    from .interactive_progress import show_progress

    by_id = {t["id"]: t for t in config["tasks"]}
    initial, rows = source, []
    for index, task_id in enumerate(ids):
        path = Path(root) / f"task-{index:04d}"
        show_progress(f"PDDL {partition}/{mode}", index, len(ids), task_id)
        row = transaction(config, path, task=by_id[task_id], source=source, job=job, mode=mode,
            partition=partition, index=index, seed=seed, arm=arm, checkpoint=checkpoint)
        rows.append(row)
        if job == "advance" or mode == "dynamic":
            source = path / "post_memory/g-memory"
        elif source != initial:
            raise ValueError("static collection must use the identical frozen support library")
    show_progress(f"PDDL {partition}/{mode}", len(ids), len(ids))
    return rows, source


def support(config):
    root = Path(config["output_dir"])
    rows, memory = stream(config, root / "support", config["order"]["support"], None,
                          job="advance", mode="dynamic", partition="support", seed=10000)
    locked(root / "initial_memory.json", {"config_digest": digest(config), "memory_dir": str(memory),
        "support_ids": config["split"]["support"], "files_sha256": files_identity(memory)})
    successes = sum(row["outcome"]["success"] == 1 for row in rows)
    insight_path = memory / "insights.json"
    insights = len(read(insight_path)) if insight_path.is_file() else 0
    print(f"[PDDL support] verified/observed successes={successes}/{len(rows)}, insights={insights}", flush=True)
    return memory


def initial_memory(config):
    saved = read(Path(config["output_dir"]) / "initial_memory.json")
    if (saved["config_digest"] != digest(config) or saved["support_ids"] != config["split"]["support"]
            or saved["files_sha256"] != files_identity(saved["memory_dir"])):
        raise ValueError("initial support library changed")
    return Path(saved["memory_dir"])


def collect(config, mode):
    source = initial_memory(config)
    root = Path(config["output_dir"]) / "collection" / mode
    for partition in ("fit", "dev"):
        _, source = stream(config, root / partition, config["order"][partition], source,
            job="labels", mode=mode, partition=partition, seed=config["diagnostic_seed"])
    # Dynamic dev starts at end-of-fit and can evolve, but never feeds fit again.


def label_rows(config, mode):
    rows, hashes = [], {}
    source = initial_memory(config)
    root = Path(config["output_dir"]) / "collection" / mode
    for partition in ("fit", "dev"):
        for index, task_id in enumerate(config["order"][partition]):
            directory = root / partition / f"task-{index:04d}"
            request = read(directory / "request.json")
            if (request["config"] != config or request["task"]["id"] != task_id
                    or request["source"] != str(source) or request["source_sha256"] != files_identity(source)
                    or request["partition"] != partition or request["mode"] != mode
                    or request["index"] != index or request["job"] != "labels"
                    or request["seed"] != config["diagnostic_seed"]):
                raise ValueError("label stream/configuration/source order changed")
            row = validate_commit(directory, request)
            if (row["task_id"] != task_id or row["label_metric"] != "progress"
                    or row["repeats"] != config["repeats"] or len(row["q_drop"]) != len(row["candidates"])):
                raise ValueError("invalid Progress label coverage")
            rows.append(row)
            hashes[str(directory / "row.json")] = sha(directory / "row.json")
            if mode == "dynamic":
                source = directory / "post_memory/g-memory"
    return rows, hashes


def train(config, *, modes=("static", "dynamic")):
    from .csm_st_worker import dedup_identity
    from .estimator import PotentialOutcomeExample
    from .runtime_gate import save_gate_checkpoint
    from .semantic_features import SentenceTransformerEmbedder, SemanticTeamFeatureBuilder
    from .st_estimator import STUtilityEstimator
    from .train_gate import _calibrate_policy

    root = Path(config["output_dir"])
    with closing(SentenceTransformerEmbedder(config["embedding_model"], cache_path=root / "semantic.sqlite")) as encoder:
        identity = dedup_identity(encoder, {"model": config["embedding_model"], "revision": None, "chunk_tokens": 192})
        locked(root / "semantic_identity.json", identity)
        builder = SemanticTeamFeatureBuilder(encoder)
        for mode in modes:
            rows, hashes = label_rows(config, mode)
            target = root / (mode + "_st")
            provenance = {"config_digest": digest(config), "label_sha256": hashes, "encoder_identity": identity}
            locked(target / "inputs.json", provenance)
            checkpoint = target / "checkpoint.json"
            if checkpoint.exists():
                metadata = read(checkpoint)["training_metadata"]
                if any(metadata.get(k) != v for k, v in provenance.items()):
                    raise ValueError("checkpoint provenance changed")
                if not (target / "training_summary.json").exists():
                    raise ValueError("incomplete training artifact; remove this mode's checkpoint and rerun train")
                continue
            examples = [PotentialOutcomeExample(builder.build(event_from_row(row, i)), row["q_use"],
                row["q_drop"][i], event_from_row(row, i).event_id, row["task_id"])
                for row in rows for i in range(len(row["candidates"]))]
            fit = [e for e in examples if e.group_id in config["split"]["fit"]]
            dev = [e for e in examples if e.group_id in config["split"]["dev"]]
            if not dev:
                raise ValueError(f"{mode}: no dev memory candidates for policy calibration; inspect support coverage")
            estimator = STUtilityEstimator(**config["st_options"], ensemble_size=config["ensemble_size"],
                seed=config["train_seed"], min_samples=8, residual_noise_scale=0.0, device=config["train_device"])
            if not estimator.fit(fit, progress=True):
                raise ValueError(f"{mode}: need at least 8 fit candidates; inspect empty-memory coverage")
            calibration = _calibrate_policy(estimator, dev, kappas=(0., .5, 1., 1.96), max_drops=1)
            metadata = {**provenance, "dataset": "pddl", "metric": "progress", "memory_mode": mode,
                "fit_task_ids": config["split"]["fit"], "dev_task_ids": config["split"]["dev"],
                "training_task_ids": sorted(config["split"]["fit"] + config["split"]["dev"]),
                "test_task_ids": config["split"]["test"], "training_events": len(examples),
                "label_definition": "mean_progress_KEEP-minus-mean_progress_SINGLE_DROP",
                "policy_calibration": calibration,
                "candidate_kinds": sorted({c["memory_type"] for row in rows for c in row["candidates"]}),
                "coverage": {part: {"tasks": len(config["split"][part]),
                    "supervised_tasks": sum(bool(r["candidates"]) for r in rows if r["partition"] == part),
                    "candidates": sum(len(r["candidates"]) for r in rows if r["partition"] == part)}
                    for part in ("fit", "dev")}}
            save(target / "training_summary.json", {"metadata": metadata, "estimator_config": estimator.config,
                "diagnostics": estimator.training_diagnostics, "contrastive_pairs": estimator.contrastive_pairs,
                "loss_history": estimator.loss_history})
            save_gate_checkpoint(checkpoint, estimator, feature_version=3,
                feature_config={"encoder": encoder.config()}, training_metadata=metadata)


def evaluate(config, *, arms=ARMS):
    from .csm_st_worker import dedup_identity
    from .semantic_features import SentenceTransformerEmbedder

    root, source = Path(config["output_dir"]), initial_memory(config)
    # Verify actual encoder weights, not just the cached model name.
    with closing(SentenceTransformerEmbedder(config["embedding_model"])) as encoder:
        identity = dedup_identity(encoder, {"model": config["embedding_model"], "revision": None, "chunk_tokens": 192})
        if identity != read(root / "semantic_identity.json"):
            raise ValueError("semantic encoder weights changed since training")
    for arm in arms:
        checkpoint = None if arm == "always_use" else root / arm / "checkpoint.json"
        if checkpoint:
            mode = arm.removesuffix("_st")
            _, hashes = label_rows(config, mode)
            metadata = read(checkpoint)["training_metadata"]
            if (metadata["config_digest"] != digest(config) or metadata["label_sha256"] != hashes
                    or metadata["metric"] != "progress" or metadata["encoder_identity"] != identity):
                raise ValueError("ST checkpoint belongs to different data/configuration")
        stream(config, root / "evaluation" / arm, config["order"]["test"], source,
            job="advance", mode="dynamic", partition="test", seed=config["evaluation_seed"],
            arm=arm, checkpoint=checkpoint)


def paired_delta(baseline, values, *, seed=71):
    deltas = [value - base for base, value in zip(baseline, values)]
    rng = random.Random(seed)
    boot = sorted(statistics.mean(rng.choices(deltas, k=len(deltas))) for _ in range(2000))
    return {"delta": statistics.mean(deltas), "delta_pp": 100 * statistics.mean(deltas),
        "ci95_pp": [100 * boot[49], 100 * boot[1949]],
        "improved": sum(v > 0 for v in deltas), "harmed": sum(v < 0 for v in deltas),
        "tied": sum(v == 0 for v in deltas), "n": len(deltas)}


def report(configs, destination, *, arms=ARMS):
    """Reject partial/misaligned evaluation instead of shrinking denominators."""
    all_rows = {arm: [] for arm in arms}
    task_info, seen, sources = {}, set(), {}
    for config in configs:
        root = Path(config["output_dir"])
        initial = initial_memory(config)
        ids = config["order"]["test"]
        if seen.intersection(ids):
            raise ValueError("test task repeated across folds")
        seen.update(ids)
        task_info.update({t["id"]: t for t in config["tasks"]})
        for arm in arms:
            source = initial
            checkpoint = None if arm == "always_use" else root / arm / "checkpoint.json"
            for index, task_id in enumerate(ids):
                path = root / "evaluation" / arm / f"task-{index:04d}"
                request = read(path / "request.json")
                if (request["config"] != config or request["task"]["id"] != task_id
                        or request["source"] != str(source) or request["source_sha256"] != files_identity(source)
                        or request["arm"] != arm or request["seed"] != config["evaluation_seed"]
                        or request["checkpoint_sha256"] != (sha(checkpoint) if checkpoint else None)):
                    raise ValueError("evaluation stream/policy identity changed")
                row = validate_commit(path, request)
                if row["task_id"] != task_id or row["memory_records_after"] != row["memory_records_before"] + 1:
                    raise ValueError("invalid dynamic evaluation transition")
                all_rows[arm].append(row)
                sources[str(path / "complete.json")] = sha(path / "complete.json")
                source = path / "post_memory/g-memory"
    result = {"primary_metric": "progress", "secondary_metric": "success", "n": len(seen),
        "evaluation_design": "five_fold_out_of_fold" if len(configs) == 5 else "fixed_holdout_pilot",
        "memory_initialization": "identical_support_M0_per_policy_then_independent_updates",
        "ci_method": "paired_problem_percentile_bootstrap_2000_seed71; conditional_on_stream_order",
        "sources_sha256": sources, "policies": {}, "comparisons": {}}
    for arm, rows in all_rows.items():
        result["policies"][arm] = {"n": len(rows),
            "progress": statistics.mean(progress_value(r) for r in rows),
            "success": statistics.mean(r["outcome"]["success"] for r in rows),
            "drop_count": sum(len(r["drop_ids"]) for r in rows),
            "candidate_count": sum(len(r["candidates"]) for r in rows),
            "by_domain": {domain: {"n": sum(task_info[r["task_id"]]["domain"] == domain for r in rows),
                "progress": statistics.mean(progress_value(r) for r in rows if task_info[r["task_id"]]["domain"] == domain),
                "success": statistics.mean(r["outcome"]["success"] for r in rows if task_info[r["task_id"]]["domain"] == domain)}
                for domain in sorted({task_info[r["task_id"]]["domain"] for r in rows})}}
    for base, arm in (("always_use", "static_st"), ("always_use", "dynamic_st"), ("static_st", "dynamic_st")):
        if base not in all_rows or arm not in all_rows:
            continue
        result["comparisons"][arm + "_minus_" + base] = {
            metric: paired_delta([r["outcome"][metric] for r in all_rows[base]],
                                 [r["outcome"][metric] for r in all_rows[arm]])
            for metric in ("progress", "success")}
    destination = Path(destination)
    report_name = "comparison" if arms == ARMS else "dynamic_only_results"
    if arms != ARMS:
        result["memory_initialization"] = "registered_support_M0_then_dynamic_updates"
        result["ci_method"] = None
        result["test_task_orders"] = [config["order"]["test"] for config in configs]
    result["support_source"] = configs[0].get("support_source", "llm")
    save(destination / (report_name + ".json"), result)
    lines = ["# PDDL Dynamic ST", "", f"Test tasks: {len(seen)} ({result['evaluation_design']}).", "",
             f"Initial support source: {result['support_source']}.", "",
             "| Policy | Progress (%) | Success (%) | Drops |", "| --- | ---: | ---: | ---: |"]
    for arm, values in result["policies"].items():
        lines.append(f"| {arm} | {100*values['progress']:.2f} | {100*values['success']:.2f} | {values['drop_count']} |")
    if arms == ARMS:
        effect = result["comparisons"]["dynamic_st_minus_static_st"]["progress"]
        lines += ["", f"Dynamic ST − Static ST Progress: {effect['delta_pp']:+.2f} pp; "
                  f"95% paired bootstrap CI [{effect['ci95_pp'][0]:+.2f}, {effect['ci95_pp'][1]:+.2f}] pp.", "",
                  "Intervals describe the registered task order. Evolving histories couple tasks."]
    (destination / (report_name + ".md")).write_text("\n".join([*lines, ""]))
    return result
