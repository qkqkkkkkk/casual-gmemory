"""Run selected exposure policies on the paper's registered dynamic test streams."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import statistics

from .. import reevaluate_dynamic_st as reeval
from ..interactive_data import digest, locked, save, sha
from ..native_st_gate import saved_st_policy
from ..run_pddl_dynamic_st import offline_models, output_lock
from . import run_autogen_retrained_st as auto
from . import run_native_gmemory_dynamic as native
from .exposure_baselines import BASELINES
from .gate_scoring import GATES, gate_settings, verify_protocol


stream = native.stream
POLICIES = ("always_use", *BASELINES, "role_projection", "memu_in_host", "memu_transfer", "oracle")
METHOD = {"role_projection": native.ARM, "memu_in_host": "dynamic_st", "memu_transfer": "dynamic_st"}


def fold_dir(root, run):
    root = root / run["spec"]["dataset"]
    return root if run["fold"] is None else root / f"fold_{run['fold']:02d}"


def registrations(args, output, policies):
    judge_smoke = args.stage == "smoke" and policies == ("llm_judge_gate",)
    for name in args.datasets:
        yield name, (list(native.pddl_streams(args.pddl_source)) if name == "pddl" else
                     [native.qa_stream(args.dynamic_source / name, output, name, judge_smoke=judge_smoke)])


def check_stream(recorded, run, mas_type):
    keys = ("fold", "source_manifest_sha256", "initial_memory_sha256", "model_identity")
    spec, expected = recorded["spec"], run["spec"]
    host = {key: value for key, value in spec["host"].items() if key != "use_projector"}
    other_host = {key: value for key, value in expected["host"].items() if key != "use_projector"}
    deployment = ("dataset", "model", "embedding_model", "evaluation_seed", "order_seed", "temperature",
                  "max_steps", "few_shots", "endpoint")
    if (recorded.get("mas_type", "macnet") != mas_type or any(recorded[k] != run[k] for k in keys)
            or spec["split"]["test"] != expected["split"]["test"] or host != other_host
            or any(spec.get(key) != expected.get(key) for key in deployment)):
        raise ValueError("previous evaluation does not match the registered host, test order or initial library")
    workflow = recorded.get("workflow_sha256")
    if workflow and workflow != native.configure_policy(run, mas_type, "always_use", None)["workflow_sha256"]:
        raise ValueError("previous evaluation used a different MAS workflow")


def collected_rows(root, run, args, policy):
    """Read a complete committed policy stream, or return None for a partial run."""
    manifest = root / "manifest.json"
    if not manifest.is_file():
        return None
    recorded = stream.read(manifest)
    check_stream(recorded, run, args.mas_type)
    if policy in GATES:
        verify_protocol(recorded.get("exposure_policy", {}), policy)
    method = METHOD.get(policy, policy)
    if recorded["method"] != method or recorded["spec"]["host"].get("use_projector", False) != (method == native.ARM):
        raise ValueError(f"wrong exposure policy in {manifest}")
    if method == "dynamic_st":
        state = recorded["st"]
        if state["rule"] != native.ST_RULE[run["spec"]["dataset"]]:
            return None
        if policy == "memu_in_host" and args.mas_type == "autogen":
            meta = native.benchmark.checkpoint_payload(Path(state["checkpoint"]))["training_metadata"]
            if meta.get("training_mas_type") != "autogen":
                raise ValueError(f"expected an AutoGen-trained checkpoint in {manifest}")
        elif state["sha256"] != sha(Path(run["source_manifest"]).parent / "dynamic_st/checkpoint.json"):
            raise ValueError(f"expected the registered MacNet checkpoint in {manifest}")
    if policy == "oracle" and recorded.get("action_space") != auto.ORACLE_ACTIONS:
        raise ValueError(f"Oracle action space differs in {manifest}")
    ids = run["spec"]["split"]["test"]
    rows, _, _ = stream.read_batches(root / "evaluate", ids, digest(recorded),
                                    {method: run["initial_memory_sha256"]}, (method,))
    return rows if len(rows) == len(ids) else None


def prior_pddl(run, policy):
    config = stream.read(run["source_manifest"])
    fold = Path(run["source_manifest"]).parent
    method = "always_use" if policy == "always_use" else "dynamic_st"
    old = fold / "evaluation" / method
    ids = run["spec"]["split"]["test"]
    paths = [old / f"task-{i:04d}" for i in range(len(ids))]
    if not all((path / "complete.json").is_file() for path in paths):
        return None
    source, rows = Path(run["initial_memory"]), []
    source_hashes = run["initial_memory_sha256"]
    checkpoint_sha = sha(fold / "dynamic_st/checkpoint.json") if method == "dynamic_st" else None
    for index, (task, path) in enumerate(zip(ids, paths, strict=True)):
        request = stream.read(path / "request.json")
        if (request["config"] != config or request["task"]["id"] != task or request["index"] != index
                or request["source"] != str(source) or request["source_sha256"] != source_hashes
                or request["arm"] != method or request["seed"] != config["evaluation_seed"]
                or request["checkpoint_sha256"] != checkpoint_sha):
            raise ValueError(f"PDDL legacy stream changed at {path}")
        row = native.pddl.validate_commit(path, request)
        if (row["task_id"] != task or row["memory_records_before"] != run["spec"]["support_records"] + index
                or row["memory_records_after"] != row["memory_records_before"] + 1):
            raise ValueError(f"PDDL legacy memory transition changed at {path}")
        rows.append({**row, "outcome": {"Progress": native.pddl.progress_value(row), "Success": row["outcome"]["success"]}})
        source = path / "post_memory/g-memory"
        source_hashes = stream.read(path / "complete.json")["post_sha256"]
    return rows, old


def prior_macnet(run, args, policy):
    spec = run["spec"]
    dataset = spec["dataset"]
    if dataset == "pddl":
        return prior_pddl(run, policy)
    source = Path(run["source_manifest"]).parent
    if policy == "memu_in_host" and dataset == "hotpotqa":
        root = args.macnet_hotpotqa_reeval
        if root is None or not (root / "manifest.json").is_file():
            return None
        _, _, baseline, identity, _ = reeval.prepare(source, root, rule=reeval.NEGATIVE_RULE)
        if stream.read(root / "manifest.json") != identity:
            raise ValueError("HotpotQA reevaluation must be the registered strictly negative MacNet run")
        path = root / "evaluate"
        rows, _, _ = stream.read_batches(path, spec["split"]["test"], digest(identity),
                                        {"dynamic_st": run["initial_memory_sha256"]}, ("dynamic_st",))
        if len(rows) != len(spec["split"]["test"]):
            return None
        compare_order(rows, [row["always_use"] for row in baseline], dataset)
        return rows, path
    if not (source / "evaluate").is_dir() or not (source / "dynamic_st/checkpoint.json").is_file():
        return None
    original = stream.read(run["source_manifest"])
    identity = digest({"spec": original, "model_identity": run["model_identity"], "stage": "evaluate",
                       "checkpoint_sha256": sha(source / "dynamic_st/checkpoint.json")})
    rows, _, _ = stream.read_batches(source / "evaluate", spec["split"]["test"], identity,
        dict.fromkeys(stream.ARMS, run["initial_memory_sha256"]), stream.ARMS)
    if len(rows) != len(spec["split"]["test"]):
        return None
    return [row[METHOD.get(policy, policy)] for row in rows], source / "evaluate"


def previous_rows(run, args, output, policy, *, need_exposures=False):
    roots = [fold_dir(output, run) / policy]
    if args.autogen_retrained_output is not None and policy in ("oracle", "memu_in_host", "always_use", "role_projection"):
        roots.append(fold_dir(args.autogen_retrained_output / "autogen_retrained", run) / METHOD.get(policy, policy))
    if args.previous_output is not None and policy not in (*BASELINES, "oracle"):
        parent = fold_dir(args.previous_output / args.mas_type, run)
        if policy != "memu_in_host" or args.mas_type == "macnet":
            method = METHOD.get(policy, policy)
            if method == "dynamic_st":
                roots.append(parent / f"{method}_{native.ST_RULE[run['spec']['dataset']]}")
            roots.append(parent / method)
    for root in roots:
        rows = collected_rows(root, run, args, policy)
        if rows is not None and (not need_exposures or all("exposures" in row for row in rows)):
            return rows, root
    if args.mas_type == "macnet" and policy in ("always_use", "memu_in_host"):
        return prior_macnet(run, args, policy)
    return None


def new_configuration(run, args, output, policy):
    method = METHOD.get(policy, policy)
    in_host_autogen = policy == "memu_in_host" and args.mas_type == "autogen"
    config = native.configure_policy(run, args.mas_type, "always_use" if in_host_autogen else method, None)
    settings = {"policy": policy, "implementation_sha256": sha(Path(__file__).with_name("exposure_baselines.py"))}
    if policy in GATES:
        settings.update(gate_settings(policy, run["model_identity"], args.ollama_models,
                                      args.ab_context, args.ab_gpu_layers))
    if in_host_autogen:
        if args.autogen_retrained_output is None:
            raise ValueError("memu_in_host on AutoGen needs --autogen-retrained-output with the trained checkpoint")
        root = fold_dir(args.autogen_retrained_output / "autogen_retrained", run)
        collected = stream.read(root / "collect/manifest.json")
        check_stream(collected, run, "autogen")
        checkpoint = root / "dynamic_st/checkpoint.json"
        metadata = native.benchmark.checkpoint_payload(checkpoint)["training_metadata"]
        spec = collected["spec"]
        if (metadata.get("training_mas_type") != "autogen" or metadata["spec_digest"] != digest(spec)
                or metadata["dataset"] != spec["dataset"] or metadata["memory_mode"] != "dynamic"
                or metadata["test_task_ids"] != spec["split"]["test"]):
            raise ValueError("AutoGen checkpoint does not match the registered fit/dev collection and test order")
        rule = native.ST_RULE[spec["dataset"]]
        st = saved_st_policy({"training_metadata": metadata}) if rule == "calibrated" else {
            "kappa": 0., "delta": 0., "max_drops": None}
        config.update(method=method, st={**st, "rule": rule, "checkpoint": str(checkpoint),
                                        "sha256": sha(checkpoint), "encoder_identity": metadata["encoder_identity"]})
    if policy == "random_matched":
        reference = previous_rows(run, args, output, "memu_in_host")
        if reference is None:
            raise ValueError("random_matched needs completed memu_in_host rows for this exact stream. "
                             "Point to the prior results or select memu_in_host first.")
        rows, _ = reference
        settings.update(seed=args.random_seed, reference={r["task_id"]: {
            "drops": drop_count(r), "initial_fingerprint": r["initial_fingerprint"]} for r in rows})
    if policy == "relevance_gate":
        settings["threshold"] = args.relevance_threshold
    return {**config, "exposure_policy": settings}


def drop_count(row):
    return len(row["drop_ids"]) if "drop_ids" in row else sum(d["action"] == "DROP" for d in row["decisions"])


def exposure_counts(row, policy, recipients):
    if "exposures" in row:
        return row["exposures"]["scheduled"], row["exposures"]["delivered"]
    if policy == "role_projection":
        return None
    if policy == "oracle":
        actions = [tuple(action["drop_ids"]) for action in row["actions"]]
        singles = {part[0] for part in actions if len(part) == 1}
        if (len(actions) != 1 + len(singles) + (len(singles) > 1) or actions.count(()) != 1
                or any(len(part) > 1 and set(part) != singles for part in actions)
                or tuple(row["drop_ids"]) not in actions):
            raise ValueError(f"incomplete recorded Oracle action space for {row['task_id']}")
        count = len(singles)
    elif "candidates" in row:
        count = len(row["candidates"])
    elif "decisions" in row:
        count = len(row["decisions"])
    else:
        return None
    dropped = len(row["drop_ids"]) if "drop_ids" in row else drop_count(row)
    if not 0 <= dropped <= count:
        raise ValueError(f"invalid exposure count for {row['task_id']}")
    return count * recipients, (count - dropped) * recipients


def compare_order(rows, baseline, dataset):
    def identity(items):
        return [(r["task_id"], r["initial_fingerprint"]) for r in items]

    if identity(rows) != identity(baseline):
        raise ValueError(f"{dataset} policy streams have different test IDs or task initial states")


def summary(dataset, policy, found, baseline, recipients):
    rows, paths = found
    if baseline:
        compare_order(rows, baseline, dataset)
    scores = {metric: statistics.mean(stream.score(r, metric) for r in rows) for metric in native.METRICS[dataset]}
    counts = [exposure_counts(row, policy, recipients) for row in rows]
    scheduled = delivered = None
    if all(count is not None for count in counts):
        scheduled, delivered = map(sum, zip(*counts, strict=True))
    keep = 100 * delivered / scheduled if scheduled else (100. if policy == "always_use" else None)
    return {"n": len(rows), "metrics_pct": {key: value * 100 for key, value in scores.items()},
            "delta_pp": {m: 100 * (value - statistics.mean(stream.score(r, m) for r in baseline))
                         for m, value in scores.items()} if baseline else {},
            "keep_pct": keep, "scheduled_exposures": scheduled, "delivered_exposures": delivered,
            "requested_drops": sum(r["requested_drops"] for r in rows) if policy == "random_matched" else None,
            "actual_drops": sum(drop_count(r) for r in rows) if policy == "random_matched" else None,
            "sources": [str(path) for path in paths]}


def write_report(root, report):
    save(root / "exposure_results.json", report)
    headers = ("Host", "Dataset", "Policy", "N", "Metric", "Score (%)", "Δ vs Always Use (pp)", "Keep (%)")
    lines = ["| " + " | ".join(headers) + " |", "|" + " --- |" * len(headers)]
    with (root / "exposure_results.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for dataset, policies in report["datasets"].items():
            for policy, data in policies.items():
                for metric, value in data["metrics_pct"].items():
                    delta, keep = data["delta_pp"].get(metric), data["keep_pct"]
                    row = (report["mas_type"], dataset, policy, str(data["n"]), metric, f"{value:.2f}",
                           "" if delta is None else f"{delta:+.2f}", "" if keep is None else f"{keep:.2f}")
                    writer.writerow(row)
                    lines.append("| " + " | ".join(row) + " |")
    for dataset, reason in report["oracle_skipped"].items():
        lines.extend(("", f"{dataset} Oracle skipped. {reason}"))
    text = "\n".join([*lines, ""])
    (root / "exposure_results.md").write_text(text)
    print(text, flush=True)


def smoke(args, output, prepared, policies):
    """Run the first real task per stream using isolated snapshots and no table report."""
    offline_models()
    root = output / "smoke"
    checks = []
    with output_lock(root):
        for runs in prepared.values():
            for run in runs:
                for policy in policies:
                    config = new_configuration(run, args, output, policy)
                    spec = config["spec"]
                    first = spec["split"]["test"][:1]
                    config["spec"] = {**spec, "split": {**spec["split"], "test": first}}
                    config["smoke"] = True
                    if policy == "llm_judge_gate":
                        config["smoke_runner_sha256"] = sha(__file__)
                    dest = fold_dir(root, run) / policy
                    locked(dest / "manifest.json", config)
                    row, = native.evaluate(dest, config, args.endpoint or spec["endpoint"], execute=True)
                    actions = row["decisions"]
                    if not actions or any(d["action"] not in {"KEEP", "DROP"} for d in actions):
                        raise ValueError(f"no valid gate decisions for {dest}")
                    if policy == "llm_judge_gate":
                        from .judge_smoke import verify_decisions

                        verify_decisions(row, args.mas_type, spec)
                    check = {"mas_type": args.mas_type, "dataset": spec["dataset"], "policy": policy,
                             "task": row["task_id"], "exposures": row["exposures"],
                             "decisions": [d["action"] for d in actions]}
                    if policy == "generator_influence_gate":
                        check["influence"] = [d["policy_scores"]["score"] for d in actions]
                    print(json.dumps(check, allow_nan=False), flush=True)
                    checks.append(check)
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--mas-type", required=True, choices=("macnet", "autogen"))
    parser.add_argument("--policies", required=True, help=", ".join(POLICIES))
    parser.add_argument("--datasets", default=native.DEFAULT_DATASETS)
    parser.add_argument("--dynamic-source", type=Path, default=native.DEFAULT_QA_SOURCE)
    parser.add_argument("--pddl-source", type=Path, default=native.DEFAULT_PDDL_SOURCE)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--previous-output", type=Path, help="Earlier native runner --output-dir")
    parser.add_argument("--autogen-retrained-output", type=Path, help="Earlier AutoGen retrained runner --output-dir")
    parser.add_argument("--macnet-hotpotqa-reeval", type=Path, help="Earlier strict-negative HotpotQA --output-dir")
    parser.add_argument("--endpoint", help="Rollout endpoint serving the registered Ollama model")
    parser.add_argument("--relevance-threshold", type=float, default=.30)
    parser.add_argument("--random-seed", type=int, default=71)
    parser.add_argument("--ollama-models", type=Path,
                        default=Path(os.getenv("OLLAMA_MODELS") or Path.home() / ".ollama/models"),
                        help="Ollama model store for exact A/B scoring of Qwen2.5 7B")
    parser.add_argument("--ab-context", type=int, default=32768, help="Full-logit scorer context length")
    parser.add_argument("--ab-gpu-layers", type=int, default=0, help="llama.cpp layers on GPU (-1 for all)")
    parser.add_argument("--stage", choices=("plan", "smoke", "evaluate", "report"), default="evaluate")
    args = parser.parse_args(argv)
    policies = tuple(dict.fromkeys(part.strip() for part in args.policies.split(",")))
    args.datasets = tuple(dict.fromkeys(part.strip() for part in args.datasets.split(",")))
    if set(policies) - set(POLICIES) or set(args.datasets) - native.METRICS.keys():
        parser.error("unknown policy or dataset; see --help")
    if not 1 <= args.ab_context <= 32768 or args.ab_gpu_layers < -1:
        parser.error("use an A/B context of 1 to 32768 tokens and >= -1 GPU layers")
    if args.stage == "smoke" and not set(policies) <= GATES.keys():
        parser.error("smoke is only available for llm_judge_gate and generator_influence_gate")
    if not -1 <= args.relevance_threshold <= 1:
        parser.error("--relevance-threshold must be in [-1, 1]")
    if args.mas_type == "macnet" and ("memu_transfer" in policies or args.autogen_retrained_output):
        parser.error("memu_transfer and --autogen-retrained-output apply to AutoGen")
    for name in ("output_dir", "dynamic_source", "pddl_source", "previous_output", "autogen_retrained_output",
                 "macnet_hotpotqa_reeval"):
        if (path := getattr(args, name)) is not None:
            setattr(args, name, path.resolve())
    output = args.output_dir / args.mas_type
    native.benchmark.separate(args.output_dir, *(p for p in (args.dynamic_source, args.pddl_source,
        args.previous_output, args.autogen_retrained_output, args.macnet_hotpotqa_reeval) if p is not None))
    prepared = dict(registrations(args, output, policies))
    if args.stage == "plan":
        plan = {"mas_type": args.mas_type, "policies": policies, "oracle": "reuse completed runs only",
                "random_reference": "completed in-host MemU on each dataset and fold",
                "datasets": {name: {"tasks": sum(len(run["spec"]["split"]["test"]) for run in runs),
                    "folds": len(runs), "endpoints": list(dict.fromkeys(args.endpoint or run["spec"]["endpoint"]
                                                                     for run in runs))}
                    for name, runs in prepared.items()}}
        print(json.dumps(plan, indent=2), flush=True)
        return plan

    if args.stage == "smoke":
        return smoke(args, output, prepared, policies)
    if args.stage == "evaluate":
        offline_models()
    report = {"mas_type": args.mas_type, "datasets": {}, "oracle_skipped": {}}
    with output_lock(output):
        for dataset, runs in prepared.items():
            found = {}
            # The matched random policy can use an in-host arm selected in this invocation.
            selected = [p for p in policies if p != "random_matched"]
            if "random_matched" in policies:
                selected.append("random_matched")
            for policy in selected:
                rows, paths = [], []
                for run in runs:
                    existing = previous_rows(run, args, output, policy,
                        need_exposures=args.stage == "evaluate" and policy == "role_projection")
                    root = fold_dir(output, run) / policy
                    if existing is not None and existing[1] == root and args.stage == "evaluate" and policy in BASELINES:
                        locked(root / "manifest.json", new_configuration(run, args, output, policy))
                    if existing is None and policy == "oracle":
                        report["oracle_skipped"][dataset] = "A completed dynamic Oracle stream was not available."
                        break
                    if existing is None:
                        if args.stage == "report":
                            raise ValueError(f"no completed {dataset}/{policy} at {root} or the supplied source")
                        config = new_configuration(run, args, output, policy)
                        locked(root / "manifest.json", config)
                        current = native.evaluate(root, config, args.endpoint or run["spec"]["endpoint"], execute=True)
                        existing = current, root
                    current, source = existing
                    rows.extend(current)
                    paths.append(source)
                else:
                    found[policy] = (rows, paths)
            baseline = found.get("always_use", ([], []))[0]
            if not baseline:
                for run in runs:
                    existing = previous_rows(run, args, output, "always_use")
                    if existing is None:
                        baseline = []
                        break
                    baseline.extend(existing[0])
            anchor = baseline or next(iter(found.values()), ([], []))[0]
            recipients = 2 if args.mas_type == "autogen" else runs[0]["spec"]["host"]["node_num"] + 1
            report["datasets"][dataset] = {}
            for policy in policies:
                if policy in found:
                    compare_order(found[policy][0], anchor, dataset)
                    report["datasets"][dataset][policy] = summary(dataset, policy, found[policy], baseline, recipients)
        write_report(output, report)
    return report


if __name__ == "__main__":
    main()
