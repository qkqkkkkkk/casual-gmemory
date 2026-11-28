"""Audit static and dynamic Semantic ST from completed experiment logs."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
from types import SimpleNamespace

from .gmemory_adapter import GMemoryRetrievalAdapter
from .interactive_data import files_identity, save
from .interactive_report import interval
from .jsonl import read_jsonl
from . import run_online_st_benchmark as online

SCHEMA = "dynamic-gmemory-error-audit-v1"


def describe(values):
    values = sorted(values)
    result = {"n": len(values), "mean": None, "std": None, "min": None, "p10": None,
              "median": None, "p90": None, "max": None}
    if values:
        def quantile(p):
            i = p * (len(values) - 1)
            lower = int(i)
            return values[lower] + (i - lower) * (values[min(lower + 1, len(values) - 1)] - values[lower])

        result.update(mean=statistics.mean(values), std=statistics.pstdev(values),
                      min=values[0], p10=quantile(.1), median=quantile(.5),
                      p90=quantile(.9), max=values[-1])
    return result


def support_ids(spec):
    """Recover exact support content IDs using only committed Chroma metadata."""
    if spec["initial_memory"] == "empty":
        return set(), "empty_initial_library"
    root = Path(spec["memory_dir"])
    database = root / "chroma.sqlite3"
    if not database.is_file():
        return None, "support_snapshot_unavailable"
    if files_identity(root) != spec["initial_library_sha256"]:
        return None, "support_snapshot_identity_mismatch"
    if database.with_name(database.name + "-wal").exists():
        return None, "support_snapshot_has_wal"
    with closing(sqlite3.connect(database.as_uri() + "?mode=ro&immutable=1", uri=True)) as conn:
        fields = ("task_main", "task_description", "task_trajectory", "label", "extra_fields")
        columns = {row[1] for row in conn.execute("PRAGMA table_info(embedding_metadata)")}
        if not {"id", "key", "string_value", "int_value"} <= columns:
            return None, "support_metadata_schema_unavailable"
        bool_value = "bool_value" if "bool_value" in columns else "NULL"
        marks = ",".join("?" for _ in fields)
        records = {}
        for key, field, text, number, boolean in conn.execute(
            f"SELECT id, key, string_value, int_value, {bool_value} "
            f"FROM embedding_metadata WHERE key IN ({marks})", fields
        ):
            value = text if text is not None else (boolean if boolean is not None else number)
            records.setdefault(key, {})[field] = value
    candidates = set()
    adapter = GMemoryRetrievalAdapter()
    for row in records.values():
        if not all(k in row for k in fields[:4]) or row["label"] not in (0, 1):
            return None, "incomplete_support_trajectory_identity"
        row["extra_fields"] = json.loads(row.get("extra_fields") or "{}")
        row["label"] = bool(row["label"])
        candidates.add(adapter.adapt(([SimpleNamespace(**row)], [], [])).successful_ids[0])
    insights = root / "insights.json"
    if insights.is_file():
        catalog = json.loads(insights.read_text(encoding="utf-8"))
        candidates.update(adapter.adapt(([], [], [row["rule"] for row in catalog])).insight_ids)
    return candidates, "verified_initial_support_content_ids"


def load_online(root, dataset):
    from .run_dynamic_memory_experiments import SCHEMA as FOLLOWUP_SCHEMA, read_stream

    root = root.resolve()
    manifest = online.frozen.read(root / "manifest.json")
    if manifest["dataset"] != dataset or manifest["schema"] not in (online.SCHEMA, FOLLOWUP_SCHEMA):
        raise ValueError("expected a matching online ST benchmark manifest")
    legacy = manifest["schema"] == online.SCHEMA
    if not legacy and manifest.get("experiment") != "baselines":
        raise ValueError("audit expects independent policy streams")
    pairs = {}
    origin_checks = {}
    total = 0
    for name, spec in manifest["streams"].items():
        total += len(spec["task_ids"])
        relative = manifest.get("stream_paths", {}).get(name)
        stream = root / relative if relative is not None else root / name
        if relative is None and dataset == "pddl" and not stream.is_dir():
            stream = root / dataset / name
        if root not in stream.resolve().parents:
            raise ValueError(f"stream path is outside its run: {stream}")
        rows, _ = read_stream(stream, spec, legacy=legacy)
        if not rows:
            continue
        ids, status = support_ids(spec)
        origin_checks[name] = status
        groups = {}
        for source in spec.get("source_sha256", {}):
            path = Path(source)
            if path.name == "benchmark_manifest.json" and path.is_file():
                experiments = online.frozen.read(path).get("experiments", {})
                groups.update({str(t["id"]): t["group"]
                               for t in experiments.get(dataset, {}).get("tasks", [])})
        for row in rows:
            task_id = str(row["task_id"])
            if task_id in pairs:
                raise ValueError(f"duplicate online task: {task_id}")
            epoch = _alfworld_scene(task_id) if dataset == "alfworld" else task_id
            pairs[task_id] = {**row, "group": (name, groups.get(task_id, epoch)),
                              "stream": name, "support_ids": ids, "policy": spec["policy"]}
    if not pairs:
        raise ValueError("online run has no committed task pairs")
    return pairs, {"registered_tasks": total, "completed_tasks": len(pairs), "support_origin": origin_checks}


def _alfworld_scene(task_id):
    match = re.search(r"-(\d+)/trial_", task_id)
    return f"FloorPlan{match[1]}" if match else task_id


def static_paths(root, dataset):
    if dataset in online.QA:
        result = next((path for path in (root / dataset, root)
                       if (path / "semantic_st/memory_gate.jsonl").is_file()), root)
        return [result / name / "memory_gate.jsonl" for name in ("semantic_st", "native_gmemory")
                if (result / name / "memory_gate.jsonl").is_file()]
    if dataset == "pddl":
        folds = sorted(root.glob("pddl_folds/fold_*/pddl/evaluation/policies.jsonl"))
        if folds:
            return folds
    return [next(path for path in (root / dataset / "evaluation/policies.jsonl", root / "evaluation/policies.jsonl")
                 if path.is_file())] if any(path.is_file() for path in (
                     root / dataset / "evaluation/policies.jsonl", root / "evaluation/policies.jsonl")) else []


def static_row(row, logfile):
    """Restore candidate metadata if original interactive action files exist."""
    action_keys = row.get("action_keys") or ()
    if len(action_keys) != 1:
        return row
    source = logfile.parent / "actions/parts" / (action_keys[0] + ".json")
    if not source.is_file():
        return row
    details = online.frozen.read(source)
    if (details.get("action_key") != action_keys[0] or details.get("task_id") != row["task_id"]
            or details.get("retrieval_fingerprint") != row.get("retrieval_fingerprint")):
        raise ValueError(f"static action record differs from policy row: {source}")
    candidates = {c["memory_id"]: c for c in details["candidates"]}
    decisions = []
    for d in row["decisions"]:
        c = candidates[d["memory_id"]]
        decisions.append({"memory_type": c["memory_type"], "memory_content": c["content"],
                          "memory_metadata": c["metadata"], **d})
    return {**row, "decisions": decisions}


def load_static(paths):
    arms = {"semantic_st": {}, "always_use": {}}
    for path in paths:
        default = "always_use" if path.parent.name == "native_gmemory" else "semantic_st"
        for row in read_jsonl(path):
            if row.get("simulation"):
                raise ValueError(f"audit requires measured outcomes: {path}")
            arm = row.get("policy", default)
            if arm not in arms:
                continue
            task_id = str(row["task_id"])
            if task_id in arms[arm]:
                raise ValueError(f"duplicate static {arm} row: {task_id}")
            arms[arm][task_id] = static_row(row, path)
    if not arms["semantic_st"]:
        raise ValueError("no static Semantic ST rows found; provide the original evaluation logs")
    return arms


def candidates_from(row, *, initial_ids=None, frozen=False):
    for d in row.get("decisions") or ():
        prediction = d.get("prediction") or {}
        actual = prediction.get("calibrated") is True and prediction.get("source") not in (
            "out_of_scope", "always_keep", "always_drop",
        )
        pred_u, sigma = (prediction.get(k) for k in ("utility", "uncertainty")) if actual else (None, None)
        kind = d.get("memory_type", "unknown")
        metadata = d.get("memory_metadata") or {}
        raw_id = re.sub(r"#\d+$", "", d["memory_id"])
        origin = ("initial_support" if frozen or initial_ids is not None and raw_id in initial_ids else
                  "post_initial_or_updated" if initial_ids is not None else "unknown")
        yield {**d, "kind": kind, "origin": origin, "drop": str(d["action"]).lower() == "drop",
               "u": _finite(pred_u), "sigma": _finite(sigma),
               "source_success": metadata.get("source_label") if kind == "trajectory" else None,
               "positive_task_count": metadata.get("positive_task_count"),
               "negative_task_count": metadata.get("negative_task_count")}


def _finite(value):
    return float(value) if type(value) in (int, float) and math.isfinite(value) else None


def describe_candidates(rows):
    labels = [bool(c["source_success"]) for c in rows if c["source_success"] in (True, False)]
    return {"n": len(rows), "u": describe([c["u"] for c in rows if c["u"] is not None]),
            "sigma": describe([c["sigma"] for c in rows if c["sigma"] is not None]),
            "memory_types": dict(Counter(c["kind"] for c in rows)),
            "origins": dict(Counter(c["origin"] for c in rows)),
            "origin_fractions": {key: sum(c["origin"] == key for c in rows) / len(rows)
                                 for key in ("initial_support", "post_initial_or_updated", "unknown")} if rows else {},
            "trajectory_source_success": {"known": len(labels), "rate": statistics.mean(labels) if labels else None},
            "insight_positive_task_count": describe([c["positive_task_count"] for c in rows
                                                    if c["positive_task_count"] is not None]),
            "insight_negative_task_count": describe([c["negative_task_count"] for c in rows
                                                    if c["negative_task_count"] is not None])}


def distribution(rows, candidates):
    selected = [c for c in candidates if c["drop"]]
    retrieve = [int(r.get("retrieved_count", len(r.get("decisions") or ()))) for r in rows]
    budgets = [int(r.get("dropped_count", 0)) for r in rows]
    return {"tasks": len(rows), "retrieved_count": describe(retrieve), "dropped_count": describe(budgets),
            "task_drop_coverage": sum(n > 0 for n in budgets) / len(rows) if rows else None,
            "candidate_drop_rate": sum(budgets) / sum(retrieve) if sum(retrieve) else None,
            "policy_settings": [json.loads(s) for s in sorted({
                json.dumps({k: r[k] for k in ("mode", "kappa", "delta", "max_drops") if k in r},
                           sort_keys=True) for r in rows})],
            "all": describe_candidates(candidates), "dropped": describe_candidates(selected),
            "by_type": {kind: {"all": describe_candidates([c for c in candidates if c["kind"] == kind]),
                               "dropped": describe_candidates([c for c in selected if c["kind"] == kind])}
                        for kind in sorted({c["kind"] for c in candidates})},
            "retained": describe_candidates([c for c in candidates if not c["drop"]])}


def field_score(row, field):
    outcome = row.get("outcome", {})
    aliases = {"Accuracy": ("Accuracy", "success"), "Answer EM": ("Answer EM", "answer_em"),
               "Answer F1": ("Answer F1", "answer_f1"), "success": ("success",), "progress": ("progress",)}
    for key in aliases[field]:
        if outcome.get(key) is not None:
            return float(outcome[key])
    if field in ("Accuracy", "Answer EM", "success") and "done" in row:
        return float(row["done"])
    if field == "Answer F1" and "reward" in row:
        return float(row["reward"])
    raise ValueError(f"missing {field} for task {row.get('task_id')}")


def transition(rows, field):
    gains = [field_score(r["semantic_st"], field) - field_score(r["always_use"], field) for r in rows]
    conditions = [r["semantic_st"]["dropped_count"] > 0 for r in rows]
    groups = [r["group"] for r in rows]
    return {"n": len(gains), "mean_delta": statistics.mean(gains),
            "improved": sum(v > 0 for v in gains), "harmed": sum(v < 0 for v in gains),
            "ties": sum(v == 0 for v in gains),
            "task_bootstrap_95ci": interval(gains), "grouped_bootstrap_95ci": interval(gains, groups=groups),
            "groups": len(set(groups)),
            "tasks_with_drop": describe([v for v, drop in zip(gains, conditions, strict=True) if drop]),
            "tasks_without_drop": describe([v for v, drop in zip(gains, conditions, strict=True) if not drop])}


def audit(args):
    from .run_dynamic_memory_experiments import metric_fields

    online_root = args.online_dir.resolve()
    if not (online_root / "manifest.json").is_file():
        online_root /= args.dataset
    sources = ([args.static_dir.resolve()] if args.static_dir else []) + list(args.static_log)
    for source in (*sources, online_root):
        if args.output_dir == source or source in args.output_dir.parents or args.output_dir in source.parents:
            raise ValueError("audit output must be separate from input logs")
    pairs, coverage = load_online(online_root, args.dataset)
    paths = list(args.static_log)
    if args.static_dir:
        paths += static_paths(args.static_dir, args.dataset)
    static = load_static(paths)

    def compare(ids_dynamic, ids_static):
        dynamic_rows, static_rows, dynamic_items, static_items = [], [], [], []
        for task_id in ids_dynamic:
            pair = pairs[task_id]
            row = pair["semantic_st"]
            dynamic_rows.append(row)
            dynamic_items.extend(candidates_from(row, initial_ids=pair["support_ids"]))
        for task_id in ids_static:
            row = static["semantic_st"][task_id]
            static_rows.append(row)
            static_items.extend(candidates_from(row, frozen=True))
        return {"dynamic": distribution(dynamic_rows, dynamic_items),
                "static": distribution(static_rows, static_items)}

    shared = sorted(set(pairs) & set(static["semantic_st"]))
    effects = {metric: transition(list(pairs.values()), field)
               for metric, field in metric_fields(args.dataset).items()}
    saved_report = online_root / "results.json"
    if saved_report.is_file():
        metrics = online.frozen.read(saved_report).get("metrics", {})
        for metric in effects:
            effects[metric]["original_report_95ci"] = metrics.get(metric, {}).get("ci")
    cases = []
    for task_id, pair in pairs.items():
        left, right = pair["always_use"], pair["semantic_st"]
        changes = {metric: field_score(right, field) - field_score(left, field)
                   for metric, field in metric_fields(args.dataset).items()}
        if any(delta < 0 for delta in changes.values()):
            old = static["semantic_st"].get(task_id)
            cases.append({"task_id": task_id, "stream": pair["stream"], "metric_delta": changes,
                          "task": right.get("task"), "original_policy": pair["policy"],
                          "same_retrieval": left.get("retrieval_fingerprint") == right.get("retrieval_fingerprint"),
                          "always_use": left["outcome"], "semantic_st": right["outcome"],
                          "original_static_semantic_st": old["outcome"] if old else None,
                          "original_static_always_use": static["always_use"].get(task_id, {}).get("outcome"),
                          "dynamic_candidates": list(candidates_from(right, initial_ids=pair["support_ids"])),
                          "static_candidates": list(candidates_from(old, frozen=True)) if old else None})
    result = {"schema": SCHEMA, "dataset": args.dataset, "online_dir": str(online_root),
              "static_logs": [str(p) for p in paths], **coverage, "matched_static_tasks": len(shared),
              "different_retrieval_tasks": sum(p["always_use"].get("retrieval_fingerprint") !=
                                               p["semantic_st"].get("retrieval_fingerprint") for p in pairs.values()),
              "all_tasks": compare(pairs, static["semantic_st"]),
              "matched_tasks": compare(shared, shared), "online_effects": effects,
              "harmed_task_count": len(cases)}
    save(args.output_dir / "audit.json", result)
    save(args.output_dir / "harmed_tasks.json", cases)
    table = [f"# {args.dataset} · Dynamic Error Audit", "",
             f"Committed tasks {len(pairs)}/{coverage['registered_tasks']}. "
             f"Tasks matched to the static log {len(shared)}.", "",
             "| Metric | Improved | Harmed | Tied | Delta (pp) | Task CI (pp) | Grouped CI (pp) |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for metric, record in effects.items():
        task = ", ".join(f"{100*v:+.2f}" for v in record["task_bootstrap_95ci"])
        group = ", ".join(f"{100*v:+.2f}" for v in record["grouped_bootstrap_95ci"])
        table.append(f"| {metric} | {record['improved']} | {record['harmed']} | {record['ties']} | "
                     f"{100*record['mean_delta']:+.2f} | [{task}] | [{group}] |")
    table += ["", "Intervals are descriptive within-run bootstraps. "
              "Each policy carries forward its own online library.", ""]
    (args.output_dir / "audit.md").write_text("\n".join(table), encoding="utf-8")
    print("\n".join(table))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--dataset", choices=online.METRICS, required=True)
    parser.add_argument("--online-dir", type=Path, required=True)
    parser.add_argument("--static-dir", type=Path)
    parser.add_argument("--static-log", type=Path, action="append", default=[])
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    args.output_dir = args.output_dir.resolve()
    args.static_log = [path.resolve() for path in args.static_log]
    if not (args.static_dir or args.static_log):
        parser.error("supply --static-dir or one or more --static-log files")
    return audit(args)


if __name__ == "__main__":
    main()
