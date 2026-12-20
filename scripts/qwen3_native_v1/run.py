"""MacNet Table 4. Reuse the registered native runner with a local Qwen3 worker."""
import argparse
import csv
import importlib.metadata
import os
from pathlib import Path
import statistics
import sys
import traceback

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
ARCHIVE = ROOT / "memu_native_v1"
sys.path[:0] = [str(ROOT), str(ARCHIVE)]
from causal_memory_control.interactive_data import digest, save, sha

# The original Git-tracked tarball is also used for the Qwen2.5 experiment.
ORIGINAL = {"run.py": "e04be525a5a9cac1a2065f57cd13d137aab78521bf20adcb3c8fabdedbe24496",
            "memu_sources.py": "fc900d1375e1e1ffc8033fc63d8581f47e17500fa893ae94565e7414ea9e44d5",
            "native_worker.py": "1fd055224f7e5b2e6fa37e06501184f1a67b1e9c646254f166d676d7d89143bd"}
for filename, expected in ORIGINAL.items():
    if sha(ARCHIVE / filename) != expected:
        raise ValueError(f"unexpected memu_native_v1/{filename}")
from memu_native_v1 import run as matrix
from memu_sources import native, sources, read

# Only redirect the old launcher's worker selection in this process. The
# original support and per-batch commit, validation and resume logic is shared.
matrix.HERE = HERE
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
ROUTE = "transformers://" + MODEL
METHODS = {**matrix.METHODS, "g-memory": "G-Memory"}
RESULTS = ROOT / native.RESULTS
LATENT = RESULTS / "latentmem_v1"
OUTPUT = RESULTS / "macnet_qwen3_native_v1"
QWEN = LATENT / "resources/qwen"
COUNTS = {"alfworld": 134, "pddl": 12, "hotpotqa": 1471, "fever": 1324, "2wiki": 300}


def assets(reference):
    versions = {k: importlib.metadata.version(k) for k in ("torch", "transformers", "sentence-transformers")}
    if any(reference["versions"][k] != v for k, v in versions.items()):
        raise ValueError("dependency versions differ from Qwen3 LatentMem")
    hashes = {k[5:]: v for k, v in reference["weights"].items() if k.startswith("qwen/")}
    hashes.update(reference["configs"])
    if len([p for p in hashes if p.endswith(".safetensors")]) != 3 or "tokenizer.json" not in hashes:
        raise ValueError("incomplete Qwen3 reference")
    for k, v in hashes.items():
        if sha(QWEN / k) != v:
            raise ValueError(f"changed Qwen3 model or tokenizer file {k}")
    return dict(model=MODEL, dtype="bfloat16", implementation="transformers-sdpa",
                versions=versions, files=hashes, thinking=False)


def prepare(args):
    jobs, identity = {}, None
    for source, history in sources(args):
        spec, fold = source["spec"], source["fold"]
        name = spec["dataset"]
        reference = LATENT / "evaluation/formal" / name / str(fold) / "macnet/latentmem"
        old = read(reference / "manifest.json")
        workflow = native.configure_policy(source, "macnet", "always_use", None)["workflow_sha256"]
        ids = spec["split"]["test"]
        if (name in jobs or len(ids) != COUNTS[name] or old["task_ids"] != ids
                or old["source"] != source["source_manifest_sha256"] or old["support"] != digest(history)
                or old["workflow"] != workflow or old["seed"] != spec["evaluation_seed"]
                or old["temperature"] != spec["temperature"] or spec["model"] != "qwen2.5:7b"):
            raise ValueError(f"registered stream, support, or MacNet settings differ for {name}")
        if identity is None:
            identity = assets(old["assets"])
        if (identity["files"] != {**{k[5:]: v for k, v in old["assets"]["weights"].items()
                                      if k.startswith("qwen/")}, **old["assets"]["configs"]}):
            raise ValueError("different Qwen3 checkpoints in reference table")
        # Compare initial task states only. No outcomes or predictions are supplied to the worker.
        states = []
        if args.stage != "smoke":
            for i, tid in enumerate(ids):
                stamp = read(reference / f"task-{i:05d}.json")
                row = stamp["row"]
                if stamp["digest"] != digest(row) or row["task_id"] != tid:
                    raise ValueError(f"reference task changed at {name}/{i}")
                states.append(row["initial_fingerprint"])
        jobs[name] = source, history, workflow, identity, states
        print("Registered", name, "fold", fold, "support", len(history), "test", len(ids),
              "temperature", spec["temperature"], "seed", spec["evaluation_seed"], flush=True)
    if set(jobs) != set(args.datasets):
        raise ValueError("missing data stream")
    return jobs


def configuration(source, records, workflow, identity, method, smoke):
    spec = source["spec"]
    if smoke:
        # Use the first fit question, never an abbreviated test stream for a formal result.
        orig = read(source["source_manifest"])
        fit = orig.get("order", orig["split"])["fit"]
        ids = [str(fit[0])]
        tasks = spec["tasks"]
        if spec["dataset"] == "pddl":
            tasks = {t["id"]: t for t in orig["tasks"]}
        spec = dict(spec, split=dict(spec["split"], test=ids), tasks=tasks)
        records = records[:2]
    if method == "chatdev":
        records = []
    host = {**spec["host"], "use_projector": method == "g-memory"}
    spec = dict(spec, host=host, model=MODEL, endpoint=ROUTE, support_records=len(records))
    run = dict(schema="macnet-qwen3-native-v1", memory=method, method=method, mas_type="macnet",
               source_manifest_sha256=source["source_manifest_sha256"], fold=source["fold"],
               source_model=source["model_identity"], model_identity=identity, spec=spec,
               smoke=smoke, support_digest=digest(records), config_sha256=sha(ROOT / "configs/configs.yaml"),
               native_sha256=source["runner_sha256"], workflow_sha256=workflow, original=ORIGINAL,
               scripts={k: sha(HERE / k) for k in ("run.py", "native_worker.py")})
    return run, records


def one(job, method, stage):
    source, records, workflow, identity, states = job
    smoke = stage == "smoke"
    run, records = configuration(source, records, workflow, identity, method, smoke)
    name = run["spec"]["dataset"]
    root = OUTPUT / ("smoke" if smoke else "formal") / name / method
    execute = stage != "report"
    with native.output_lock(root):
        initial, hashes = matrix.initialize(root / "support", run, records, ROUTE, execute)
        config = dict(run, start_sha256=hashes)
        rows = matrix.evaluate(root / "macnet", config, initial, ROUTE, execute)
        if not smoke and [r["initial_fingerprint"] for r in rows] != states:
            raise ValueError(f"{name} / {method} starting states differ from the paired evaluation")
        if method == "g-memory" and any(len(row["projection"]) != 1 for row in rows):
            raise ValueError("missing native role projection")
        metrics = {k: 100 * statistics.mean(native.stream.score(r, k) for r in rows) for k in native.METRICS[name]}
        result = dict(n=len(rows), metrics_pct=metrics, method=method, dataset=name,
                      model=MODEL, smoke=smoke, rows_digest=digest(rows), manifest_digest=digest(config),
                      order_digest=digest([(r["task_id"],r["initial_fingerprint"]) for r in rows]))
        save(root / "summary.json", result)
        print("PASS", stage, name, method, len(rows), metrics, flush=True)


def summary():
    table = [["MacNet", "Backbone"] + [name + " " + k for name in matrix.COLUMNS for k in matrix.COLUMNS[name]]]
    pairs, results = {}, []
    for method, label in METHODS.items():
        row = [label, MODEL]
        for name, keys in matrix.COLUMNS.items():
            path = OUTPUT / "formal" / name / method / "summary.json"
            if not path.is_file():
                row.extend([""] * len(keys))
                continue
            result = read(path)
            if (result["model"] != MODEL or result["smoke"] or result["n"] != COUNTS[name]
                    or result["dataset"] != name or result["method"] != method
                    or pairs.setdefault(name, result["order_digest"]) != result["order_digest"]):
                raise ValueError(f"incompatible result at {path}")
            row.extend(f"{result['metrics_pct'][k]:.2f}" for k in keys)
            results.append(result)
        table.append(row)
    save(OUTPUT / "comparison.json", dict(results=results, unit="percent", expected=len(COUNTS)*len(METHODS)))
    tmp = OUTPUT / "comparison.csv.tmp"
    with tmp.open("w", newline="", encoding="utf-8-sig") as f:
        csv.writer(f).writerows(table)
    tmp.replace(OUTPUT / "comparison.csv")
    print("Validated groups", len(results), "/", len(COUNTS)*len(METHODS), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("plan","smoke","evaluate","report"), default="plan")
    parser.add_argument("--datasets", nargs="+", choices=COUNTS, default=["pddl","fever","2wiki","hotpotqa","alfworld"])
    parser.add_argument("--memories", nargs="+", choices=METHODS, default=list(METHODS))
    args = parser.parse_args()
    if Path.cwd() != ROOT or not sys.platform.startswith("linux"):
        parser.error("launch in the registered Linux checkout")
    args.dynamic_source = native.DEFAULT_QA_SOURCE.resolve()
    args.pddl_source = native.DEFAULT_PDDL_SOURCE.resolve()
    args.wiki_source = RESULTS / "twowiki_dynamic_gpu7_v1/dynamic"
    args.output_dir = OUTPUT
    os.environ.update(OPENAI_API_KEY="EMPTY", OPENAI_API_BASE="offline", ANONYMIZED_TELEMETRY="False")
    native.offline_models()
    # Always reconstruct the full history for the cross-check, even for ChatDev-only runs.
    selected = args.memories
    args.memories = list(METHODS)
    jobs = prepare(args)
    print(MODEL, "MacNet", len(selected) * sum(COUNTS[n] for n in jobs), "formal tasks", flush=True)
    if args.stage == "plan":
        return
    failed = []
    with native.output_lock(OUTPUT):
        for name, job in jobs.items():
            for method in selected:
                print("START", args.stage, name, method, flush=True)
                try:
                    one(job, method, args.stage)
                except Exception:
                    traceback.print_exc()
                    failed.append((name, method))
                    if args.stage == "smoke":
                        raise
                if args.stage != "smoke":
                    summary()
    if failed:
        raise SystemExit(f"Failed groups: {failed}. Re-run to resume.")
    print("DONE", args.stage, flush=True)


if __name__ == "__main__":
    main()
