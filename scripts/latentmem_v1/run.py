"""Evaluate the released Qwen3 LatentMem on the registered Table 4 test streams."""
import argparse
import csv
import os
import sys
import time
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(ROOT), str(HERE / "upstream"), str(HERE.parent / "memu_metagpt_v1")]
from memu_sources import sources, native, read
from causal_memory_control.experiments import run_autogen_retrained_st as auto
from causal_memory_control.interactive_data import digest, locked, save, sha
from stage import MODULES, REV

COLUMNS = {"alfworld": ("Success",), "pddl": ("Progress",), "hotpotqa": ("Answer F1", "Answer EM"),
           "fever": ("Accuracy",), "2wiki": ("Answer F1", "Answer EM")}
HOSTS = ("macnet", "autogen")
METHODS = ("latentmem", "no_memory")
BASE = ROOT / native.RESULTS / "latentmem_v1"
WEIGHTS = {
    "composer/model.safetensors": "9ba1cb7954f4b0e7339c63a3bc84ffb2e695d87a144ff963f746567682c35974",
    "qwen/model-00001-of-00003.safetensors": "75311d91bb08cf0b882913da464a1e722a31fb44db35208663487efb7a3d8ed6",
    "qwen/model-00002-of-00003.safetensors": "0b48adbb1f60e901153d91907ba11ce63bd4b8b584482e730f48808d055dfba1",
    "qwen/model-00003-of-00003.safetensors": "7dd39ccca5e4de123c74c14af44c9bf2eb75df33b4614382af0134528e060d5d",
    "qwen/tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
}


def parse():
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    p.add_argument("--stage", choices=("plan", "smoke", "evaluate", "report"), default="plan")
    p.add_argument("--output-dir", type=Path, default=BASE / "evaluation")
    p.add_argument("--resources", type=Path, default=BASE / "resources")
    p.add_argument("--dynamic-source", type=Path, default=native.DEFAULT_QA_SOURCE)
    p.add_argument("--pddl-source", type=Path, default=native.DEFAULT_PDDL_SOURCE)
    p.add_argument("--wiki-source", type=Path, default=native.RESULTS / "twowiki_dynamic_gpu7_v1/dynamic")
    p.add_argument("--datasets", nargs="+", choices=COLUMNS, default=list(COLUMNS))
    p.add_argument("--hosts", nargs="+", choices=HOSTS, default=HOSTS)
    args = p.parse_args()
    if Path.cwd() != ROOT or not sys.platform.startswith("linux"):
        p.error("Run from the registered Linux checkout")
    if len(set(args.datasets)) != len(args.datasets) or len(set(args.hosts)) != len(args.hosts):
        p.error("duplicate datasets or hosts")
    for key in ("dynamic_source", "pddl_source", "wiki_source", "output_dir", "resources"):
        setattr(args, key, getattr(args, key).resolve())
    native.benchmark.separate(args.output_dir, args.dynamic_source, args.pddl_source, args.wiki_source, args.resources)
    return args


def verified_assets(root):
    if (HERE / "upstream/REVISION").read_text().strip() != REV:
        raise ValueError("wrong upstream revision")
    for path, expected in WEIGHTS.items():
        if sha(root / path) != expected:
            raise ValueError(f"unexpected model file: {path}")
    files = [*(HERE / "upstream" / name for name in MODULES), HERE / "bridge.py", HERE / "run.py",
             HERE.parent / "memu_metagpt_v1/memu_sources.py", Path(native.__file__), Path(auto.__file__)]
    import importlib.metadata as meta
    return dict(source=REV, weights=WEIGHTS,
        scripts={str(file.relative_to(ROOT)): sha(file) for file in files},
        versions={k: meta.version(k) for k in ("transformers", "torch", "peft", "sentence-transformers")},
        configs={p.name: sha(p) for p in sorted((root / "qwen").glob("*.json"))})


def stream_data(source, smoke):
    spec = auto.configure(source)["spec"]
    name = spec["dataset"]
    ids = spec["split"]["fit"][:1] if smoke else spec["split"]["test"]
    if name == "pddl":
        module, tasks = None, [spec["tasks"][key] for key in ids]
    else:
        module, tasks = native.stream.batch_tasks(spec, ids)
    if not ids or [str(task["id"]) for task in tasks] != ids:
        raise ValueError("task order differs from registration")
    return spec, ids, module, tasks


def check_row(row, task_id, method, previous, name):
    if row["previous"] != previous or row["task_id"] != task_id or not row["initial_fingerprint"]:
        raise ValueError("changed run, state or task order")
    rec = row["trajectory"]
    n = rec["calls"] if method == "latentmem" else 0
    if (rec["calls"] < 1 or rec["injected"] != n or len(rec["selected"]) != n
            or not rec["steps"] or any(k not in (0, 1) for k in rec["selected"])):
        raise ValueError("invalid memory or agent call counts")
    for metric in COLUMNS[name]:
        native.stream.score(row, metric)


def execute(root, run, data, support, client):
    spec, ids, module, tasks = data
    method, host, name = run["method"], run["host"], spec["dataset"]
    previous = digest(run)
    manifest = root / "manifest.json"
    if client:
        locked(manifest, run)
    if read(manifest) != run:
        raise ValueError("registration changed")
    rows = []
    from contextlib import nullcontext
    with client.arm(method, root) if client else nullcontext() as memory:
        if client:
            for rec in support:
                client.append(rec)
        for i, (task_id, task) in enumerate(zip(ids, tasks, strict=True)):
            file = root / f"task-{i:05d}.json"
            if file.exists() or not client:
                stored = read(file)
                row = stored["row"]
                if stored["digest"] != digest(row):
                    raise ValueError(f"modified episode {file}")
            else:
                started = time.monotonic()
                row = native.episode(spec, host, task, memory, client, spec["evaluation_seed"], None, module=module)
                row.update(previous=previous, trajectory=client.record(), seconds=time.monotonic()-started)
            check_row(row, task_id, method, previous, name)
            previous = digest(row)
            if client:
                locked(file, dict(row=row, digest=previous))
                client.append(row["trajectory"])
            rows.append(row)
            if client and (i < 2 or (i + 1) % 10 == 0 or i + 1 == len(ids)):
                print(host, method, name, f"{i+1}/{len(ids)}", "calls", row["trajectory"]["calls"],
                      "hits", sum(row["trajectory"]["selected"]), flush=True)
    if method == "latentmem" and not any(sum(row["trajectory"]["selected"]) for row in rows):
        if len(ids) > 1:
            raise ValueError("no successful trajectory was selected in this stream")
        print("WARNING: reranking selected no example on the single smoke question")
    return rows


def paired(rows):
    def keys(arm):
        return [(r["task_id"], r["initial_fingerprint"]) for r in arm]
    if not rows["latentmem"] or keys(rows["latentmem"]) != keys(rows["no_memory"]):
        raise ValueError("unpaired tasks or starting states")


def report(out, totals, args):
    headers = ["host", "method", "backbone"]
    for name in COLUMNS:
        if name in args.datasets:
            headers.extend(name + " " + m for m in COLUMNS[name])
    table = []
    for host in args.hosts:
        for method in METHODS:
            values = [host, method, "Qwen3-4B-Instruct-2507"]
            for name, metrics in COLUMNS.items():
                if name not in args.datasets:
                    continue
                rows = totals[host, method, name]
                if not rows or len({r["task_id"] for r in rows}) != len(rows):
                    raise ValueError("empty or overlapping test folds")
                values += [100 * mean(native.stream.score(r, m) for r in rows) for m in metrics]
            table.append(values)
    tag = "table4" if set(args.datasets) == set(COLUMNS) and set(args.hosts) == set(HOSTS) else (
        "subset-" + "-".join([*args.hosts, *args.datasets]))
    save(out / (tag + ".json"), [dict(zip(headers, row, strict=True)) for row in table])
    with (out / (tag + ".csv")).open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(headers)
        for row in table:
            writer.writerow([*row[:3], *(f"{v:.2f}" for v in row[3:])])
    print(out / (tag + ".csv"))


def main():
    args = parse()
    os.environ.update(OPENAI_API_KEY="EMPTY", OPENAI_API_BASE="offline", ANONYMIZED_TELEMETRY="False")
    native.offline_models()
    smoke = args.stage == "smoke"
    client = assets = None
    if args.stage != "plan":
        sys.path.insert(0, str(args.resources / "lib"))
        assets = verified_assets(args.resources)
        print("Verified the released model and tokenizer checksums.", flush=True)
    if args.stage in ("smoke", "evaluate"):
        from causal_memory_control.interactive_envs import quiet_native_imports
        quiet_native_imports()
        from bridge import Client
        import torch
        if torch.cuda.device_count() != 1:
            raise ValueError("bind one available GPU before evaluation")
        client = Client(args.resources)
    from collections import defaultdict
    from contextlib import nullcontext
    totals = defaultdict(list)
    with native.output_lock(args.output_dir) if args.stage != "plan" else nullcontext():
        for source, support in sources(args):
            data = stream_data(source, smoke)
            spec, ids, _, _ = data
            name, fold = spec["dataset"], source["fold"]
            print(name, "fold", fold, "support", len(support), "success", sum(r["label"] for r in support),
                  "tasks", len(ids), "source", spec["model"], "evaluation Qwen3-4B-Instruct-2507", flush=True)
            if args.stage == "plan":
                continue
            for host in args.hosts:
                root = args.output_dir / ("smoke" if smoke else "formal") / name / str(fold) / host
                arms = {}
                for method in METHODS:
                    run = dict(schema="latentmem-v1", host=host, method=method, dataset=name, fold=fold,
                               seed=spec["evaluation_seed"], temperature=spec["temperature"], task_ids=ids,
                               source=source["source_manifest_sha256"], support=digest(support), assets=assets,
                               workflow=native.configure_policy(source, host, "always_use", None)["workflow_sha256"])
                    arms[method] = execute(root / method, run, data, support, client)
                    totals[host, method, name].extend(arms[method])
                paired(arms)
        if args.stage in ("evaluate", "report"):
            report(args.output_dir, totals, args)


if __name__ == "__main__":
    main()
