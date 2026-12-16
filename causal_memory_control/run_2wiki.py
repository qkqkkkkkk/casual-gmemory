"""Formal 2Wiki dynamic G-Memory experiment, using an existing HotpotQA host configuration."""
import argparse
from collections import Counter, defaultdict
import json
import os
from pathlib import Path
import random
import subprocess
import sys

from scripts.download_2wiki import iter_rows, title_key
from . import run_dynamic_st_benchmark as benchmark
from .dynamic_st_stream import read
from .interactive_data import files_identity, locked, sha
from .interactive_runtime import model_identity
from .run_pddl_dynamic_st import output_lock

SIZES = {"support": 500, "fit": 500, "dev": 100, "test": 300}
POLICIES = "always_use,memu_in_host,always_drop,relevance_gate,role_projection,random_matched"
SEED = 71


def draw(groups, n, rng):
    total = sum(map(len, groups.values()))
    if total < n:
        raise ValueError(f"only {total} eligible questions for {n} requested")
    counts = {k: n * len(v) // total for k, v in groups.items()}
    order = sorted(groups, key=lambda k: (-(n * len(groups[k]) % total), k))
    for k in order[:n-sum(counts.values())]:
        counts[k] += 1
    ids = [groups[k].pop() for k in sorted(groups) for _ in range(counts[k])]
    rng.shuffle(ids)
    return ids


def sample(raw, out, sizes=SIZES):
    rng = random.Random(SEED)
    questions, ids, split, selected, audit = set(), set(), {}, {}, {}
    # Select dev first so its question text can never enter the training stream.
    for source, parts in (("dev", ("test",)), ("train", ("support", "fit", "dev"))):
        path = raw / (source + ".json")
        groups, excluded = defaultdict(list), Counter()
        for row in iter_rows(path):
            key = row["_id"]
            if key in ids:
                raise ValueError(f"duplicate id {key}")
            ids.add(key)
            text = " ".join(row["question"].casefold().split())
            lengths = defaultdict(int)
            for title, sentences in row["context"]:
                t = title_key(title)
                lengths[t] = max(lengths[t], len(sentences))
            if not row["supporting_facts"] or any(not 0 <= i < lengths[title_key(t)]
                                                  for t, i in row["supporting_facts"]):
                excluded["invalid_support"] += 1
                continue
            if text in questions:
                excluded["duplicate_question"] += 1
                continue
            questions.add(text)
            groups[row["type"]].append(key)
        for k in sorted(groups):
            rng.shuffle(groups[k])
        for part in parts:
            split[part] = draw(groups, sizes[part], rng)
        keep = {key for part in parts for key in split[part]}
        for row in iter_rows(path):
            if row["_id"] in keep:
                selected[row["_id"]] = {k: row[k] for k in
                    ("_id", "type", "question", "answer", "context", "supporting_facts")}
        audit[source] = {"sha256": sha(path), "excluded": dict(excluded)}
    rows, numeric, types = [], {}, {}
    for part in SIZES:
        numeric[part] = list(range(len(rows), len(rows)+len(split[part])))
        rows.extend(selected[k] for k in split[part])
        types[part] = dict(Counter(selected[k]["type"] for k in split[part]))
    data = out / "questions.json"
    locked(data, rows)
    locked(out / "split.json", {"dataset": "2wiki", "seed": SEED, "source": audit,
        "original_ids": split, "split": numeric, "types": types, "data_sha256": sha(data)})
    print(json.dumps(types), flush=True)
    return data, benchmark.normalize_split(numeric)


def run(module, *args):
    subprocess.run([sys.executable, "-u", "-m", module, *map(str, args)], check=True)


def register(root, template, endpoint, data, split):
    old = read(template)
    if old["dataset"] != "hotpotqa" or old["schema"] != benchmark.SCHEMA:
        raise ValueError("Expected dynamic HotpotQA manifest.json")
    spec = {k: old[k] for k in ("schema", "model", "embedding_model", "temperature", "semantic_model",
        "semantic_revision", "semantic_chunk_tokens", "diagnostic_seed", "evaluation_seed", "train_seed",
        "train_device", "commit_every")}
    host = dict(old["host"], use_projector=False, failed_topk=0, use_critic=False)
    spec.update(dataset="2wiki", repo=str(benchmark.ROOT), endpoint=endpoint or old["endpoint"],
        host=host, split=split, registered_counts=SIZES, tasks={}, gpu=None, data=str(data),
        repeats=2, order_seed=SEED, support_records=SIZES["support"],
        implementation_sha256=benchmark.implementation_identity("2wiki"))
    identity = model_identity(spec["endpoint"], spec["model"])
    reference = template.with_name("model_identity.json")
    if reference.exists() and identity != read(reference):
        raise ValueError("Ollama model identity differs from HotpotQA")
    work = root / "dynamic/2wiki"
    locked(work / "model_identity.json", identity)
    locked(root / "design.json", spec)
    memory = root / "support/g-memory"
    sources = {str(p): sha(p) for p in (template, data, root / "split.json")}
    # Once cloned, the sealed initial copy is authoritative. The support
    # builder's logs and SQLite sidecars can still change after it exits.
    if (work / "initial").is_dir():
        manifest = work / "manifest.json"
        previous = read(manifest)
        locked(manifest, dict(spec, source_memory=str(memory), source_sha256=sources,
                              source_memory_sha256=previous["source_memory_sha256"]))
        benchmark.initial_memory(work, previous, create=False)
        return manifest
    flags = []
    for key in benchmark.HOST_KEYS:
        flags.extend(["--"+key.replace("_", "-"), host[key]])
    run("causal_diagnostic.hotpotqa_oracle_recipient.build_snapshot", "--ordered-2wiki",
        "--data", data, "--support-count", len(split["support"]), "--split-seed", SEED,
        "--evaluation-count", sum(len(split[k]) for k in ("fit","dev","test")),
        "--endpoint", spec["endpoint"], "--model", spec["model"], "--temperature", spec["temperature"],
        "--embedding-model", spec["embedding_model"], "--output-memory-dir", memory,
        *flags, *(["--resume"] if memory.exists() else []))
    snapshot = read(memory / "causal_snapshot_manifest.json")
    if (snapshot["benchmark"] != "2WikiMultiHopQA" or snapshot["memory_records"] != len(split["support"])
            or list(map(str, snapshot["support_ids"])) != split["support"]
            or list(map(str, snapshot["evaluation_ids"])) != split["fit"]+split["dev"]+split["test"]):
        raise ValueError("2Wiki snapshot differs from registered split")
    spec.update(source_memory=str(memory), source_memory_sha256=files_identity(memory),
        source_sha256=sources)
    locked(work / "manifest.json", spec)
    benchmark.initial_memory(work, spec, create=True)
    return work / "manifest.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, default=Path("causal_memory_control/results/dynamic_st_three_full_v1/hotpotqa/manifest.json"))
    parser.add_argument("--output", type=Path, default=Path("causal_memory_control/results/twowiki_dynamic_v1"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/2wiki"))
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--archive", type=Path)
    source.add_argument("--mirror", action="store_true", help="Use the checked HF mirror instead of Dropbox")
    parser.add_argument("--endpoint")
    parser.add_argument("--stage", choices=("sample", "prepare", "macnet", "autogen", "all"), default="all")
    args = parser.parse_args()
    root, data_dir = args.output.resolve(), args.data_dir.resolve()
    if args.mirror:
        data_dir /= "xanhho"
    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")
    with output_lock(root):
        if args.stage != "sample" and not args.template.is_file():
            parser.error(f"missing {args.template}, use --template pointing to the HotpotQA dynamic manifest")
        if args.archive or not (data_dir / "download_manifest.json").exists():
            run("scripts.download_2wiki", "--output-dir", data_dir,
                *(["--archive", args.archive] if args.archive else ["--mirror"] if args.mirror else []))
        manifest = read(data_dir / "download_manifest.json")
        if args.mirror:
            from scripts.download_2wiki import PARQUET
            for name, (_, expected) in PARQUET.items():
                if manifest["splits"][name].get("parquet_sha256") != expected:
                    raise ValueError(f"{name} is not from the registered mirror")
        for name in ("train", "dev"):
            if sha(data_dir / "raw" / (name + ".json")) != manifest["splits"][name]["sha256"]:
                raise ValueError(f"{name} does not match download manifest")
        data, split = sample(data_dir / "raw", root)
        if args.stage == "sample":
            return
        path = register(root, args.template.resolve(), args.endpoint, data, split)
        for host in ("macnet", "autogen"):
            if args.stage not in ("all", host):
                continue
            common = ["--datasets", "2wiki", "--dynamic-source", root / "dynamic"]
            extra = []
            for stage in ("collect", "train"):
                if host == "macnet":
                    benchmark.dataset_job(path, stage)
                else:
                    run("causal_memory_control.experiments.run_autogen_retrained_st",
                        *common, "--output-dir", root / "training", "--stage", stage)
                    extra = ["--autogen-retrained-output", root / "training"]
            run("causal_memory_control.experiments.run_exposure_policies", *common, *extra,
                "--output-dir", root / "table", "--mas-type", host, "--policies", POLICIES)
            print(root / "table" / host / "exposure_results.csv", flush=True)


if __name__ == "__main__":
    main()
