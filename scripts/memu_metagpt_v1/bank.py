"""Verified support replay and resumable, isolated MetaGPT-M memory snapshots."""
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

from causal_memory_control.interactive_data import digest, files_identity, locked, save, sha
from causal_memory_control.interactive_progress import run_logged
from memu_sources import native, read
from worker import returns

HERE = Path(__file__).resolve().parent


def launch(root, temp, run, endpoint, **job):
    request = temp / "request.json"
    save(request, dict(manifest=str(root / "manifest.json"), identity=digest(run), endpoint=endpoint, **job))
    os.environ["PYTHONHASHSEED"] = str(run["spec"]["order_seed"])
    run_logged([sys.executable, "-B", "-u", str(HERE / "worker.py"), str(request)],
               root / "worker.log", cwd=run["spec"]["repo"])


def seal(temp):
    bank = temp / "bank"
    native.clone_memory(temp / "live", bank)
    hashes = files_identity(bank)
    if "chroma.sqlite3" not in hashes:
        raise ValueError("empty MetaGPT-M checkpoint")
    shutil.rmtree(temp / "live")
    return hashes


def initialize(root, run, records, endpoint, execute):
    target = root / "initial"
    if execute:
        locked(root / "manifest.json", run)
        locked(root / "support.json", records)
        if not target.exists():
            with TemporaryDirectory(dir=root, prefix=".preparing-") as scratch:
                temp = Path(scratch)
                launch(root, temp, run, endpoint)
                save(temp / "commit.json", {"identity": digest(run), "files": seal(temp)})
                temp.rename(target)
    commit = read(target / "commit.json")
    if (read(root / "manifest.json") != run or digest(read(root / "support.json")) != run["support_digest"]
            or commit["identity"] != digest(run) or files_identity(target / "bank") != commit["files"]):
        raise ValueError(f"support checkpoint changed: {root}")
    return target / "bank", commit["files"]


def task_ids(run):
    split = run["spec"]["split"]
    return split["fit"] + split["dev"] if run["phase"] == "collect" else split["test"]


def validate(run, rows, offset):
    spec, ids = run["spec"], task_ids(run)
    collecting = run["phase"] == "collect"
    seed = spec["diagnostic_seed" if collecting else "evaluation_seed"]
    metrics = native.METRICS[spec["dataset"]]
    for i, row in enumerate(rows, offset):
        before, n = spec["support_records"] + i, row["retrieved"]
        if (i >= len(ids) or row["task_id"] != ids[i] or not row["initial_fingerprint"]
                or row["seed"] != seed or row["memory_records_before"] != before
                or row["memory_records_after"] != before + 1 or not 0 <= n <= spec["host"]["successful_topk"]
                or not 0 <= row["kept"] <= n or n - row["kept"] != len(row["drop_ids"])):
            raise ValueError(f"invalid task, seed, exposure or memory transition at {i}")
        for key in metrics:
            native.stream.score(row, key)
        if collecting:
            items = [item["memory_id"] for item in row["candidates"]]
            trials = row["repeats"]
            use, drop = returns(ids[i], metrics[0], items, trials)
            if (row["partition"] != ("fit" if i < len(spec["split"]["fit"]) else "dev")
                    or len(set(items)) != n or len(items) != n or row["drop_ids"]
                    or any(c["memory_type"] != "trajectory" for c in row["candidates"])
                    or row["metric"] != metrics[0] or trials[0]["keep"] != row["outcome"]
                    or [t["seed"] for t in trials] != list(range(seed, seed + spec["repeats"]))
                    or any(set(t["single_drop"]) != set(items) for t in trials)
                    or row["q_use"] != use or row["q_drop"] != drop
                    or row["team_utility"] != [use - v for v in drop]):
                raise ValueError("invalid paired labels")
        elif run["phase"] == "memu":
            if (len(row["decisions"]) != n or len(row["drop_ids"]) > run["st"]["max_drops"]
                    or any(d["predicted_u"] is None for d in row["decisions"])):
                raise ValueError("missing prediction or suppression budget exceeded")
        elif row["drop_ids"] or row["decisions"]:
            raise ValueError("unexpected gate on full retention")


def prefix(root, run):
    rows, last = [], None
    identity, previous = digest(run), run["start_sha256"]
    for path in sorted(root.glob("batch-*")):
        commit, part = read(path / "commit.json"), read(path / "rows.json")
        if (not part or commit["parent"] != previous or commit["identity"] != identity
                or path.name != f"batch-{len(rows)+len(part):06d}" or sha(path / "rows.json") != commit["rows"]):
            raise ValueError(f"changed batch: {path}")
        validate(run, part, len(rows))
        rows.extend(part)
        last, previous = path / "bank", commit["files"]
    if last and (not last.is_dir() or files_identity(last) != previous):
        raise ValueError(f"changed latest bank: {last}")
    return rows, last, previous


def evaluate(root, run, initial, endpoint, execute):
    manifest = root / "manifest.json"
    if execute:
        locked(manifest, run)
    elif read(manifest) != run:
        raise ValueError(f"experiment registration mismatch: {manifest}")
    spec, ids = run["spec"], task_ids(run)
    rows, last, previous = prefix(root, run)
    if not execute and len(rows) != len(ids):
        raise ValueError(f"incomplete stream {root}: {len(rows)}/{len(ids)}")
    while len(rows) < len(ids):
        part = ids[len(rows):len(rows) + spec["commit_every"]]
        with TemporaryDirectory(dir=root, prefix=".pending-") as scratch:
            temp = Path(scratch)
            source = last or initial
            if source is not None:
                if files_identity(source) != previous:
                    raise ValueError(f"changed source: {source}")
                native.clone_memory(source, temp / "live")
            launch(root, temp, run, endpoint, ids=part, offset=len(rows), total=len(ids))
            batch = read(temp / "rows.json")
            if len(batch) != len(part):
                raise ValueError("worker omitted tasks")
            validate(run, batch, len(rows))
            hashes = seal(temp)
            save(temp / "commit.json", {"identity": digest(run), "parent": previous, "files": hashes,
                                         "rows": sha(temp / "rows.json"), "endpoint": endpoint})
            target = root / f"batch-{len(rows)+len(batch):06d}"
            temp.rename(target)
            # Drop only this run's superseded batch copy. Never remove an input bank.
            if last is not None:
                shutil.rmtree(last)
            last, previous = target / "bank", hashes
            rows.extend(batch)
    return prefix(root, run)[0] if execute else rows
