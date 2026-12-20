"""Share unclaimed Table 4 combinations across GPUs 2 and 7.

Leave run.py, native_worker.py, and the original launcher's shared CSV alone.
The native per-combination lock spans support replay through summary.json.
"""
import argparse
import fcntl
import os
from pathlib import Path
import subprocess
import sys
import traceback
from types import SimpleNamespace

import run as q

DATA = ("fever", "2wiki", "hotpotqa", "alfworld")
FIRST = {"2a": "hotpotqa", "2b": "alfworld", "7b": "2wiki", "7a": "fever"}


def schedule(lane):
    priority = [(FIRST[lane], "g-memory")]
    # Expensive, independent G-Memory streams first. Other tasks run in
    # reverse dataset order to avoid racing an existing forward-only queue.
    remaining = [(d, m) for m in ("g-memory", "generative", "metagpt", "memorybank",
                                  "voyager", "chatdev") for d in reversed(DATA)]
    return list(dict.fromkeys(priority + remaining))


def inputs(datasets):
    args = SimpleNamespace(dynamic_source=q.native.DEFAULT_QA_SOURCE.resolve(),
        pddl_source=q.native.DEFAULT_PDDL_SOURCE.resolve(),
        wiki_source=q.RESULTS / "twowiki_dynamic_gpu7_v1/dynamic",
        datasets=list(datasets), memories=list(q.METHODS), output_dir=q.OUTPUT, stage="evaluate")
    return q.prepare(args)


def claim(job, method):
    try:
        q.one(job, method, "evaluate")
    except RuntimeError as exc:
        if isinstance(exc.__cause__, BlockingIOError) and str(exc) == "another launcher is writing this experiment directory":
            return False
        raise
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lane", choices=FIRST)
    parser.add_argument("--plan", action="store_true")
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or Path.cwd() != q.ROOT:
        parser.error("run on the registered Linux host")
    if set(schedule(args.lane)) != {(d, m) for d in DATA for m in q.METHODS}:
        raise ValueError("unexpected Table 4 methods")
    gpu = args.lane[0]
    expected = subprocess.check_output(["nvidia-smi", "-i", gpu, "--query-gpu=uuid",
                                        "--format=csv,noheader"], text=True).strip()
    if not expected.startswith("GPU-") or os.environ.get("CUDA_VISIBLE_DEVICES") != expected:
        raise ValueError("wrong GPU binding")
    q.native.offline_models()
    with (q.OUTPUT / ("lane-" + args.lane + ".lock")).open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        jobs = inputs(DATA)
        print("LANE", args.lane, expected, flush=True)
        failures = []
        for dataset, method in schedule(args.lane):
            root = q.OUTPUT / "formal" / dataset / method
            if (root / "summary.json").is_file():
                continue
            if args.plan:
                print("CANDIDATE", dataset, method)
                continue
            try:
                print("TRY", dataset, method, flush=True)
                if not claim(jobs[dataset], method):
                    print("BUSY", dataset, method, flush=True)
            except Exception:
                traceback.print_exc()
                failures.append((dataset, method))
        if failures:
            raise SystemExit(f"Failed groups: {failures}")
        print("DONE lane", args.lane, flush=True)


if __name__ == "__main__":
    main()
