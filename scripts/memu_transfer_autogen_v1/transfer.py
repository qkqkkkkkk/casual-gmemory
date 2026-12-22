"""AutoGen only. Evaluate frozen G-Memory MemU checkpoints on native MetaGPT-M."""
import argparse
import csv
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path[:0] = [str(HERE.parent / "memu_metagpt_v1"), str(ROOT)]
import run as meta
from run import bank, digest, locked, native, read, save, sha
from causal_memory_control.experiments.run_exposure_policies import compare_order, fold_dir
from causal_memory_control.reevaluate_dynamic_st import copy_cache
from causal_memory_control.st_policy import validate_st_checkpoint

RESULTS = ROOT / native.RESULTS
OUTPUT = RESULTS / "memu_transfer_autogen_v1"
NATIVE = RESULTS / "memu_native_v1/formal"
COUNTS = {"alfworld":134, "hotpotqa":1471, "fever":1324, "2wiki":300}

def register(args, source, history):
    from causal_memory_control.experiments.run_exposure_policies import check_stream
    from scripts.memu_transfer_autogen_v1.worker import settings
    run, _ = meta.registration(args, source, history)
    spec = dict(run["spec"], mas_type="autogen")
    name = spec["dataset"]
    if (len(spec["split"]["test"]) != COUNTS[name] or spec["model"] != "qwen2.5:7b"
            or source["fold"] is not None or spec["host"]["use_projector"]):
        raise ValueError(name)
    root = RESULTS / ("twowiki_autogen_calibrated_v1" if name=="2wiki" else "autogen_retraining_v1/autogen_retrained/"+name)
    path = root / ("table/autogen/2wiki/memu_in_host/manifest.json" if name=="2wiki" else "dynamic_st/manifest.json")
    configured, collection = read(path), read(root/"collect/manifest.json")
    for item in (configured, collection):
        check_stream(item, source, "autogen")
    st, ck = configured["st"], root/"dynamic_st/checkpoint.json"
    if configured["method"]!="dynamic_st" or Path(st["checkpoint"]).resolve()!=ck.resolve() or sha(ck)!=st["sha256"]:
        raise ValueError("Wrong checkpoint "+name)
    payload = validate_st_checkpoint(ck)
    if payload["training_metadata"]["spec_digest"] != digest(collection["spec"]):
        raise ValueError("Training manifest mismatch")
    settings(dict(run, phase="memu", spec=spec, source_policy=st, source_memory="gmemory"),payload)
    # bank.validate needs a finite upper bound. The worker always uses the original
    # source_policy, including max_drops=None for HotpotQA.
    limit = st["max_drops"] if st["max_drops"] is not None else spec["host"]["successful_topk"]
    return dict(run, schema="memu-transfer-autogen-v1", phase="memu", spec=spec, source_memory="gmemory",
                workflow_sha256=configured["workflow_sha256"], source_policy=st, st=dict(max_drops=limit),
                transfer_scripts={f: sha(HERE / f) for f in ("transfer.py", "worker.py")})


def control(args, source, history, root):
    from memu_native_v1 import run as matrix

    prior = fold_dir(NATIVE, source) / "metagpt"
    path, stage = prior, "report"
    opts = SimpleNamespace(stage=stage, hosts=["autogen"], endpoint=args.endpoint)
    _, rows, baseline, identity = next(matrix.experiment(opts, source, history, "metagpt", path))
    return rows, baseline, identity


def paired(name, baseline, gated):
    if not baseline or len({r["task_id"] for r in baseline}) != len(baseline):
        raise ValueError("empty or duplicated control stream")
    compare_order(gated, baseline, name)
    if any(a["seed"] != b["seed"] for a, b in zip(baseline, gated, strict=True)):
        raise ValueError("evaluation seeds differ")
    scores = {}
    for metric in native.METRICS[name]:
        x, y = [[native.stream.score(r, metric) for r in rows] for rows in (baseline, gated)]
        scores[metric] = dict(native_pct=100 * statistics.mean(x), transfer_pct=100 * statistics.mean(y),
                              delta_pp=100 * statistics.mean(b - a for a, b in zip(x, y, strict=True)))
    return dict(dataset=name, tasks=len(gated), retrieved=sum(r["retrieved"] for r in gated),
                drops=sum(len(r["drop_ids"]) for r in gated), changed_tasks=sum(bool(r["drop_ids"]) for r in gated),
                native_digest=digest(baseline), transfer_digest=digest(gated), scores=scores)


def evaluate(args, source, reference, run, root):
    spec = run["spec"]
    execute = args.stage == "evaluate"
    if execute and native.model_identity(args.endpoint, spec["model"]) != run["model_identity"]:
        raise ValueError("different Ollama model or template")
    baseline, path, identity = reference
    initial = path.parent / "support/initial/bank"
    config = dict(run, start_sha256=read(path / "manifest.json")["start_sha256"],
                  baseline=str(path), baseline_identity=identity, baseline_digest=digest(baseline))
    if execute:
        locked(root / "memu/manifest.json", config)
        # Reuse only exact seeded requests. Each arm advances its own cloned bank.
        copy_cache(path / "responses.sqlite", root / "responses.sqlite")
    gated = bank.evaluate(root / "memu", config, initial, args.endpoint, execute)
    result = dict(paired(spec["dataset"], baseline, gated), fold=run["fold"],
                  baseline=str(path), policy=run["source_policy"], manifest=digest(config))
    if execute:
        locked(root / "paired.json", result)
    elif read(root / "paired.json") != result:
        raise ValueError("paired report changed")
    return result


def report(results):
    info = dict(host="autogen",source="gmemory",target="metagpt",results=results)
    if [r["dataset"] for r in results] == list(COUNTS):
        info["average"] = {k: statistics.mean(r["scores"][native.METRICS[r["dataset"]][0]][k] for r in results)
                           for k in ("native_pct","transfer_pct","delta_pp")}
    save(OUTPUT / "comparison.json", info)
    with (OUTPUT / "comparison.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "fold", "tasks", "metric", "MetaGPT-M (%)", "frozen MemU (%)",
                         "delta (pp)", "retrieved", "drops", "tasks with drops"])
        for r in results:
            for metric, scores in r["scores"].items():
                writer.writerow([r["dataset"], r["fold"], r["tasks"], metric,
                                 *[f"{scores[k]:.4f}" for k in ("native_pct", "transfer_pct", "delta_pp")],
                                 r["retrieved"], r["drops"], r["changed_tasks"]])


        if "average" in info:
            writer.writerow(["Avg.","",sum(COUNTS.values()),"primary",*info["average"].values(),"","",""])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["plan", "evaluate", "report"], default="plan")
    stage = parser.parse_args().stage
    if Path.cwd() != ROOT or sys.platform != "linux":
        raise SystemExit("Run from the registered Linux server repository")
    args = meta.parse(["--stage", stage, "--hosts", "autogen", "--datasets", ",".join(COUNTS), "--output-dir", str(OUTPUT)])
    native.offline_models()
    # Select this process's worker without changing the shared retraining scripts.
    bank.HERE = HERE
    jobs = []
    for source, history in meta.sources(args):
        run = register(args, source, history)
        name, st = run["spec"]["dataset"], run["source_policy"]
        n = len(run["spec"]["split"]["test"])
        print("PLAN", name, "n", n, "source", st["sha256"][:12], st["rule"], "kappa", st["kappa"],
              "max_drops", st["max_drops"], flush=True)
        jobs.append((source, control(args, source, history, None), run))
    if stage == "plan":
        return
    results = []
    with native.output_lock(OUTPUT):
        for source, reference, run in jobs:
            root = fold_dir(OUTPUT / "formal", source)
            result = evaluate(args, source, reference, run, root)
            results.append(result)
            print("PAIRED", result["dataset"], result["tasks"], result["scores"], flush=True)
            report(results)


if __name__ == "__main__":
    main()
