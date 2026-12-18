"""Continue the frozen GPU7 AutoGen prefix in a separate calibrated 2Wiki run."""
import argparse
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from ..interactive_data import digest, locked, sha
from ..native_st_gate import saved_st_policy
from ..run_2wiki import POLICIES, SEED
from ..run_pddl_dynamic_st import offline_models, output_lock
from . import run_autogen_retrained_st as auto
from . import run_exposure_policies as table
from . import run_native_gmemory_dynamic as native

# One audited migration, c4c96ba -> 7562fe3. Collection and native episodes
# are unchanged. Only the two evaluation gates and stream validation changed.
# Pin both source manifests, the last committed batch and the entire current
# implementation registry. Never accept this exception in the default runner.
SOURCE_SHA = "cd156690b436e59207cebd2bfa5b5fb796682d65d1332b01e1e7eeab5addfd1a"
COLLECT_SHA = "c4bd82a6953e4215d7c73ee4a0800b3d32728f132f7b7be15b4240f10a24f504"
PREFIX_SHA = "eba6cebd817159432c84d70ffdce9a1f61dffd4f0d4d56467d45cb9e774a5b7e"
CODE_DIGEST = "7c0fed46ec1233f15ed9016bc7a26ae191086e2419c66a7fb375a0b78f63bde5"
PREFIX = 150


def committed(folder, config):
    split = config["spec"]["split"]
    return auto.stream.read_batches(folder / "evaluate", split["fit"] + split["dev"], digest(config),
                                    {"collect": config["initial_memory_sha256"]}, ("collect",))


def prepare(source, output):
    native.benchmark.separate(output, source)
    dynamic = source / "dynamic/2wiki"
    old = source / "training/autogen_retrained/2wiki/collect"
    manifest = dynamic / "manifest.json"
    if sha(manifest) != SOURCE_SHA or sha(old / "manifest.json") != COLLECT_SHA:
        raise ValueError("expected the original GPU7 2Wiki and AutoGen collection manifests")
    spec = auto.stream.read(manifest)
    code = native.benchmark.implementation_identity("2wiki")
    if Path(spec["repo"]) != native.benchmark.ROOT or digest(code) != CODE_DIGEST:
        raise ValueError("the registered checkout or audited 2Wiki code changed")
    for path, expected in spec["source_sha256"].items():
        if sha(path) != expected:
            raise ValueError(f"registered input changed: {path}")
    initial = native.benchmark.initial_memory(dynamic, spec, create=False)
    run = native.registered_stream(spec, manifest, initial, auto.stream.read(dynamic / "model_identity.json"))
    config = {**auto.configure(run), "method": "collect"}
    if config != auto.stream.read(old / "manifest.json"):
        raise ValueError("AutoGen workflow, model or initial memory changed")
    rows, batches, _ = committed(old, config)
    if len(rows) != PREFIX or sha(batches[-1] / "commit.json") != PREFIX_SHA:
        raise ValueError("original committed prefix changed; keep the old launcher suspended")
    record = {"source": str(old), "source_sha256": SOURCE_SHA, "collect_sha256": COLLECT_SHA,
              "prefix": PREFIX, "prefix_sha256": PREFIX_SHA, "labels_digest": digest(rows),
              "implementation_sha256": code, "launcher_sha256": sha(__file__), "rule": "calibrated"}
    return run, config, batches, record


def copy_prefix(target, config, batches, record):
    # Only published batches. Never copy a paused worker's SQLite DB or pending task.
    if not target.exists():
        with TemporaryDirectory(dir=target.parent, prefix=".import-") as tmp:
            staging = Path(tmp)
            locked(staging / "manifest.json", config)
            for batch in batches:
                shutil.copytree(batch, staging / "evaluate" / batch.name)
            verify_prefix(staging, config, record)
            staging.rename(target)
    return verify_prefix(target, config, record)


def verify_prefix(target, config, record):
    if auto.stream.read(target / "manifest.json") != config:
        raise ValueError("different collection in the destination")
    rows, _, _ = committed(target, config)
    if (len(rows) < PREFIX or digest(rows[:PREFIX]) != record["labels_digest"]
            or sha(target / f"evaluate/batch-{PREFIX:06d}/commit.json") != PREFIX_SHA):
        raise ValueError("imported AutoGen prefix does not match the source")
    return len(rows)


def evaluate(output, run, checkpoint, meta):
    split = run["spec"]["split"]
    calibration = meta["policy_calibration"]
    if (not calibration["calibration_task_ids"] or meta["training_mas_type"] != "autogen" or meta["dataset"] != "2wiki"
            or meta["memory_mode"] != "dynamic"
            or any(meta[f"{part}_task_ids"] != split[part] for part in ("fit", "dev", "test"))
            or not set(calibration["calibration_task_ids"]) <= set(split["dev"])):
        raise ValueError("checkpoint does not use the registered AutoGen fit and calibration sets")
    settings = saved_st_policy({"training_metadata": meta})
    st = {**settings, "rule": "calibrated", "checkpoint": str(checkpoint),
          "sha256": sha(checkpoint), "encoder_identity": meta["encoder_identity"]}
    locked(output / "calibration.json", {"st": st, "policy_calibration": calibration})
    print("AutoGen calibration", settings, flush=True)
    results, summaries = {}, {}
    for policy in POLICIES.split(","):
        method = table.METHOD.get(policy, policy)
        # The generic dynamic_st configuration would load the MacNet checkpoint.
        base = "always_use" if policy == "memu_in_host" else method
        config = native.configure_policy(run, "autogen", base, None)
        exposure = {"policy": policy, "implementation_sha256": sha(Path(__file__).with_name("exposure_baselines.py"))}
        if policy == "memu_in_host":
            config.update(method=method, st=st)
        elif policy == "relevance_gate":
            exposure["threshold"] = .30
        elif policy == "random_matched":
            exposure.update(seed=SEED, reference={row["task_id"]: {
                "drops": table.drop_count(row), "initial_fingerprint": row["initial_fingerprint"]}
                for row in results["memu_in_host"]})
        config["exposure_policy"] = exposure
        dest = output / "table/autogen/2wiki" / policy
        locked(dest / "manifest.json", config)
        print("Evaluating", policy, flush=True)
        rows = native.evaluate(dest, config, run["spec"]["endpoint"], execute=True)
        if policy == "memu_in_host" and any(table.drop_count(r) > settings["max_drops"] for r in rows):
            raise ValueError("calibrated drop budget exceeded")
        results[policy] = rows
        summaries[policy] = table.summary("2wiki", policy, (rows, [dest]), results["always_use"], 2)
        report = {"mas_type": "autogen", "st": st, "datasets": {"2wiki": summaries}, "oracle_skipped": {}}
        table.write_report(output / "table/autogen", report)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", action="store_true", help="read and validate only, no model calls")
    parser.add_argument("--source", type=Path, default=native.RESULTS / "twowiki_dynamic_gpu7_v1")
    parser.add_argument("--output", type=Path, default=native.RESULTS / "twowiki_autogen_calibrated_v1")
    args = parser.parse_args(argv)
    output = args.output.resolve()
    run, config, batches, record = prepare(args.source.resolve(), output)
    spec = config["spec"]
    target = output / "collect"
    if (output / "continuation.json").exists():
        if auto.stream.read(output / "continuation.json") != record:
            raise ValueError("different continuation settings or launcher in destination")
    elif target.exists():
        raise ValueError("missing continuation provenance for existing collection")
    if args.plan:
        n = verify_prefix(target, config, record) if target.exists() else PREFIX
        print("Validated", n, "committed tasks", {k: len(v) for k, v in spec["split"].items()},
              spec["endpoint"], POLICIES, flush=True)
        return
    offline_models()
    with output_lock(output):
        if auto.model_identity(spec["endpoint"], spec["model"]) != run["model_identity"]:
            raise ValueError("different Ollama model or template on the registered endpoint")
        locked(output / "continuation.json", record)
        n = copy_prefix(target, config, batches, record)
        print("Continuing AutoGen collection from", n, "committed tasks", flush=True)
        rows = auto.run_measured(target, config, spec["endpoint"], execute=True)
        print("Training and calibrating AutoGen", flush=True)
        checkpoint, meta = auto.train(output, config, rows, execute=True)
        return evaluate(output, run, checkpoint, meta)


if __name__ == "__main__":
    main()
