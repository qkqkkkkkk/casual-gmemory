"""Validate the paper's task streams and reconstruct only their support episodes."""
from pathlib import Path
import math

from causal_memory_control.experiments import run_native_gmemory_dynamic as native
from causal_memory_control.interactive_data import digest, sha

read = native.stream.read

# A new experiment can consume the sealed 2Wiki inputs from c4c96ba with
# 7562fe3. The only runner diff is inside qa_stream. The episode function
# is byte-identical. Neither of the two gate modules is used by this runner.
WIKI_VERSIONS = {
    "run_exposure_policies": ("cd143434e2deb7f7a7827d19ac9e12b629b590aebbc03429c2afe5b24e1ce94c",
                              "27be5fc64b2e4cd419c8afdb01f86d4ec21c6f5cf122699e702a42c23c400c3c"),
    "run_native_gmemory_dynamic": ("d1eee8f9d91511a370ef937037b40d4641e0838037a3c0094d4292c344280fa1",
                                   "18fc49041c1e98f9f38803bf908e72c32411d6895270437f8f03ac24496348cd"),
    "exposure_baselines": ("ab8999967b25da8b1b94929d2fdd15cd0ebfacceb4b980366e1e31df22a2f333",
                           "4009ef565e24402864330cf05b87b5d1f70b45c7af9e719d643e9eb339237e1d"),
}


def qa_stream(directory, output, name):
    if name not in ("hotpotqa", "2wiki"):
        return native.qa_stream(directory, output, name)
    manifest = directory / "manifest.json"
    spec = read(manifest)
    if (spec["schema"] != native.benchmark.SCHEMA or spec["dataset"] != name
            or Path(spec["repo"]) != native.benchmark.ROOT):
        raise ValueError(f"Run from the registered {name} checkout {spec['repo']}")
    native.benchmark.separate(output, Path(spec["source_memory"]))
    old, now = spec["implementation_sha256"], native.benchmark.implementation_identity(name)
    changed = {k: (old.get(k), now.get(k)) for k in old.keys() | now.keys() if old.get(k) != now.get(k)}
    data = Path(spec["data"])
    if sha(data) != spec["source_sha256"][str(data)]:
        raise ValueError(f"registered {name} questions changed")
    if name == "2wiki":
        permitted = {f"causal_memory_control/experiments/{k}.py": v for k, v in WIKI_VERSIONS.items()}
        if changed and changed != permitted:
            raise ValueError(f"Unverified change in registered 2Wiki code: {sorted(changed)}")
        split = data.with_name("split.json")
        if (sha(split) != spec["source_sha256"][str(split)]
                or native.benchmark.normalize_split(read(split)["split"]) != spec["split"]):
            raise ValueError("2Wiki split differs from registration")
    else:
        # Apply the same sealed-HotpotQA check on both server runner versions.
        builder = "causal_diagnostic/hotpotqa_oracle_recipient/build_snapshot.py"
        if changed.get(builder) == (
                "12d83111ad038ecd0eca98694266479a1478a8fc96be9a3a8a939e97f7e61970",
                "e49842a888e3648cba0a8c99e32ee65f9fd62830e527181fdf5cbcbec479eeff"):
            now[builder] = old[builder]
        native.benchmark.registered_spec(manifest, dict(spec, implementation_sha256=now))
    initial = native.benchmark.initial_memory(directory, spec, create=False)
    run = native.registered_stream(spec, manifest, initial, read(directory / "model_identity.json"))
    run["source_changes"] = {k: list(v) for k, v in changed.items()}
    return run


def qa_records(run, ids):
    spec = run["spec"]
    snapshot = read(Path(run["initial_memory"]) / "causal_snapshot_manifest.json")
    if list(map(str, snapshot["support_ids"])) != ids or snapshot["memory_records"] != len(ids):
        raise ValueError("QA support IDs or record count changed")
    mod, tasks = native.stream.batch_tasks(spec, ids)
    fever = spec["dataset"] == "fever"
    for task, item in zip(tasks, snapshot["support_runs"], strict=True):
        key = "claim_id" if fever else "task_id"
        raw = item["decision_raw_output"]
        if str(item[key]) != str(task["id"]) or not isinstance(raw, str):
            raise ValueError("missing or misaligned original QA decision")
        env = mod.OfflineFeverEnv() if fever else mod.OfflineHotpotQAEnv()
        env.set_env(task)
        env.reset()
        action = env.process_action(raw)
        observation, reward, done = env.step(action)
        score, success, feedback = env.feedback()
        if (not done or env.last_prediction != item["prediction"] or not math.isclose(score, item["reward"])
                or success != item["success"]):
            raise ValueError(f"support replay mismatch at {item[key]}")
        yield dict(task_id=str(task["id"]), seed=snapshot["build_seed"], query=task["task_main"],
                   state=task["task_description"], label=success, feedback=feedback,
                   steps=[dict(action=action, observation=observation, step_reward=reward)])


def alf_rows(spec, ids):
    paths = [Path(p) for p in spec["source_sha256"] if Path(p).name == "snapshot.json"]
    snapshot_path, = paths
    if sha(snapshot_path) != spec["source_sha256"][str(snapshot_path)]:
        raise ValueError("ALFWorld support registration changed")
    snapshot = read(snapshot_path)
    if "source_snapshot_sha256" in snapshot:
        # The 845-task subset copied the bank but kept the original support logs.
        config_path = snapshot_path.parents[1] / "benchmark_manifest.json"
        if sha(config_path) != spec["source_sha256"][str(config_path)]:
            raise ValueError("ALFWorld partial manifest changed")
        origin = read(config_path)["partial_diagnostic"]
        snapshot_path = Path(origin["source_dir"]) / "alfworld/snapshot.json"
        if sha(snapshot_path) != snapshot["source_snapshot_sha256"]:
            raise ValueError("ALFWorld original snapshot changed")
        snapshot = read(snapshot_path)
    if snapshot["support_ids"] != ids:
        raise ValueError("wrong ALFWorld support order")
    for index in range(len(ids)):
        marker = snapshot_path.parent / "support/committed" / f"{index:04d}.json"
        if sha(marker) != snapshot["support_episode_sha256"][marker.name]:
            raise ValueError(f"modified ALFWorld support marker {marker}")
        entry = read(marker)
        episode = (snapshot_path.parent / entry["directory"]).parent / "episode.json"
        if (entry["task_id"] != ids[index] or entry["config_digest"] != snapshot["config_digest"]
                or sha(episode) != entry["episode_sha256"]):
            raise ValueError(f"modified ALFWorld episode {episode}")
        yield read(episode)


def pddl_rows(manifest, ids):
    config = read(manifest)
    for index, task_id in enumerate(ids):
        path = manifest.parent / "support" / f"task-{index:04d}"
        job = read(path / "request.json")
        if (job["config"] != config or job["partition"] != "support" or job["task"]["id"] != task_id
                or job["index"] != index or job["job"] != "advance"):
            raise ValueError(f"invalid PDDL support registration {path}")
        yield native.pddl.validate_commit(path, job)


def support_records(run):
    spec = run["spec"]
    name = spec["dataset"]
    manifest = Path(run["source_manifest"])
    source = read(manifest)
    split = native.benchmark.normalize_split(source["split"])
    ids = source["order"]["support"] if name == "pddl" else split["support"]
    if (len(ids) != spec["support_records"] or sorted(ids) != sorted(split["support"])
            or sorted(spec["split"]["test"]) != sorted(split["test"])):
        raise ValueError(f"invalid {name} support or test IDs")
    if name in ("pddl", "alfworld"):
        rows = pddl_rows(manifest, ids) if name == "pddl" else alf_rows(spec, ids)
        records = []
        for row in rows:
            graph = row["message_graph"]
            label = graph["label"]
            if type(label) is not bool or label != bool(row["outcome"]["success"]) or row["drop_ids"]:
                raise ValueError("wrong interactive support outcome or policy")
            trajectory = row["trajectory"]
            text = "\n\n>" + "".join(f"{s['action']}\n{s['observation']}\n>" for s in trajectory)
            if text != graph["task_trajectory"] or row["query"] != graph["task_main"]:
                raise ValueError("support trajectory does not match the original task context")
            records.append(dict(task_id=row["task_id"], seed=row["seed"], query=row["query"],
                                state=graph["task_description"], steps=trajectory, label=label, feedback=None))
    else:
        records = list(qa_records(run, ids))
    if [r["task_id"] for r in records] != ids:
        raise ValueError(f"{name} support history differs from registered order")
    return records


def sources(args):
    for dataset in args.datasets:
        if dataset == "pddl":
            runs = list(native.pddl_streams(args.pddl_source))
        else:
            parent = args.wiki_source if dataset == "2wiki" else args.dynamic_source
            runs = [qa_stream(parent / dataset, args.output_dir, dataset)]
        if not runs:
            raise ValueError(f"no registered streams for {dataset}")
        for run in runs:
            spec = run["spec"]
            if spec["host"]["failed_topk"] != 0 or spec["host"]["successful_topk"] <= 0:
                raise ValueError("expected the paper's success-only trajectory retrieval")
            if spec["commit_every"] < 1 or len(set(spec["split"]["test"])) != len(spec["split"]["test"]):
                raise ValueError("invalid batch size or test stream")
            history = support_records(run)
            run["support_digest"] = digest(history)
            yield run, history
