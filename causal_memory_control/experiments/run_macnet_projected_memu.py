"""Apply frozen MacNet MemU before the native role projector on the five paper streams.

This launcher is additive. The registered 2Wiki code includes the hash of the
original native runner, whose worker only supports mutually exclusive arms.
"""
import argparse
from contextlib import closing
import csv
import os
from pathlib import Path
import shutil
import statistics
import sys
from tempfile import TemporaryDirectory

from ..interactive_data import digest, files_identity, locked, save, sha
from ..interactive_progress import run_logged, show_progress
from ..run_pddl_dynamic_st import offline_models, output_lock
from . import run_2wiki_autogen_calibrated as wiki
from . import run_exposure_policies as table
from . import run_native_gmemory_dynamic as native

ARM = "memu_role_projection"
DATASETS = ("pddl", "2wiki", "alfworld", "fever", "hotpotqa")
ROOT = native.RESULTS.resolve()
WIKI = ROOT / "twowiki_dynamic_gpu7_v1"
OUTPUT = ROOT / "macnet_projected_memu_v1"
read = native.stream.read


def registered(name):
    if name == "pddl":
        run, = native.pddl_streams(native.DEFAULT_PDDL_SOURCE.resolve())
        return run
    if name != "2wiki":
        return native.qa_stream(native.DEFAULT_QA_SOURCE.resolve() / name, OUTPUT, name)
    # Same frozen source and audited implementation as the calibrated 2Wiki run.
    source = WIKI / "dynamic/2wiki"
    path = source / "manifest.json"
    spec = read(path)
    if (sha(path) != wiki.SOURCE_SHA or Path(spec["repo"]) != native.benchmark.ROOT
            or digest(native.benchmark.implementation_identity(name)) != wiki.CODE_DIGEST
            or any(sha(p) != h for p, h in spec["source_sha256"].items())):
        raise ValueError("registered 2Wiki inputs or implementation changed")
    initial = native.benchmark.initial_memory(source, spec, create=False)
    return native.registered_stream(spec, path, initial, read(source / "model_identity.json"))


def prepare(name):
    run = registered(name)
    rule = "calibrated" if name == "2wiki" else native.ST_RULE[name]
    gate = native.configure_policy(run, "macnet", "dynamic_st", rule)
    role = native.configure_policy(run, "macnet", native.ARM, None)
    base = table.fold_dir(WIKI / "table/macnet" if name == "2wiki" else ROOT / "exposure_table_v1/macnet", run)

    def recorded(folder, expected):
        old = read(folder / "manifest.json")
        table.check_stream(old, run, "macnet")
        if any(old.get(k) != expected.get(k) for k in ("method", "st", "spec", "workflow_sha256")):
            raise ValueError(f"control differs from the registered arm: {folder}")
        return native.evaluate(folder, old, old["spec"]["endpoint"], execute=False)

    projection = recorded(base / "role_projection", role)
    if name in ("2wiki", "hotpotqa"):
        folder = WIKI / "macnet_calibrated_v1" if name == "2wiki" else base / "memu_in_host"
        memu = recorded(folder, gate)
    else:
        memu, folder = table.prior_macnet(run, None, "memu_in_host")
    table.compare_order(memu, projection, name)
    if any(len(r["projections"]) != 1 or r["projections"][0]["role"] != "solver" for r in projection):
        raise ValueError("expected one native solver projection per MacNet task")
    config = {**gate, "spec": role["spec"], "method": ARM, "launcher_sha256": sha(__file__),
              "controls": {"role_projection": str(base / "role_projection"), "memu": str(folder)},
              "control_digests": {"memu": digest(memu), "role_projection": digest(projection)}}
    return config, memu, projection


class ProjectionAudit:
    """Observe the native calls without changing any list or prompt."""

    def begin_audit(self):
        self.retained = None
        self.projections = []

    def apply_retrieval_gate(self, result, **context):
        if self.retained is not None or result[1]:
            raise ValueError("expected one retrieval and no failed trajectories")
        filtered = super().apply_retrieval_gate(result, **context)
        self.retained = list(filtered[2])
        self.counts = (len(result[0]) + len(result[2]), len(filtered[0]), len(filtered[2]))
        return filtered

    def project_insights(self, raw_insights, role=None, task_traj=None):
        if role != "solver" or raw_insights != self.retained or self.projections:
            raise ValueError("expected exactly one native projection of the retained solver insights")
        projected = super().project_insights(raw_insights, role, task_traj)
        self.projections.append({"role": role, "retrieved": len(raw_insights), "generated": len(projected),
                                 "input_digest": digest(raw_insights), "output_digest": digest(projected)})
        return projected

    def finish_audit(self, row, config):
        if len(self.projections) != 1:
            raise ValueError("missing role projection")
        host = config["spec"]["host"]
        p, = self.projections
        p["injected"] = min(p["generated"], host["insights_topk"])
        total, traj, insights = self.counts
        decisions = row["decisions"]
        budget = config["st"]["max_drops"]
        drops = table.drop_count(row)
        if (len(decisions) != total or total - drops != traj + insights
                or sum(d["action"] == "KEEP" and d["memory_type"] == "insight" for d in decisions) != insights
                or (budget is not None and drops > budget)):
            raise ValueError("MemU decisions disagree with the retained candidates or drop budget")
        # Projected rules are generated text. Count actual prompt slots separately
        # from retained source candidates, including an empty projector input.
        row.update(projections=self.projections, gate_counts={"retrieved": total, "retained": traj + insights},
                   prompt_slots=(host["node_num"] + 1) * (traj + p["injected"]))


def worker(path):
    from ..interactive_envs import quiet_native_imports
    quiet_native_imports()
    from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat
    from mas.memory.mas_memory.GMemory import GMemory
    from mas.utils import EmbeddingFunc
    from ..csm_st_worker import dedup_identity
    from ..gmemory_adapter import GMemoryRetrievalAdapter
    from ..insight_metadata import load_insight_catalog
    from ..reevaluate_dynamic_st import load_gate

    class Memory(ProjectionAudit, GMemory):
        pass

    class Client(SeededCachedChat):
        error = None

        def __call__(self, *args, **kwargs):
            try:
                result = super().__call__(*args, **kwargs)
                if not result.strip():
                    raise ValueError("empty model response")
                return result
            except Exception as exc:
                self.error = exc
                raise

    request = read(path)
    root = Path(request["root"])
    cfg = read(root / "manifest.json")
    spec, st = cfg["spec"], cfg["st"]
    name, seed = spec["dataset"], spec["evaluation_seed"]
    checkpoint = Path(st["checkpoint"])
    if (digest(cfg) != request["identity"] or cfg["launcher_sha256"] != sha(__file__)
            or cfg["runner_sha256"] != sha(native.__file__) or cfg["method"] != ARM
            or not spec["host"]["use_projector"] or cfg["mas_type"] != "macnet" or sha(checkpoint) != st["sha256"]):
        raise ValueError("worker, manifest, or gate changed")
    ids = request["ids"]
    module, tasks = ((None, [spec["tasks"][i] for i in ids]) if name == "pddl"
                     else native.stream.batch_tasks(spec, ids))
    folder = path.parent / ARM / "g-memory"
    rows = []
    with closing(Client(spec["model"], root / "responses.sqlite", api_base=request["endpoint"],
                        experiment_seed=seed)) as client, \
            closing(load_gate(checkpoint, root / "semantic.sqlite", st["rule"], name)) as gate:
        encoder = st["encoder_identity"]
        settings = {k: encoder[k] for k in ("model", "revision", "chunk_tokens")}
        if dedup_identity(gate.feature_builder.embedder, settings) != encoder:
            raise ValueError("deployment encoder changed")
        memory = Memory(namespace="g-memory", global_config={"working_dir": str(folder.parent),
            "persist_dir": str(folder), "read_only": False, "hop": 1},
            llm_model=client, embedding_func=EmbeddingFunc(spec["embedding_model"]))
        for i, task in enumerate(tasks, request["start"]):
            before = spec["support_records"] + i
            if str(task["id"]) != spec["split"]["test"][i] or memory.memory_size != before:
                raise ValueError("task order or memory size changed")
            gate.adapter = GMemoryRetrievalAdapter(insight_catalog=load_insight_catalog(folder))
            memory.begin_audit()
            row = native.episode(spec, "macnet", task, memory, client, seed, gate, module=module)
            if client.error or memory.memory_size != before + 1:
                raise RuntimeError("invalid rollout or memory update") from client.error
            memory.finish_audit(row, cfg)
            row.update(memory_records_before=before, memory_records_after=memory.memory_size)
            rows.append(row)
            show_progress(f"{name} macnet/{ARM}", i+1, len(spec["split"]["test"]), str(task["id"]))
    save(path.parent / "rows.json", rows)


def evaluate(root, cfg, reference, endpoint):
    """Commit only after the worker closes its SQLite handles and the task states match."""
    spec, identity = cfg["spec"], digest(cfg)
    name, ids = spec["dataset"], spec["split"]["test"]
    locked(root / "manifest.json", cfg)
    path = root / "evaluate"
    path.mkdir(exist_ok=True)
    rows, batches, previous = native.stream.read_batches(path, ids, identity,
        {ARM: cfg["initial_memory_sha256"]}, (ARM,))
    table.compare_order(rows, reference[:len(rows)], name)
    os.environ["PYTHONHASHSEED"] = str(spec["order_seed"])
    for start in range(len(rows), len(ids), spec["commit_every"]):
        if native.model_identity(endpoint, spec["model"]) != cfg["model_identity"]:
            raise ValueError("Ollama model or template differs from registration")
        part = ids[start:start + spec["commit_every"]]
        with TemporaryDirectory(prefix=".pending-", dir=path) as tmp:
            pending = Path(tmp)
            memory = pending / ARM / "g-memory"
            native.clone_memory(batches[-1] / ARM / "g-memory" if batches else Path(cfg["initial_memory"]), memory)
            request = pending / "request.json"
            save(request, {"root": str(root), "identity": identity, "ids": part, "start": start, "endpoint": endpoint})
            run_logged([sys.executable, "-u", "-m", __spec__.name, "--worker-request", str(request)],
                       root / "evaluate.log", cwd=spec["repo"])
            end = start + len(part)
            table.compare_order(read(pending / "rows.json"), reference[start:end], name)
            stable = memory.with_name("stable")
            native.clone_memory(memory, stable)
            shutil.rmtree(memory)
            stable.rename(memory)
            hashes = {ARM: files_identity(memory)}
            if not hashes[ARM]:
                raise ValueError("empty memory checkpoint")
            save(pending / "commit.json", {"identity": identity, "parent_memory_sha256": previous,
                "memory_sha256": hashes, "rows_sha256": sha(pending / "rows.json"), "rollout_endpoint": endpoint})
            target = path / f"batch-{end:06d}"
            pending.rename(target)
            if batches:
                shutil.rmtree(batches[-1] / ARM)
            batches.append(target)
            previous = hashes
    return native.evaluate(root, cfg, endpoint, execute=False)


def comparison(name, memu, projection, joint):
    table.compare_order(joint, memu, name)
    table.compare_order(joint, projection, name)
    metrics = {}
    for metric in native.METRICS[name]:
        def score(rows):
            return 100 * statistics.mean(native.stream.score(r, metric) for r in rows)
        m, p, j = map(score, (memu, projection, joint))
        metrics[metric] = dict(memu=m, role_projection=p, combined=j, vs_memu_pp=j-m, vs_projection_pp=j-p)
    return {"n": len(joint), "metrics": metrics, "projection_calls": sum(len(r["projections"]) for r in joint),
            "empty_inputs": sum(not r["projections"][0]["retrieved"] for r in joint),
            "candidate_drops": sum(table.drop_count(r) for r in joint),
            "candidates": sum(r["gate_counts"]["retrieved"] for r in joint)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker-request", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--stage", choices=("plan", "evaluate", "report"), default="plan")
    parser.add_argument("--datasets", default=",".join(DATASETS))
    parser.add_argument("--endpoint", default="http://127.0.0.1:11457/v1")
    args = parser.parse_args(argv)
    offline_models()
    if args.worker_request:
        return worker(args.worker_request)
    names = tuple(dict.fromkeys(args.datasets.split(",")))
    if set(names) - set(DATASETS):
        parser.error(f"expected comma-separated datasets from {DATASETS}")
    jobs = {}
    for name in names:
        cfg, memu, projection = jobs[name] = prepare(name)
        print(name, len(memu), "tasks", cfg["st"]["rule"], "max drops", cfg["st"]["max_drops"],
              "projection on; both controls validated", flush=True)
    if args.stage == "plan":
        return
    with output_lock(OUTPUT):
        for name, (cfg, memu, projection) in jobs.items():
            root = OUTPUT / name
            if args.stage == "report":
                if read(root / "manifest.json") != cfg:
                    raise ValueError("report manifest mismatch")
                rows = native.evaluate(root, cfg, args.endpoint, execute=False)
            else:
                rows = evaluate(root, cfg, memu, args.endpoint)
            summary = comparison(name, memu, projection, rows)
            save(root / "comparison.json", summary)
            print("DONE", name, summary, flush=True)
        with (OUTPUT / "comparison.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["Dataset", "N", "Metric", "MemU (%)", "Role Projection (%)", "Combined (%)",
                             "vs MemU (pp)", "vs Role Projection (pp)"])
            for name in DATASETS:
                path = OUTPUT / name / "comparison.json"
                if path.exists():
                    report = read(path)
                    for metric, scores in report["metrics"].items():
                        writer.writerow([name, report["n"], metric, *[f"{scores[k]:.2f}" for k in
                            ("memu", "role_projection", "combined", "vs_memu_pp", "vs_projection_pp")]])


if __name__ == "__main__":
    main()
