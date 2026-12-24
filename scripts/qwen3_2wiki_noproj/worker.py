"""2Wiki only. Deploy the frozen projector-on MemU checkpoint with projection off."""
from contextlib import closing
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen3_native_v1"))
import run as q
from scripts.qwen3_native_v1 import native_worker as qw
sys.path.insert(0, str(HERE.parent / "memu_metagpt_v1"))
import bank
import worker as meta
from causal_memory_control.interactive_data import digest, save, sha
from causal_memory_control.native_st_gate import saved_st_policy

native, stream, read = q.native, q.native.stream, q.read
OLD = q.RESULTS / "macnet_qwen3_memu_v1/2wiki/g-memory"
BASE = q.OUTPUT / "formal/2wiki/g-memory"
OUT = q.RESULTS / "macnet_qwen3_memu_eval_noproj_v1/2wiki/g-memory"
SCHEMA = "qwen3-2wiki-memu-eval-only-noproj-v1"
METRICS = native.METRICS["2wiki"]


def derive(old, base, hashes, control):
    """Check the original registered inputs before copying just the host setting."""
    spec = dict(base["spec"], mas_type="macnet", repeats=2, train_device="cuda:0",
                split=native.benchmark.normalize_split(base["spec"]["split"]))
    expected = dict(base, schema="qwen3-memu-v1", arm="g-memory", spec=spec,
                    phase="memu", start_sha256=hashes, baseline_digest=digest(control),
                    bank_code=sha(bank.__file__), meta_code=sha(meta.__file__))
    for key, value in expected.items():
        if old.get(key) != value:
            raise ValueError(f"Original MemU registration differs at {key}")
    if (spec["dataset"] != "2wiki" or spec["host"]["use_projector"] is not True
            or len(spec["split"]["test"]) != 300):
        raise ValueError("Expected 300 registered projector-on 2Wiki tasks")

    checkpoint = OLD / "train/dynamic_st/checkpoint.json"
    payload = native.benchmark.checkpoint_payload(checkpoint)
    md = payload["training_metadata"]
    policy = dict(rule="calibrated", **saved_st_policy(payload), checkpoint=str(checkpoint),
                  sha256=sha(checkpoint), encoder_identity=md["encoder_identity"])
    if (old["st"] != policy or md["spec_digest"] != digest(spec) or md["dataset"] != "2wiki"
            or md["test_task_ids"] != spec["split"]["test"]
            or not set(md["policy_calibration"]["calibration_task_ids"]) <= set(spec["split"]["dev"])):
        raise ValueError("Checkpoint, calibration or split differs from the projector-on run")
    return dict(old, schema=SCHEMA, worker=sha(__file__), source_manifest_digest=digest(old),
                spec=dict(spec, host=dict(spec["host"], use_projector=False)))


def paired(reference, rows):
    def key(r):
        return r["task_id"], r["seed"], r["initial_fingerprint"]
    if list(map(key, reference)) != list(map(key, rows)):
        raise ValueError("Different task order, evaluation seed or initial task state")


def prepare():
    native.benchmark.separate(OUT.resolve(), OLD.resolve(), BASE.resolve())
    args = SimpleNamespace(datasets=["2wiki"], memories=["g-memory"], stage="evaluate",
                           wiki_source=q.RESULTS / "twowiki_dynamic_gpu7_v1/dynamic", output_dir=OUT)
    source, history, workflow, identity, states = q.prepare(args)["2wiki"]
    base, records = q.configuration(source, history, workflow, identity, "g-memory", False)
    initial, hashes = q.matrix.initialize(BASE / "support", base, records, q.ROUTE, False)
    control = q.matrix.evaluate(BASE / "macnet", dict(base, start_sha256=hashes), initial, q.ROUTE, False)
    if (digest(control) != read(BASE / "summary.json")["rows_digest"]
            or [r["initial_fingerprint"] for r in control] != states):
        raise ValueError("Native G-Memory control changed")
    old = read(OLD / "memu/manifest.json")
    run = derive(old, base, hashes, control)
    # Both runners use the same batch commit format. Only read the completed old stream.
    projected = q.matrix.evaluate(OLD / "memu", old, initial, q.ROUTE, False)
    paired(control, projected)
    if (digest(projected) != read(OLD / "summary.json")["rows_digest"]
            or any(r["projection"]["role"] != "solver" for r in projected)):
        raise ValueError("Missing original solver projection or changed MemU results")
    print("READY 2wiki n=300, frozen checkpoint", run["st"]["sha256"],
          "calibrated", {k: run["st"][k] for k in ("kappa", "delta", "max_drops")},
          "train_projector=True eval_projector=False")
    return run, initial, control, projected


def validate(run, rows, offset):
    q.matrix.validate(run, rows, offset)
    for row in rows:
        drops = [d["memory_id"] for d in row["decisions"] if d["action"] == "DROP"]
        if (row["projection_calls"] != 0 or row["drop_ids"] != drops
                or len(drops) > run["st"]["max_drops"]
                or any(d["predicted_u"] is None for d in row["decisions"])):
            raise ValueError("Unexpected projection, missing prediction or invalid suppression budget")


def episode(spec, task, memory, client, gate, module):
    if spec["host"]["use_projector"] is not False or gate is None:
        raise ValueError("This evaluation requires MemU with projection disabled")
    memory.retrievals, memory.projections = [], []
    before, seed = memory.memory_size, spec["evaluation_seed"]
    row = native.episode(spec, "macnet", task, memory, client, seed, gate, module=module)
    if client.failure:
        raise RuntimeError("Qwen3 generation failed") from client.failure
    if memory.projections or len(memory.retrievals) != 1:
        raise ValueError("Expected one retrieval with no role projection")
    return dict(row, seed=seed, memory_records_before=before, memory_records_after=memory.memory_size,
                projection_calls=len(memory.projections),
                drop_ids=[d["memory_id"] for d in row["decisions"] if d["action"] == "DROP"])


def batch(path):
    job = read(path)
    root = OUT / "memu"
    cfg = read(root / "manifest.json")
    spec, st = cfg["spec"], cfg["st"]
    if (Path(job["manifest"]) != root / "manifest.json" or path.parent.parent != root
            or cfg["schema"] != SCHEMA or cfg["phase"] != "memu" or cfg["memory"] != "g-memory"
            or cfg["worker"] != sha(__file__) or digest(cfg) != job["identity"]
            or job["endpoint"] != q.ROUTE or spec["model"] != q.MODEL or spec["dataset"] != "2wiki"
            or spec["host"]["use_projector"] is not False or st["rule"] != "calibrated"
            or sha(st["checkpoint"]) != st["sha256"]):
        raise ValueError("Unexpected job or changed checkpoint")
    from causal_memory_control.interactive_envs import quiet_native_imports
    quiet_native_imports()
    from mas.utils import EmbeddingFunc
    from causal_memory_control.csm_st_worker import dedup_identity
    from causal_memory_control.gmemory_adapter import GMemoryRetrievalAdapter
    from causal_memory_control.insight_metadata import load_insight_catalog
    from causal_memory_control.reevaluate_dynamic_st import load_gate

    directory = path.parent / "live"
    embedding = EmbeddingFunc(spec["embedding_model"])
    client = qw.Chat(root / "responses.sqlite", spec["evaluation_seed"], cfg["model_identity"])
    with closing(client.cache), closing(load_gate(st["checkpoint"], root / "semantic.sqlite",
                                                  st["rule"], spec["dataset"])) as gate:
        if dedup_identity(gate.feature_builder.embedder, stream.encoder_spec(spec)) != st["encoder_identity"]:
            raise ValueError("Encoder changed")
        memory = qw.gmemory(directory, client, embedding)
        module, tasks = stream.batch_tasks(spec, job["ids"])
        rows = []
        for i, task in enumerate(tasks, job["offset"]):
            gate.adapter = GMemoryRetrievalAdapter(insight_catalog=load_insight_catalog(directory))
            row = episode(spec, task, memory, client, gate, module)
            rows.append(row)
            meta.show_progress("2wiki/g-memory/memu-noproj", i + 1, job["total"], row["task_id"])
        save(path.parent / "rows.json", rows)


def summarize(run, control, projected, rows):
    paired(control, projected)
    paired(control, rows)
    if len(rows) != 300:
        raise ValueError("Incomplete 2Wiki evaluation")
    def scores(group):
        return {k: 100 * statistics.mean(stream.score(r, k) for r in group) for k in METRICS}
    baseline, on, off = map(scores, (control, projected, rows))
    return dict(dataset="2wiki", n=len(rows), model=q.MODEL, experiment=SCHEMA,
                checkpoint_sha256=run["st"]["sha256"], train_projector=True, eval_projector=False,
                projection_calls=sum(r["projection_calls"] for r in rows),
                dropped=sum(len(r["drop_ids"]) for r in rows),
                native_pct=baseline, memu_on_pct=on, memu_off_pct=off,
                off_minus_on_pp={k: off[k] - on[k] for k in METRICS},
                off_minus_native_pp={k: off[k] - baseline[k] for k in METRICS},
                rows_digest=digest(rows))


def main(mode):
    if not sys.platform.startswith("linux") or Path.cwd() != q.ROOT:
        raise SystemExit("Run in the registered server checkout")
    native.offline_models()
    if mode.endswith("/request.json"):
        return batch(Path(mode))
    if mode not in ("plan", "run", "report"):
        raise SystemExit("Use plan, run or report")
    run, initial, control, projected = prepare()
    if mode == "plan":
        return
    bank.HERE, bank.validate = HERE, validate
    with native.output_lock(OUT):
        rows = bank.evaluate(OUT / "memu", run, initial, q.ROUTE, mode == "run")
        result = summarize(run, control, projected, rows)
        if mode == "run":
            save(OUT / "summary.json", result)
        for key in ("native_pct", "memu_on_pct", "memu_off_pct", "off_minus_on_pp", "off_minus_native_pp"):
            print(key, " ".join(f"{metric}={v:.2f}" for metric, v in result[key].items()))
        print("DONE 300/300 projection_calls =", result["projection_calls"])


if __name__ == "__main__":
    main(sys.argv[1])
