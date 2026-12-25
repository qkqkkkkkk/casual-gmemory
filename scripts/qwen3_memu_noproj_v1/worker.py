"""MacNet Qwen3, no role projection during diagnostic, training, deployment or Oracle."""
from contextlib import closing
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace
import traceback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "qwen3_native_v1"))
import run as q
from scripts.qwen3_native_v1 import native_worker as qw
sys.path.insert(0, str(HERE.parent / "memu_metagpt_v1"))
import bank
import worker as meta
from causal_memory_control.interactive_data import locked, save, sha, digest
from causal_memory_control.insight_metadata import load_insight_catalog
from causal_memory_control.native_st_gate import saved_st_policy
from causal_memory_control.features import task_context_metadata

native, stream, read = q.native, q.native.stream, q.read
OUT = q.RESULTS / "macnet_qwen3_memu_noproj_v1"
OLD = q.RESULTS / "macnet_qwen3_memu_v1"
SCHEMA = "qwen3-memu-noproj-v1"
G, O = "g-memory", "oracle"
PENDING = {G: ("hotpotqa", "alfworld", "fever"),
           O: ("2wiki", "fever", "hotpotqa", "alfworld")}


def spec_for(base):
    spec = base["spec"]
    if base["memory"] != G or spec["host"]["use_projector"] is not True:
        raise ValueError("Native control must keep its original role projection")
    return dict(spec, host=dict(spec["host"], use_projector=False),
                mas_type="macnet", repeats=2, train_device="cuda:0",
                split=native.benchmark.normalize_split(spec["split"]))


def check_run(run):
    s, arm, phase = run["spec"], run["arm"], run["phase"]
    if (arm not in PENDING or run["schema"] != SCHEMA or run["memory"] != G or s["dataset"] not in PENDING[arm]
            or s["host"]["use_projector"] is not False or s["model"] != q.MODEL
            or s["mas_type"] != "macnet"
            or (phase not in ("collect", "train", "memu") if arm == G else phase != O)):
        raise ValueError("Invalid no-projection job")


def validate(run, rows, offset):
    check_run(run)
    s, phase = run["spec"], run["phase"]
    ids = bank.task_ids(run)
    seed = s["diagnostic_seed" if phase == "collect" else "evaluation_seed"]
    for i, r in enumerate(rows, offset):
        n = s["support_records"] + i
        if (r["projection_calls"] != 0 or r["task_id"] != ids[i] or r["seed"] != seed or not r["initial_fingerprint"]
                or (r["memory_records_before"],r["memory_records_after"]) != (n,n+1)):
            raise ValueError("Invalid G-Memory transition")
        metrics = native.METRICS[s["dataset"]]
        for k in metrics:
            stream.score(r,k)
        if phase == O:
            winner = best(r["actions"], metrics)
            if r["outcome"] != winner["outcome"] or r["drop_ids"] != winner["drop_ids"]:
                raise ValueError("Oracle commit mismatch")
        elif phase == "memu":
            cap = run["st"]["max_drops"]
            if ((cap is not None and len(r["drop_ids"]) > cap)
                    or any(d["predicted_u"] is None for d in r["decisions"])):
                raise ValueError("Invalid learned gate")
        else:
            keys = [c["memory_id"] for c in r["candidates"]]
            use, drop = meta.returns(ids[i],metrics[0],keys,r["repeats"])
            if r["q_use"] != use or r["q_drop"] != drop or r["repeats"][0]["keep"] != r["outcome"]:
                raise ValueError("Invalid utility trials")


def best(actions, metrics):
    return max(actions,key=lambda a: (*[stream.score(a,k) for k in metrics],-len(a["drop_ids"])))


def episode(s, task, mem, client, module, gate, seed):
    if s["host"]["use_projector"] is not False:
        raise ValueError("Projection enabled")
    mem.retrievals, mem.projections = [], []
    r = native.episode(s,"macnet",task,mem,client,seed,gate,module=module)
    if client.failure:
        raise RuntimeError("Qwen3 generation failed") from client.failure
    if mem.projections:
        raise ValueError("Unexpected role projection")
    ds = r["decisions"]
    return dict(r, seed=seed, projection_calls=len(mem.projections),
                drop_ids=[d["memory_id"] for d in ds if d["action"]=="DROP"])


def probes(s,task,live,client,module,path,adapter,oracle):
    from causal_diagnostic.memory import FrozenBranchMemory

    class Replay(FrozenBranchMemory):
        def retrieve_memory(self,**kw):
            return self.apply_retrieval_gate(
                super().retrieve_memory(**kw),
                query_task=kw["query_task"],
                task_state=self.current_task_context.task_description)

    tid,n = str(task["id"]),live.memory_size
    seed = s["evaluation_seed" if oracle else "diagnostic_seed"]
    metrics = native.METRICS[s["dataset"]]

    def trial(mem,at,ref=None,drops=()):
        gate = meta.auto.BranchGate(
            adapter,path,tid,at,reference=ref,drops=drops,capture=ref is None)
        r = episode(s,task,mem,client,module,gate,at)
        r.update(gate.observed,
                 task_config=task_context_metadata(gate._task_config),
                 exposure_count=len(gate.exposure_agent_ids),
                 retrieval_fingerprint=gate._retrieval_fingerprint)
        if ref is not None:
            stream.matched(r,ref,list(drops))
        elif r["drop_ids"]:
            raise ValueError("KEEP failed")
        return r,gate.frozen

    old = live._read_only
    try:
        live._read_only = oracle
        base,frozen = trial(live,seed)
    finally:
        live._read_only = old

    if live.memory_size != n + int(not oracle):
        raise ValueError("Probe wrote to the live bank")

    keys = [c["memory_id"] for c in base["candidates"]]

    def replay(at,drops=()):
        mem = Replay(frozen_retrieval=frozen,memory_records=n)
        return trial(mem,at,base,drops)[0]

    if oracle:
        options = [base]+[replay(seed,[k]) for k in keys]
        if len(keys)>1:
            options.append(replay(seed,keys))
        win = best(options,metrics)
        result,_ = trial(live,seed,base,win["drop_ids"])
        result["actions"] = [
            dict(drop_ids=r["drop_ids"],outcome=r["outcome"]) for r in options]
        return result

    trials = [
        dict(seed=t,keep=(base if t==seed else replay(t))["outcome"],
             single_drop={k:replay(t,[k])["outcome"] for k in keys})
        for t in range(seed,seed+s["repeats"])]

    use,drop = meta.returns(tid,metrics[0],keys,trials)

    return dict(base,metric=metrics[0],q_use=use,q_drop=drop,
                team_utility=[use-v for v in drop],repeats=trials)


def batch(path):
    job = read(path)
    root = Path(job["manifest"]).parent
    cfg = read(job["manifest"])
    check_run(cfg)
    s, phase = cfg["spec"], cfg["phase"]
    if (root != OUT / s["dataset"] / cfg["arm"] / phase
            or digest(cfg) != job["identity"] or cfg["worker"] != sha(__file__)
            or job["endpoint"] != q.ROUTE or cfg["bank_code"] != sha(bank.__file__)
            or cfg["meta_code"] != sha(meta.__file__)):
        raise ValueError("Worker configuration changed")
    if phase == "train":
        collect = root.parent / "collect"
        run = read(collect / "manifest.json")
        if run != dict({k:v for k,v in cfg.items() if k != "provenance"}, phase="collect", st=None):
            raise ValueError("Collection configuration changed")
        rows = bank.evaluate(collect, run, None, q.ROUTE, False)
        if digest(rows) != cfg["provenance"]["labels_digest"]:
            raise ValueError("Changed labels")
        stream.train(root, s, rows)
        return

    from causal_memory_control.interactive_envs import quiet_native_imports
    quiet_native_imports()
    from mas.utils import EmbeddingFunc
    from causal_memory_control.reevaluate_dynamic_st import load_gate
    from causal_memory_control.csm_st_worker import dedup_identity
    from contextlib import ExitStack

    directory = path.parent / "live"
    with ExitStack() as stack:
        embedding = EmbeddingFunc(s["embedding_model"])
        client = qw.Chat(root / "responses.sqlite", s["evaluation_seed"], cfg["model_identity"])
        stack.callback(client.cache.close)
        mem = qw.gmemory(directory, client, embedding)
        gate = None
        if phase == "memu":
            st = cfg["st"]
            if (Path(st["checkpoint"]) != root.parent / "train/dynamic_st/checkpoint.json"
                    or sha(st["checkpoint"]) != st["sha256"]):
                raise ValueError("Wrong weights")
            gate = stack.enter_context(closing(load_gate(
                st["checkpoint"], root / "semantic.sqlite", st["rule"], s["dataset"])))
            if dedup_identity(gate.feature_builder.embedder, stream.encoder_spec(s)) != st["encoder_identity"]:
                raise ValueError("Encoder changed")
        rows = []
        module, tasks = stream.batch_tasks(s, job["ids"])
        for i, task in enumerate(tasks, job["offset"]):
            before = mem.memory_size
            adapter = meta.GMemoryRetrievalAdapter(insight_catalog=load_insight_catalog(directory))
            if gate is None:
                r = probes(s, task, mem, client, module, path.parent, adapter, phase == O)
                if phase == "collect":
                    r["partition"] = "fit" if i < len(s["split"]["fit"]) else "dev"
            else:
                gate.adapter = adapter
                r = episode(s, task, mem, client, module, gate, s["evaluation_seed"])
            rows.append(dict(r, memory_records_before=before, memory_records_after=mem.memory_size))
            meta.show_progress(f"{s['dataset']}/{cfg['arm']}/{phase}", i+1, job["total"], r["task_id"])
        save(path.parent / "rows.json", rows)


def train(root,run,labels,execute):
    s = run["spec"]
    coverage = stream.label_coverage(labels,s)

    if coverage["fit"]["candidates"]<stream.MIN_FIT or not coverage["dev"]["candidates"]:
        raise ValueError(f"Insufficient fit/dev candidates: {coverage}")

    provenance = dict(
        dataset=s["dataset"],training_mas_type="macnet",memory=run["memory"],
        memory_mode="dynamic",spec_digest=digest(s),
        labels_digest=digest(labels),coverage=coverage,
        metric=native.METRICS[s["dataset"]][0],
        **{p+"_task_ids":s["split"][p] for p in ("fit","dev","test")})

    cfg = dict(run,phase="train",provenance=provenance)
    ck = root/"dynamic_st/checkpoint.json"

    if execute:
        locked(root/"manifest.json",cfg)
        if not ck.exists():
            bank.launch(root,root,cfg,q.ROUTE)

    if read(root/"manifest.json")!=cfg:
        raise ValueError("Different training inputs")

    payload = native.benchmark.checkpoint_payload(ck)
    md = payload["training_metadata"]

    if (md!=read(ck.parent/"training_summary.json")["metadata"]
            or any(md[k]!=provenance[k] for k in
                   ("spec_digest","labels_digest","dataset","test_task_ids"))
            or not set(md["policy_calibration"]["calibration_task_ids"])
            <=set(s["split"]["dev"])):
        raise ValueError("Wrong gate or calibration split")

    policy = dict(rule="calibrated",**saved_st_policy(payload))

    if s["dataset"]=="hotpotqa":
        policy = dict(rule="negative_unlimited",kappa=0.,delta=0.,max_drops=None)

    return dict(policy,checkpoint=str(ck),sha256=sha(ck),
                encoder_identity=md["encoder_identity"])


def one(job,arm,mode):
    source,history,flow,identity,states = job
    method = G

    base,records = q.configuration(source,history,flow,identity,method,False)

    name = base["spec"]["dataset"]
    baseline = q.OUTPUT/"formal"/name/method

    initial,hashes = q.matrix.initialize(
        baseline/"support",base,records,q.ROUTE,False)

    control = q.matrix.evaluate(
        baseline/"macnet",dict(base,start_sha256=hashes),
        initial,q.ROUTE,False)

    if (digest(control)!=read(baseline/"summary.json")["rows_digest"]
            or [r["initial_fingerprint"] for r in control]!=states):
        raise ValueError("Unpaired native control")

    s = spec_for(base)
    if name=="alfworld":
        for tid in s["split"]["fit"]+s["split"]["dev"]:
            if any(sha(q.ROOT/p)!=h for p,h in s["tasks"][tid]["files"].items()):
                raise ValueError("ALFWorld training data changed")

    run = dict(
        base,schema=SCHEMA,spec=s,arm=arm,start_sha256=hashes,
        baseline_digest=digest(control),worker=sha(__file__),
        bank_code=sha(bank.__file__),meta_code=sha(meta.__file__))

    print("QUEUE", name, arm, "use_projector=False", {k:len(v) for k,v in s["split"].items()})
    if mode == "plan":
        return
    root = OUT / name / arm
    execute = mode == "run"
    with native.output_lock(root):
        def evaluate(phase, st=None):
            cfg = dict(run, phase=phase, st=st)
            check_run(cfg)
            return bank.evaluate(root / phase, cfg, initial, q.ROUTE, execute)
        if arm == O:
            rows = evaluate(O)
        else:
            labels = evaluate("collect")
            st = train(root / "train", run, labels, execute)
            print("DEPLOY", name, st["rule"], st["kappa"], st["max_drops"])
            rows = evaluate("memu", st)
        if any(any(a[k] != b[k] for k in ("task_id", "seed", "initial_fingerprint"))
               for a,b in zip(control, rows, strict=True)):
            raise ValueError("Unpaired test streams")
        def scores(group):
            return {k:100 * statistics.mean(stream.score(r,k) for r in group) for k in native.METRICS[name]}
        x, y = scores(control), scores(rows)
        result = dict(dataset=name, arm=arm, n=len(rows), native=x, scores=y,
                      delta_pp={k:y[k]-x[k] for k in x}, rows_digest=digest(rows),
                      config=digest(run), use_projector=False, projection_calls=sum(r["projection_calls"] for r in rows))
        if execute:
            locked(root / "summary.json", result)
        elif read(root / "summary.json") != result:
            raise ValueError("Changed summary")
        print("DONE", name, arm, result)


def main():
    if not sys.platform.startswith("linux") or Path.cwd() != q.ROOT:
        raise SystemExit("Use the server checkout")
    native.offline_models()
    mode = sys.argv[1]
    if mode.endswith("/request.json"):
        bank.HERE, bank.validate = HERE, validate
        return batch(Path(mode))
    arm = sys.argv[2]
    if arm not in (*PENDING, "metagpt") or mode not in ("plan", "run", "report"):
        raise SystemExit("Usage: worker.py plan|run|report g-memory|oracle|metagpt")
    if arm == "metagpt":
        # Preserve the original worker checksum and the two existing no-projection streams.
        from scripts.qwen3_memu_v1 import worker as original
        bank.HERE, bank.validate = original.HERE, original.validate
        names, output = ("alfworld", "fever"), OLD
        for name in names:
            registration = read(OLD / name / arm / "collect/manifest.json")
            if (registration["spec"]["host"]["use_projector"] is not False
                    or registration["worker"] != sha(original.__file__)
                    or registration["memory"] != "metagpt"
                    or registration["spec"]["dataset"] != name):
                raise ValueError(f"Incompatible original MetaGPT stream for {name}")
    else:
        bank.HERE, bank.validate = HERE, validate
        names, output = PENDING[arm], OUT
    native.benchmark.separate(OUT.resolve(), OLD.resolve(), q.OUTPUT.resolve())
    jobs = q.prepare(SimpleNamespace(datasets=names, memories=list(q.METHODS), stage="evaluate",
        dynamic_source=native.DEFAULT_QA_SOURCE.resolve(), pddl_source=native.DEFAULT_PDDL_SOURCE.resolve(),
        wiki_source=q.RESULTS / "twowiki_dynamic_gpu7_v1/dynamic", output_dir=output))
    failures = []
    for name in names:
        try:
            if arm == "metagpt":
                original.one(jobs[name], arm, mode)
                if mode == "run":
                    original.table()
            else:
                one(jobs[name], arm, mode)
        except Exception:
            traceback.print_exc()
            failures.append(name)
    if failures:
        raise SystemExit(f"Failed groups: {failures}")


if __name__ == "__main__":
    main()
