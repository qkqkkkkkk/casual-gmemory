from pathlib import Path
import statistics, sys
sys.path.insert(0, str(Path.cwd()))
from scripts.qwen3_memu_v1 import worker as r

q, bank = r.q, r.bank
bank.HERE = Path(__file__).resolve().parent
r.native.offline_models()
out = q.RESULTS / "macnet_qwen3_metagpt_matched_v1"
rules = {"2wiki": (0., 1), "hotpotqa": (0., None), "fever": (1., 1)}
load = r.meta.load_policy

def settings(name):
    k, n = rules[name]
    return dict(rule="negative_unlimited" if n is None else "fixed",
                kappa=k, delta=0., max_drops=n)

def deploy(c, cache):
    st = dict(c["original_st"], **settings(c["spec"]["dataset"]))
    if c["matched_worker"] != r.sha(__file__) or st != c["st"]:
        raise ValueError("changed rule")
    gate = load(dict(c, st=c["original_st"]), cache)
    gate.kappa, gate.delta, gate.max_drops = st["kappa"], 0., st["max_drops"]
    return gate

def validate(c, rows, offset):
    st = c["st"]
    if st["max_drops"] is None:
        st = dict(st, max_drops=c["spec"]["host"]["successful_topk"])
    r.check_meta(dict(c, st=st), rows, offset)
    for x in rows:
        ds = x["decisions"]
        v = [d["predicted_u"] + st["kappa"]*d["uncertainty"] for d in ds]
        ids = sorted((i for i,s in enumerate(v) if s < 0), key=v.__getitem__)
        if {i for i,d in enumerate(ds) if d["action"]=="DROP"} != set(ids[:st["max_drops"]]):
            raise ValueError("wrong drops")

def evaluate(name):
    policy = settings(name)
    old = r.OUT / name / "metagpt"
    dst = out / name
    p = old / "memu/manifest.json"
    if not p.is_file():
        raise SystemExit(f"Wait for {p}")
    c = r.read(p)
    s, st = c["spec"], c["st"]
    ck = old / "train/dynamic_st/checkpoint.json"
    if (s["dataset"] != name or s["model"] != q.MODEL or s["host"]["use_projector"]
        or s["mas_type"] != "macnet" or c["memory"] != "metagpt" or c["phase"] != "memu"
        or c["worker"] != r.sha(r.__file__) or st["checkpoint"] != str(ck) or st["sha256"] != r.sha(ck)
        or c["bank_code"] != r.sha(bank.__file__) or c["meta_code"] != r.sha(r.meta.__file__)):
        raise ValueError("changed source")
    cfg = dict(c, st=dict(st, **policy), original_st=st, matched_worker=r.sha(__file__))
    base = q.OUTPUT / "formal" / name / "metagpt"
    initial = base / "support/initial/bank"
    ref = q.matrix.evaluate(base/"macnet", r.read(base/"macnet/manifest.json"), initial, q.ROUTE, False)
    if r.digest(ref) != c["baseline_digest"]:
        raise ValueError("changed baseline")
    print("START", name, policy)
    with r.native.output_lock(dst):
        bank.validate = validate
        rows = bank.evaluate(dst/"memu", cfg, initial, q.ROUTE, True)
        if any(a[k] != b[k] for a,b in zip(ref,rows,strict=True)
               for k in ("task_id","seed","initial_fingerprint")):
            raise ValueError("unpaired")
        scores = {k:100*statistics.mean(r.stream.score(x,k) for x in rows) for k in r.native.METRICS[name]}
        result = dict(dataset=name,n=len(rows),scores=scores,policy=policy,checkpoint=st["sha256"],
                      retrieved=sum(x["retrieved"] for x in rows),dropped=sum(len(x["drop_ids"]) for x in rows))
        r.locked(dst/"summary.json", result)
        print("DONE", result)

if len(sys.argv)==2 and sys.argv[1].endswith("/request.json"):
    r.meta.load_policy = deploy
    r.batch(Path(sys.argv[1]))
else:
    for name in sys.argv[1:] or ["2wiki","hotpotqa"]:
        evaluate(name)
