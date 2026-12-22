"""Read-only deployment of the AutoGen G-Memory gate on MetaGPT-M retrieval."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "memu_metagpt_v1"), str(HERE.parents[1])]
import worker as meta
from causal_memory_control.native_st_gate import saved_st_policy
from causal_memory_control.st_policy import validate_st_checkpoint


class FrozenGate(meta.MetaGate):
    def end_task(self, *args, **kwargs):
        event = super().end_task(*args, **kwargs)
        print("Transfer", event["task_id"], "retrieved", event["retrieved_count"],
              "dropped", event["dropped_count"], flush=True)
        return event


def settings(run, payload):
    spec, st = run["spec"], run["source_policy"]
    if run["phase"] != "memu" or spec["mas_type"] != "autogen" or run["memory"] != "metagpt":
        raise ValueError("only AutoGen G-Memory -> MetaGPT-M deployment is permitted")
    m = payload["training_metadata"]
    if (m.get("training_mas_type")!="autogen" or m["dataset"]!=spec["dataset"] or m["memory_mode"]!="dynamic"
        or m.get("memory","gmemory")!="gmemory" or run["source_memory"]!="gmemory" or "trajectory" not in m["candidate_kinds"]
        or m["encoder_identity"]!=st["encoder_identity"] or any(m[p+"_task_ids"]!=spec["split"][p] for p in ("fit","dev","test"))
        or not set(m["policy_calibration"]["calibration_task_ids"])<=set(spec["split"]["dev"])):
        raise ValueError("Wrong AutoGen training stream")
    if spec["dataset"] == "hotpotqa":
        expected = dict(rule="negative_unlimited", kappa=0., delta=0., max_drops=None)
    else:
        expected = dict(rule="calibrated", **saved_st_policy(payload))
    if any(st[k] != v for k, v in expected.items()):
        raise ValueError("source deployment rule changed")
    expected.pop("rule")
    return expected


def frozen_policy(run, cache):
    from causal_memory_control.csm_st_worker import dedup_identity

    st = run["source_policy"]
    if meta.sha(st["checkpoint"]) != st["sha256"]:
        raise ValueError("source checkpoint changed")
    options = settings(run, validate_st_checkpoint(st["checkpoint"]))
    gate = FrozenGate.from_checkpoint(st["checkpoint"], mode="learned", semantic_cache_path=cache, **options)
    gate.adapter = meta.MetaAdapter()
    if dedup_identity(gate.feature_builder.embedder, meta.native.stream.encoder_spec(run["spec"])) != st["encoder_identity"]:
        gate.close()
        raise ValueError("transfer encoder differs from training")
    return gate


if __name__ == "__main__":
    request = Path(sys.argv[1])
    job = meta.read(request)
    if sys.platform != "linux" or meta.read(job["manifest"])["phase"] != "memu":
        raise SystemExit("Server evaluation only")
    # Only this subprocess uses the source deployment rule. Keep GPU 0's worker intact.
    meta.load_policy = frozen_policy
    meta.main(request)
