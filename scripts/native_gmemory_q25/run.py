"""Rerun only native G-Memory on the two Qwen2.5-7B blocks of Table 4."""
import argparse
import csv
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from causal_memory_control.experiments import run_macnet_projected_memu as sources
from causal_memory_control.experiments import run_native_gmemory_dynamic as native
from causal_memory_control.interactive_data import digest, locked, save, sha

OUT = sources.ROOT / "native_gmemory_q25_rerun_v1"
HOSTS = ("macnet", "autogen")
COUNTS = {"alfworld": 134, "hotpotqa": 1471, "fever": 1324, "2wiki": 300}
read = native.stream.read


def previous(host, name):
    if name == "2wiki":
        source = "twowiki_dynamic_gpu7_v1" if host == "macnet" else "twowiki_autogen_calibrated_v1"
        return sources.ROOT / source / "table" / host / name / "role_projection"
    if host == "macnet":
        return sources.ROOT / "exposure_table_v1/macnet" / name / "role_projection"
    return sources.ROOT / "autogen_retraining_v1/autogen_retrained" / name / native.ARM


def prepare(host, name):
    # registered() also verifies the sealed 2Wiki code and the original support bank.
    source = sources.registered(name)
    config = native.configure_policy(source, host, native.ARM, None)
    reference = previous(host, name)
    old = read(reference / "manifest.json")
    if host == "autogen" and name != "2wiki":
        config["spec"]["mas_type"] = host
    else:
        if old["exposure_policy"]["policy"] != "role_projection":
            raise ValueError(f"wrong baseline: {reference}")
        config["exposure_policy"] = dict(policy="role_projection",
            implementation_sha256=sha(Path(native.__file__).with_name("exposure_baselines.py")))
    for key in ("spec", "mas_type", "method", "workflow_sha256", "source_manifest_sha256",
                "model_identity", "initial_memory", "initial_memory_sha256", "fold"):
        if old[key] != config[key]:
            raise ValueError(f"{reference}: different {key}")
    spec = config["spec"]
    if (spec["model"] != "qwen2.5:7b" or spec["gpu"] is not None or not spec["host"]["use_projector"]
            or len(spec["split"]["test"]) != COUNTS[name] or "st" in old):
        raise ValueError(f"unexpected experiment: {reference}")
    config["reference_manifest_sha256"] = sha(reference / "manifest.json")
    return config


def validate(host, name, rows):
    # Compare only task IDs and initial states after inference. Old predictions are never inputs.
    ref = previous(host, name)
    original = native.evaluate(ref, read(ref / "manifest.json"), None, execute=False)
    sources.table.compare_order(rows, original, name)
    roles = ["solver"] if host == "macnet" else ["solver", "ground truth agent"]
    if len(rows) != COUNTS[name] or any(sorted(p["role"] for p in r["projections"]) != sorted(roles)
                                        or r.get("decisions") for r in rows):
        raise ValueError(f"unexpected count, projection or gate: {host}/{name}")
    scores = {m: 100 * statistics.mean(native.stream.score(r, m) for r in rows)
              for m in native.METRICS[name]}
    return dict(host=host, dataset=name, n=len(rows), scores_pct=scores, rows_digest=digest(rows),
                order_digest=digest([(r["task_id"], r["initial_fingerprint"]) for r in rows]))


def report(write):
    table = [["Host", "ALFWorld SR", "HotpotQA F1", "HotpotQA EM", "FEVER Acc.", "2Wiki F1", "2Wiki EM", "Avg."]]
    complete = 0
    for host in HOSTS:
        row, primary = [host], []
        for name in COUNTS:
            path = OUT / host / name / "summary.json"
            if path.exists():
                result = read(path)
                if (result["host"], result["dataset"], result["n"]) != (host, name, COUNTS[name]):
                    raise ValueError(f"invalid summary: {path}")
                values = [f"{result['scores_pct'][m]:.2f}" for m in native.METRICS[name]]
                primary.append(Decimal(values[0]))
                complete += 1
            else:
                values = [""] * len(native.METRICS[name])
            row.extend(values)
        row.append(str((sum(primary)/4).quantize(Decimal(".01"), rounding=ROUND_HALF_UP))
                   if len(primary) == 4 else "")
        table.append(row)
    if write:
        tmp = OUT / "comparison.csv.tmp"
        with tmp.open("w", encoding="utf-8-sig", newline="") as f:
            csv.writer(f).writerows(table)
        tmp.replace(OUT / "comparison.csv")
    print(f"Validated {complete}/8")
    csv.writer(sys.stdout).writerows(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("plan", "evaluate", "verify", "status", "report"))
    parser.add_argument("--host", choices=HOSTS)
    parser.add_argument("--dataset", choices=COUNTS)
    args = parser.parse_args()
    if not sys.platform.startswith("linux") or Path.cwd() != ROOT:
        parser.error("use the registered Linux checkout")
    if args.action in ("status", "report"):
        return report(args.action == "report")
    native.offline_models()
    if args.action == "plan":
        for host in HOSTS:
            for name, count in COUNTS.items():
                spec = prepare(host, name)["spec"]
                print(host, name, count, spec["model"], spec["temperature"], spec["evaluation_seed"],
                      "support", spec["support_records"], "projector", spec["host"]["use_projector"])
        return
    host, name = args.host, args.dataset
    if not host or not name:
        parser.error("select one complete host and dataset stream")
    execute = args.action == "evaluate"
    endpoint = None
    if execute:
        endpoint = "http://" + os.environ["OLLAMA_HOST"] + "/v1"
        if not endpoint.startswith("http://127.0.0.1:") or not os.environ["CUDA_VISIBLE_DEVICES"].startswith("GPU-"):
            parser.error("use the private GPU launcher")
    config = prepare(host, name)
    target = OUT / host / name
    with native.output_lock(target):
        manifest = target / "manifest.json"
        if execute:
            locked(manifest, config)
        elif read(manifest) != config:
            raise ValueError("changed registration")
        rows = native.evaluate(target, config, endpoint, execute=execute)
        result = validate(host, name, rows)
        result["manifest_sha256"] = sha(manifest)
        save(target / "summary.json", result)
        print("PASS", host, name, result, flush=True)


if __name__ == "__main__":
    main()
