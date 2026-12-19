"""Retrain MemU on native MetaGPT-M trajectories. Start with --stage plan."""
import argparse
import csv
import os
from pathlib import Path
import statistics
import sys
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(Path.cwd()))
from causal_memory_control.interactive_data import digest, locked, save, sha
from causal_memory_control.native_st_gate import saved_st_policy
from causal_memory_control.experiments import run_autogen_retrained_st as auto
import bank
from memu_sources import native, sources, read

HOSTS = {"macnet": "MacNet", "autogen": "AutoGen"}
COLUMNS = {"alfworld": ("Success",), "pddl": ("Progress",), "hotpotqa": ("Answer F1", "Answer EM"),
           "fever": ("Accuracy",), "2wiki": ("Answer F1", "Answer EM")}
FILES = ("run.py", "memu_sources.py", "worker.py", "bank.py")


def parse(argv):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--stage", choices=["plan", "smoke", "collect", "train", "evaluate", "report", "all"], default="plan")
    parser.add_argument("--endpoint", default=os.getenv("GATE_ENDPOINT"), help="Server Ollama /v1 endpoint")
    parser.add_argument("--dynamic-source", type=Path, default=native.DEFAULT_QA_SOURCE)
    parser.add_argument("--pddl-source", type=Path, default=native.DEFAULT_PDDL_SOURCE)
    parser.add_argument("--wiki-source", type=Path, default=native.RESULTS / "twowiki_dynamic_gpu7_v1/dynamic")
    parser.add_argument("--output-dir", type=Path, default=native.RESULTS / "memu_metagpt_v1")
    for name, mapping in [("hosts", HOSTS), ("datasets", COLUMNS)]:
        parser.add_argument("--" + name, default=",".join(mapping), help="CSV: " + ",".join(mapping))
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--train-device")
    parser.add_argument("--commit-every", type=int)
    args = parser.parse_args(argv)
    if args.repeats < 1 or (args.commit_every is not None and args.commit_every < 1):
        parser.error("positive repeats and commit-every required")
    for name, mapping in [("hosts", HOSTS), ("datasets", COLUMNS)]:
        parts = getattr(args, name).split(",")
        if set(parts) - mapping.keys() or len(parts) != len(set(parts)):
            parser.error(f"choose distinct --{name} from {','.join(mapping)}")
        setattr(args, name, parts)
    for key in ("output_dir", "dynamic_source", "pddl_source", "wiki_source"):
        setattr(args, key, getattr(args, key).expanduser().resolve())
    native.benchmark.separate(args.output_dir, args.dynamic_source, args.pddl_source, args.wiki_source)
    if sys.platform == "darwin" and args.stage not in ("plan", "report"):
        parser.error("Run experiments on the Linux server only.")
    if args.stage in ("all", "smoke", "collect", "evaluate"):
        url = urlsplit(args.endpoint or "")
        if (url.scheme not in ("http", "https") or not url.hostname or url.username or url.password
                or url.query or url.fragment or url.path.rstrip("/") != "/v1"):
            parser.error("provide --endpoint http://HOST:PORT/v1 or export GATE_ENDPOINT on the server")
    return args


def registration(args, source, history):
    spec = auto.configure(source, repeats=args.repeats, train_device=args.train_device,
                          commit_every=args.commit_every)["spec"]
    spec.pop("mas_type", None)
    split = spec["split"]
    if args.stage == "smoke":
        # One real positive support example suffices for an isolated prompt check.
        history = [r for r in history if r["label"]][:2] or history[:2]
        spec["support_records"] = len(history)
        spec["split"] = dict(support=[r["task_id"] for r in history], fit=split["fit"][:2],
                             dev=split["dev"][:1], test=[])
    files = ["configs/configs.yaml", "mas/memory/mas_memory/metagpt.py", "mas/memory/common.py",
             "mas/memory/mas_memory/memory_base.py", "causal_diagnostic/memory.py",
             "causal_diagnostic/oracle_recipient/seeded_client.py", auto.__file__, native.__file__]
    run = dict(schema="memu-metagpt-v1", memory="metagpt", phase="support", spec=spec,
               fold=source["fold"], source_manifest_sha256=source["source_manifest_sha256"],
               model_identity=source["model_identity"], support_digest=digest(history),
               source_changes=source.get("source_changes", {}),
               scripts={k: sha(HERE / k) for k in FILES}, implementation={str(k): sha(k) for k in files})
    return run, history


def checkpoint(root, run, rows, coverage, execute):
    spec, split = run["spec"], run["spec"]["split"]
    provenance = dict(training_mas_type=spec["mas_type"], memory="metagpt", memory_mode="dynamic",
        dataset=spec["dataset"], fold=run["fold"], spec_digest=digest(spec), labels_digest=digest(rows),
        coverage=coverage, metric=native.METRICS[spec["dataset"]][0], fit_task_ids=split["fit"],
        dev_task_ids=split["dev"], test_task_ids=split["test"])
    config = dict(run, phase="train", provenance=provenance)
    file, manifest = root / "checkpoint.json", root / "manifest.json"
    if execute:
        locked(manifest, config)
        if not file.exists():
            bank.launch(root, root, config, None)
    if read(manifest) != config:
        raise ValueError("training configuration changed")
    meta = native.benchmark.checkpoint_payload(file)["training_metadata"]
    if (any(meta.get(k) != v for k, v in provenance.items())
            or meta != read(root / "training_summary.json")["metadata"]
            or not set(meta["policy_calibration"]["calibration_task_ids"]) <= set(split["dev"])):
        raise ValueError("incorrect checkpoint or calibration tasks")
    st = dict(saved_st_policy({"training_metadata": meta}), checkpoint=str(file),
              sha256=sha(file), encoder_identity=meta["encoder_identity"])
    if execute:
        locked(root / "deployment.json", st)
    elif read(root / "deployment.json") != st:
        raise ValueError("deployment checkpoint changed")
    print(spec["mas_type"], spec["dataset"], "calibration", meta["policy_calibration"]["selected"], flush=True)
    return st


def experiment(args, root, run, initial):
    spec, stage = run["spec"], args.stage
    labels = bank.evaluate(root / "collect", dict(run, phase="collect"), initial, args.endpoint,
                           stage in ("smoke", "all", "collect"))
    coverage = {}
    for part in ("fit", "dev"):
        subset = [r for r in labels if r["partition"] == part]
        us = [v for r in subset for v in r["team_utility"]]
        coverage[part] = dict(tasks=len(subset), retrieved_tasks=sum(r["retrieved"] > 0 for r in subset),
                              candidates=len(us), nonzero=sum(u != 0 for u in us), harmful=sum(u < 0 for u in us))
    print(spec["mas_type"], spec["dataset"], coverage, flush=True)
    if stage != "report":
        locked(root / "coverage.json", coverage)
    if stage in ("smoke", "collect"):
        return
    summary = dict(fold=run["fold"], coverage=coverage, directory=str(root), registration=digest(run))
    if coverage["fit"]["candidates"] < native.stream.MIN_FIT or not coverage["dev"]["candidates"]:
        print("INCOMPLETE: insufficient trajectories for fitting or calibration", root, flush=True)
        return dict(summary, status="insufficient_candidates"), [], []
    if not coverage["fit"]["nonzero"] or not coverage["dev"]["nonzero"]:
        print("WARNING: all utility labels in fit or dev are zero", root, flush=True)
    st = checkpoint(root / "train", run, labels, coverage, stage in ("train", "all"))
    if stage == "train":
        return
    base, gated = [bank.evaluate(root / phase, dict(run, phase=phase, st=st if phase == "memu" else None),
                                 initial, args.endpoint, stage in ("evaluate", "all"))
                   for phase in ("baseline", "memu")]
    for a, b in zip(base, gated, strict=True):
        if any(a[key] != b[key] for key in ("task_id", "initial_fingerprint", "seed")):
            raise ValueError("unpaired test environments")
        if not b["drop_ids"] and a["retrieved_ids"] == b["retrieved_ids"] and a["outcome"] != b["outcome"]:
            raise ValueError(f"identical exposures produced different outcomes for {a['task_id']}")
    summary.update(status="complete", st=st, baseline_digest=digest(base), memu_digest=digest(gated),
                   changed_retrievals=sum(a["retrieved_ids"] != b["retrieved_ids"] for a, b in zip(base, gated)),
                   tasks=len(base), drops=sum(len(r["drop_ids"]) for r in gated))
    if stage != "report":
        locked(root / "paired.json", summary)
    elif read(root / "paired.json") != summary:
        raise ValueError("paired evaluation changed")
    return summary, base, gated


def delta_tex(value, delta):
    direction = "Up" if delta > 0 else "Down"
    change = r"\memuSame" if round(delta, 2) == 0 else rf"\memu{direction}{{{abs(delta):.2f}}}"
    return f"{value:.2f}" + change


def report(args, results):
    header = ["MAS", "Memory"] + [f"{d} {m}" for d in args.datasets for m in COLUMNS[d]]
    table, details, reference, tex = [header], [], {}, []
    for host in args.hosts:
        baseline, memu, deltas = [HOSTS[host], "MetaGPT-M"], [HOSTS[host], "MemU vs. MetaGPT-M"], [HOSTS[host], "delta_pp"]
        cells = []
        for name in args.datasets:
            groups = results[host, name]
            summary = dict(host=host, dataset=name, folds=[g[0] for g in groups])
            details.append(summary)
            if any(g[0]["status"] != "complete" for g in groups):
                for row in (baseline, memu, deltas):
                    row.extend(["NA"] * len(COLUMNS[name]))
                cells.extend([r"\missing"] * len(COLUMNS[name]))
                continue
            base, gated = [[r for g in groups for r in g[i]] for i in (1, 2)]
            order = [(r["task_id"], r["initial_fingerprint"]) for r in base]
            if (not base or len({item[0] for item in order}) != len(order)
                    or order != reference.setdefault(name, order)):
                raise ValueError("repeated test IDs or different initial environments across hosts")
            summary.update(n=len(base), order_digest=digest(order), metrics={},
                baseline_with_candidates=sum(bool(r["retrieved"]) for r in base),
                memu_with_candidates=sum(bool(r["retrieved"]) for r in gated))
            for metric in native.METRICS[name]:
                x, y = [[native.stream.score(r, metric) for r in rows] for rows in (base, gated)]
                a, b = 100 * statistics.mean(x), 100 * statistics.mean(y)
                delta = 100 * statistics.mean(j - i for i, j in zip(x, y, strict=True))
                summary["metrics"][metric] = dict(baseline_pct=a, memu_pct=b, delta_pp=delta)
                if metric in COLUMNS[name]:
                    baseline.append(f"{a:.2f}")
                    memu.append(f"{b:.2f}")
                    deltas.append(f"{delta:+.2f}")
                    cells.append(delta_tex(b, delta))
        table.extend([baseline, memu, deltas])
        tex.extend(["% " + HOSTS[host], "& MetaGPT-M & " + " & ".join(
            r"\missing" if v == "NA" else v for v in baseline[2:]) + r" \\",
            r"\rowcolor[HTML]{E7EDF9}", r"\cellcolor{white}& \textbf{MemU} vs.\ MetaGPT-M & "
            + " & ".join(cells) + r" \\"])
    full = args.datasets == list(COLUMNS) and args.hosts == list(HOSTS)
    path = args.output_dir / ("table4" if full else "table4-" + digest([args.hosts, args.datasets])[:10])
    save(path.with_suffix(".json"), dict(results=details, columns=header))
    with path.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as fp:
        csv.writer(fp).writerows(table)
    if args.datasets == list(COLUMNS):
        path.with_suffix(".tex").write_text("\n".join(tex) + "\n")
    for row in table:
        print(" | ".join(row))
    print("Report", path, flush=True)
    if any("metrics" not in s for s in details):
        raise SystemExit("Incomplete group(s) marked NA. Check coverage before reporting.")


def main(argv=None):
    args = parse(argv)
    if Path.cwd() != native.benchmark.ROOT or not Path("configs/configs.yaml").is_file():
        raise SystemExit("Launch from the registered casual-gmemory repository root")
    prepared = []
    for source, history in sources(args):
        run, history = registration(args, source, history)
        spec = run["spec"]
        n = {k: len(v) for k, v in spec["split"].items()}
        count = (n["fit"] + n["dev"]) * (1 + spec["host"]["successful_topk"]) * spec["repeats"]
        print(spec["dataset"], "fold", run["fold"], "per host", n, "successful support",
              sum(r["label"] for r in history), "collection episodes <=", count,
              "paired test episodes", 2 * n["test"], "K", spec["repeats"], "model", spec["model"], flush=True)
        prepared.append((source, run, history))
    print("Hosts", args.hosts, "Output", args.output_dir, flush=True)
    if args.stage == "plan":
        return
    native.offline_models()
    results = {}
    for source, run, history in prepared:
        spec, fold = run["spec"], run["fold"]
        name = spec["dataset"]
        root = args.output_dir / ("smoke" if args.stage == "smoke" else "formal") / name
        if fold is not None:
            root /= f"fold_{fold:02d}"
        if args.stage in ("all", "collect", "smoke", "evaluate"):
            if native.model_identity(args.endpoint, spec["model"]) != run["model_identity"]:
                raise ValueError(f"unexpected server model or template for {name}")
        if args.stage == "report" and not root.exists():
            raise ValueError(f"missing experiment {root}")
        with native.output_lock(root):
            initial, hashes = bank.initialize(root / "support", run, history, args.endpoint,
                                              args.stage in ("smoke", "collect", "all"))
            for host in args.hosts:
                workflow = native.configure_policy(source, host, "always_use", None)["workflow_sha256"]
                config = dict(run, spec=dict(spec, mas_type=host), start_sha256=hashes, workflow_sha256=workflow)
                group = experiment(args, root / host, config, initial)
                results.setdefault((host, name), []).append(group)
    if args.stage in ("all", "report", "evaluate"):
        report(args, results)


if __name__ == "__main__":
    main()
