"""Train and evaluate Dynamic ST from a completed PDDL dynamic collection."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import pddl_dynamic_st as experiment
from .interactive_data import locked, sha
from .run_pddl_dynamic_st import SCHEMA, offline_models, output_lock

COLLECTOR = "causal_memory_control/pddl_dynamic_st.py"
ORIGINAL_COLLECTOR_SHA = "f06d0a7bf583d209a85ee9478b1a73158cfa85627beba915309cc93d8c80a94d"
LAUNCHER = "causal_memory_control/run_pddl_dynamic_st.py"
# These versions used the same task and label schema before expert support.
COMPATIBLE_INPUTS = {
    COLLECTOR: {ORIGINAL_COLLECTOR_SHA, "42795725582af7860ded5a9dc3ce0d1ebd718a6af4e0d352cb8010cb5572fad0"},
    LAUNCHER: {"9bcefb1d45427f13ce8309349aafb0697b65e4808e83e1085a88d7dce21cb59e"},
}


def registered_run(root):
    path = root / "experiment_manifest.json"
    manifest = experiment.read(path)
    if (manifest["schema"] != SCHEMA or Path(manifest["options"]["output_dir"]) != root
            or not manifest["configs"]):
        raise ValueError("expected the original PDDL Dynamic ST experiment directory")

    for config in manifest["configs"]:
        fold = root / f"fold_{config['fold']:02d}"
        if Path(config["output_dir"]) != fold or experiment.read(fold / "manifest.json") != config:
            raise ValueError(f"registered fold manifest changed: {fold}")
    return path, manifest


def dynamic_coverage(configs):
    from .interactive_empty_memory import coverage

    summaries = []
    for config in configs:
        rows, _ = experiment.label_rows(config, "dynamic")
        counts = coverage(rows, {"split": config["split"]})
        summaries.append({"fold": config["fold"], **{
            part: {"tasks": len(values["registered_task_ids"]),
                   "tasks_with_candidates": len(values["supervised_task_ids"]),
                   "candidates": values["candidate_count"],
                   "nonzero_team_utility": sum(value != 0 for row in rows if row["partition"] == part
                                               for value in row["team_utility"])}
            for part, values in counts.items()}})
    return summaries


def verify_runtime(configs):
    """Keep the collection identity while auditing the recovery implementation."""
    repo = Path(__file__).resolve().parents[1]
    for config in configs:
        if Path(config["repo"]) != repo:
            raise ValueError("run the recovery entry point from the registered source checkout")
        inputs = {**config["code_sha256"], **config["source_sha256"]}
        for task in config["tasks"]:
            inputs.update(task["files"])
        for relative, expected in inputs.items():
            if expected in COMPATIBLE_INPUTS.get(relative, ()):
                continue
            if sha(repo / relative) != expected:
                raise ValueError(f"registered source changed: {relative}")
    return {COLLECTOR: sha(repo / COLLECTOR), str(Path(__file__).relative_to(repo)): sha(__file__)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--stage", choices=("coverage", "train", "evaluate", "report", "all"), default="all")
    args = parser.parse_args(argv)
    root = args.output_dir.resolve()
    if args.stage == "coverage":
        _, manifest = registered_run(root)
        summaries = dynamic_coverage(manifest["configs"])
        print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)
        return summaries

    offline_models()
    with output_lock(root):
        path, manifest = registered_run(root)
        configs = manifest["configs"]
        implementation = verify_runtime(configs)
        summaries = dynamic_coverage(configs)
        print(json.dumps(summaries, ensure_ascii=False, indent=2), flush=True)
        for summary in summaries:
            if summary["fit"]["candidates"] < 8 or summary["dev"]["candidates"] == 0:
                raise ValueError(f"fold {summary['fold']}: Dynamic ST needs at least 8 fit candidates "
                                 "and at least 1 dev candidate under the registered policy")
        if args.stage in ("evaluate", "all"):
            from .interactive_runtime import model_identity

            identity = model_identity(configs[0]["endpoint"], configs[0]["model"])
            if identity != manifest["model_identity"]:
                raise ValueError("Ollama model identity changed since the dynamic collection")

        locked(root / "dynamic_only_manifest.json", {"collection_manifest_sha256": sha(path),
               "implementation_sha256": implementation, "coverage": summaries,
               "train_modes": ["dynamic"], "evaluation_arms": ["dynamic_st"]})
        if args.stage in ("train", "all"):
            for config in configs:
                experiment.train(config, modes=("dynamic",))
        if args.stage in ("evaluate", "all"):
            for config in configs:
                experiment.evaluate(config, arms=("dynamic_st",))
        if args.stage in ("report", "all"):
            return experiment.report(configs, root, arms=("dynamic_st",))
    return root


if __name__ == "__main__":
    main()
