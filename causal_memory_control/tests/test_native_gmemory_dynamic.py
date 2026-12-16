"""Exercise native role projection, prompt injection, and one-arm resume."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from causal_memory_control.experiments import run_exposure_policies as exposures
from causal_memory_control.experiments import run_native_gmemory_dynamic as cli
from causal_memory_control.estimator import PotentialOutcomeExample
from causal_memory_control.interactive_data import digest, files_identity, save, sha
from causal_memory_control.interactive_envs import quiet_native_imports
from causal_memory_control.run_pddl_dynamic_st import SCHEMA as PDDL_SCHEMA
from causal_memory_control.runtime_gate import save_gate_checkpoint
from causal_memory_control.st_estimator import STUtilityEstimator
from causal_memory_control.tests.test_dynamic_st_benchmark import FixtureChat, seed_library, spec
from causal_memory_control.tests.test_online_st_benchmark import FixedEmbedding
from causal_memory_control.tests.test_semantic_jev import TinyEncoder
from causal_memory_control.types import PotentialOutcomePrediction


class FixtureEpisode:
    def __init__(self, task, _repo, max_steps):
        self.max_trials, self.pddl = max_steps, task["dataset"] == "pddl"
        self.task_main = task["id"]
        self.task_description = f"Initial state for {self.task_main}"
        self.initial_fingerprint = digest(self.task_description)
        self.reset()

    def reset(self):
        self.won = False
        self.steps = self.invalid_actions = 0

    def process_action(self, action):
        return action.strip()

    def step(self, _action):
        self.steps += 1
        self.won = not self.pddl
        return "fixture observation", float(self.won), True

    def feedback(self):
        return float(self.won), self.won, "fixture feedback"

    def result(self):
        return {"progress": .25, "success": float(self.won), "won": self.won,
                "steps": self.steps, "invalid_actions": self.invalid_actions}

    def close(self):
        pass


class NativeRoleProjectionTest(unittest.TestCase):
    def test_four_datasets_use_native_projection_and_resume_one_arm(self):
        quiet_native_imports()
        model = {"digest": "fixture"}
        original_insight = "General advice about this registered support experience."
        projected_insight = "ROLE-PROJECTION-FIXTURE Adapt this advice for the solver."
        received, projected = [], []

        class ProjectionChat(FixtureChat):
            def __call__(self, messages, **kwargs):
                system, user = (message.content for message in messages[:2])
                if "personalized insights tailored" in system:
                    projected.append(user)
                    return "1. " + projected_insight
                if "You are a smart agent designed to solve problems" in system:
                    received.append(user)
                return super().__call__(messages, **kwargs)

        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                mock.patch.dict(os.environ), \
                mock.patch("mas.memory.mas_memory.GMemory.logging.FileHandler", side_effect=lambda *a, **kw: logging.NullHandler()), \
                mock.patch("causal_memory_control.interactive_envs.Episode", FixtureEpisode), \
                mock.patch("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat", ProjectionChat), \
                mock.patch("mas.utils.EmbeddingFunc", FixedEmbedding), \
                mock.patch.object(cli, "model_identity", return_value=model) as identify:
            root = Path(directory).resolve()
            qa_source, pddl_source, output = root / "qa", root / "pddl", root / "results"
            support = root / "seed/g-memory"
            seed_library(support)
            save(support / "insights.json", [{"rule": original_insight, "score": 2,
                "positive_correlation_tasks": ["support marker"], "negative_correlation_tasks": []}])

            for dataset in ("alfworld", "hotpotqa", "fever"):
                data = None
                if dataset == "hotpotqa":
                    data = root / "hotpotqa.json"
                    save(data, [{"_id": str(i), "question": f"Which city {i}?", "answer": "Paris",
                                 "context": [["Page", ["Paris is a city."]]], "supporting_facts": [["Page", 0]]}
                                for i in range(3)])
                elif dataset == "fever":
                    data = root / "fever.jsonl"
                    data.write_text("".join(json.dumps({"id": i, "claim": f"fact {i}", "label": "SUPPORTS"}) + "\n"
                                            for i in range(3)))
                tasks = {i: {"id": i, "dataset": dataset, "config": {"task_type": "put"}, "files": {}}
                         for i in ("1", "2")} if dataset == "alfworld" else {}
                config = {**spec(dataset, data=data, tasks=tasks), "schema": cli.benchmark.SCHEMA,
                          "gpu": None, "order_seed": 71, "split": {"test": ["1", "2"]},
                          "source_memory": str(support), "source_memory_sha256": files_identity(support),
                          "source_sha256": {str(data): sha(data)} if data else {},
                          "implementation_sha256": cli.benchmark.implementation_identity(dataset)}
                config["host"]["insights_topk"] = 1
                source = qa_source / dataset
                save(source / "manifest.json", config)
                save(source / "model_identity.json", model)
                cli.benchmark.initial_memory(source, config, create=True)

            fold = pddl_source / "fold_00"
            tasks = [{"id": key, "dataset": "pddl", "config": {"game_name": "gripper"}, "files": {}}
                     for key in ("pddl:one", "pddl:two")]
            split = {"support": ["s"], "test": ["pddl:two", "pddl:one"]}
            config = {**spec("pddl"), "fold": 0, "output_dir": str(fold), "tasks": tasks, "split": split,
                      "order": split, "source_sha256": {}, "code_sha256": {}, "order_seed": 71,
                      "successful_topk": 1, "insights_topk": 1}
            save(fold / "manifest.json", config)
            save(fold / "initial_memory.json", {"config_digest": digest(config), "memory_dir": str(support),
                "support_ids": split["support"], "files_sha256": files_identity(support)})
            save(pddl_source / "experiment_manifest.json", {"schema": PDDL_SCHEMA,
                "options": {"output_dir": str(pddl_source)}, "configs": [config], "model_identity": model})

            original = {source: files_identity(source) for source in (qa_source, pddl_source, support)}
            endpoint = "http://localhost:2/v1"
            args = ["--dynamic-source", str(qa_source), "--pddl-source", str(pddl_source),
                    "--output-dir", str(output), "--endpoint", endpoint]
            self.assertEqual(cli.main([*args, "--stage", "plan"]),
                {name: {"test_tasks": 2, "endpoints": [endpoint]} for name in cli.DEFAULT_DATASETS.split(",")})
            self.assertFalse(output.exists())
            identify.assert_not_called()
            old = next(cli.pddl_streams(pddl_source))
            save(output / "pddl/fold_00/manifest.json", {**old, "runner_sha256": cli.MACNET_PROJECTION_SHA256})
            calls = []

            def worker(command, *a, **kw):
                request = cli.stream.read(command[-1])
                self.assertEqual(request["endpoint"], endpoint)
                calls.append(request["ids"])
                if len(calls) == 2:
                    raise KeyboardInterrupt
                cli.batch_worker(Path(command[-1]))

            first_commit = output / "pddl/fold_00/evaluate/batch-000001/commit.json"
            with mock.patch("causal_memory_control.interactive_progress.run_logged", side_effect=worker):
                with self.assertRaises(KeyboardInterrupt):
                    cli.main(args)
                first_sha = sha(first_commit)
                result = cli.main(args)
            self.assertEqual(sha(first_commit), first_sha)
            self.assertEqual(calls[:3], [["pddl:two"], ["pddl:one"], ["pddl:one"]])
            self.assertEqual(calls[3:], [["1", "2"]] * 3)
            self.assertEqual(result["method"], "native_gmemory")
            measures = result["datasets"]
            self.assertEqual(measures["pddl"]["test_task_order"], split["test"])
            self.assertEqual(measures["pddl"]["metrics"], {"Progress": .25, "Success": 0.})
            self.assertEqual(measures["alfworld"]["metrics"], {"Success": 1.})
            self.assertEqual(measures["hotpotqa"]["metrics"], {"Answer F1": 1., "Answer EM": 1.})
            self.assertEqual(measures["fever"]["metrics"], {"Accuracy": 1.})
            self.assertEqual(len(projected), 8)
            self.assertTrue(all("solver" in prompt for prompt in projected))
            self.assertIn(original_insight, projected[0])
            self.assertNotIn(original_insight, projected[1])  # The previous PDDL failure removed the rule.
            self.assertTrue(all(original_insight in prompt for prompt in projected[2:]))
            self.assertEqual(len(received), 20)
            self.assertTrue(all(projected_insight in prompt and original_insight not in prompt for prompt in received))
            self.assertEqual(result, cli.main([*args, "--stage", "report"]))
            self.assertEqual({source: files_identity(source) for source in original}, original)

            encoder = TinyEncoder()
            estimator = STUtilityEstimator(ensemble_size=2, hidden_sizes=(4,), min_samples=2, epochs=1)
            self.assertTrue(estimator.fit([PotentialOutcomeExample({"feature": float(i)}, .25, .75, str(i), str(i))
                                           for i in range(4)]))
            for dataset in cli.DEFAULT_DATASETS.split(","):
                source = fold if dataset == "pddl" else qa_source / dataset
                config = cli.stream.read(source / "manifest.json")
                digest_key = "config_digest" if dataset == "pddl" else "spec_digest"
                metadata = {digest_key: digest(config), "dataset": dataset, "memory_mode": "dynamic",
                    "test_task_ids": config["split"]["test"], "candidate_kinds": ["trajectory", "insight"],
                    "encoder_identity": {"model": "test-encoder", "revision": None, "chunk_tokens": 192},
                    "policy_calibration": {"enabled": True, "recommended_kappa": .5, "delta": 0.,
                                           "recommended_max_drops": 1}}
                save_gate_checkpoint(source / "dynamic_st/checkpoint.json", estimator, feature_version=3,
                                     feature_config={"encoder": encoder.config()}, training_metadata=metadata)

            original_with_st = {source: files_identity(source) for source in original}
            registered = cli.qa_stream(qa_source / "alfworld", output, "alfworld")
            auto = output / "autogen/alfworld"
            old_keep = cli.configure_policy(registered, "autogen", "always_use", None)
            old_st = cli.configure_policy(registered, "autogen", "dynamic_st", "negative_unlimited")
            for path, run in ((auto / "always_use", old_keep), (auto / "dynamic_st", old_st)):
                save(path / "manifest.json", {**run, "runner_sha256": cli.PREVIOUS_RUNNER_SHA256})
            old_st_sha = sha(auto / "dynamic_st/manifest.json")
            projected.clear()
            received.clear()
            args += ["--mas-type", "autogen"]
            plan = cli.main([*args, "--stage", "plan"])
            self.assertEqual([r["episodes"] for r in plan.values()], [6] * 4)
            self.assertEqual({name: entry["st_rule"] for name, entry in plan.items()},
                             {"pddl": "calibrated", "alfworld": "calibrated", "fever": "calibrated",
                              "hotpotqa": "negative_unlimited"})
            prediction = PotentialOutcomePrediction(.25, .75, -.5, "negative", .1,
                                                    "bootstrap_semantic_st_direct_u", True, 4)
            zero = PotentialOutcomePrediction(.5, .5, 0., "neutral", .1,
                                             "bootstrap_semantic_st_direct_u", True, 4)
            with mock.patch("causal_memory_control.semantic_features.SentenceTransformerEmbedder", return_value=encoder), \
                    mock.patch.object(STUtilityEstimator, "predict",
                                      side_effect=lambda features: zero if features.get("memory_type::insight") else prediction), \
                    mock.patch("causal_memory_control.interactive_progress.run_logged",
                               side_effect=lambda command, *a, **kw: cli.batch_worker(Path(command[-1]))):
                result = cli.main(args)
            self.assertEqual(result["mas_type"], "autogen")
            self.assertEqual(result["st_training_mas_type"], "macnet")
            self.assertEqual(len(projected), 16)
            self.assertEqual(sum("ground truth agent" in prompt for prompt in projected), 8)
            self.assertEqual(len(received), 24)  # One solver action per task and policy in this fixture.
            self.assertEqual(sum(projected_insight in prompt for prompt in received), 8)
            for name, summary in result["datasets"].items():
                self.assertEqual(set(summary["policies"]), set(cli.POLICIES))
                self.assertEqual(summary["st_rule"], cli.ST_RULE[name])
                self.assertEqual(summary["policies"]["dynamic_st"]["tasks_with_drop"], 2)
                self.assertEqual(summary["policies"]["native_gmemory"]["projection_invocations"], 4)
            rows_path = output / "autogen/hotpotqa/dynamic_st/evaluate/batch-000002/rows.json"
            rows = cli.stream.read(rows_path)
            self.assertTrue(any(d["predicted_u"] == 0. and d["action"] == "KEEP"
                                for row in rows for d in row["decisions"]))
            self.assertTrue(all(d["action"] == ("DROP" if d["predicted_u"] < 0. else "KEEP")
                                for row in rows for d in row["decisions"]))
            self.assertEqual(sha(auto / "dynamic_st/manifest.json"), old_st_sha)
            self.assertEqual(cli.stream.read(auto / "always_use/manifest.json")["runner_sha256"],
                             cli.PREVIOUS_RUNNER_SHA256)
            calibrated = cli.stream.read(auto / "dynamic_st_calibrated/manifest.json")["st"]
            self.assertEqual((calibrated["rule"], calibrated["kappa"], calibrated["max_drops"]), ("calibrated", .5, 1))
            self.assertEqual(cli.main([*args, "--stage", "report"]), result)
            self.assertEqual({source: files_identity(source) for source in original}, original_with_st)

            table_args = ["--dynamic-source", str(qa_source), "--pddl-source", str(pddl_source),
                          "--output-dir", str(output / "table"), "--datasets", "fever,pddl", "--endpoint", endpoint]
            with mock.patch("causal_memory_control.semantic_features.SentenceTransformerEmbedder", return_value=encoder), \
                    mock.patch.object(STUtilityEstimator, "predict", return_value=prediction), \
                    mock.patch("causal_memory_control.interactive_progress.run_logged",
                               side_effect=lambda command, *a, **kw: cli.batch_worker(Path(command[-1]))):
                macnet = exposures.main([*table_args, "--mas-type", "macnet", "--policies",
                    "random_matched,memu_in_host,always_use,always_drop,role_projection"])
                transfer = exposures.main([*table_args, "--mas-type", "autogen", "--policies", "memu_transfer"])
            for name in ("fever", "pddl"):
                controls = macnet["datasets"][name]
                self.assertEqual(controls["always_use"]["keep_pct"], 100.)
                self.assertEqual(controls["always_drop"]["keep_pct"], 0.)
                self.assertEqual(controls["role_projection"]["keep_pct"], 100.)
                self.assertEqual(controls["random_matched"]["requested_drops"], 2)
                self.assertEqual(controls["random_matched"]["actual_drops"], 2)
                self.assertEqual(transfer["datasets"][name]["memu_transfer"]["keep_pct"],
                                 controls["memu_in_host"]["keep_pct"])


if __name__ == "__main__":
    unittest.main()
