"""Exercise label provenance, branch isolation, recovery and actual ST fitting."""
from contextlib import redirect_stdout
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from causal_memory_control import pddl_dynamic_st as experiment
from causal_memory_control import resume_pddl_dynamic_st_only as resume
from causal_memory_control import run_pddl_dynamic_st as cli
from causal_memory_control.interactive_data import digest, files_identity, pddl_inventory, save
from causal_memory_control.interactive_runtime import NativeRunner, audit
from causal_memory_control.tests.test_semantic_jev import TinyEncoder

REPO = Path(__file__).resolve().parents[2]


class StateRunner:
    """Progress responds to DROP while all Success labels stay zero."""
    calls = []
    fail_drop_once = False

    def __init__(self, config, root, memory_dir, *, writable=False):
        self.path, self.writable = Path(memory_dir), writable
        self.path.mkdir(parents=True, exist_ok=True)
        path = self.path / "records.json"
        self.records = experiment.read(path) if path.exists() else []
        self.memory = SimpleNamespace(memory_size=len(self.records))

    def run(self, task, seed, drops=(), *, expected=None, select_drops=None):
        count = len(self.records)
        candidates = [{"memory_id": f"state-{count}-bad", "memory_type": "insight", "content": "harmful memory",
                       "metadata": {"retrieval_index": 0}},
                      {"memory_id": f"state-{count}-good", "memory_type": "insight", "content": "helpful memory",
                       "metadata": {"retrieval_index": 1}}]
        row = {"task_id": task["id"], "seed": seed, "query": task["id"], "state": "public initial state",
            "task_config": task["config"], "exposure_count": 4, "candidates": candidates,
            "initial_fingerprint": digest(task["id"]), "retrieval_fingerprint": digest(candidates)}
        if select_drops:
            drops = select_drops(row)
        if drops and StateRunner.fail_drop_once:
            StateRunner.fail_drop_once = False
            raise RuntimeError("interrupted diagnostic branch")
        value = (.75 if candidates[0]["memory_id"] in drops else
                 .1 if candidates[1]["memory_id"] in drops else .25) + .005*count
        row.update(drop_ids=list(drops), outcome={"success": 0., "progress": value, "won": False},
                   trajectory=[{"action": "move", "observation": "public"}])
        StateRunner.calls.append((task["id"], seed, self.writable, count, list(drops)))
        if expected:
            audit(row, expected, drops)
        if self.writable:
            self.records.append({"task_id": task["id"], "drops": list(drops)})
            save(self.path / "records.json", self.records)
            self.memory.memory_size += 1
        return row

    def remember_retrieval(self, row):
        pass

    def close(self):
        pass


def fixture(root):
    tasks = [{"id": str(i), "dataset": "pddl", "domain": "blockworld", "group": str(i),
              "config": {"game_name": "blockworld"}} for i in range(9)]
    split = {"support": ["0"], "fit": ["1", "2", "3", "4"], "dev": ["5", "6"], "test": ["7", "8"]}
    return {"repo": str(REPO), "output_dir": str(root), "tasks": tasks, "split": split,
        "order": deepcopy(split), "repeats": 2, "diagnostic_seed": 0, "evaluation_seed": 2000,
        "embedding_model": "test-encoder", "train_seed": 23, "train_device": "cpu", "ensemble_size": 2,
        "st_options": {"epochs": 2, "hidden_sizes": [8, 4], "beta": .01}}


class DynamicSTTests(unittest.TestCase):
    def setUp(self):
        StateRunner.calls, StateRunner.fail_drop_once = [], False

    def execute_worker(self, command, *args, **kwargs):
        experiment.worker(Path(command[-1]))

    def pipeline_patches(self):
        return (mock.patch.object(experiment, "NativeRunner", StateRunner),
                mock.patch("causal_memory_control.interactive_progress.run_logged", side_effect=self.execute_worker))

    def test_plan_only_is_read_only_and_five_folds_cover_all_60(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "absent"
            with redirect_stdout(io.StringIO()), \
                 mock.patch("causal_memory_control.interactive_runtime.model_identity", side_effect=AssertionError("network")):
                small = cli.main(["--plan-only", "--output-dir", str(output)])
                full = cli.main(["--plan-only", "--folds", "5", "--output-dir", str(output)])
            self.assertFalse(output.exists())
            self.assertEqual(small["test_tasks"], 12)
            self.assertEqual(full["test_tasks"], 60)
            self.assertEqual(small["writes_or_model_loads_or_service_calls"], 0)
            self.assertEqual(small["total_team_schedules_upper_bound"], 1164)
        with self.assertRaises(SystemExit), redirect_stdout(io.StringIO()):
            cli.parse_args(["--diagnostic-seed", "-1"])

    def test_dynamic_pre_task_states_static_freeze_and_progress_sign(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root, (runner_patch, worker_patch) = Path(directory), self.pipeline_patches()
            config = fixture(root)
            with runner_patch, worker_patch:
                initial = experiment.support(config)
                frozen_hash = files_identity(initial)
                experiment.collect(config, "static")
                experiment.collect(config, "dynamic")
                static, _ = experiment.label_rows(config, "static")
                dynamic, _ = experiment.label_rows(config, "dynamic")
                self.assertEqual({r["memory_state_digest"] for r in static}, {digest(frozen_hash)})
                self.assertEqual([r["memory_records_before"] for r in dynamic], [1, 2, 3, 4, 5, 6])
                self.assertEqual(dynamic[4]["partition"], "dev")
                self.assertEqual([r["memory_records_after"] for r in dynamic], [2, 3, 4, 5, 6, 7])
                self.assertEqual(len({r["memory_state_digest"] for r in dynamic}), 6)
                self.assertAlmostEqual(dynamic[0]["team_utility"][0], -.5)
                self.assertAlmostEqual(dynamic[0]["team_utility"][1], .15)
                self.assertEqual(len(dynamic[0]["branches"]), 4)
                last = root / "collection/dynamic/dev/task-0001/post_memory/g-memory/records.json"
                records = experiment.read(last)
                self.assertEqual(len(records), 7)
                self.assertTrue(all(not row["drops"] for row in records))
                self.assertFalse({"7", "8"}.intersection(r["task_id"] for r in records))
                self.assertEqual(files_identity(initial), frozen_hash)
                calls = len(StateRunner.calls)
                experiment.collect(config, "dynamic")
                self.assertEqual(len(StateRunner.calls), calls)
                path = root / "collection/dynamic/fit/task-0000/actions/parts"
                action = next(path.glob("*.json"))
                action.write_text("{}")
                with self.assertRaisesRegex(ValueError, "label/action changed"):
                    experiment.label_rows(config, "dynamic")

    def test_interruption_reuses_normal_update_and_rejects_source_tampering(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root, (runner_patch, worker_patch) = Path(directory), self.pipeline_patches()
            config = fixture(root)
            with runner_patch, worker_patch:
                initial = experiment.support(config)
                StateRunner.fail_drop_once = True
                with self.assertRaisesRegex(RuntimeError, "interrupted"):
                    experiment.collect(config, "dynamic")
                self.assertFalse((root / "collection/dynamic/fit/task-0000").exists())
                self.assertEqual(sum(c[0] == "1" and c[2] for c in StateRunner.calls), 1)
                experiment.collect(config, "dynamic")
                self.assertEqual(sum(c[0] == "1" and c[2] for c in StateRunner.calls), 1)
                (initial / "records.json").write_text("[]")
                with self.assertRaisesRegex(ValueError, "support library changed"):
                    experiment.collect(config, "dynamic")

    def test_actual_st_training_dynamic_deployment_and_complete_report(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root, (runner_patch, worker_patch) = Path(directory), self.pipeline_patches()
            config = fixture(root)
            with runner_patch, worker_patch, \
                 mock.patch("causal_memory_control.semantic_features.SentenceTransformerEmbedder",
                            side_effect=lambda *a, **kw: TinyEncoder()):
                experiment.support(config)
                experiment.collect(config, "static")
                experiment.collect(config, "dynamic")
                experiment.train(config)
                experiment.train(config)
                for mode in ("static", "dynamic"):
                    checkpoint = experiment.read(root / (mode + "_st/checkpoint.json"))
                    self.assertEqual(checkpoint["training_metadata"]["metric"], "progress")
                    self.assertEqual(checkpoint["training_metadata"]["fit_task_ids"], config["split"]["fit"])
                    self.assertEqual(checkpoint["estimator"]["schema"], "st-direct-utility-estimator-v1")
                experiment.evaluate(config)
                result = experiment.report([config], root)
                self.assertEqual(result["n"], 2)
                self.assertEqual(result["policies"]["always_use"]["success"], 0)
                self.assertGreater(result["policies"]["always_use"]["progress"], 0)
                self.assertTrue((root / "comparison.md").exists())
                for arm in experiment.ARMS:
                    row = experiment.read(root / f"evaluation/{arm}/task-0000/row.json")
                    self.assertEqual(row["memory_records_before"], 1)
                    final = experiment.read(root / f"evaluation/{arm}/task-0001/post_memory/g-memory/records.json")
                    self.assertEqual([r["task_id"] for r in final], ["0", "7", "8"])
                experiment.evaluate(config)
                (root / "evaluation/dynamic_st/task-0001/complete.json").unlink()
                with self.assertRaises(FileNotFoundError):
                    experiment.report([config], root)

    def test_resume_trains_and_evaluates_from_dynamic_labels_only(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root, (runner_patch, worker_patch) = Path(directory).resolve(), self.pipeline_patches()
            fold = root / "fold_00"
            config = {**fixture(fold), "fold": 0, "endpoint": "fixture", "model": "fixture",
                      "code_sha256": {resume.COLLECTOR: resume.ORIGINAL_COLLECTOR_SHA}, "source_sha256": {}}
            for task in config["tasks"]:
                task["files"] = {}
            manifest = {"schema": cli.SCHEMA, "options": {"output_dir": str(root)},
                        "configs": [config], "model_identity": {"digest": "fixture"}}
            save(root / "experiment_manifest.json", manifest)
            save(fold / "manifest.json", config)
            with runner_patch, worker_patch, \
                 mock.patch("causal_memory_control.semantic_features.SentenceTransformerEmbedder",
                            side_effect=lambda *a, **kw: TinyEncoder()), \
                 mock.patch("causal_memory_control.interactive_runtime.model_identity",
                            return_value=manifest["model_identity"]) as model_identity:
                experiment.support(config)
                experiment.collect(config, "dynamic")
                args = ["--output-dir", str(root)]
                summary = resume.main([*args, "--stage", "coverage"])
                self.assertEqual(summary[0]["fit"]["candidates"], 8)
                self.assertEqual(summary[0]["dev"]["candidates"], 4)
                resume.main([*args, "--stage", "train"])
                model_identity.assert_not_called()
                resume.main([*args, "--stage", "evaluate"])
                result = resume.main([*args, "--stage", "report"])
                self.assertEqual(result["test_task_orders"], [["7", "8"]])
                self.assertEqual(set(result["policies"]), {"dynamic_st"})
                self.assertFalse(result["comparisons"])
                self.assertFalse((fold / "static_st").exists())
                self.assertFalse((fold / "evaluation/always_use").exists())
                self.assertEqual(experiment.read(root / "experiment_manifest.json"), manifest)
                self.assertTrue((root / "dynamic_only_results.md").exists())

    def test_verified_support_plan_seeds_a_retrievable_native_trajectory(self):
        from causal_memory_control.interactive_envs import quiet_native_imports
        quiet_native_imports()

        class Chat:
            def __init__(self, *args, **kwargs):
                self.calls = self.cache_hits = 0

            def __call__(self, *args, **kwargs):
                self.calls += 1
                return "Verified steps from the support replay."

            def close(self):
                pass

        class Embedding:
            def __init__(self, model):
                pass

            def embed_query(self, text):
                return [1., 0., 0.]

            def embed_documents(self, texts):
                return [self.embed_query(text) for text in texts]

        tasks, _ = pddl_inventory(REPO)
        task = next(task for task in tasks if task["id"] == "pddl:barman:p06")
        config = {"repo": str(REPO), "split": {"support": [task["id"]]}, "model": "fixture",
                  "endpoint": "http://invalid.test/v1", "embedding_model": "fixture",
                  "support_source": "verified_expert"}
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
             mock.patch("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat", Chat), \
             mock.patch("mas.utils.EmbeddingFunc", Embedding):
            root = Path(directory)
            request = {"config": config, "task": task, "source": None, "source_sha256": {},
                       "job": "advance", "partition": "support", "seed": 10000}
            save(root / "request.json", request)
            experiment.worker(root / "request.json")
            row = experiment.validate_commit(root, request)
            self.assertEqual(row["outcome"]["success"], 1.)
            self.assertEqual(row["outcome"]["invalid_actions"], 0)
            self.assertEqual(row["policy"], "verified_expert")
            self.assertEqual(row["memory_records_after"], 1)
            runner = NativeRunner(config, root, root / "post_memory/g-memory")
            try:
                trajectories, _, _ = runner.memory._retrieve_memory_raw(
                    row["query"], successful_topk=1, failed_topk=0, insight_windows=0, threshold=0.)
                self.assertEqual(len(trajectories), 1)
                self.assertTrue(trajectories[0].label)
                self.assertIn(row["trajectory"][0]["action"], trajectories[0].task_trajectory)
            finally:
                runner.close()
            with self.assertRaisesRegex(ValueError, "only registered PDDL support"):
                experiment.verified_support_episode(None, {**config, "split": {"support": []}}, task, 0)

    def test_real_native_pddl_hook_selects_before_exposure(self):
        from causal_memory_control.interactive_envs import quiet_native_imports
        quiet_native_imports()
        from mas.memory.mas_memory.memory_base import MASMemoryBase

        observed = []

        class Memory(MASMemoryBase):
            def retrieve_memory(self, **kwargs):
                return self.apply_retrieval_gate(([], [], ["sample memory"]),
                    query_task=kwargs["query_task"], task_state=self.current_task_context.task_description)

        class Chat:
            def __init__(self, *args, **kwargs):
                self.calls = self.cache_hits = 0
            def __call__(self, messages, **kwargs):
                observed.extend(m.content for m in messages)
                self.calls += 1
                return "check valid actions"
            def close(self):
                pass

        tasks, _ = pddl_inventory(REPO)
        selected = next(r for r in tasks if r["id"] == "pddl:blockworld:problem1")
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
             mock.patch("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat", Chat), \
             mock.patch("mas.memory.mas_memory.GMemory.GMemory", Memory), \
             mock.patch("mas.utils.EmbeddingFunc", return_value=None):
            config = {"repo": str(REPO), "model": "mock", "endpoint": "http://invalid.test/v1", "max_steps": 1,
                "few_shots": 0, "successful_topk": 0, "insights_topk": 1, "temperature": .7, "embedding_model": "mock"}
            runner = NativeRunner(config, directory, Path(directory) / "unused")
            callback = mock.Mock(side_effect=lambda row: [row["candidates"][0]["memory_id"]])
            try:
                row = runner.run(selected, 2000, select_drops=callback)
                self.assertEqual(callback.call_count, 1)
                self.assertEqual(row["drop_ids"], [row["candidates"][0]["memory_id"]])
                self.assertNotIn("sample memory", "\n".join(observed))
                with self.assertRaisesRegex(ValueError, "unavailable memory"):
                    runner.run(selected, 2000, select_drops=lambda row: ["missing"])
            finally:
                runner.close()


if __name__ == "__main__":
    unittest.main()
