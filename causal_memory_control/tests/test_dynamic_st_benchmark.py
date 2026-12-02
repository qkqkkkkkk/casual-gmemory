"""Exercise frozen replay, native updates, and resuming the paired stream."""

from contextlib import closing, redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat
from causal_memory_control import dynamic_st_stream as stream
from causal_memory_control import run_dynamic_st_benchmark as cli
from causal_memory_control.interactive_data import alf_inventory, save, sha
from causal_memory_control.tests.test_online_st_benchmark import FixedEmbedding
from causal_memory_control.tests.test_semantic_jev import TinyEncoder


class FixtureChat(SeededCachedChat):
    """Use the real constructor and cache setup, with local fake responses."""

    def __call__(self, messages, **kwargs):
        system = str(messages[0].content)
        if "Finish[SUPPORTS]" in system:
            return "Finish[SUPPORTS]"
        if "Finish[" in system:
            return "Finish[Paris]"
        return "look"


def spec(name, *, data=None, tasks=None):
    return {"dataset": name, "repo": str(cli.ROOT), "data": str(data) if data else None, "tasks": tasks or {},
        "model": "fixture", "endpoint": "http://localhost:1/v1", "embedding_model": "fixture",
        "semantic_model": "test-encoder", "semantic_revision": None, "semantic_chunk_tokens": 192,
        "host": {"graph_type": "Chain", "node_num": 1, "failed_topk": 0, "successful_topk": 1, "insights_topk": 0},
        "temperature": .7, "max_steps": 1, "few_shots": 0, "repeats": 2, "commit_every": 5,
        "train_device": "cpu", "train_seed": 23, "diagnostic_seed": 0, "evaluation_seed": 2000,
        "support_records": 1}


def seed_library(path):
    from mas.memory.mas_memory.GMemory import GMemory

    with closing(FixtureChat("fixture", path.parent / "support_responses.sqlite",
                             experiment_seed=10000, api_base="http://localhost:1/v1")) as client:
        memory = GMemory(namespace="g-memory", global_config={"working_dir": str(path.parent),
            "persist_dir": str(path), "read_only": False}, llm_model=client, embedding_func=FixedEmbedding(None))
        memory.init_task_context("support marker", "support marker initial state")
        memory.move_memory_state("remember this marker", "support feedback", reward=1.)
        memory.save_task_context(True)
    return memory


class DynamicBenchmarkTest(unittest.TestCase):
    def patches(self):
        from causal_memory_control.interactive_envs import quiet_native_imports
        quiet_native_imports()
        return (mock.patch("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat", FixtureChat),
                mock.patch("mas.utils.EmbeddingFunc", FixedEmbedding))

    def test_fever_commits_resumes_trains_and_pairs_evaluation(self):
        chat, embedding = self.patches()
        with tempfile.TemporaryDirectory() as directory, chat, embedding, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
             mock.patch("causal_memory_control.semantic_features.SentenceTransformerEmbedder",
                        side_effect=lambda *a, **kw: TinyEncoder()):
            root = Path(directory).resolve()
            data = root / "fever.jsonl"
            data.write_text("".join(json.dumps({"id": i, "claim": f"fact {i}", "label": "SUPPORTS"}) + "\n"
                                    for i in range(1, 13)))
            config = {**spec("fever", data=data), "split": {"support": ["0"],
                "fit": list(map(str, range(1, 9))), "dev": ["9", "10"], "test": ["11", "12"]}}
            save(root / "manifest.json", config)
            save(root / "model_identity.json", {"digest": "fixture"})
            initial = root / "initial/g-memory"
            support_dir = root / "seed/g-memory"
            support = seed_library(support_dir)
            stream.clone_memory(support_dir, initial)
            calls = []

            def worker(command, *_args, **_kwargs):
                calls.append(stream.read(command[-1])["endpoint"])
                stream.batch_worker(command[-1])
                if len(calls) == 2:
                    raise KeyboardInterrupt

            with mock.patch("causal_memory_control.interactive_progress.run_logged", side_effect=worker):
                with self.assertRaises(KeyboardInterrupt):
                    stream.stream(root, config, "collect", initial)
                self.assertTrue((root / "collect/batch-000005/commit.json").is_file())
                self.assertFalse((root / "collect/batch-000010").exists())
                first_commit = sha(root / "collect/batch-000005/commit.json")
                route = "http://localhost:2/v1"
                rows = stream.stream(root, config, "collect", initial, endpoint=route)
                self.assertEqual(len(rows), 10)
                self.assertEqual(calls, [config["endpoint"], config["endpoint"], route])
                self.assertEqual(sha(root / "collect/batch-000005/commit.json"), first_commit)
                self.assertEqual(stream.read(root / "collect/batch-000010/commit.json")["rollout_endpoint"], route)
                self.assertEqual([r["memory_records_before"] for r in rows], list(range(1, 11)))
                self.assertEqual(len(rows[0]["repeats"][0]["single_drop"]), 1)
                self.assertEqual(stream.label_coverage(rows, config)["fit"]["candidates"], 8)
                self.assertEqual(support.memory_size, 1)
                stream.train(root, config, rows)
                evaluated = stream.stream(root, config, "evaluate", initial, endpoint=route)
                self.assertEqual([r["task_id"] for r in evaluated], ["11", "12"])
                for arm in stream.ARMS:
                    self.assertEqual([r[arm]["memory_records_before"] for r in evaluated], [1, 2])
                result = stream.report(root, config, evaluated)
                self.assertEqual(result["metrics"]["Accuracy"]["delta_pp"], 0.)
                self.assertEqual(calls[-1], route)

    def test_old_manifest_resume_keeps_digest_and_rejects_different_model(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "manifest.json"
            original = {**spec("fever"), "implementation_sha256": {**cli.PRE_ENDPOINT_RESUME_SHA256,
                                                                  "unrelated.py": "unchanged"}}
            save(path, original)
            proposed = {**original, "implementation_sha256": {**dict.fromkeys(cli.PRE_ENDPOINT_RESUME_SHA256, "new"),
                                                               "unrelated.py": "unchanged"}}
            self.assertEqual(cli.registered_spec(path, proposed), original)
            with self.assertRaisesRegex(ValueError, "registered input/configuration changed"):
                cli.registered_spec(path, {**proposed, "endpoint": "http://localhost:2/v1"})
            with mock.patch.object(cli, "initial_memory"), mock.patch.object(stream, "stream") as rollout, \
                 mock.patch("causal_memory_control.interactive_runtime.model_identity", return_value={"digest": "different"}):
                save(root / "model_identity.json", {"digest": "original"})
                with self.assertRaisesRegex(ValueError, "different Ollama model"):
                    cli.dataset_job(path, "collect", "http://localhost:2/v1")
                rollout.assert_not_called()

    def test_hotpotqa_uses_answer_f1_and_alfworld_uses_explicit_success(self):
        chat, embedding = self.patches()
        with tempfile.TemporaryDirectory() as directory, chat, embedding, redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            data = root / "hotpotqa.json"
            save(data, [{"_id": "test", "question": "Which city?", "answer": "Paris",
                         "context": [["Page", ["Paris is a city."]]], "supporting_facts": [["Page", 0]]}])
            configs = [(spec("hotpotqa", data=data), "0")]
            if (cli.ROOT / "data/alfworld/json_2.1.1/train").is_dir():
                tasks, _ = alf_inventory(cli.ROOT)
                task = next(t for t in tasks if t["official_split"] == "train")
                configs.append((spec("alfworld", tasks={task["id"]: task}), task["id"]))
            with closing(FixtureChat("fixture", root / "responses.sqlite",
                                     experiment_seed=0, api_base="http://localhost:1/v1")) as client:
                client.branch_errors = 0
                for config, key in configs:
                    name = config["dataset"]
                    module, (task,) = stream.batch_tasks(config, [key])
                    memory = seed_library(root / name / "g-memory")
                    row = stream.collect_one(config, task, memory, client, module, root, stream.FixedGate().adapter)
                    self.assertEqual(row["metric"], "Answer F1" if name == "hotpotqa" else "Success")
                    self.assertEqual(len(row["q_drop"]), 1)
                    self.assertEqual(memory.memory_size, 2)

    def test_normalized_partitions_exclude_overlap_and_pilot_is_deterministic(self):
        args = cli.parse_args(["--output-dir", "unused", "--fit-tasks", "2", "--dev-tasks", "1"])
        source = cli.normalize_split({"support": [0], "fit": [1, 2, 3], "dev": [4, 5], "test": [6]})
        selected = cli.select_tasks(source, "fever", args)
        self.assertEqual(selected, cli.select_tasks(source, "fever", args))
        self.assertEqual(len(selected["fit"]), 2)
        self.assertEqual(len(selected["dev"]), 1)
        self.assertEqual(selected["test"], ["6"])
        with self.assertRaisesRegex(ValueError, "overlapping"):
            cli.normalize_split({**source, "test": [3]})

    def test_qa_plan_imports_actual_checkpoint_fit_dev_not_nominal_pool(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory).resolve()
            source, retest, output = (root / name for name in ("source", "retest", "output"))
            data, memory, checkpoint = source / "qa.jsonl", source / "memory", root / "checkpoint.json"
            save(data, {})
            save(source / "benchmark_manifest.json", {"experiments": {"fever": {"memory_dir": str(memory),
                "data": str(data), "training_claims": 4, "evaluation_count": 5}}})
            save(memory / "causal_snapshot_manifest.json", {"design_hash": "snapshot", "support_ids": [0],
                "evaluation_ids": [1, 2, 3, 4, 5], "source_md5": hashlib.md5(data.read_bytes()).hexdigest()})
            save(checkpoint, {"schema": "gmemory-team-exposure-gate-v1",
                "estimator": {"schema": "st-direct-utility-estimator-v1"},
                "feature_builder": {"encoder": {"model": "fixture"}},
                "training_metadata": {"fit_task_ids": [4, 2], "training_task_ids": [1, 2, 4],
                    "policy_calibration": {"calibration_task_ids": [1]},
                    "training_contexts": [{"snapshot_design_hash": "snapshot"}]}})
            save(retest / "fever/semantic_st/run_manifest.json", {"run": {"checkpoint": str(checkpoint),
                "checkpoint_sha256": sha(checkpoint), "evaluation_ids": [5], "model": "fixture",
                "endpoint": "http://127.0.0.1:1/v1", "temperature": .7, "embedding_model": "fixture",
                "graph_type": "Chain", "node_num": 3, "successful_topk": 2, "insights_topk": 2, "threshold": 0.}})
            plan = cli.main(["--stage", "plan", "--datasets", "fever", "--output-dir", str(output),
                "--qa-source", str(source), "--qa-retest", str(retest)])
            self.assertEqual(set(plan["fever"]["fit_task_order"]), {"2", "4"})
            self.assertEqual(plan["fever"]["dev_task_order"], ["1"])
            self.assertEqual(plan["fever"]["test_task_order"], ["5"])
            self.assertFalse(output.exists())
