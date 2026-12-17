"""Exercise AutoGen fit/dev labels, independent deployment, and the dynamic Oracle."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from causal_memory_control.experiments import run_autogen_retrained_st as cli
from causal_memory_control.experiments import run_exposure_policies as exposures
from causal_memory_control.experiments import gate_scoring
from causal_memory_control.interactive_data import digest, files_identity, save, sha
from causal_memory_control.interactive_envs import quiet_native_imports
from causal_memory_control.run_pddl_dynamic_st import SCHEMA
from causal_memory_control.tests.test_dynamic_st_benchmark import FixtureChat, seed_library, spec
from causal_memory_control.tests.test_native_gmemory_dynamic import FixtureEpisode
from causal_memory_control.tests.test_online_st_benchmark import FixedEmbedding
from causal_memory_control.tests.test_semantic_jev import TinyEncoder


class ScoredEpisode(FixtureEpisode):
    def step(self, action):
        self.steps += 1
        self.won = action == "good"
        return "fixture observation", float(self.won), True

    def result(self):
        return {**super().result(), "progress": 1. if self.won else .25}


class ContextChat(FixtureChat):
    def __call__(self, messages, **kwargs):
        if isinstance(messages[0], dict):
            if "Assess the target memory" in messages[0]["content"]:
                target = json.loads(messages[1]["content"])["target_memory"]["text"]
                return "DROP" if "Misleading fixture insight" in target else "KEEP"
            return "proposed fixture response"
        system, user = [message.content for message in messages[:2]]
        if "personalized insights tailored" in system:
            return "1. Use the task state carefully."
        if "You are a smart agent designed to solve problems" in system:
            harmful = "Misleading fixture insight." in user
            if "Finish[SUPPORTS]" in system:
                return "Finish[REFUTES]" if harmful else "Finish[SUPPORTS]"
            if "Finish[" in system:
                return "Finish[Lyon]" if harmful else "Finish[Paris]"
            return "bad" if harmful else "good"
        return super().__call__(messages, **kwargs)


def fixture_ab(messages):
    context = json.loads(messages[1]["content"])["retrieved_memories"]
    return -1. if any("Misleading fixture insight" in c["text"] for c in context) else 1.


class AutoGenRetrainingTest(unittest.TestCase):
    def test_four_datasets_recollect_train_and_resume_oracle(self):
        quiet_native_imports()
        model = {"digest": "fixture"}
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                mock.patch.dict(os.environ), \
                mock.patch("mas.memory.mas_memory.GMemory.logging.FileHandler", side_effect=lambda *a, **kw: logging.NullHandler()), \
                mock.patch("causal_memory_control.interactive_envs.Episode", ScoredEpisode), \
                mock.patch("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat", ContextChat), \
                mock.patch.object(gate_scoring, "judge", side_effect=lambda client, prompt: client(prompt)), \
                mock.patch.object(gate_scoring, "resolve_model", return_value={"sha256": "fixture"}), \
                mock.patch.object(gate_scoring, "ABScorer", return_value=fixture_ab), \
                mock.patch("mas.utils.EmbeddingFunc", FixedEmbedding), \
                mock.patch("causal_memory_control.semantic_features.SentenceTransformerEmbedder", side_effect=lambda *a, **kw: TinyEncoder()), \
                mock.patch.object(cli, "model_identity", return_value=model) as identify, \
                mock.patch.object(cli.native, "model_identity", return_value=model):
            root = Path(directory).resolve()
            dynamic, pddl, output = (root / name for name in ("qa", "pddl", "results"))
            support = root / "seed/g-memory"
            seed_library(support)
            save(support / "insights.json", [{"rule": "Misleading fixture insight.", "score": 100,
                "positive_correlation_tasks": ["support marker"], "negative_correlation_tasks": []}])

            split = {"support": ["0"], "fit": list(map(str, range(1, 9))), "dev": ["9"], "test": ["10", "11", "12"]}
            for name in cli.native.METRICS:
                data = None
                if name in ("hotpotqa","2wiki"):
                    data = root / f"{name}.json"
                    save(data, [{"_id": str(i), "question": f"Which city {i}?", "answer": "Paris",
                                 "context": [["Page", ["Paris is a city."]]], "supporting_facts": [["Page", 0]]}
                                for i in range(13)])
                elif name == "fever":
                    data = root / "fever.jsonl"
                    data.write_text("".join(json.dumps({"id": i, "claim": f"fact {i}", "label": "SUPPORTS"}) + "\n"
                                            for i in range(13)))
                tasks = {i: {"id": i, "dataset": name, "files": {},
                             "config": {"game_name": "gripper"} if name == "pddl" else {"task_type": "put"}}
                         for i in split["fit"] + split["dev"] + split["test"]} if data is None else {}
                config = {**spec(name, data=data, tasks=tasks), "split": split, "gpu": None, "order_seed": 71,
                          "ensemble_size": 2, "st_options": {"hidden_sizes": [8], "epochs": 1, "beta": .01}}
                config["host"]["insights_topk"] = 1
                if name == "pddl":
                    source = pddl / "fold_00"
                    config.update(fold=0, output_dir=str(source), order=split, tasks=list(tasks.values()),
                                  code_sha256={}, source_sha256={}, successful_topk=1, insights_topk=1)
                    save(source / "manifest.json", config)
                    save(source / "initial_memory.json", {"config_digest": digest(config), "memory_dir": str(support),
                        "support_ids": split["support"], "files_sha256": files_identity(support)})
                    save(pddl / "experiment_manifest.json", {"schema": SCHEMA, "options": {"output_dir": str(pddl)},
                         "configs": [config], "model_identity": model})
                else:
                    source = dynamic / name
                    config.update(schema=cli.native.benchmark.SCHEMA, source_memory=str(support),
                        source_memory_sha256=files_identity(support), source_sha256={str(data): sha(data)} if data else {},
                        implementation_sha256=cli.native.benchmark.implementation_identity(name))
                    save(source / "manifest.json", config)
                    save(source / "model_identity.json", model)
                    cli.native.benchmark.initial_memory(source, config, create=True)

            originals = {p: files_identity(p) for p in (dynamic, pddl, support)}
            args = ["--datasets", ",".join(cli.native.METRICS), "--dynamic-source", str(dynamic), "--pddl-source", str(pddl), "--output-dir", str(output),
                    "--repeats", "1", "--commit-every", "2"]
            planned = cli.main([*args, "--stage", "plan"])
            self.assertEqual(planned["pddl"]["tasks"], {"fit": 8, "dev": 1, "test": 3})
            self.assertFalse(output.exists())
            identify.assert_not_called()

            interrupted = False

            def worker(command, *_args, **_kw):
                nonlocal interrupted
                request = cli.stream.read(command[-1])
                config = cli.stream.read(request["manifest"])
                if command[3] != cli.__spec__.name:
                    return cli.native.batch_worker(Path(command[-1]))
                if config["method"] == "oracle" and request["start"] == 2 and not interrupted:
                    interrupted = True
                    raise KeyboardInterrupt
                return cli.batch_worker(Path(command[-1]))

            fold = output / "autogen_retrained/pddl/fold_00"
            commit = fold / "oracle/evaluate/batch-000002/commit.json"
            with mock.patch("causal_memory_control.interactive_progress.run_logged", side_effect=worker):
                with self.assertRaises(KeyboardInterrupt):
                    cli.main(args)
                first_commit = sha(commit)
                result = cli.main(args)
            self.assertEqual(sha(commit), first_commit)
            for name, summary in result.items():
                self.assertEqual(summary["st_training_mas_type"], "autogen")
                self.assertEqual(set(summary["policies"]), set(cli.POLICIES))
                self.assertEqual(summary["test_task_order"], split["test"])
                self.assertEqual(summary["policies"]["oracle"]["tasks_with_drop"], 3)
                metric = cli.native.METRICS[name][0]
                self.assertEqual(summary["policies"]["oracle"]["metrics"][metric], 1.)
                self.assertLess(summary["policies"]["always_use"]["metrics"][metric], 1.)
            action_rows = cli.stream.read(fold / "oracle/evaluate/batch-000002/rows.json")
            self.assertTrue(all(len(row["actions"]) == 4 and len(row["drop_ids"]) == 1 for row in action_rows))
            labels = cli.stream.read(fold / "collect/evaluate/batch-000002/rows.json")
            self.assertTrue(any(value < 0 for row in labels for value in row["team_utility"]))
            self.assertEqual(cli.main([*args, "--stage", "report"]), result)
            self.assertEqual({p: files_identity(p) for p in originals}, originals)

            table_root = root / "table"
            earlier_results = files_identity(output)
            table_args = ["--datasets", ",".join(cli.native.METRICS), "--mas-type", "autogen", "--dynamic-source", str(dynamic), "--pddl-source", str(pddl),
                          "--output-dir", str(table_root), "--autogen-retrained-output", str(output),
                          "--policies", "always_use,always_drop,random_matched,relevance_gate,llm_judge_gate,"
                          "generator_influence_gate,role_projection,memu_in_host,oracle"]
            with mock.patch("causal_memory_control.interactive_progress.run_logged", side_effect=worker):
                self.assertEqual(exposures.main([*table_args, "--stage", "plan"])["datasets"]["pddl"]["tasks"], 3)
                self.assertFalse(table_root.exists())
                checks = exposures.main([*table_args, "--stage", "smoke", "--datasets", "fever,hotpotqa",
                                         "--policies", "llm_judge_gate,generator_influence_gate"])
                self.assertEqual(len(checks), 4)
                self.assertTrue(all(check["task"] == split["test"][0] for check in checks))
                self.assertFalse((table_root / "autogen/exposure_results.json").exists())
                self.assertFalse((table_root / "autogen/fever").exists())
                table = exposures.main(table_args)
            self.assertEqual(table, exposures.main([*table_args, "--stage", "report"]))
            self.assertEqual(files_identity(output), earlier_results)
            self.assertEqual(table["oracle_skipped"], {})
            for name, policies in table["datasets"].items():
                self.assertEqual(policies["always_drop"]["keep_pct"], 0.)
                self.assertEqual(policies["oracle"]["keep_pct"], 50.)
                self.assertEqual(policies["role_projection"]["keep_pct"], 100.)
                self.assertEqual(policies["random_matched"]["requested_drops"], policies["random_matched"]["actual_drops"])
                primary = cli.native.METRICS[name][0]
                self.assertEqual(policies["memu_in_host"]["metrics_pct"][primary],
                                 100 * result[name]["policies"]["dynamic_st"]["metrics"][primary])
                self.assertEqual(policies["generator_influence_gate"]["metrics_pct"][primary], 100.)
                self.assertEqual(policies["llm_judge_gate"]["metrics_pct"][primary], 100.)
            with mock.patch("causal_memory_control.interactive_progress.run_logged") as launch:
                missing = exposures.main(["--mas-type", "macnet", "--datasets", "fever", "--policies", "oracle",
                    "--output-dir", str(table_root), "--dynamic-source", str(dynamic), "--pddl-source", str(pddl)])
                launch.assert_not_called()
            self.assertIn("fever", missing["oracle_skipped"])
