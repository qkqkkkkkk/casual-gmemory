"""Reevaluate a completed dynamic stream with either zero-threshold rule."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import replace
import io
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from causal_memory_control import dynamic_st_stream as stream
from causal_memory_control import reevaluate_dynamic_st as cli
from causal_memory_control.interactive_data import digest, files_identity, save, sha
from causal_memory_control.interactive_envs import quiet_native_imports
from causal_memory_control.tests.test_dynamic_st_benchmark import FixtureChat, seed_library, spec
from causal_memory_control.tests.test_online_st_benchmark import FixedEmbedding
from causal_memory_control.tests.test_semantic_jev import TinyEncoder
from causal_memory_control.types import PotentialOutcomePrediction


class DynamicSTReevaluationTest(unittest.TestCase):
    def test_hotpotqa_reuses_always_use_and_resumes_unlimited_drops(self):
        quiet_native_imports()
        with TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                mock.patch.dict(os.environ), \
                mock.patch("mas.memory.mas_memory.GMemory.logging.FileHandler",
                           side_effect=lambda *a, **kw: logging.NullHandler()), \
                mock.patch("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat", FixtureChat), \
                mock.patch("mas.utils.EmbeddingFunc", FixedEmbedding), \
                mock.patch("causal_memory_control.semantic_features.SentenceTransformerEmbedder",
                           side_effect=lambda *a, **kw: TinyEncoder()):
            root = Path(directory).resolve()
            source, output = root / "original", root / "positive"
            data = root / "hotpotqa.json"
            save(data, [{"_id": str(i), "question": f"Which city {i}?", "answer": "Paris",
                         "context": [["Page", ["Paris is a city."]]], "supporting_facts": [["Page", 0]]}
                        for i in range(14)])
            support = source / "seed/g-memory"
            seed_library(support)
            config = {**spec("hotpotqa", data=data), "schema": cli.original.SCHEMA, "gpu": None, "order_seed": 71,
                      "split": {"support": ["0"], "fit": list(map(str, range(1, 9))),
                                "dev": ["9", "10"], "test": ["13", "11", "12"]},
                      "source_memory": str(support), "source_memory_sha256": files_identity(support),
                      "source_sha256": {str(data): sha(data)}, "commit_every": 2,
                      "implementation_sha256": cli.original.implementation_identity("hotpotqa")}
            config["host"]["successful_topk"] = 2
            save(source / "manifest.json", config)
            model = {"digest": "fixture"}
            save(source / "model_identity.json", model)
            initial = cli.original.initial_memory(source, config, create=True)
            endpoint = "http://localhost:2/v1"
            with mock.patch("causal_memory_control.interactive_progress.run_logged",
                            side_effect=lambda command, *a, **kw: stream.batch_worker(command[-1])):
                stream.train(source, config, stream.stream(source, config, "collect", initial))
                original_rows = stream.stream(source, config, "evaluate", initial, endpoint=endpoint)
            original_result = stream.report(source, config, original_rows)
            original_files = files_identity(source)
            self.assertEqual(original_result["policy_calibration"]["policy"], "always_keep")
            args = ["--source-dir", str(source), "--output-dir", str(output)]
            with mock.patch("causal_memory_control.interactive_runtime.model_identity", return_value=model) as identify:
                plan = cli.main([*args, "--stage", "plan"])
                identify.assert_not_called()
                self.assertEqual(plan["rule"], "positive_unlimited")
                self.assertEqual(plan["endpoint"], endpoint)
                self.assertEqual(plan["new_team_episodes_at_most"], 3)
                self.assertFalse(output.exists())
                _, _, _, legacy_identity, _ = cli.prepare(source, output)
                save(output / "manifest.json", {**legacy_identity, "runner_sha256": cli.LEGACY_RUNNER_SHA256})

                calls = []

                def worker(command, *a, **kw):
                    request = Path(command[-1])
                    calls.append(stream.read(request)["ids"])
                    self.assertFalse((request.parent / "always_use").exists())
                    cli.batch_worker(request)
                    if len(calls) == 2:
                        raise KeyboardInterrupt

                zero = PotentialOutcomePrediction(.5, .5, 0., "neutral", .1, "bootstrap_semantic_st_direct_u", True, 8)
                with mock.patch("causal_memory_control.interactive_progress.run_logged", side_effect=worker), \
                        mock.patch("causal_memory_control.st_estimator.STUtilityEstimator.predict", return_value=zero):
                    with self.assertRaises(KeyboardInterrupt):
                        cli.main(args)
                    committed = output / "evaluate/batch-000002/commit.json"
                    first = sha(committed)
                    self.assertFalse((output / "evaluate/batch-000003").exists())
                    result = cli.main(args)

                self.assertEqual(calls, [["13", "11"], ["12"], ["12"]])
                self.assertEqual(sha(committed), first)
                self.assertEqual(result["test_task_order"], config["split"]["test"])
                self.assertEqual(result["tasks_with_drop"], 3)
                self.assertEqual(result["max_drops_per_task"], 2)
                self.assertEqual(result["total_drops"], 5)
                for metric in ("Answer F1", "Answer EM"):
                    self.assertEqual(result["metrics"][metric]["always_use"], original_result["metrics"][metric]["always_use"])
                self.assertEqual(result, cli.main([*args, "--stage", "report"]))
                self.assertEqual(identify.call_args_list, [mock.call(endpoint, config["model"])] * 2)

                # The strict rule keeps zero and positive predictions, but can drop
                # multiple negative candidates from the same task.
                negative = root / "negative"
                negative_args = ["--source-dir", str(source), "--output-dir", str(negative),
                                 "--deletion-rule", "negative_unlimited"]
                predictions = iter([0., .5, -.5, -.2, -.1])
                with mock.patch("causal_memory_control.interactive_progress.run_logged",
                                side_effect=lambda command, *a, **kw: cli.batch_worker(Path(command[-1]))), \
                        mock.patch("causal_memory_control.st_estimator.STUtilityEstimator.predict",
                                   side_effect=lambda _: replace(zero, utility=next(predictions))):
                    strict = cli.main(negative_args)
                self.assertEqual(strict["policy"]["drop_condition"], "predicted_U < 0")
                self.assertEqual(strict["policy"]["keep_condition"], "predicted_U >= 0")
                self.assertEqual(strict["test_task_order"], config["split"]["test"])
                self.assertEqual(strict["tasks_with_drop"], 2)
                self.assertEqual(strict["max_drops_per_task"], 2)
                self.assertEqual(strict["total_drops"], 3)
                self.assertEqual(strict["metrics"], result["metrics"])
                self.assertEqual(strict, cli.main([*negative_args, "--stage", "report"]))
                with self.assertRaisesRegex(ValueError, "registered input/configuration changed"):
                    cli.main([*args, "--deletion-rule", "negative_unlimited", "--stage", "report"])

            saved_manifest = stream.read(output / "manifest.json")
            self.assertEqual(saved_manifest["runner_sha256"], cli.LEGACY_RUNNER_SHA256)
            self.assertEqual(stream.read(committed)["identity"], digest(saved_manifest))
            rows = stream.read(output / "evaluate/batch-000003/rows.json")
            self.assertEqual(rows[0]["memory_records_after"], 4)
            self.assertEqual(files_identity(source), original_files)


if __name__ == "__main__":
    unittest.main()
