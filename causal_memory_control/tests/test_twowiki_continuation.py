"""Exercise a paused prefix, independent calibration and repeated evaluation offline."""
from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from causal_memory_control.experiments import run_2wiki_autogen_calibrated as cli
from causal_memory_control.interactive_data import digest, files_identity, save, sha
from causal_memory_control.interactive_envs import quiet_native_imports
from causal_memory_control.tests.test_autogen_retrained_st import ContextChat
from causal_memory_control.tests.test_dynamic_st_benchmark import FixedEmbedding, TinyEncoder, seed_library, spec
from causal_memory_control.tests.test_twowiki import example


class ContinuationTest(unittest.TestCase):
    def test_migrate_and_resume(self):
        quiet_native_imports()
        model = {"digest": "fixture"}
        with TemporaryDirectory() as folder, ExitStack() as stack:
            stack.enter_context(redirect_stderr(io.StringIO()))
            stack.enter_context(redirect_stdout(io.StringIO()))
            stack.enter_context(patch.dict(os.environ))
            for key, value in (("mas.utils.EmbeddingFunc", FixedEmbedding),
                ("mas.memory.mas_memory.GMemory.logging.FileHandler", lambda *a, **kw: logging.NullHandler()),
                ("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat", ContextChat),
                ("causal_memory_control.semantic_features.SentenceTransformerEmbedder", lambda *a, **kw: TinyEncoder())):
                stack.enter_context(patch(key, value))
            root = Path(folder).resolve()
            old, new = root / "old", root / "new"
            source = old / "dynamic/2wiki"
            collect = old / "training/autogen_retrained/2wiki/collect"
            data = old / "questions.json"
            save(data, [example(i) for i in range(13)])
            support = old / "seed/g-memory"
            seed_library(support)
            save(support / "insights.json", [{"rule": "Misleading fixture insight.", "score": 100,
                "positive_correlation_tasks": ["support marker"], "negative_correlation_tasks": []}])
            split = {"support": ["0"], "fit": list(map(str, range(1, 9))), "dev": ["9"], "test": ["10", "11", "12"]}
            benchmark = cli.native.benchmark
            code = benchmark.implementation_identity("2wiki")
            config = dict(spec("2wiki", data=data), split=split, gpu=None, order_seed=71, commit_every=4,
                          schema=benchmark.SCHEMA, source_memory=str(support), source_memory_sha256=files_identity(support),
                          source_sha256={str(data): sha(data)}, implementation_sha256={**code, "old": "fixture"},
                          ensemble_size=2, st_options={"hidden_sizes": [8], "epochs": 1, "beta": .01})
            config["host"]["insights_topk"] = 1
            manifest = source / "manifest.json"
            save(manifest, config)
            save(source / "model_identity.json", model)
            initial = benchmark.initial_memory(source, config, create=True)
            run = cli.native.registered_stream(config, manifest, initial, model)
            registered = {**cli.auto.configure(run), "method": "collect"}

            def worker(command, *args, **kwargs):
                path = Path(command[-1])
                if command[3] == cli.auto.__name__:
                    if old in path.parents and cli.auto.stream.read(path)["start"] == 4:
                        raise KeyboardInterrupt
                    return cli.auto.batch_worker(path)
                return cli.native.batch_worker(path)

            stack.enter_context(patch("causal_memory_control.interactive_progress.run_logged", side_effect=worker))
            identify = stack.enter_context(patch.object(cli.auto, "model_identity", return_value=model))
            stack.enter_context(patch.object(cli.native, "model_identity", return_value=model))
            with self.assertRaises(KeyboardInterrupt):
                cli.auto.run_measured(collect, registered, config["endpoint"], execute=True)
            save(collect / "evaluate/.pending-test/request.json", {"unfinished": True})
            prefix = collect / "evaluate/batch-000004/commit.json"
            stack.enter_context(patch.multiple(cli, SOURCE_SHA=sha(manifest), COLLECT_SHA=sha(collect / "manifest.json"),
                                               PREFIX_SHA=sha(prefix), PREFIX=4, CODE_DIGEST=digest(code)))
            args = ["--source", str(old), "--output", str(new)]
            originals = files_identity(old)
            identify.reset_mock()
            cli.main([*args, "--plan"])
            identify.assert_not_called()
            self.assertFalse(new.exists())
            with patch.object(cli, "CODE_DIGEST", "different"), self.assertRaisesRegex(ValueError, "code changed"):
                cli.main(args)
            report = cli.main(args)
            self.assertEqual(files_identity(old), originals)
            self.assertFalse((new / "collect/evaluate/.pending-test").exists())
            self.assertEqual(sha(new / "collect/evaluate/batch-000004/commit.json"), sha(prefix))
            self.assertEqual(report["st"]["rule"], "calibrated")
            self.assertEqual(set(report["datasets"]["2wiki"]), set(cli.POLICIES.split(",")))
            self.assertEqual(cli.auto.stream.read(new / "calibration.json")["policy_calibration"]["calibration_task_ids"], ["9"])
            table = new / "table/autogen/2wiki"
            memu = cli.auto.stream.read(table / "memu_in_host/evaluate/batch-000003/rows.json")
            ref = cli.auto.stream.read(table / "random_matched/manifest.json")["exposure_policy"]["reference"]
            self.assertEqual({k: v["drops"] for k, v in ref.items()}, {r["task_id"]: cli.table.drop_count(r) for r in memu})
            with patch("causal_memory_control.interactive_progress.run_logged", side_effect=AssertionError):
                self.assertEqual(cli.main(args), report)
            save(new / "collect/evaluate/batch-000004/rows.json", [])
            with self.assertRaisesRegex(ValueError, "invalid committed"):
                cli.main(args)
