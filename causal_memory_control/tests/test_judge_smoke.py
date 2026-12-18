"""Offline checks for the two-host Judge smoke script and registered streams."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import logging
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest import mock

from causal_memory_control.experiments import judge_smoke, run_exposure_policies as cli
from causal_memory_control.interactive_data import files_identity, save, sha
from causal_memory_control.interactive_envs import quiet_native_imports
from causal_memory_control.tests.test_dynamic_st_benchmark import FixtureChat, seed_library, spec
from causal_memory_control.tests.test_online_st_benchmark import FixedEmbedding


class JudgeSmokeTest(unittest.TestCase):
    def test_script_order_and_failure(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            script = root / "scripts/smoke_exposure_gates.sh"
            script.parent.mkdir()
            shutil.copy(cli.native.benchmark.ROOT / "scripts" / script.name, script)
            fake = root / "python"
            fake.write_text('#!/bin/bash\necho "$@"\n[[ "$*" != *"$FAIL_PAIR"* ]]\n')
            fake.chmod(0o755)
            for options, fail, datasets in [
                ([], "none", ["fever", "hotpotqa"]),
                (["--with-2wiki"], "none", ["fever", "hotpotqa", "2wiki"]),
                (["--with-2wiki"], "macnet --datasets fever", ["fever", "hotpotqa"]),
            ]:
                env = dict(os.environ, PATH=f"{root}:{os.environ['PATH']}", FAIL_PAIR=fail,
                           GATE_ENDPOINT="http://localhost:1/v1", GATE_QA_SOURCE="/qa", GATE_2WIKI_SOURCE="/wiki")
                run = subprocess.run(["bash", str(script), *options], env=env, text=True, capture_output=True)
                self.assertEqual(run.returncode, int(fail != "none"), run.stderr)
                calls = [line for line in run.stdout.splitlines() if line.startswith("-u -m ")]
                pairs = [(host, dataset) for dataset in datasets for host in ("macnet", "autogen")]
                self.assertEqual(len(calls), len(pairs))
                for call, (host, dataset) in zip(calls, pairs, strict=True):
                    self.assertIn(f"--stage smoke --mas-type {host} --datasets {dataset} --policies llm_judge_gate", call)
                    self.assertIn("--dynamic-source " + ("/wiki " if dataset == "2wiki" else "/qa "), call)
                    self.assertIn("--endpoint http://localhost:1/v1", call)

    def test_bad_delivery_fails(self):
        row = {"decisions": [{"memory_id": "m", "reason": "llm_judge_gate", "action": "DROP"}],
               "task_id": "t", "exposures": {"scheduled": 2, "delivered": 2}}
        with self.assertRaisesRegex(ValueError, "disagree"):
            judge_smoke.verify_decisions(row, "autogen", {"dataset": "fever"})

    def test_both_hosts_use_structured_judge_and_separate_snapshots(self):
        quiet_native_imports()
        model = {"digest": "fixture"}

        def decide(**payload):
            self.assertEqual(payload["response_format"]["type"], "json_schema")
            target = json.loads(payload["messages"][1]["content"])["target_memory"]
            answer = "DROP" if target["kind"] == "insight" else "KEEP"
            message = SimpleNamespace(content=json.dumps({"decision": answer}))
            return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        class OfflineChat(FixtureChat):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.client.chat.completions.create = decide

        def worker(cmd, *args, **kwargs):
            cli.native.batch_worker(Path(cmd[-1]))

        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()), \
                mock.patch.dict(os.environ), mock.patch("mas.utils.EmbeddingFunc", FixedEmbedding), \
                mock.patch("mas.memory.mas_memory.GMemory.logging.FileHandler", return_value=logging.NullHandler()), \
                mock.patch("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat", OfflineChat), \
                mock.patch("causal_memory_control.interactive_progress.run_logged", side_effect=worker), \
                mock.patch.object(cli.native, "model_identity", return_value=model):
            root = Path(folder).resolve()
            source, output, support = root / "qa", root / "results", root / "seed/g-memory"
            seed_library(support)
            save(support / "insights.json", [{"rule": "Fixture insight.", "score": 100,
                "positive_correlation_tasks": ["support marker"], "negative_correlation_tasks": []}])
            datasets = ("fever", "hotpotqa", "2wiki")
            for name in datasets:
                data = source / name / "questions.json"
                data.parent.mkdir(parents=True)
                if name == "fever":
                    data.write_text('{"id": 1, "claim": "fixture claim", "label": "SUPPORTS"}\n')
                else:
                    save(data, [{"_id": str(i), "question": f"City {i}?", "answer": "Paris",
                                 "context": [["Page", ["Paris."]]], "supporting_facts": [["Page", 0]]}
                                for i in range(2)])
                code = cli.native.benchmark.implementation_identity(name)
                if name == "2wiki":
                    for key, (old, new) in judge_smoke.LEGACY_2WIKI.items():
                        self.assertEqual(code[key], new)
                        code[key] = old
                    with self.assertRaisesRegex(ValueError, "unverified"):
                        judge_smoke.verify_2wiki_source(code, cli.native.benchmark.implementation_identity(name)
                                                       | {"unknown.py": "unexpected"})
                config = dict(spec(name, data=data), split={"test": ["1", "2"]}, gpu=None, order_seed=71,
                              schema=cli.native.benchmark.SCHEMA, source_memory=str(support),
                              source_memory_sha256=files_identity(support), source_sha256={str(data): sha(data)},
                              implementation_sha256=code)
                config["host"]["insights_topk"] = 1
                save(data.parent / "manifest.json", config)
                save(data.parent / "model_identity.json", model)
                cli.native.benchmark.initial_memory(data.parent, config, create=True)

            original = files_identity(source)
            args = ["--dynamic-source", str(source), "--output-dir", str(output), "--policies", "llm_judge_gate"]
            for host in ("macnet", "autogen"):
                checks = cli.main([*args, "--stage", "smoke", "--datasets", ",".join(datasets), "--mas-type", host])
                self.assertEqual([c["dataset"] for c in checks], list(datasets))
                for check in checks:
                    self.assertEqual((check["mas_type"], check["task"]), (host, "1"))
                    self.assertEqual(check["decisions"], ["KEEP", "DROP"])
                self.assertFalse((output / host / "exposure_results.json").exists())
            with self.assertRaisesRegex(ValueError, "registered input"):
                cli.main([*args, "--stage", "evaluate", "--datasets", "2wiki", "--mas-type", "autogen"])
            self.assertEqual(files_identity(source), original)
