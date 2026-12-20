"""Tests with no trained model, no GPU and no LLM service."""
import sqlite3
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import native_worker as worker
import run as q
from causal_memory_control.interactive_data import save


class Checks(unittest.TestCase):
    def test_isolated_backbone_and_roles(self):
        spec = {"model": "qwen2.5:7b", "host": {"use_projector": True}, "split": {"test": ["a"]}}
        src = dict(spec=spec, source_manifest_sha256="s", runner_sha256="h", fold=None, model_identity={})
        self.assertEqual(len(q.METHODS), 6)
        self.assertEqual(6 * sum(q.COUNTS.values()), 19446)
        for method in q.METHODS:
            run, records = q.configuration(src, [{"id": 1}], {}, {}, method, False)
            self.assertEqual(run["spec"]["model"], "Qwen/Qwen3-4B-Instruct-2507")
            self.assertEqual(run["spec"]["host"]["use_projector"], method == "g-memory")
            self.assertEqual(len(records), int(method != "chatdev"))
            self.assertEqual(run["spec"]["split"], spec["split"])
            self.assertEqual(run["mas_type"], "macnet")
        self.assertEqual(spec["model"], "qwen2.5:7b")
        self.assertTrue(spec["host"]["use_projector"])

    def test_seed_and_cache(self):
        client = object.__new__(worker.Chat)
        client.identity, client.experiment_seed = "fixture", 2000
        client.cache = sqlite3.connect(":memory:")
        self.addCleanup(client.cache.close)
        client.cache.execute("create table responses (key text primary key, answer text)")
        messages = [dict(role="user", content="What?")]
        with patch.object(client, "generate", return_value="Paris") as generate:
            for _ in range(2):
                self.assertEqual(client(messages, temperature=.7), "Paris")
            self.assertEqual((client.calls, client.cache_hits), (1, 1))
            seed = generate.call_args.args[1]
            client(messages, temperature=.1)
            client.experiment_seed = 2001
            client(messages, temperature=.7)
            self.assertNotEqual(seed, generate.call_args.args[1])
            self.assertEqual(generate.call_count, 3)

    def test_projection_required(self):
        spec = dict(dataset="pddl", evaluation_seed=2000, host={"use_projector": True},
                    split={"test": ["q"]}, tasks={"q": {"id": "q"}})
        job = {"ids": ["q"], "offset": 0}
        client = SimpleNamespace(failure=None, calls=0, cache_hits=0)
        memory = SimpleNamespace(current_task_context=SimpleNamespace(task_trajectory="trajectory"))
        def episode(*args, **kwargs):
            memory.retrievals.append([1, 0, 2])
            memory.projections.append(dict(role="solver", inputs=2, generated=3))
            return {"task_id": "q"}
        with patch.object(q.native, "episode", side_effect=episode):
            rows = worker.measure_gmemory({"spec": spec}, job, memory, client)
            self.assertEqual(rows[0]["projection"][0]["role"], "solver")
            spec["host"]["use_projector"] = False
            with self.assertRaises(ValueError):
                worker.measure_gmemory({"spec": spec}, job, memory, client)

    def test_partial_table_and_alignment(self):
        with TemporaryDirectory() as directory, patch.object(q, "OUTPUT", Path(directory)):
            root = Path(directory) / "formal/fever"
            stub = dict(model=q.MODEL, smoke=False, dataset="fever", n=1324, metrics_pct={"Accuracy": 0.})
            save(root/"voyager/summary.json", dict(stub, method="voyager", order_digest="a"))
            q.summary()
            self.assertEqual(len(q.read(q.OUTPUT/"comparison.json")["results"]), 1)
            save(root/"chatdev/summary.json", dict(stub, method="chatdev", order_digest="b"))
            with self.assertRaises(ValueError):
                q.summary()


if __name__ == "__main__":
    unittest.main()
