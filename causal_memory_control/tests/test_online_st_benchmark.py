"""Exercise real writable G-Memory and recover a pair of committed libraries."""

import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from causal_memory_control import run_online_st_benchmark as online
from causal_memory_control.runtime_gate import GMemoryExposureGate
from causal_memory_control.types import PotentialOutcomePrediction


class FixedEmbedding:
    def __init__(self, _):
        pass

    def embed_query(self, text):
        return [.8, .6, 0.] if "first fact" in text else [1., 0., 0.]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class FixedChat:
    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, messages, **kwargs):
        text = "\n".join(message.content for message in messages)
        if "second fact" in text and "marker for memory exposure" in text:
            return "Finish[REFUTES]"
        return "Finish[SUPPORTS]"

    def close(self):
        pass


class NegativePredictor:
    fitted = True

    def predict(self, _):
        return PotentialOutcomePrediction(.25, .75, -.5, "negative", .01, "test", True, 10)


def patched_worker(request):
    from causal_memory_control.interactive_envs import quiet_native_imports

    quiet_native_imports()
    with mock.patch("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat", FixedChat), \
         mock.patch("mas.utils.EmbeddingFunc", FixedEmbedding), \
         mock.patch("causal_memory_control.native_st_gate.load_semantic_st_gate") as load:
        load.return_value = GMemoryExposureGate(mode="learned", estimator=NegativePredictor(), max_drops=1)
        online.worker(Path(request))


class OnlineSTTest(unittest.TestCase):
    def test_independent_native_libraries_resume_from_a_single_committed_prefix(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            data = root / "fever.jsonl"
            facts = ["first fact and marker for memory exposure", "second fact", "third fact"]
            data.write_text("".join(json.dumps({"id": i, "claim": fact, "label": "SUPPORTS"}) + "\n"
                                    for i, fact in enumerate(facts)))
            tasks = [{"id": i, "group": i} for i in range(len(facts))]
            spec = {"dataset": "fever", "task_ids": [t["id"] for t in tasks], "initial_memory": "empty",
                    "data": str(data), "schema": online.SCHEMA, "checkpoint": "fixture", "encoder_identity": None,
                    "host": {"graph_type": "Chain", "node_num": 2, "failed_topk": 0, "use_critic": False},
                    "policy": {"rule": "calibrated"}, "embedding_model": "fixture", "model": "fixture",
                    "endpoint": "http://localhost:1/v1", "seed": 2000, "temperature": .7}
            calls = []

            def execute(command, *args, **kwargs):
                request = Path(command[-1])
                start = online.frozen.read(request)["start"]
                calls.append(start)
                code = ("import sys; from causal_memory_control.tests.test_online_st_benchmark "
                        "import patched_worker; patched_worker(sys.argv[1])")
                process = subprocess.run([sys.executable, "-c", code, str(request)], capture_output=True, text=True)
                self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
                if calls == [0, 1]:
                    raise KeyboardInterrupt

            output = root / "stream"
            with mock.patch("causal_memory_control.interactive_progress.run_logged", side_effect=execute):
                with self.assertRaises(KeyboardInterrupt):
                    online.run_stream(output, tasks, spec, 1)
                current, batches = online.stream_state(output, tasks, spec)
                self.assertEqual([r["task_id"] for r in current], [0])
                self.assertEqual(len(batches), 1)
                completed = online.run_stream(output, tasks, spec, 1)
                self.assertEqual(completed, online.run_stream(output, tasks, spec, 1))
            self.assertEqual(calls, [0, 1, 1, 2])
            rows, batches = completed
            self.assertEqual(rows[1]["always_use"]["outcome"]["Accuracy"], 0.)
            self.assertEqual(rows[1]["semantic_st"]["outcome"]["Accuracy"], 1.)
            for arm in online.ARMS:
                self.assertEqual([row[arm]["memory_records_before"] for row in rows], [0, 1, 2])
                self.assertEqual(rows[-1][arm]["memory_records_after"], 3)
                self.assertFalse((batches[0] / arm / "g-memory").exists())
                self.assertTrue((batches[-1] / arm / "g-memory/chroma.sqlite3").exists())
            result = online.build_report(SimpleNamespace(dataset="fever", initial_memory="empty"),
                                         [(output, tasks, spec, completed)])
            self.assertEqual(result["metrics"]["Accuracy"]["delta"], 1 / 3)
            self.assertGreater(result["different_retrieval_tasks"], 0)
