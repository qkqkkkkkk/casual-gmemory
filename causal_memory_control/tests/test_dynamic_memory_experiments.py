"""Guard independent writes, snapshot isolation, and offline log reuse."""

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

from causal_memory_control import online_memory_audit as audit
from causal_memory_control import run_dynamic_memory_experiments as followup
from causal_memory_control.interactive_data import digest, files_identity, save
from causal_memory_control.runtime_gate import GMemoryExposureGate
from causal_memory_control.tests.test_online_st_benchmark import FixedChat, FixedEmbedding, NegativePredictor
from causal_memory_control.types import MemoryCandidate


def patched_worker(path):
    from causal_memory_control.interactive_envs import quiet_native_imports

    quiet_native_imports()
    spec = followup.online.frozen.read(Path(path))["spec"]

    class FixtureGate(GMemoryExposureGate):
        def begin_task(self, task_id, task_config):
            super().begin_task(task_id, task_config)
            self.max_drops = 0 if spec["experiment"] == "snapshots" and task_id == 2 else 1

    with mock.patch("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat", FixedChat), \
         mock.patch("mas.utils.EmbeddingFunc", FixedEmbedding), \
         mock.patch("causal_memory_control.native_st_gate.load_semantic_st_gate") as load:
        load.return_value = FixtureGate(mode="learned", estimator=NegativePredictor(), max_drops=1)
        followup.worker(Path(path))


class DynamicMemoryExperimentsTest(unittest.TestCase):
    def fixture(self, root, experiment):
        data = root / "fever.jsonl"
        claims = ["first fact and marker for memory exposure", "second fact", "third fact"]
        data.write_text("".join(json.dumps({"id": i, "claim": claim, "label": "SUPPORTS"}) + "\n"
                                for i, claim in enumerate(claims)), encoding="utf-8")
        tasks = [{"id": i, "group": i} for i in range(len(claims))]
        spec = {"dataset": "fever", "task_ids": [t["id"] for t in tasks], "initial_memory": "empty",
                "stream": "stream", "experiment": experiment, "random_seed": 71, "repeats": 2,
                "exploration_candidates": 1, "data": str(data), "schema": followup.SCHEMA,
                "checkpoint": "fixture", "encoder_identity": None,
                "host": {"graph_type": "Chain", "node_num": 2, "failed_topk": 0, "use_critic": False},
                "policy": {"rule": "calibrated"}, "embedding_model": "fixture", "model": "fixture",
                "endpoint": "http://localhost:1/v1", "seed": 2000, "temperature": .7}
        return tasks, spec

    def run_stream(self, root, tasks, spec):
        def execute(command, *args, **kwargs):
            code = ("import sys; from causal_memory_control.tests.test_dynamic_memory_experiments "
                    "import patched_worker; patched_worker(sys.argv[1])")
            result = subprocess.run([sys.executable, "-c", code, command[-1]], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

        with mock.patch("causal_memory_control.interactive_progress.run_logged", side_effect=execute):
            rows = followup.run_stream(root, tasks, spec, 2)
            self.assertEqual(rows, followup.run_stream(root, tasks, spec, 2))
        return followup.read_stream(root, spec)

    def test_split_safe_snapshot_and_single_candidate_labels(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            tasks, spec = self.fixture(root, "snapshots")
            rows, chunks = self.run_stream(root / "stream", tasks, spec)
            self.assertEqual(rows[1]["repeats"][0]["always_use"]["Accuracy"], 0)
            self.assertEqual(rows[1]["repeats"][0]["semantic_st"]["Accuracy"], 1)
            self.assertEqual(rows[1]["repeats"][0]["random_matched"]["Accuracy"], 1)
            self.assertEqual(len(rows[1]["st_drop_ids"]), 1)
            self.assertEqual(rows[2]["st_drop_ids"], [])
            self.assertTrue(rows[2]["exploration_ids"])
            self.assertEqual([row["memory_records_after"] for row in rows], [1, 2, 3])
            self.assertTrue((chunks[-1] / "always_use/g-memory/chroma.sqlite3").exists())
            self.assertFalse((chunks[-1] / "semantic_st").exists())
            _, labels = followup.snapshot_report("fever", rows, list(range(3)))
            item = next(r for r in labels if r["task_id"] == 1)
            self.assertEqual(item["team_utility"], -1)
            self.assertEqual(item["repeats"], 2)

    def test_independent_baselines_and_log_only_audit(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            tasks, spec = self.fixture(root, "baselines")
            online_root = root / "online"
            rows, batches = self.run_stream(online_root / "stream", tasks, spec)
            for arm in followup.BASELINES:
                self.assertEqual([row[arm]["memory_records_after"] for row in rows], [1, 2, 3])
                self.assertTrue((batches[-1] / arm / "g-memory/chroma.sqlite3").exists())
            self.assertEqual(rows[1]["always_use"]["outcome"]["Accuracy"], 0)
            self.assertEqual(rows[1]["semantic_st"]["outcome"]["Accuracy"], 1)
            self.assertEqual(rows[1]["random_matched"]["requested_drop_budget"], {"trajectory": 1})
            support = batches[-1] / "semantic_st/g-memory"
            ids, status = audit.support_ids({"initial_memory": "support", "memory_dir": str(support),
                                             "initial_library_sha256": files_identity(support)})
            self.assertEqual(status, "verified_initial_support_content_ids")
            self.assertIn(rows[1]["semantic_st"]["decisions"][0]["memory_id"], ids)
            save(online_root / "manifest.json", {"dataset": "fever", "schema": followup.SCHEMA,
                                                  "experiment": "baselines", "streams": {"stream": spec}})
            static_log = root / "static.jsonl"
            static_log.write_text("".join(json.dumps(row["semantic_st"]) + "\n" for row in rows), encoding="utf-8")
            result = audit.main(["--dataset", "fever", "--online-dir", str(online_root),
                                 "--static-log", str(static_log), "--output-dir", str(root / "audit")])
            self.assertEqual(result["matched_static_tasks"], 3)
            self.assertEqual(result["online_effects"]["Accuracy"]["improved"], 1)

    def test_matched_budget_respects_type_and_shortfall(self):
        candidates = [MemoryCandidate("traj", "trajectory", ""), MemoryCandidate("insight", "insight", "")]
        selected = followup.select_matched(candidates, {"trajectory": 2, "insight": 0},
                                           rng=followup.stable_rng(42))
        self.assertEqual(selected, ("traj",))

    def test_development_pool_excludes_all_bound_ids_and_duplicate_claims(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            data = root / "fever.jsonl"
            claims = ["Support", "Fit", "Old dev", "Test", " test ", "Fresh dev"]
            data.write_text("".join(json.dumps({"id": i, "claim": claim, "label": "SUPPORTS"}) + "\n"
                                    for i, claim in enumerate(claims)), encoding="utf-8")
            checkpoint = root / "checkpoint.json"
            save(checkpoint, {"schema": "gmemory-team-exposure-gate-v1",
                "estimator": {"schema": "st-direct-utility-estimator-v1"},
                "training_metadata": {"training_task_ids": [1, 2]}})
            save(root / "causal_snapshot_manifest.json", {"support_ids": [0], "evaluation_ids": [1, 2, 3, 4, 5]})
            args = SimpleNamespace(dataset="fever", development_seed=7, development_count=1, development_data=None)
            spec = {"data": str(data), "memory_dir": str(root), "task_ids": [3], "checkpoint": str(checkpoint)}
            self.assertEqual(followup.development_tasks(args, spec), [{"id": 5, "group": 5}])

    def test_legacy_pddl_audit_reads_nested_folds(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            spec = {"task_ids": ["pddl:gripper:p01"], "initial_memory": "empty", "policy": {}}
            pair = {"task_id": spec["task_ids"][0]} | {
                arm: {"memory_records_before": 0, "memory_records_after": 1} for arm in followup.online.ARMS}
            save(root / "manifest.json", {"dataset": "pddl", "schema": followup.online.SCHEMA,
                                          "streams": {"fold_00": spec}})
            save(root / "pddl/fold_00/batch-000001/pairs.json", {"spec_digest": digest(spec), "pairs": [pair]})
            pairs, coverage = audit.load_online(root, "pddl")
            self.assertIn(pair["task_id"], pairs)
            self.assertEqual(coverage["completed_tasks"], 1)


if __name__ == "__main__":
    unittest.main()
