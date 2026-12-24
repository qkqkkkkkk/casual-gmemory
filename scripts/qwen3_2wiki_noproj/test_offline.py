"""Offline synthetic records only. No Qwen, Ollama, embedding service, or GPU."""
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.qwen3_2wiki_noproj import worker as w
from causal_memory_control.interactive_data import files_identity


class QuickCheck(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.old_dir = self.root / "original"
        self.enterContext(patch.object(w, "OLD", self.old_dir))
        ids = list(map(str, range(300)))
        spec = dict(dataset="2wiki", host=dict(use_projector=True, node_num=3),
                    split=dict(support=["s"], fit=["f"], dev=["d"], test=ids),
                    evaluation_seed=2000, support_records=1, commit_every=25)
        self.base = dict(spec=spec, memory="g-memory", schema="native")
        spec = dict(spec, mas_type="macnet", repeats=2, train_device="cuda:0")
        ck = self.old_dir / "train/dynamic_st/checkpoint.json"
        calibration = dict(enabled=True, recommended_max_drops=1, recommended_kappa=.5,
                           delta=0., calibration_task_ids=["d"])
        md = dict(spec_digest=w.digest(spec), test_task_ids=ids, dataset="2wiki",
                  encoder_identity="enc", policy_calibration=calibration)
        w.save(ck, dict(schema="gmemory-team-exposure-gate-v1",
                        estimator=dict(schema="st-direct-utility-estimator-v1"), training_metadata=md))
        st = dict(checkpoint=str(ck), sha256=w.sha(ck), encoder_identity="enc",
                  rule="calibrated", kappa=.5, delta=0., max_drops=1)
        self.initial = self.root / "initial"
        self.initial.mkdir()
        with sqlite3.connect(self.initial / "chroma.sqlite3") as conn:
            conn.execute("create table support (id integer)")
        conn.close()
        self.hashes = files_identity(self.initial)
        self.rows = [dict(task_id=k, seed=2000, initial_fingerprint=f"task-{k}",
                          outcome={"Answer F1": .5, "Answer EM": 0.}, decisions=[], drop_ids=[],
                          memory_records_before=i+1, memory_records_after=i+2, projection_calls=0)
                     for i, k in enumerate(ids)]
        self.old = dict(self.base, spec=spec, arm="g-memory", phase="memu", st=st,
                        schema="qwen3-memu-v1", worker="original", start_sha256=self.hashes,
                        baseline_digest=w.digest(self.rows), bank_code=w.sha(w.bank.__file__),
                        meta_code=w.sha(w.meta.__file__))

    def derive(self):
        return w.derive(self.old, self.base, self.hashes, self.rows)

    def test_frozen_policy_and_isolation(self):
        original = w.digest(self.old)
        run = self.derive()
        self.assertEqual(original, w.digest(self.old))
        self.assertTrue(self.base["spec"]["host"]["use_projector"])
        self.assertEqual(run["spec"]["host"], dict(use_projector=False, node_num=3))
        self.assertEqual(run["st"], self.old["st"])
        self.old["st"]["kappa"] = 1.
        with self.assertRaisesRegex(ValueError, "Checkpoint"):
            self.derive()

    def test_gate_required_and_actual_projection_rejected(self):
        run = self.derive()
        mem, client = SimpleNamespace(memory_size=1), SimpleNamespace(failure=None)
        gate = object()
        def fake(spec, host, task, memory, client, seed, received, **kwargs):
            self.assertIs(received, gate)
            memory.retrievals.append([1, 0, 0])
            memory.memory_size += 1
            if task == "project":
                memory.projections.append({"role": "solver"})
            return dict(self.rows[0], decisions=[dict(action="DROP", memory_id="id", predicted_u=-.4)])
        with patch.object(w.native, "episode", side_effect=fake):
            row = w.episode(run["spec"], "first", mem, client, gate, None)
            w.validate(run, [row], 0)
            self.assertEqual(row["drop_ids"], ["id"])
            for task, active in [("project", gate), ("first", None)]:
                with self.assertRaises(ValueError):
                    w.episode(run["spec"], task, mem, client, active, None)

    def test_resume_fresh_bank_and_compare_300(self):
        run = self.derive()
        target = self.root / "new/memu"
        calls = []
        def launch(root, temp, cfg, endpoint, *, ids, offset, total):
            self.assertEqual(root, target)
            self.assertEqual(cfg["phase"], "memu")
            self.assertEqual(total, 300)
            calls.append(offset)
            if calls == [0, 25]:
                raise RuntimeError("interrupted")
            w.save(temp / "rows.json", self.rows[offset:offset + len(ids)])
        with patch.object(w.bank, "validate", w.validate), patch.object(w.bank, "launch", launch):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                w.bank.evaluate(target, run, self.initial, w.q.ROUTE, True)
            rows = w.bank.evaluate(target, run, self.initial, w.q.ROUTE, True)
            self.assertEqual(rows, w.bank.evaluate(target, run, self.initial, w.q.ROUTE, False))
        self.assertEqual(calls, [0, 25] + list(range(25, 300, 25)))
        self.assertEqual(self.hashes, files_identity(self.initial))
        on = [dict(r, outcome={"Answer F1": .75, "Answer EM": 1.}) for r in self.rows]
        result = w.summarize(run, self.rows, on, rows)
        self.assertEqual(result["off_minus_on_pp"], {"Answer F1": -25., "Answer EM": -100.})
        with self.assertRaises(ValueError):
            w.summarize(run, self.rows, on, rows[::-1])
        with self.assertRaises(ValueError):
            w.summarize(run, self.rows[:-1], on[:-1], rows[:-1])


if __name__ == "__main__":
    unittest.main()
