"""CPU fixture for the no-projection queue. No model or network access."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch, Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.qwen3_memu_noproj_v1 import worker as w


def fixture():
    spec = dict(dataset="fever", host=dict(use_projector=True, node_num=3),
                split=dict(support=["0"], fit=["1"], dev=["2"], test=["3"]),
                model=w.q.MODEL, evaluation_seed=2000, diagnostic_seed=1000,
                support_records=1, commit_every=1)
    return dict(schema=w.SCHEMA, memory=w.G, arm=w.G, spec=spec)


class Checks(unittest.TestCase):
    def test_original_control_stays_projected(self):
        base = fixture()
        spec = w.spec_for(base)
        self.assertEqual(spec["host"], dict(use_projector=False, node_num=3))
        self.assertTrue(base["spec"]["host"]["use_projector"])
        self.assertEqual(spec["split"], base["spec"]["split"])
        self.assertNotIn("2wiki", w.PENDING[w.G])
        self.assertIn("2wiki", w.PENDING[w.O])
        for phase in ("collect", "train", "memu", "oracle"):
            run = dict(base, phase=phase, arm=w.O if phase == w.O else w.G)
            w.check_run(dict(run, spec=spec))
            with self.assertRaises(ValueError):
                w.check_run(run)

    def test_detect_projection_call(self):
        mem, client = SimpleNamespace(), SimpleNamespace(failure=None)
        def fake(*a, **kw):
            mem.projections.append({"role": "solver"})
            return {"decisions":[]}
        with patch.object(w.native, "episode", side_effect=fake):
            with self.assertRaisesRegex(ValueError, "Unexpected role"):
                w.episode(w.spec_for(fixture()), {}, mem, client, None, object(), 1)

    def test_collection_and_oracle(self):
        base = fixture()
        spec = w.spec_for(base)
        for oracle in (False, True):
            mem = SimpleNamespace(memory_size=1, _read_only=False)
            client = SimpleNamespace(failure=None)
            key = "3" if oracle else "1"
            def fake(s, host, task, bank, client, seed, gate, **kwargs):
                self.assertFalse(s["host"]["use_projector"])
                if bank is mem and not mem._read_only:
                    mem.memory_size += 1
                gate.observed = dict(query="q", state="s", candidates=[dict(memory_id="c")])
                gate._task_config = {}
                gate._retrieval_fingerprint = "r"
                return dict(decisions=[dict(memory_id="c", action="DROP" if gate.drops else "KEEP")],
                            task_id=key, initial_fingerprint="t", outcome={"Accuracy":float(bool(gate.drops))})
            with patch.object(w.native, "episode", side_effect=fake), patch.object(w, "task_context_metadata", return_value={}):
                row = w.probes(spec, dict(id=key), mem, client, None, Path("."), Mock(), oracle)
            row.update(memory_records_before=1, memory_records_after=mem.memory_size)
            self.assertEqual(mem.memory_size, 2)
            self.assertEqual(row["projection_calls"], 0)
            if oracle:
                self.assertEqual(row["drop_ids"], ["c"])
            else:
                self.assertEqual(row["team_utility"], [-1.])
                self.assertEqual(len(row["repeats"]), 2)
            run = dict(base, spec=spec, phase=w.O if oracle else "collect", arm=w.O if oracle else w.G)
            w.validate(run, [row], 0)
            with self.assertRaises(ValueError):
                w.validate(run, [dict(row, projection_calls=1)], 0)

    def test_train_requires_matching_collection(self):
        with TemporaryDirectory() as temp, patch.object(w, "OUT", Path(temp)):
            root = Path(temp) / "fever/g-memory"
            base = fixture()
            run = dict(base, spec=w.spec_for(base), worker=w.sha(w.__file__),
                       bank_code=w.sha(w.bank.__file__), meta_code=w.sha(w.meta.__file__))
            cfg = dict(run, phase="train", provenance=dict(labels_digest=w.digest(["label"])))
            path = root / "train/request.json"
            w.save(path, dict(manifest=str(root / "train/manifest.json"), endpoint=w.q.ROUTE, identity=w.digest(cfg)))
            w.save(root / "train/manifest.json", cfg)
            w.save(root / "collect/manifest.json", dict(run, phase="collect", st=None))
            with patch.object(w.bank, "evaluate", return_value=["label"]), patch.object(w.stream, "train") as train:
                w.batch(path)
                train.assert_called_once_with(root / "train", cfg["spec"], ["label"])
                w.save(root / "collect/manifest.json", dict(run, spec=base["spec"], phase="collect", st=None))
                with self.assertRaisesRegex(ValueError, "Collection configuration"):
                    w.batch(path)


if __name__ == "__main__":
    unittest.main()
