"""Offline tests for order, projection accounting and paired score differences."""
import unittest

from causal_memory_control.experiments import run_macnet_projected_memu as run


class NativeStub:
    def apply_retrieval_gate(self, result, **context):
        return result[0], [], result[2][1:]

    def project_insights(self, rules, role, task_traj):
        return ["solver: " + s for s in rules]


class Memory(run.ProjectionAudit, NativeStub):
    pass


class ProjectedMemUTest(unittest.TestCase):
    def setUp(self):
        self.cfg = {"spec": {"host": {"node_num": 3, "insights_topk": 3}}, "st": {"max_drops": 1}}
        self.row = {"task_id": "a", "initial_fingerprint": "x", "outcome": {"Accuracy": 1.},
                    "decisions": [{"action": "KEEP", "memory_type": "trajectory"},
                                  {"action": "DROP", "memory_type": "insight"},
                                  {"action": "KEEP", "memory_type": "insight"}]}
        self.mem = Memory()
        self.mem.begin_audit()
        self.filtered = self.mem.apply_retrieval_gate((["t"], [], ["discard", "retain"]))

    def test_projection_follows_gate_and_is_counted(self):
        self.assertEqual(self.mem.project_insights(self.filtered[2], "solver"), ["solver: retain"])
        self.mem.finish_audit(self.row, self.cfg)
        self.assertEqual(self.row["prompt_slots"], 8)
        self.assertEqual(self.row["gate_counts"], {"retrieved": 3, "retained": 2})
        with self.assertRaises(ValueError):
            self.mem.project_insights(self.filtered[2], "solver")

    def test_unfiltered_missing_and_over_budget_fail(self):
        with self.assertRaises(ValueError):
            self.mem.project_insights(["discard", "retain"], "solver")
        with self.assertRaises(ValueError):
            self.mem.finish_audit(self.row, self.cfg)
        self.mem.project_insights(["retain"], "solver")
        self.cfg["st"]["max_drops"] = 0
        with self.assertRaises(ValueError):
            self.mem.finish_audit(self.row, self.cfg)

    def test_empty_rules_still_use_native_projection(self):
        self.mem.begin_audit()
        self.mem.apply_retrieval_gate((["t"], [], ["discard"]))
        self.assertEqual(self.mem.project_insights([], "solver"), [])
        self.row["decisions"].pop()
        self.mem.finish_audit(self.row, self.cfg)
        self.assertEqual(self.row["prompt_slots"], 4)

    def test_compare_paired_metrics_and_reject_misalignment(self):
        self.mem.project_insights(self.filtered[2], "solver")
        self.mem.finish_audit(self.row, self.cfg)
        joint = [self.row]
        old = [{**self.row, "outcome": {"Accuracy": 0.}}]
        scores = run.comparison("fever", old, joint, joint)["metrics"]["Accuracy"]
        self.assertEqual(scores["vs_memu_pp"], 100.)
        self.assertEqual(scores["vs_projection_pp"], 0.)
        old[0]["initial_fingerprint"] = "y"
        with self.assertRaises(ValueError):
            run.comparison("fever", old, joint, joint)


if __name__ == "__main__":
    unittest.main()
