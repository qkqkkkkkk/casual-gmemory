"""No GPU or language model required."""
import unittest
from unittest.mock import patch

import extra


class ParallelTests(unittest.TestCase):
    def test_priorities_and_coverage(self):
        expected = {(d, m) for d in ("alfworld", "fever", "hotpotqa", "2wiki") for m in extra.q.METHODS}
        self.assertEqual(len(expected), 24)
        for lane, dataset in extra.FIRST.items():
            plan = extra.schedule(lane)
            self.assertEqual(plan[0], (dataset, "g-memory"))
            self.assertEqual(len(plan), 24)
            self.assertEqual(set(plan), expected)

    def test_only_skip_locked_combinations(self):
        def busy(*_):
            raise RuntimeError("another launcher is writing this experiment directory") from BlockingIOError()
        with patch.object(extra.q, "one", side_effect=busy):
            self.assertFalse(extra.claim(None, "voyager"))
        with patch.object(extra.q, "one", side_effect=RuntimeError("model failed")):
            with self.assertRaisesRegex(RuntimeError, "model failed"):
                extra.claim(None, "voyager")
        with patch.object(extra.q, "one") as one:
            self.assertTrue(extra.claim("job", "g-memory"))
            one.assert_called_once_with("job", "g-memory", "evaluate")


if __name__ == "__main__":
    unittest.main()
