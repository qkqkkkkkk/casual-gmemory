"""Gate protocol checks with no Ollama process or model weights."""

import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace
import unittest
from unittest import mock

from causal_memory_control.experiments import gate_scoring as gates
from causal_memory_control.experiments.exposure_baselines import BaselineGate, messages


class GateScoringTest(unittest.TestCase):
    def test_judge_only_caches_valid_structured_responses(self):
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE responses (key TEXT PRIMARY KEY, response TEXT NOT NULL)")
        db.execute("INSERT INTO responses VALUES ('v1', ?)", ("DROP\n\nThe target memory does not help.",))
        client = mock.Mock(model_name="fixture", db=db, calls=0, cache_hits=0)
        client._request_seed.return_value = 17
        create = client.client.chat.completions.create
        choice = SimpleNamespace(message=SimpleNamespace(), finish_reason="stop")
        create.return_value.choices = [choice]
        prompt = messages("Return JSON.", {"task": "example"})
        for bad in ('DROP\n\nExplanation', '{"decision":"KEEP","extra":1}', '{"decision":"maybe"}'):
            choice.message.content = bad
            with self.assertRaises(ValueError):
                gates.judge(client, prompt)
        self.assertEqual(db.execute("SELECT count(*) FROM responses").fetchone()[0], 1)
        choice.message.content = '{"decision":"DROP"}'
        self.assertEqual(gates.judge(client, prompt), "DROP")
        self.assertEqual(create.call_args.kwargs["response_format"]["json_schema"]["schema"], gates.DECISION_SCHEMA)
        create.reset_mock()
        self.assertEqual(gates.judge(client, prompt), "DROP")
        create.assert_not_called()
        self.assertEqual(client.cache_hits, 1)

    def test_exact_difference_outside_top_twenty(self):
        scorer = object.__new__(gates.ABScorer)
        model = scorer.model = mock.Mock(input_ids=[], n_tokens=0)
        model.tokenize.return_value = [5]
        model.longest_token_prefix.return_value = 0
        model.n_ctx.return_value = 100
        scorer.labels = (20, 21)
        logits = [9.] * 20 + [-11., -7.]
        model._ctx.get_logits_ith.return_value = logits
        prompt = messages("A or B", {"state": "Finish[short answer]"})
        self.assertEqual(scorer(prompt), -4.)
        model._ctx.get_logits_ith.assert_called_once_with(-1)
        logits[20] = float("nan")
        with self.assertRaisesRegex(ValueError, "nonfinite"):
            scorer(prompt)
        model.n_ctx.return_value = 1
        with self.assertRaisesRegex(ValueError, "untruncated"):
            scorer(prompt)

    def test_anchor_and_leave_one_out(self):
        with mock.patch.object(gates, "resolve_model", return_value={}), \
                mock.patch.object(gates, "ABScorer") as backend:
            settings = gates.gate_settings("generator_influence_gate", {"digest": "test"}, Path("."), 4096, 0)
            client = mock.Mock(return_value="fixed response")
            gate = BaselineGate("generator_influence_gate", settings, client, None)
            backend.return_value.side_effect = [2., 3., 1., 2.]
            gate.set_exposure_agent_ids(["solver", "reviewer"])
            gate.begin_task("5614", {})
            kept = gate.filter_retrieval(([], [], ["first", "second", "third"]), query_task="q", task_state="s")
            self.assertEqual(kept[2], ["second", "third"])
            client.assert_called_once()
            queries = [json.loads(call.args[0][1]["content"]) for call in backend.return_value.call_args_list]
            self.assertEqual([q["proposed_response"] for q in queries], ["fixed response"] * 4)
            self.assertEqual([len(q["retrieved_memories"]) for q in queries], [3, 2, 2, 2])
            client.binary_label_probabilities.assert_not_called()

    def test_rejects_stale_protocol_and_other_model(self):
        with self.assertRaisesRegex(ValueError, "protocol"):
            gates.verify_protocol({}, "llm_judge_gate")
        with self.assertRaisesRegex(ValueError, "Qwen"):
            gates.resolve_model(Path("."), "other")
