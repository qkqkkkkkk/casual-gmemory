"""Exercise the ST plug-in at the host's retrieval boundary."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import importlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from causal_memory_control import run_native_st_benchmark as cli
from causal_memory_control import fever_experiment, hotpotqa_experiment
from causal_memory_control.interactive_data import digest, save
from causal_memory_control.runtime_gate import GMemoryExposureGate
from causal_memory_control.st_estimator import STUtilityEstimator
from causal_memory_control.tests import test_fever_experiment, test_hotpotqa_gate
from causal_memory_control.tests.test_full_gate_benchmark import cache
from causal_memory_control.tests.test_st_encoder_benchmark import encoders
from causal_memory_control.tests.test_st_gate import _FeverSTMacNet, _STMemory
from causal_memory_control.tests.test_st_mpnet_tuning import fixture
from causal_memory_control.tests.test_st_policy_reevaluation import source_bytes
from causal_memory_control.types import PotentialOutcomePrediction


class NativeSTTests(unittest.TestCase):
    def test_qa_runs_both_arms_with_the_old_head_and_resumes(self):
        for name in ("fever", "hotpotqa"):
            with self.subTest(dataset=name), tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
                root = Path(directory).resolve()
                stack.enter_context(redirect_stdout(io.StringIO()))
                stack.enter_context(redirect_stderr(io.StringIO()))
                stack.enter_context(mock.patch("causal_memory_control.semantic_features.SentenceTransformerEmbedder",
                                               side_effect=encoders))
                adapter, old = fixture(root, name)
                runner = fever_experiment if name == "fever" else hotpotqa_experiment
                if name == "fever":
                    for patch in test_fever_experiment.FeverRunnerTests._patches():
                        stack.enter_context(patch)
                    macnet = _FeverSTMacNet
                else:
                    test_hotpotqa_gate.HotpotRunnerTests.patches(stack)
                    macnet = test_hotpotqa_gate._HotpotMacNet
                stack.enter_context(mock.patch.object(runner, "GMemory", _STMemory))
                stack.enter_context(mock.patch.object(runner, "MacNet", macnet))

                def execute(command, *args, **kwargs):
                    result = importlib.import_module(command[3]).main(command[4:])
                    target = Path(command[command.index("--output-dir") + 1])
                    if not (target / "llm_cache.sqlite").exists():
                        cache(target / "llm_cache.sqlite")
                    return result

                (old.output_dir / "semantic_st/run_manifest.json").unlink()
                for mode, label in (("always_keep", "native_gmemory"), ("learned", "semantic_st")):
                    execute(adapter.evaluation_command(old, mode=mode, output=old.output_dir / label, resume=False))
                preserved = {**source_bytes(root / "old"), **source_bytes(root / "source")}
                output = root / "new"
                argv = ["--dataset", name, "--source-dir", str(root / "old"), "--output-dir", str(output)]
                with mock.patch("causal_memory_control.interactive_progress.run_logged", side_effect=execute) as calls, \
                     mock.patch.object(STUtilityEstimator, "fit", side_effect=AssertionError("retraining")):
                    plan = cli.main(argv)
                    self.assertFalse(output.exists())
                    self.assertEqual(plan["checkpoint"], str(old.checkpoint))
                    self.assertEqual(plan["policy"]["rule"], "calibrated" if name == "fever" else "positive_unlimited")
                    result = cli.main([*argv, "--stage", "evaluate"])
                    self.assertEqual(result, cli.main([*argv, "--stage", "evaluate"]))
                    self.assertEqual(calls.call_count, 2)
                self.assertEqual(result["n"], len(cli.read(output / "semantic_st/run_manifest.json")["run"]["evaluation_ids"]))
                self.assertEqual(preserved, {p: p.read_bytes() for p in preserved})

    def test_native_interactive_macnet_filters_memory_before_generation(self):
        from causal_memory_control.interactive_envs import quiet_native_imports

        quiet_native_imports()
        from mas.memory.mas_memory.memory_base import MASMemoryBase

        class Memory(MASMemoryBase):
            def retrieve_memory(self, *, query_task, **kwargs):
                return self.apply_retrieval_gate(([], [], ["synthetic harmful hint"]), query_task=query_task,
                    task_state=self.current_task_context.task_description)

        class Predictor:
            fitted = True

            def predict(self, features):
                return PotentialOutcomePrediction(.25, .75, -.5, "negative", .01, "test", True, 10)

        native = cli.read(cli.TASK_LIST)[0]
        cases = {"alfworld": {"native_task": native, "config": {"env_kwargs": {"gamefile": native["gamefile"]},
            "task_type": "examine"}}, "pddl": {"config": {"game_name": "blockworld", "problem_index": 0}}}
        for name, task in cases.items():
            with self.subTest(dataset=name), tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
                output = Path(directory)
                seen = []

                def client(messages, **kwargs):
                    seen.append("\n".join(message.content for message in messages))
                    return "think: find bowl" if name == "alfworld" else "check valid actions"

                env = cli.native_env(name, 1)
                try:
                    memory = Memory(namespace="test", global_config={"working_dir": directory}, llm_model=client,
                                    embedding_func=None)
                    task.update(id=name, group=name)
                    manifest = {"dataset": name, "seed": 2000, "few_shots": 0,
                        "policy": {"rule": "calibrated", "max_drops": 1}, "host": {
                        "graph_type": "Random", "node_num": 3, "failed_topk": 0, "insights_topk": 1}}
                    baseline = GMemoryExposureGate(mode="always_keep")
                    learned = GMemoryExposureGate(mode="learned", estimator=Predictor(), max_drops=1)
                    left, reference = cli.run_episode(task, env, memory, client, baseline, manifest, output)
                    self.assertTrue(any("synthetic harmful hint" in prompt for prompt in seen))
                    seen.clear()
                    right, _ = cli.run_episode(task, env, memory, client, learned, manifest, output, reference)
                    self.assertFalse(any("synthetic harmful hint" in prompt for prompt in seen))
                    self.assertEqual(right["dropped_count"], 1)
                    cli.check_pair(name, left, right)
                    save(output / "pairs" / (digest(name) + ".json"), {"manifest_digest": digest(manifest),
                         "always_use": left, "semantic_st": right})
                    self.assertEqual(cli.summarize_pairs([(output, [task], manifest, None, None)])["tasks_with_drop"], 1)
                finally:
                    env.close()
