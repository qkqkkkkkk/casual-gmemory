"""CPU checks only. No benchmark scores, pretrained generations or model services."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

os.environ.update(CUDA_VISIBLE_DEVICES="", OPENAI_API_KEY="EMPTY", OPENAI_API_BASE="offline",
                  TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
import run
run.native.offline_models()
sys.path.insert(0, str(run.BASE / "resources/lib"))
from causal_memory_control.interactive_envs import quiet_native_imports
quiet_native_imports()
from bridge import Bank, Client, Memory, Trajectory, as_trajectory
from latentmem.mas_core.memory.backbone import utils
from transformers import Qwen3Config, Qwen3ForCausalLM, AutoTokenizer
from safetensors.torch import save_file
import torch


def record(label=True):
    return dict(state="past case", label=label, steps=[dict(action="Finish[red]", observation="done")])


class BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.work = tempfile.TemporaryDirectory(dir=run.BASE)
        root = Path(cls.work.name)
        # A tiny untrained decoder checks tensor interfaces. Reuse cached vocabulary only.
        tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct", local_files_only=True)
        tok.save_pretrained(root)
        actor = Qwen3ForCausalLM(Qwen3Config(vocab_size=len(tok), hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1, head_dim=16,
            pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, tie_word_embeddings=False))
        actor.eval().to(torch.bfloat16).save_pretrained(root)
        client = Client.__new__(Client)
        client.tokenizer, client.actor = tok, actor
        client.encoder = SimpleNamespace(embed_query=lambda s: [float(len(s))])
        client.stop_cache = {}

        def build_checkpoint(module, state, strict):
            save_file({"centralized_memory." + k: v.detach().clone() for k, v in module.state_dict().items()},
                      str(root / "test.safetensors"))
        with patch("bridge.load_file", return_value={}), patch.object(Memory, "load_state_dict", build_checkpoint):
            Memory(root, actor, "unused")
        client.memory = Memory(root, actor, root / "test.safetensors")
        cls.client, cls.root = client, root

    @classmethod
    def tearDownClass(cls):
        cls.work.cleanup()

    def test_retrieval(self):
        c = self.client
        bank = Bank(c.actor, c.tokenizer, c.encoder)
        first = record()
        bank.add(as_trajectory(first))
        bank.add(as_trajectory(record(False)))
        self.assertEqual(bank._retrieve(first["state"], 1, 0), ([], []))
        hits, misses = bank._retrieve("different", 1, 0)
        self.assertEqual((len(hits), len(misses)), (1, 0))
        self.assertEqual(hits[0].to_text(), as_trajectory(first).to_text())
        first["steps"][0]["responses"] = {"solver": "previous response"}
        role = Trajectory.from_serializable(as_trajectory(first).to_serializable())
        bank._extract_agent_context([role], "solver")
        self.assertEqual(role.extra_fields["solver"], "previous response")

    def test_arms_and_resume(self):
        from causal_memory_control import fever_experiment as mod
        task = mod.prepare_example(dict(id=1, claim="The sky is blue.", label="SUPPORTS", evidence=[]))
        spec = dict(dataset="fever", evaluation_seed=2000, temperature=.7,
                    host=dict(graph_type="Chain", node_num=3, use_critic=False, use_projector=False))
        data = spec, ["1"], mod, [task]
        c = self.client
        answer = torch.tensor([c.tokenizer.encode("Finish[SUPPORTS]", add_special_tokens=False)])
        for host, count in [("macnet", 4), ("autogen", 1)]:
            arms = {}
            for method in run.METHODS:
                root = self.root / host / method
                registration = dict(host=host, method=method)
                with patch.object(utils, "llm_generate", return_value=["9"]), \
                     patch.object(c.actor, "generate", return_value=answer) as generate:
                    rows = run.execute(root, registration, data, [record()], c)
                    self.assertEqual(generate.call_count, count)
                    rec = rows[0]["trajectory"]
                    self.assertEqual(rec["injected"], count if method == "latentmem" else 0)
                    self.assertEqual(len(rec["steps"][0]["responses"]), count)
                    self.assertEqual(run.execute(root, registration, data, [record()], c), rows)
                    self.assertEqual(generate.call_count, count)
                    arms[method] = rows
            run.paired(arms)
            arms["latentmem"][0]["initial_fingerprint"] = "changed"
            with self.assertRaises(ValueError):
                run.paired(arms)

    def test_registered_workflows(self):
        # Only fitting tasks, at most one environment step. No output survives this test.
        c = self.client
        with patch.object(sys, "argv", ["run.py"]):
            args = run.parse()
        seen = set()
        for source, support in run.sources(args):
            spec, ids, module, tasks = run.stream_data(source, True)
            self.assertFalse(set(ids).intersection(spec["split"]["test"]))
            name = spec["dataset"]
            spec["max_steps"] = 1
            data = (spec, ids, module, tasks)
            answer = {"alfworld": "look", "pddl": "look", "fever": "Finish[SUPPORTS]"}.get(name, "Finish[test]")
            tokens = torch.tensor([c.tokenizer.encode(answer, add_special_tokens=False)])
            for host in run.HOSTS:
                arms = {}
                for method in run.METHODS:
                    path = self.root / "registered" / name / host / method
                    with patch.object(utils, "llm_generate", side_effect=lambda *a: ["9"] * len(a[-1])), \
                         patch.object(c.actor, "generate", return_value=tokens):
                        arms[method] = run.execute(path, dict(host=host, method=method), data, support, c)
                run.paired(arms)
                seen.add((name, host))
        self.assertEqual(seen, {(d, h) for d in run.COLUMNS for h in run.HOSTS})

    def test_generate_embeds(self):
        c = self.client
        tokens = c.tokenizer("test", return_tensors="pt").input_ids
        with torch.inference_mode():
            x = c.actor.get_input_embeddings()(tokens)
            out = c.actor.generate(inputs_embeds=x, attention_mask=torch.ones_like(tokens), max_new_tokens=1)
        self.assertEqual(out.shape, (1, 1))


if __name__ == "__main__":
    unittest.main()
