"""Run the released LatentMem modules inside the two registered host workflows."""
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import networkx as nx
import numpy as np
import torch
from peft import LoraConfig
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, StopStringCriteria

from latentmem.mas_core.base_centralized_memory import BaseCentralizedMemory
from latentmem.mas_core.memory import LatentMem
from latentmem.mas_core.memory.backbone.experience import ExperienceBank
from latentmem.mas_core.memory.backbone.utils import EmbeddingFunction
from latentmem.mas_core.memory.composer import Composer
from latentmem.utils.message import MessageGraph, MessageNode, Trajectory

from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat
from mas.agents import Agent
from mas.memory import MASMemoryBase


class Step(MessageGraph):
    def to_serializable(self):
        import json
        data = super().to_serializable()
        if not self.mas_message_graph:
            data["mas_message_graph_data"] = json.dumps(nx.node_link_data(nx.DiGraph()))
        return data


def as_trajectory(record):
    # A registered support trajectory may lack individual agents' messages.
    # Upstream expects an actual node-link graph even for an empty graph.
    steps = []
    for step in record["steps"]:
        graph = Step(action=step["action"], observation=step["observation"],
                             mas_message_graph=nx.DiGraph())
        for role, answer in step.get("responses", {}).items():
            graph.update_message_graph(MessageNode(response=answer), role)
        steps.append(graph)
    return Trajectory(task_init_description=record["state"], trajectory=steps, label=record["label"])


class Index:
    """Small, deterministic squared-L2 index rebuilt from committed episodes."""
    def __init__(self, encoder):
        self.encoder, self.entries = encoder, []
        self.cache = {}

    def embedding(self, text):
        if text not in self.cache:
            self.cache[text] = np.asarray(self.encoder.embed_query(text), dtype=np.float32)
        return self.cache[text]

    def add_documents(self, docs):
        for doc in docs:
            self.entries.append((doc, self.embedding(doc.page_content)))

    def similarity_search_with_score(self, query, k, filter):
        vec = self.embedding(query)
        scored = [(doc, float(np.sum((vec - emb)**2))) for doc, emb in self.entries
                  if doc.metadata["label"] == filter["label"]]
        return sorted(scored, key=lambda pair: pair[1])[:k]


class Bank(ExperienceBank):
    """Use the authors' retrieval and reranking, sharing the frozen agent for scoring."""
    def __init__(self, model, tokenizer, encoder):
        self.pos_shots_num, self.neg_shots_num = 1, 0
        self.llm, self.tokenizer = model, tokenizer
        self.generation_common_settings = dict(do_sample=True, temperature=1.0,
            pad_token_id=tokenizer.pad_token_id, eos_token_id=tokenizer.eos_token_id)
        self.main_memory = Index(encoder)
        self.selected = []

    def retrieve(self, query, agent_role, **kwargs):
        result = super().retrieve(query, agent_role, **kwargs)
        self.selected.append(len(result.pos_shots))
        return result


class Memory(LatentMem):
    def __init__(self, path, actor, checkpoint):
        BaseCentralizedMemory.__init__(self)
        self.use_weaver = True
        config = LoraConfig(r=16, lora_alpha=32, target_modules=["q_proj", "v_proj"],
                            lora_dropout=0.1, bias="none", task_type="CAUSAL_LM")
        self.weaver = Composer(str(path), latents_len=8, peft_config=config)
        self.config = self.weaver.config
        self.register_agents([SimpleNamespace(model=actor)])
        state = load_file(str(checkpoint), device="cpu")
        prefix = "centralized_memory."
        if not all(key.startswith(prefix) for key in state):
            raise ValueError("expected the published centralized memory checkpoint")
        self.load_state_dict({key[len(prefix):]: value for key, value in state.items()}, strict=True)
        self.to(device=actor.device, dtype=actor.dtype).eval().requires_grad_(False)


class HostMemory(MASMemoryBase):
    def init_task_context(self, task_main, task_description=None):
        self.llm_model.begin(task_description)
        return super().init_task_context(task_main, task_description)

    def retrieve_memory(self, **kwargs):
        # No text exemplar or G-Memory insight reaches the host prompt.
        return [], [], []

    def move_memory_state(self, action, observation, **kwargs):
        client = self.llm_model
        client.steps.append(dict(action=action, observation=observation, responses=client.responses))
        client.responses = {}
        super().move_memory_state(action, observation, **kwargs)

    def add_memory(self, message):
        self.llm_model.label = bool(message.label)


class Client:
    model_name = "Qwen/Qwen3-4B-Instruct-2507"
    experiment_seed = 0

    def __init__(self, resources):
        path = resources / "qwen"
        self.actor = AutoModelForCausalLM.from_pretrained(str(path), torch_dtype=torch.bfloat16,
            attn_implementation="sdpa", local_files_only=True).eval().requires_grad_(False).to("cuda:0")
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.memory = Memory(path, self.actor, resources / "composer/model.safetensors")
        self.encoder = EmbeddingFunction("sentence-transformers/all-MiniLM-L6-v2", torch.device("cpu"))
        self.run_memory = False
        self.stop_cache = {}

    def begin(self, state):
        self.state, self.responses, self.steps = state, {}, []
        self.calls, self.injected, self.label, self.failure = 0, 0, None, None
        if self.run_memory:
            self.memory.rag_memory.selected = []

    @contextmanager
    def arm(self, method, directory):
        self.run_memory = method == "latentmem"
        if self.run_memory:
            self.memory.rag_memory = Bank(self.actor, self.tokenizer, self.encoder)

        # The original solver nodes share a reasoning module. Pass the executing
        # agent's name separately without modifying its messages or topology.
        original = Agent.response

        def response(agent, *args, **kwargs):
            self.role = {"dicision": "decision", "ground_truth": "ground truth agent"}.get(agent.name, agent.name)
            return original(agent, *args, **kwargs)

        try:
            with patch.object(Agent, "response", response):
                yield HostMemory(namespace="latentmem", global_config={"working_dir": str(directory)},
                                 llm_model=self, embedding_func=None)
        finally:
            if self.run_memory:
                self.memory.rag_memory = None

    def append(self, record):
        if self.run_memory:
            self.memory.add_memory(as_trajectory(record))

    def record(self):
        if self.failure is not None:
            raise RuntimeError("host caught a generation failure") from self.failure
        if self.label is None or not self.steps or not self.calls or self.responses:
            raise ValueError("incomplete host interaction")
        return dict(state=self.state, steps=self.steps, label=self.label, calls=self.calls,
                    injected=self.injected, selected=self.memory.rag_memory.selected if self.run_memory else [])

    @torch.inference_mode()
    def __call__(self, messages, temperature=None, max_tokens=None, stop_strs=None, num_comps=None):
        try:
            rendered = SeededCachedChat._messages(messages)
            seed = SeededCachedChat._request_seed(self, rendered)
            tokens = self.tokenizer.apply_chat_template(rendered, add_generation_prompt=True,
                enable_thinking=False, return_tensors="pt").to(self.actor.device)
            inputs = self.actor.get_input_embeddings()(tokens)
            if self.run_memory:
                torch.manual_seed(seed)
                result = self.memory.retrieve_memory(self.state, SimpleNamespace(role=self.role))
                latent = result.latent_memory
                if latent.shape != (8, inputs.size(-1)) or not torch.isfinite(latent).all():
                    raise ValueError("invalid LatentMem projection")
                inputs = torch.cat([inputs, latent.unsqueeze(0).to(inputs)], dim=1)
                self.injected += 1
            options = dict(max_new_tokens=max_tokens or 512, do_sample=bool(temperature),
                           pad_token_id=self.tokenizer.pad_token_id)
            if temperature:
                options["temperature"] = temperature
            stops = tuple(stop_strs or ())
            if stops:
                if stops not in self.stop_cache:
                    self.stop_cache[stops] = StopStringCriteria(self.tokenizer, list(stops))
                options["stopping_criteria"] = [self.stop_cache[stops]]
            torch.manual_seed(seed)
            mask = torch.ones(inputs.shape[:2], device=inputs.device, dtype=torch.long)
            ids = self.actor.generate(inputs_embeds=inputs, attention_mask=mask, **options)
            answer = self.tokenizer.decode(ids[0], skip_special_tokens=True)
            for marker in stops:
                answer = answer.split(marker, 1)[0]
            if not answer.strip():
                raise ValueError("empty agent output")
            self.calls += 1
            self.responses[self.role] = answer
            return answer
        except Exception as exc:
            self.failure = exc
            raise
