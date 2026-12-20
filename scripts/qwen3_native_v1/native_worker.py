"""One isolated native memory batch. All calls share the same frozen Qwen3 backbone."""
import os
from pathlib import Path
import random
import sqlite3
import sys

from run import HERE, MODEL, QWEN, ROUTE, digest, native, read, save, sha
from memu_native_v1 import native_worker as baseline


class Chat:
    model_name = MODEL
    failure = None
    calls = cache_hits = 0

    def __init__(self, cache, seed, identity):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if torch.cuda.device_count() != 1:
            raise RuntimeError("bind one physical GPU")
        self.experiment_seed = seed
        self.identity = digest(identity)
        self.cache = sqlite3.connect(cache, timeout=60)
        self.cache.execute("create table if not exists responses (key text primary key, answer text not null)")
        self.stops = {}
        self.tokenizer = AutoTokenizer.from_pretrained(QWEN, local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(QWEN, local_files_only=True,
            torch_dtype=torch.bfloat16, attn_implementation="sdpa").eval().requires_grad_(False).to("cuda:0")

    def generate(self, rendered, seed, temperature, limit, stops):
        import torch
        from transformers import StopStringCriteria
        with torch.inference_mode():
            tokens = self.tokenizer.apply_chat_template(rendered, add_generation_prompt=True,
                enable_thinking=False, return_tensors="pt").to(self.model.device)
            inputs = self.model.get_input_embeddings()(tokens)
            kwargs = dict(max_new_tokens=limit, do_sample=bool(temperature), pad_token_id=self.tokenizer.pad_token_id)
            if temperature:
                kwargs["temperature"] = temperature
            if stops:
                if stops not in self.stops:
                    self.stops[stops] = StopStringCriteria(self.tokenizer, list(stops))
                kwargs["stopping_criteria"] = [self.stops[stops]]
            torch.manual_seed(seed)
            outputs = self.model.generate(inputs_embeds=inputs, attention_mask=torch.ones_like(tokens), **kwargs)
            answer = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
            for marker in stops:
                answer = answer.split(marker, 1)[0]
            if not answer.strip():
                raise ValueError("empty generation")
            return answer

    def __call__(self, messages, temperature=None, max_tokens=None, stop_strs=None, num_comps=None):
        from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat
        if self.failure is not None:
            raise RuntimeError("prior generation failed") from self.failure
        try:
            if num_comps not in (None, 1):
                raise ValueError("only single completions are registered")
            rendered = SeededCachedChat._messages(messages)
            seed = SeededCachedChat._request_seed(self, rendered)
            temp = 0.1 if temperature is None else float(temperature)
            stops, limit = tuple(stop_strs or ()), max_tokens or 512
            key = digest([self.identity, rendered, seed, temp, limit, stops])
            hit = self.cache.execute("select answer from responses where key=?", (key,)).fetchone()
            if hit:
                self.cache_hits += 1
                return hit[0]
            answer = self.generate(rendered, seed, temp, limit, stops)
            self.cache.execute("insert into responses values (?, ?)", (key, answer))
            self.cache.commit()
            self.calls += 1
            return answer
        except Exception as error:
            self.failure = error
            raise


def gmemory(directory, client, embedding):
    from mas.memory.mas_memory.GMemory import GMemory

    class Observed(GMemory):
        def retrieve_memory(self, *args, **kwargs):
            result = super().retrieve_memory(*args, **kwargs)
            self.retrievals.append(list(map(len, result)))
            return result

        def project_insights(self, raw_insights, role=None, task_traj=None):
            projected = super().project_insights(raw_insights, role, task_traj)
            self.projections.append(dict(role=role, inputs=len(raw_insights), generated=len(projected)))
            return projected

    return Observed(namespace="g-memory", global_config={"working_dir": str(directory.parent),
        "persist_dir": str(directory), "read_only": False, "hop": 1}, llm_model=client, embedding_func=embedding)


def measure_gmemory(run, job, memory, client):
    spec, ids = run["spec"], job["ids"]
    seed, name = spec["evaluation_seed"], spec["dataset"]
    if not spec["host"]["use_projector"]:
        raise ValueError("native G-Memory requires role projection")
    module, tasks = ((None, [spec["tasks"][k] for k in ids]) if name == "pddl"
                     else native.stream.batch_tasks(spec, ids))
    rows = []
    for index, task in enumerate(tasks, job["offset"]):
        memory.retrievals, memory.projections = [], []
        before, calls, hits = baseline.size(memory), client.calls, client.cache_hits
        row = native.episode(spec, "macnet", task, memory, client, seed, None, module=module)
        if client.failure:
            raise RuntimeError("model failed during scheduling") from client.failure
        retrieved, = memory.retrievals
        projection, = memory.projections
        if retrieved[1] or projection["role"] != "solver" or projection["inputs"] != retrieved[2]:
            raise ValueError("native projection and retrieved insights differ")
        row.update(seed=seed, memory_records_before=before, memory_records_after=baseline.size(memory),
                   retrieved=retrieved, projection=memory.projections, model_calls=client.calls-calls,
                   cache_hits=client.cache_hits-hits, trajectory=memory.current_task_context.task_trajectory)
        rows.append(row)
        baseline.show_progress(f"macnet/{name}/g-memory", index+1, len(spec["split"]["test"]), row["task_id"])
    return rows


def main(path):
    if not sys.platform.startswith("linux"):
        raise SystemExit("server only")
    native.offline_models()
    os.environ.update(OPENAI_API_KEY="EMPTY", OPENAI_API_BASE="offline", ANONYMIZED_TELEMETRY="False")
    job = read(path)
    manifest = Path(job["manifest"])
    cfg = read(manifest)
    spec, method = cfg["spec"], cfg["memory"]
    if (digest(cfg) != job["identity"] or cfg["model_identity"]["model"] != MODEL
            or spec["model"] != MODEL or job["endpoint"] != ROUTE or cfg["mas_type"] != "macnet"
            or cfg["native_sha256"] != sha(native.__file__)
            or any(sha(HERE / k) != h for k, h in cfg["scripts"].items())):
        raise ValueError("unregistered worker configuration")
    from causal_memory_control.interactive_envs import quiet_native_imports
    quiet_native_imports()
    from mas.utils import EmbeddingFunc
    import numpy as np
    import torch
    embedding = EmbeddingFunc(spec["embedding_model"]) if method != "chatdev" else None
    client = Chat(manifest.parent / "responses.sqlite", spec["evaluation_seed"], cfg["model_identity"])
    try:
        directory = path.parent / "live"
        memory = (gmemory(directory, client, embedding) if method == "g-memory"
                  else baseline.make_memory(method, directory, client, embedding))
        if "support" in job:
            records = read(job["support"])
            if digest(records) != cfg["support_digest"]:
                raise ValueError("different support trajectories")
            seed = records[0]["seed"]
            random.seed(seed)
            np.random.seed(seed % 2**32)
            torch.manual_seed(seed)
            baseline.replay(memory, client, records)
            if client.failure:
                raise RuntimeError("model failed during support replay") from client.failure
        else:
            rows = (measure_gmemory(cfg, job, memory, client) if method == "g-memory" else
                    baseline.measure(cfg, job["ids"], memory, client, job["offset"]))
            save(path.parent / "rows.json", rows)
    finally:
        client.cache.close()


if __name__ == "__main__":
    main(Path(sys.argv[1]))
