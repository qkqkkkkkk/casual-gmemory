"""Versioned KEEP/DROP decoding and raw Qwen2.5 logits for the two dynamic gates."""

from functools import lru_cache
import json
import math
from pathlib import Path

from ..interactive_data import digest, sha

DECISION_SCHEMA = {"type": "object", "properties": {"decision": {"type": "string", "enum": ["KEEP", "DROP"]}},
                   "required": ["decision"], "additionalProperties": False}
JUDGE = "keep_drop_json_v2"
INFLUENCE = "qwen25_chatml_exact_ab_v2"
# The plain system/user template below is for this specific Ollama artifact.
QWEN_MANIFEST = "845dbda0ea48ed749caafd9e6037047aa19acfcfd82e704d7ca97d631a0b697e"
LLAMA_VERSION = "0.3.16"
GATES = {"llm_judge_gate": JUDGE, "generator_influence_gate": INFLUENCE}


def verify_protocol(settings, policy):
    if settings.get("protocol") != GATES[policy] or settings.get("scorer_sha256") != sha(__file__):
        raise ValueError(f"{policy} protocol changed; use a separate output directory")


def judge(client, prompt):
    """Validate before caching. Keep v1 text replies out of this namespace."""
    payload = dict(model=client.model_name, messages=prompt, seed=client._request_seed(prompt),
                   temperature=0, max_tokens=32, response_format={"type": "json_schema", "json_schema": {
                       "name": "memory_decision", "strict": True, "schema": DECISION_SCHEMA}})
    key = digest([JUDGE, payload])
    hit = client.db.execute("SELECT response FROM responses WHERE key=?", (key,)).fetchone()
    if hit is not None:
        if hit[0] not in ("KEEP", "DROP"):
            raise ValueError("invalid cached judge decision")
        client.cache_hits += 1
        return hit[0]
    choice = client.client.chat.completions.create(**payload).choices[0]
    if choice.finish_reason != "stop":
        raise ValueError(f"judge did not finish normally: {choice.finish_reason}")
    result = json.loads(choice.message.content or "")
    if not isinstance(result, dict) or set(result) != {"decision"} or result["decision"] not in ("KEEP", "DROP"):
        raise ValueError("judge returned an invalid structured decision")
    answer = result["decision"]
    with client.db:
        client.db.execute("INSERT INTO responses VALUES (?, ?)", (key, answer))
    client.calls += 1
    return answer


@lru_cache(maxsize=4)
def resolve_model(models, model_digest):
    """Check the Ollama manifest and its GGUF blob before registering a run."""
    if model_digest != QWEN_MANIFEST:
        raise ValueError("exact A/B requires the registered Qwen2.5 7B Q4_K_M template and weights")
    directory = Path(models).expanduser().resolve()
    library = directory / "manifests/registry.ollama.ai/library/qwen2.5"
    for tag in ("7b", "latest"):
        manifest = library / tag
        if manifest.is_file() and sha(manifest) == model_digest:
            break
    else:
        raise ValueError(f"no matching Qwen2.5 manifest in {library}; check --ollama-models")
    layer, = [item for item in json.loads(manifest.read_text())["layers"]
              if item["mediaType"] == "application/vnd.ollama.image.model"]
    checksum = layer["digest"].removeprefix("sha256:")
    blob = directory / "blobs" / ("sha256-" + checksum)
    if sha(blob) != checksum:
        raise ValueError("Ollama GGUF checksum mismatch")
    return {"path": str(blob), "sha256": checksum, "llama_cpp": LLAMA_VERSION}


def gate_settings(policy, model_identity, models, context, gpu_layers):
    config = {"scorer_sha256": sha(__file__), "protocol": GATES[policy]}
    if policy == "llm_judge_gate":
        return config
    weights = resolve_model(models, model_identity["digest"])
    return {**config, "weights": weights, "context": context, "gpu_layers": gpu_layers}


class ABScorer:
    """Extract the unnormalized next-token logits for the literal tokens A and B."""

    def __init__(self, settings):
        import llama_cpp

        weights = settings["weights"]
        if llama_cpp.__version__ != weights["llama_cpp"] or sha(weights["path"]) != weights["sha256"]:
            raise ValueError("registered llama-cpp-python version or GGUF changed")
        if settings["gpu_layers"] and not llama_cpp.llama_supports_gpu_offload():
            raise ValueError("GPU layers requested with a CPU-only llama.cpp build")
        self.model = llama_cpp.Llama(model_path=weights["path"], n_ctx=settings["context"], n_threads=6,
                                     n_threads_batch=8, n_gpu_layers=settings["gpu_layers"], verbose=False)
        self.labels = []
        for label in (b"A", b"B"):
            ids = self.model.tokenize(label, add_bos=False)
            if len(ids) != 1 or self.model.detokenize(ids) != label:
                raise ValueError(f"{label!r} must be a single token")
            self.labels.append(ids[0])
        if self.labels[0] == self.labels[1]:
            raise ValueError("A and B have the same token id")

    def __call__(self, prompt):
        if [m["role"] for m in prompt] != ["system", "user"]:
            raise ValueError("expected a system and user turn")
        model = self.model
        tokens = []
        for turn in prompt:
            tokens.extend(model.tokenize(f"<|im_start|>{turn['role']}\n".encode(), add_bos=False, special=True))
            tokens.extend(model.tokenize(turn["content"].encode(), add_bos=False, special=False))
            tokens.extend(model.tokenize(b"<|im_end|>\n", add_bos=False, special=True))
        tokens.extend(model.tokenize(b"<|im_start|>assistant\n", add_bos=False, special=True))
        if len(tokens) > model.n_ctx():
            raise ValueError(f"untruncated A/B prompt needs {len(tokens)} tokens, context is {model.n_ctx()}")
        # Reuse only the exact prefix. Always evaluate the last token for fresh logits.
        model.n_tokens = model.longest_token_prefix(model.input_ids[:model.n_tokens], tokens[:-1])
        model.eval(tokens[model.n_tokens:])
        # llama-cpp-python 0.3.16 does not populate .scores when logits_all=False.
        logits = model._ctx.get_logits_ith(-1)
        if not logits:
            raise RuntimeError("llama.cpp returned no logits for the final prompt token")
        a, b = (float(logits[i]) for i in self.labels)
        if not math.isfinite(a - b):
            raise ValueError("nonfinite A/B logits")
        return a - b  # log softmax(A) - log softmax(B); the normalizer cancels.
