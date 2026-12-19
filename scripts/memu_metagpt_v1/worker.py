"""One isolated batch of native MetaGPT-M, or a separate training process."""
import os
import statistics
import sys
from contextlib import ExitStack, closing
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))
from causal_memory_control.experiments import run_autogen_retrained_st as auto
from causal_memory_control.experiments import run_native_gmemory_dynamic as native
from causal_memory_control.interactive_data import digest, save, sha
from causal_memory_control.interactive_progress import show_progress
from causal_memory_control.gmemory_adapter import GMemoryRetrievalAdapter
from causal_memory_control.runtime_gate import GMemoryExposureGate

read = native.stream.read


class MetaAdapter(GMemoryRetrievalAdapter):
    @staticmethod
    def _trajectory(message, index):
        item = GMemoryRetrievalAdapter._trajectory(message, index)
        return replace(item, metadata=dict(item.metadata, memory_schema_version="metagpt-native"))


def meta_event(event):
    # The shared event constructors otherwise hard-code the old retrieval source.
    return replace(event, retrieval=replace(event.retrieval, source="metagpt"))


class MetaGate(GMemoryExposureGate):
    def _build_event(self, *args, **kwargs):
        return meta_event(super()._build_event(*args, **kwargs))


class ExposureHook:
    """Apply only post-retrieval decisions. In the baseline, return the native tuple intact."""
    def retrieve_memory(self, **kwargs):
        result = super().retrieve_memory(**kwargs)
        if result[1] or result[2] or any(m.label is not True for m in result[0]):
            raise ValueError("expected native successful trajectories only")
        filtered = self.apply_retrieval_gate(result, query_task=kwargs["query_task"],
                                              task_state=self.current_task_context.task_description)
        retrieved = MetaAdapter().adapt(result).successful_ids
        self.counts.append((list(retrieved), len(filtered[0])))
        return filtered


def make_memory(directory, client, embedding):
    from mas.memory.mas_memory.metagpt import MetaGPTMASMemory

    class ObservedMetaGPT(ExposureHook, MetaGPTMASMemory):
        @property
        def memory_size(self):
            return self.main_memory._collection.count()

    return ObservedMetaGPT(namespace="metagpt", global_config={
        "working_dir": str(directory.parent), "persist_dir": str(directory), "read_only": False
    }, llm_model=client, embedding_func=embedding)


def replay(memory, client, records):
    for i, item in enumerate(records, 1):
        client.experiment_seed = item["seed"]
        memory.init_task_context(item["query"], item["state"])
        for step in item["steps"]:
            memory.move_memory_state(step["action"], step["observation"], reward=step["step_reward"])
        memory.save_task_context(item["label"], feedback=item["feedback"])
        memory.backward(item["label"])
        if i % 10 == 0 or i == len(records):
            show_progress("MetaGPT-M support", i, len(records))
    if memory.memory_size != len(records):
        raise ValueError("support replay size mismatch")


def rollout(spec, task, memory, client, module, seed, gate):
    memory.counts = []
    row = native.episode(spec, spec["mas_type"], task, memory, client, seed, gate, module=module)
    if client.failure:
        raise RuntimeError("a model request failed during native scheduling") from client.failure
    (ids, kept), = memory.counts
    n = len(ids)
    decisions = row.pop("decisions", [])
    drops = [d["memory_id"] for d in decisions if d["action"] == "DROP"]
    if (n - kept != len(drops) or (gate is not None and [d["memory_id"] for d in decisions] != ids)
            or any(d["memory_type"] != "trajectory" for d in decisions)):
        raise ValueError("incorrect trajectory exposure counts")
    return dict(row, seed=seed, retrieved=n, retrieved_ids=ids, kept=kept, drop_ids=drops, decisions=decisions)


def collect(spec, task, memory, client, module, path):
    from causal_diagnostic.memory import FrozenBranchMemory
    from causal_memory_control.features import task_context_metadata

    class Replay(ExposureHook, FrozenBranchMemory):
        pass

    before, seed = memory.memory_size, spec["diagnostic_seed"]
    adapter = MetaAdapter()
    metric, task_id = native.METRICS[spec["dataset"]][0], str(task["id"])

    def branch(bank, at_seed, reference=None, drops=()):
        gate = auto.BranchGate(adapter, path, task_id, at_seed, drops=drops,
                               reference=reference, capture=reference is None)
        row = rollout(spec, task, bank, client, module, at_seed, gate)
        row.update(gate.observed, task_config=task_context_metadata(gate._task_config),
                   retrieval_fingerprint=gate._retrieval_fingerprint,
                   exposure_count=len(gate.exposure_agent_ids))
        if reference is not None:
            native.stream.matched(row, reference, list(drops))
        elif row["drop_ids"]:
            raise ValueError("the live diagnostic rollout must retain all trajectories")
        return row, gate.frozen

    # Exactly the first full-retention episode advances the diagnostic bank.
    base, frozen = branch(memory, seed)
    ids = [c["memory_id"] for c in base["candidates"]]

    def probe(at_seed, drops=()):
        fixed = Replay(frozen_retrieval=frozen, memory_records=before)
        return branch(fixed, at_seed, base, drops)[0]["outcome"]

    trials = []
    for at_seed in range(seed, seed + spec["repeats"]):
        use = base["outcome"] if at_seed == seed else probe(at_seed)
        trials.append(dict(seed=at_seed, keep=use,
                           single_drop={key: probe(at_seed, (key,)) for key in ids}))
    use, drop = returns(task_id, metric, ids, trials)
    return dict(base, metric=metric, q_use=use, q_drop=drop,
                team_utility=[use - v for v in drop], repeats=trials)


def returns(task_id, metric, ids, trials):
    def score(outcome):
        return native.stream.score(dict(task_id=task_id, outcome=outcome), metric)
    return (statistics.mean(score(t["keep"]) for t in trials),
            [statistics.mean(score(t["single_drop"][k]) for t in trials) for k in ids])


def measure(run, job, path, memory, client, gate=None):
    spec, phase = run["spec"], run["phase"]
    name, ids = spec["dataset"], job["ids"]
    if (phase == "memu") != (gate is not None):
        raise ValueError("wrong deployment gate")
    if name == "pddl":
        module, tasks = None, [spec["tasks"][k] for k in ids]
    else:
        module, tasks = native.stream.batch_tasks(spec, ids)
    if [str(t["id"]) for t in tasks] != ids:
        raise ValueError("task order changed")
    rows = []
    for index, task in enumerate(tasks, job["offset"]):
        before = memory.memory_size
        if before != spec["support_records"] + index:
            raise ValueError("unexpected bank size")
        if phase == "collect":
            row = collect(spec, task, memory, client, module, path)
            row["partition"] = "fit" if index < len(spec["split"]["fit"]) else "dev"
        else:
            row = rollout(spec, task, memory, client, module, spec["evaluation_seed"], gate)
        row.update(memory_records_before=before, memory_records_after=memory.memory_size)
        rows.append(row)
        show_progress(f"{spec['mas_type']}/{name}/{phase}", index + 1, job["total"], row["task_id"])
    return rows


def train(root, spec, rows, provenance):
    from causal_memory_control.csm_st_worker import dedup_identity
    from causal_memory_control.estimator import PotentialOutcomeExample
    from causal_memory_control.interactive_runtime import event_from_row
    from causal_memory_control.runtime_gate import save_gate_checkpoint
    from causal_memory_control.semantic_features import SemanticTeamFeatureBuilder, SentenceTransformerEmbedder
    from causal_memory_control.st_estimator import STUtilityEstimator
    from causal_memory_control.train_gate import _calibrate_policy

    settings = native.stream.encoder_spec(spec)
    with closing(SentenceTransformerEmbedder(**settings, cache_path=root / "semantic.sqlite")) as encoder:
        builder = SemanticTeamFeatureBuilder(encoder)
        examples = {"fit": [], "dev": []}
        for row in rows:
            for i, q_drop in enumerate(row["q_drop"]):
                event = meta_event(event_from_row(row, i))
                examples[row["partition"]].append(PotentialOutcomeExample(
                    builder.build(event), row["q_use"], q_drop, event.event_id, row["task_id"]))
        options = spec.get("st_options", {"hidden_sizes": [128, 64], "epochs": 10, "beta": .01})
        model = STUtilityEstimator(**options, ensemble_size=spec.get("ensemble_size", 12),
            min_samples=native.stream.MIN_FIT, seed=spec["train_seed"], residual_noise_scale=0.,
            device=spec["train_device"])
        if not model.fit(examples["fit"], progress=True):
            raise ValueError("insufficient fit samples")
        calibration = _calibrate_policy(model, examples["dev"], kappas=(0., .5, 1., 1.96), max_drops=1)
        meta = dict(provenance, encoder_identity=dedup_identity(encoder, settings),
                    policy_calibration=calibration, candidate_kinds=["trajectory"])
        save(root / "training_summary.json", dict(metadata=meta, estimator_config=model.config,
             diagnostics=model.training_diagnostics, contrastive_pairs=model.contrastive_pairs,
             loss_history=model.loss_history))
        save_gate_checkpoint(root / "checkpoint.json", model, feature_version=3,
                             feature_config={"encoder": encoder.config()}, training_metadata=meta)


def load_policy(run, cache):
    from causal_memory_control.native_st_gate import saved_st_policy
    from causal_memory_control.csm_st_worker import dedup_identity
    st = run["st"]
    if sha(st["checkpoint"]) != st["sha256"]:
        raise ValueError("checkpoint changed")
    settings = saved_st_policy(native.benchmark.checkpoint_payload(st["checkpoint"]))
    if any(st[k] != v for k, v in settings.items()):
        raise ValueError("saved development rule changed")
    gate = MetaGate.from_checkpoint(st["checkpoint"], mode="learned", semantic_cache_path=cache, **settings)
    gate.adapter = MetaAdapter()
    if dedup_identity(gate.feature_builder.embedder, native.stream.encoder_spec(run["spec"])) != st["encoder_identity"]:
        gate.close()
        raise ValueError("deployment encoder differs from training")
    return gate


def main(path):
    if sys.platform == "darwin":
        raise SystemExit("Server execution only")
    native.offline_models()
    job = read(path)
    root, batch = Path(job["manifest"]).parent, path.parent
    run = read(job["manifest"])
    if digest(run) != job["identity"]:
        raise ValueError("registration changed")
    spec = run["spec"]
    if spec["gpu"] is not None:
        os.environ.setdefault("CUDA_VISIBLE_DEVICES", "" if spec["gpu"] == "cpu" else str(spec["gpu"]))
        os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ.update(ANONYMIZED_TELEMETRY="False", OPENAI_API_KEY="EMPTY",
                      OPENAI_API_BASE=job["endpoint"] or "offline")
    if run["phase"] == "train":
        rows = [r for f in sorted((root.parent / "collect").glob("batch-*/rows.json")) for r in read(f)]
        if digest(rows) != run["provenance"]["labels_digest"]:
            raise ValueError("training labels changed")
        train(root, spec, rows, run["provenance"])
        return

    from causal_memory_control.interactive_envs import quiet_native_imports
    quiet_native_imports()
    from causal_diagnostic.oracle_recipient.seeded_client import SeededCachedChat
    from mas.utils import EmbeddingFunc

    class CheckedChat(SeededCachedChat):
        failure = None

        def __call__(self, *args, **kwargs):
            if self.failure:
                raise RuntimeError("prior request failed") from self.failure
            try:
                response = super().__call__(*args, **kwargs)
                if not response.strip():
                    raise ValueError("empty model response")
                return response
            except Exception as exc:
                self.failure = exc
                raise

    with ExitStack() as stack:
        client = stack.enter_context(closing(CheckedChat(spec["model"], root.parent / "responses.sqlite",
            experiment_seed=spec["evaluation_seed"], api_base=job["endpoint"], api_key="EMPTY")))
        memory = make_memory(batch / "live", client, EmbeddingFunc(spec["embedding_model"]))
        if run["phase"] == "support":
            history = read(root / "support.json")
            if digest(history) != run["support_digest"]:
                raise ValueError("changed support history")
            replay(memory, client, history)
        else:
            gate = (stack.enter_context(closing(load_policy(run, root / "semantic.sqlite")))
                    if run["phase"] == "memu" else None)
            save(batch / "rows.json", measure(run, job, batch, memory, client, gate))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
