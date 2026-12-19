"""Offline fixture only. No model downloads, real chat client or network."""
import io
import json
import logging
import os
from contextlib import ExitStack, closing, redirect_stdout, redirect_stderr
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run
from run import native, digest, read, save, sha, bank
import worker
import memu_sources as data
from causal_memory_control.interactive_data import files_identity


class Stub:
    failure = None

    def __call__(self, messages, **kwargs):
        seen = any("support-marker" in m.content for m in messages)
        return "Finish[REFUTES]" if seen else "Finish[SUPPORTS]"

    def embed_documents(self, texts):
        return [[1., 0.] for _ in texts]

    def embed_query(self, query):
        return [1., 0.]


class TinyEncoder:
    def __init__(self, *a, **kw):
        pass

    def embed(self, text):
        return [0., 1.] if "support-marker" in text else [1., 0.]

    def config(self):
        return dict(type="sentence-transformer-chunk-mean-v1", model="stub",
                    revision=None, dimensions=2, chunk_tokens=192)

    def close(self):
        pass


class Episode:
    def __init__(self, task, repo, steps):
        self.max_trials = steps
        self.task_description = self.task_main = task["id"]
        self.initial_fingerprint = digest(task["id"])

    def reset(self):
        self.steps = self.invalid_actions = 0
        self.won = False

    def process_action(self, action):
        return action

    def step(self, action):
        self.steps += 1
        self.won = "SUPPORTS" in action
        return "obs", float(self.won), self.steps >= self.max_trials

    def feedback(self):
        return float(self.won), self.won, "feedback"

    def result(self):
        return dict(progress=.5, success=float(self.won), won=self.won,
                    steps=self.steps, invalid_actions=0)

    def close(self):
        pass


def fixture(root):
    support = root / "seed"
    save(support / "causal_snapshot_manifest.json", dict(support_ids=[0], build_seed=42, memory_records=1,
         support_runs=[dict(claim_id=0, decision_raw_output="Finish[SUPPORTS]", prediction="SUPPORTS",
                            reward=1., success=True)]))
    fp = root / "sample.jsonl"
    fp.write_text("".join(json.dumps(dict(id=i, claim=f"claim {i}" if i else "support-marker",
                                        label="SUPPORTS")) + "\n" for i in range(12)))
    src = root / "dynamic/fever"
    spec = dict(dataset="fever", schema=native.benchmark.SCHEMA, repo=str(Path.cwd()), gpu=None,
         host=dict(graph_type="Chain", node_num=3, successful_topk=1, failed_topk=0,
                   insights_topk=1, use_projector=False, use_critic=False, threshold=0.),
         model="stub", endpoint="offline", embedding_model="stub", temperature=0.,
         evaluation_seed=100, order_seed=71, commit_every=4, support_records=1,
         split=dict(support=["0"], fit=list(map(str, range(1, 9))), dev=["9"], test=["11", "10"]),
         data=str(fp), source_sha256={str(fp): sha(fp)}, source_memory=str(support),
         source_memory_sha256=files_identity(support), implementation_sha256=native.benchmark.implementation_identity("fever"),
         train_seed=11, train_device="cpu", ensemble_size=2, st_options=dict(hidden_sizes=[4], epochs=1, beta=.01),
         semantic_model="stub", semantic_revision=None, semantic_chunk_tokens=192, diagnostic_seed=7, repeats=2)
    save(src / "manifest.json", spec)
    save(src / "model_identity.json", {"digest": "offline"})
    native.benchmark.initial_memory(src, spec, create=True)
    return src, spec


def dispatch(root, temp, run, endpoint, **job):
    fake = Stub()
    if run["phase"] == "train":
        rows = [r for p in sorted((root.parent / "collect").glob("batch-*/rows.json")) for r in read(p)]
        assert digest(rows) == run["provenance"]["labels_digest"]
        worker.train(root, run["spec"], rows, run["provenance"])
        return
    memory = worker.make_memory(temp / "live", fake, fake)
    if run["phase"] == "support":
        worker.replay(memory, fake, read(root / "support.json"))
        return
    with ExitStack() as st:
        gate = None
        if run["phase"] == "memu":
            gate = st.enter_context(closing(worker.load_policy(run, root / "unused")))
        save(temp / "rows.json", worker.measure(run, job, temp, memory, fake, gate))


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        st = ExitStack()
        cls.addClassCleanup(st.close)
        import threading
        from tqdm import tqdm
        tqdm.set_lock(threading.RLock())
        st.enter_context(patch.object(socket.socket, "connect", side_effect=AssertionError("network disabled")))
        st.enter_context(patch.object(bank, "run_logged", side_effect=AssertionError("subprocess disabled")))
        st.enter_context(patch.dict(os.environ, ANONYMIZED_TELEMETRY="False", OPENAI_API_BASE="offline",
                                   OPENAI_API_KEY="EMPTY", TRANSFORMERS_OFFLINE="1", HF_HUB_OFFLINE="1"))
        for name, mock in {"sentence_transformers": SimpleNamespace(SentenceTransformer=None),
                           "finch": SimpleNamespace(FINCH=None)}.items():
            if name in sys.modules:
                st.callback(sys.modules.__setitem__, name, sys.modules[name])
            else:
                st.callback(sys.modules.pop, name, None)
            sys.modules[name] = mock
        st.enter_context(patch.object(logging, "FileHandler", side_effect=lambda *a, **kw: logging.NullHandler()))
        st.enter_context(patch("causal_memory_control.semantic_features.SentenceTransformerEmbedder", TinyEncoder))
        st.enter_context(patch("causal_memory_control.interactive_envs.Episode", Episode))
        from causal_memory_control.interactive_envs import quiet_native_imports
        quiet_native_imports()

    def setUp(self):
        st = ExitStack()
        self.addCleanup(st.close)
        st.enter_context(redirect_stdout(io.StringIO()))
        st.enter_context(redirect_stderr(io.StringIO()))
        self.root = Path(st.enter_context(TemporaryDirectory())).resolve()
        self.src, self.spec = fixture(self.root)

    def test_all_hosts_and_datasets(self):
        fake = Stub()
        data = self.root / "qa.json"
        save(data, [{"_id": str(i), "question": f"Q{i}?", "answer": "Paris",
                     "context": [["T", ["Paris"]]], "supporting_facts": [["T", 0]]} for i in range(3)])
        for host in run.HOSTS:
            for name in run.COLUMNS:
                with self.subTest(host=host, dataset=name):
                    task = dict(id="1", dataset=name, config={"game_name": "gripper", "task_type": "put"})
                    spec = dict(self.spec, dataset=name, mas_type=host, max_steps=2, few_shots=0, tasks={"1": task},
                                host=dict(self.spec["host"], successful_topk=2), support_records=2)
                    if name in ("hotpotqa", "2wiki"):
                        spec["data"] = str(data)
                    path = self.root / name / host
                    memory = worker.make_memory(path, fake, fake)
                    worker.replay(memory, fake, [dict(query=f"q{i}", state=f"support-marker {i}", steps=[],
                                  seed=1, label=True, feedback="done") for i in range(2)])
                    run_data = dict(spec=spec, phase="collect")
                    rows = worker.measure(run_data, dict(ids=["1"], offset=0, total=1), path, memory, fake)
                    bank.validate(run_data, rows, 0)
                    self.assertEqual(rows[0]["retrieved"], 2)
                    self.assertEqual(rows[0]["exposure_count"], 4 if host == "macnet" else 2)
                    self.assertEqual(len(rows[0]["repeats"][0]["single_drop"]), 2)
                    self.assertEqual(memory.memory_size, 3)
                    self.assertNotIn("answer", rows[0]["task_config"])
                    self.assertNotIn("label", rows[0]["task_config"])

    def test_empty_retrieval(self):
        fake = Stub()
        memory = worker.make_memory(self.root / "empty", fake, fake)
        worker.replay(memory, fake, [dict(query="q", state="failed", steps=[], seed=1, label=False, feedback="")])
        config = dict(spec=dict(self.spec, mas_type="macnet"), phase="collect")
        rows = worker.measure(config, dict(ids=["1"], offset=0, total=1), self.root, memory, fake)
        bank.validate(config, rows, 0)
        self.assertEqual(rows[0]["team_utility"], [])
        with patch.object(bank, "evaluate", return_value=rows), patch.object(run, "checkpoint") as fit:
            summary, _, _ = run.experiment(SimpleNamespace(stage="all", endpoint=None), self.root,
                                            dict(config, fold=None), None)
            self.assertEqual(summary["status"], "insufficient_candidates")
            fit.assert_not_called()

    def test_table(self):
        args = run.parse(["--output-dir", str(self.root)])
        results = {}
        for host in args.hosts:
            for name in args.datasets:
                def row(value):
                    return dict(task_id="a", initial_fingerprint="b", retrieved=1,
                                outcome={k: value for k in native.METRICS[name]})
                results[host, name] = [({"status": "complete"}, [row(.12346)], [row(.23454)])]
        run.report(args, results)
        tex = (self.root / "table4.tex").read_text()
        self.assertEqual(tex.count(r"23.45\memuUp{11.11}"), 14)
        self.assertEqual(run.delta_tex(50, -1.5), r"50.00\memuDown{1.50}")
        self.assertEqual(run.delta_tex(50, 0), r"50.00\memuSame")

    def test_interactive_support(self):
        for name in ("alfworld", "pddl"):
            root = self.root / name
            split = dict(support=["0"], fit=["1"], dev=["2"], test=["3"])
            config = dict(split=split, order=split)
            row = dict(task_id="0", query="Q", outcome={"success": 1.}, seed=7, drop_ids=[],
                trajectory=[dict(action="do", observation="ok", step_reward=1)],
                message_graph=dict(task_main="Q", task_description="S", label=True, task_trajectory="\n\n>do\nok\n>"))
            if name == "pddl":
                sub = root / "support/task-0000"
                job = dict(config=config, partition="support", index=0, job="advance", task=dict(id="0"))
                save(sub / "request.json", job)
                save(sub / "row.json", row)
                save(sub / "complete.json", dict(input_digest=digest(job), post_sha256={},
                    artifact_sha256={"row.json": sha(sub / "row.json")}))
                inputs = {}
            else:
                original = self.root / "source/alfworld"
                episode = original / "support/attempts/unique/episode.json"
                save(episode, row)
                marker = original / "support/committed/0000.json"
                save(marker, dict(directory="support/attempts/unique/committed", config_digest="original",
                                  task_id="0", episode_sha256=sha(episode)))
                save(original / "snapshot.json", dict(config_digest="original", support_ids=["0"],
                                                      support_episode_sha256={marker.name: sha(marker)}))
                partial = root / "alfworld/snapshot.json"
                save(partial, dict(source_snapshot_sha256=sha(original / "snapshot.json")))
                copied = root / "benchmark_manifest.json"
                save(copied, dict(partial_diagnostic=dict(source_dir=str(original.parent))))
                inputs = {str(p): sha(p) for p in [partial, copied]}
            save(root / "manifest.json", config)
            r = dict(spec={"dataset": name, "split": split, "support_records": 1, "source_sha256": inputs},
                     source_manifest=str(root / "manifest.json"))
            record, = data.support_records(r)
            self.assertEqual(record["steps"], row["trajectory"])

    def test_qa_sources(self):
        for name in ("hotpotqa", "2wiki"):
            base = self.root / name
            path = base / "questions.json"
            save(path, [{"_id": str(i), "question": f"Q{i}?", "answer": "Paris",
                         "context": [["T", ["Paris"]]], "supporting_facts": [["T", 0]]} for i in range(5)])
            snapshot = base / "g-memory/causal_snapshot_manifest.json"
            save(snapshot, dict(support_ids=[0], build_seed=42, memory_records=1,
                support_runs=[dict(task_id=0, decision_raw_output="Finish[Paris]", prediction="Paris", reward=1., success=True)]))
            s = dict(self.spec, dataset=name, data=str(path),
                     split=dict(support=["0"], fit=["1"], dev=["2"], test=["3"]))
            save(base / "manifest.json", s)
            r = dict(spec=s, source_manifest=str(base / "manifest.json"), initial_memory=str(snapshot.parent))
            record, = data.support_records(r)
            self.assertTrue(record["label"])
            split = base / "split.json"
            save(split, {"split": s["split"]})
            s.update(source_memory=str(snapshot.parent), source_memory_sha256=files_identity(snapshot.parent),
                     source_sha256={str(f): sha(f) for f in [path, split]},
                     implementation_sha256=native.benchmark.implementation_identity(name))
            if name == "2wiki":
                for key, (old, new) in data.WIKI_VERSIONS.items():
                    k = f"causal_memory_control/experiments/{key}.py"
                    if s["implementation_sha256"][k] == new:
                        s["implementation_sha256"][k] = old
            save(base / "manifest.json", s)
            save(base / "model_identity.json", {"digest": "offline"})
            native.benchmark.initial_memory(base, s, create=True)
            verified = data.qa_stream(base, self.root / "results", name)
            self.assertEqual(data.support_records(verified), [record])
            path.write_text("[]")
            with self.assertRaisesRegex(ValueError, "questions changed"):
                data.qa_stream(base, self.root / "results", name)
            s["split"]["test"] = ["0"]
            save(base / "manifest.json", s)
            with self.assertRaisesRegex(ValueError, "overlapping"):
                data.support_records(r)

    def test_full_pipeline(self):
        out = self.root / "results"
        original = files_identity(self.src)
        args = run.parse(["--datasets", "fever", "--dynamic-source", str(self.src.parent), "--output-dir", str(out)])
        with patch.object(run, "parse", return_value=args), patch.object(bank, "launch", side_effect=dispatch) as emit, \
                patch.object(native, "model_identity", return_value={"digest": "offline"}) as probe:
            run.main()
            self.assertFalse(out.exists())
            probe.assert_not_called()
            args.stage = "smoke"
            run.main()
            self.assertFalse(list(out.glob("table4*")))
            args.stage = "all"
            def interrupted(*a, **job):
                if job.get("offset") == 4:
                    raise KeyboardInterrupt
                dispatch(*a, **job)
            with patch.object(bank, "launch", side_effect=interrupted), self.assertRaises(KeyboardInterrupt):
                run.main()
            folder = out / "formal/fever"
            first = folder / "macnet/collect/batch-000004/rows.json"
            checksum = sha(first)
            emit.reset_mock()
            run.main()
            self.assertEqual(emit.call_args_list[0].kwargs["offset"], 4)
            self.assertEqual(sha(first), checksum)
            for host in run.HOSTS:
                path = folder / host
                meta = read(path / "train/checkpoint.json")["training_metadata"]
                self.assertEqual(meta["training_mas_type"], host)
                self.assertEqual(meta["memory"], "metagpt")
                self.assertEqual(meta["policy_calibration"]["calibration_task_ids"], ["9"])
                self.assertEqual(meta["coverage"]["fit"]["harmful"], 8)
                self.assertEqual(meta["test_task_ids"], ["11", "10"])
                for arm in ("baseline", "memu"):
                    rows = read(path / arm / "batch-000002/rows.json")
                    self.assertEqual([r["memory_records_before"] for r in rows], [1, 2])
                    self.assertTrue(all(r["retrieved"] == 1 for r in rows))
            emit.reset_mock()
            run.main()
            emit.assert_not_called()
            probe.reset_mock()
            args.stage = "report"
            run.main()
            probe.assert_not_called()
            report, = out.glob("table4*.json")
            self.assertEqual(len(read(report)["results"]), 2)
            self.assertEqual(original, files_identity(self.src))
            first.write_text("[]")
            with self.assertRaisesRegex(ValueError, "changed batch"):
                run.main()


if __name__ == "__main__":
    unittest.main()
