import importlib
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from causal_memory_control import run_2wiki as cli, dynamic_st_stream as stream
from causal_memory_control.interactive_data import save, sha
from causal_memory_control.tests.test_dynamic_st_benchmark import spec, FixedEmbedding, TinyEncoder
from causal_memory_control.tests.test_autogen_retrained_st import ContextChat


def example(i):
    return {"_id": str(i), "question": f"Where {i}?", "answer": "Paris",
            "context": [["City", ["Paris is a city."]]], "supporting_facts": [["City", 0]],
            "type": ("comparison","inference","compositional","bridge-comparison")[i % 4]}


class WikiTest(unittest.TestCase):
    def test_mirror(self):
        import json
        from scripts import download_2wiki as download
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            self.skipTest("Optional mirror dependency pyarrow is missing")
        with TemporaryDirectory() as d:
            root = Path(d)
            (root/"downloads").mkdir()
            hashes = {}
            for i, name in enumerate(("train", "dev")):
                row = example(i)
                for key in ("context", "supporting_facts"):
                    row[key] = json.dumps(row[key])
                path = root/"downloads"/(name+".parquet")
                pq.write_table(pa.Table.from_pylist([row]), path)
                hashes[name] = path.stat().st_size, sha(path)
            with patch.dict(download.PARQUET, hashes):
                download.main(["--output-dir",d,"--mirror"])
                self.assertEqual(cli.read(root/"raw/train.json"), [example(0)])
                path.write_bytes(b"broken")
                with self.assertRaisesRegex(ValueError, "unexpected cached file"):
                    download.main(["--output-dir",d,"--mirror"])

    def test_full_sample(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            save(root/"train.json", [example(i) for i in range(1200)] +
                 [dict(example(5000), question=" WHERE 1200? "), dict(example(5001), supporting_facts=[["X", 4]])])
            save(root/"dev.json", [example(i) for i in range(1200,1500)])
            data, split = cli.sample(root, root)
            self.assertEqual(split, cli.sample(root, root)[1])
            self.assertEqual({k:len(v) for k,v in split.items()}, cli.SIZES)
            rows = cli.read(data)
            self.assertEqual(len({r["question"].lower().strip() for r in rows}), 1400)
            self.assertTrue(all(int(rows[int(i)]["_id"]) >= 1200 for i in split["test"]))
            self.assertEqual(set(cli.read(root/"split.json")["types"]["test"].values()), {75})
            module, tasks = stream.batch_tasks({"dataset":"2wiki","data":str(data)}, ["1100"])
            self.assertIn("2WikiMultiHopQA", tasks[0]["task_main"])
            self.assertNotIn("HotpotQA", module.HOTPOTQA_SYSTEM_PROMPT)
            self.assertNotIn("supporting_facts", tasks[0]["task_description"])

    def test_dynamic_hosts(self):
        from causal_memory_control.interactive_envs import quiet_native_imports
        quiet_native_imports()
        from causal_diagnostic.hotpotqa_oracle_recipient import build_snapshot as snapshot
        from causal_memory_control.experiments import run_autogen_retrained_st as auto
        def module_run(module, *args):
            importlib.import_module(module).main(list(map(str, args)))
        def worker(command, *args, **kwargs):
            target = stream if command[3].endswith("run_dynamic_st_benchmark") else importlib.import_module(command[3])
            target.batch_worker(Path(command[-1]))
        with TemporaryDirectory() as d, ExitStack() as stack:
            root = Path(d).resolve()
            template = spec("hotpotqa")
            template["host"].update(node_num=2, threshold=0.)
            save(root/"template.json", dict(template, schema=cli.benchmark.SCHEMA))
            source = {}
            for name, indices in (("train",range(11)), ("dev",range(11,14))):
                path = root/"raw"/(name+".json")
                save(path, [example(i) for i in indices])
                source[name] = {"sha256":sha(path)}
            save(root/"download_manifest.json", {"splits":source})
            stack.enter_context(patch.dict(cli.SIZES, support=2, fit=8, dev=1, test=3))
            stack.enter_context(patch.object(sys, "argv", ["test", "--data-dir", str(root),
                "--template", str(root/"template.json"), "--output", str(root/"run")]))
            for obj in (cli,auto,auto.native,importlib.import_module("causal_memory_control.interactive_runtime")):
                stack.enter_context(patch.object(obj, "model_identity", return_value={"digest":"fixture"}))
            for key, value in (("mas.utils.EmbeddingFunc",FixedEmbedding),
                ("causal_diagnostic.oracle_recipient.seeded_client.SeededCachedChat",ContextChat),
                ("causal_memory_control.interactive_progress.run_logged",worker),
                ("causal_memory_control.semantic_features.SentenceTransformerEmbedder",lambda *a,**kw:TinyEncoder())):
                stack.enter_context(patch(key,value))
            stack.enter_context(patch.object(snapshot,"SeededCachedChat",ContextChat))
            stack.enter_context(patch.object(snapshot,"EmbeddingFunc",FixedEmbedding))
            stack.enter_context(patch.object(cli,"run",module_run))
            cli.main()
            with patch("causal_memory_control.interactive_progress.run_logged",side_effect=AssertionError):
                cli.main()
            for host in ("macnet","autogen"):
                results = cli.read(root/"run/table"/host/"exposure_results.json")["datasets"]["2wiki"]
                self.assertEqual(set(results),set(cli.POLICIES.split(",")))
                self.assertTrue(all(r["n"]==3 for r in results.values()))
