# Dynamic G-Memory follow-up experiments

Run from the repository root in the existing G-Memory environment. The commands reuse the registered host, frozen support library, and original Semantic ST checkpoint for each dataset. Set `--source-dir` if your artifacts live outside the paths registered by `run_native_st_benchmark.py`. Pass your existing Ollama endpoint for rollout stages.

## 1. Dynamic baselines

```bash
python -u -m causal_memory_control.run_dynamic_memory_experiments baselines \
  --dataset hotpotqa \
  --initial-memory support \
  --endpoint http://127.0.0.1:11454/v1 \
  --output-dir causal_memory_control/results/dynamic_baselines_hotpotqa_v1 \
  --stage evaluate
```

Each policy starts from a separate copy of the same support library and writes the trajectory it actually executes. The six policies are Always Use, original Semantic ST, Always Global Drop, Random Matched, Random Single, and Similarity Matched. Random Matched uses the ST arm's per-task trajectory and insight budgets and samples from its own ST-eligible candidates. Similarity Matched uses the same quotas and drops candidates with the lowest query cosine similarity. Random Single samples one ST-eligible candidate whenever one is present. The report records budget shortfalls when independent histories yield insufficient candidates of a requested type.

Replace `hotpotqa` in the dataset and output arguments to run ALFWorld, FEVER or PDDL. For ALFWorld and PDDL, copy the graph type and node count from the original dynamic run if they differ from the defaults.

## 2. Dynamic error audit

```bash
python -m causal_memory_control.run_dynamic_memory_experiments audit \
  --dataset alfworld \
  --online-dir causal_memory_control/results/online_st_gpu4_v1/alfworld \
  --static-dir causal_memory_control/results/alfworld_partial845_v1 \
  --output-dir causal_memory_control/results/dynamic_error_audit_alfworld_v1
```

Use the actual online result directory containing `manifest.json`. The audit reads published batches and runs offline. Supply the original static result directory or use repeatable `--static-log` arguments for the corresponding `memory_gate.jsonl` or `policies.jsonl` files. It exports `audit.md`, `audit.json`, and `harmed_tasks.json`. The JSON includes whole-cohort and matched-task distributions for utility, uncertainty, candidate composition, source success, and drop rates, along with task and grouped bootstrap intervals. Candidate origin is determined by exact content identity against the registered support snapshot. Modified insights and newly inserted content share one audit category. An unavailable support snapshot yields unknown origin.

## 3. Shared dynamic snapshots

```bash
python -u -m causal_memory_control.run_dynamic_memory_experiments snapshots \
  --dataset hotpotqa \
  --initial-memory support \
  --endpoint http://127.0.0.1:11454/v1 \
  --development-count 40 --repeats 2 --commit-every 5 \
  --output-dir causal_memory_control/results/dynamic_snapshot_hotpotqa_v1 \
  --stage evaluate
```

Run a separate ALFWorld job by changing the dataset and output arguments. The development sample is drawn before scoring ST. It excludes support, fitted training, previous development and registered test tasks. ALFWorld uses unused training tasks outside registered test scenes. Use `--alfworld-dev-scope scene` when additional scenes are available and scene separation from training is needed. FEVER and HotpotQA accept an independent context-supplied QA source via `--development-data`. The existing PDDL five-fold experiment reserves all 60 problems for outer testing, so experiment 3 requires additional PDDL development data to extend to that benchmark.

The Always Use reference stores its experience after capturing each task's retrieval. A read-only copy of those ordered candidates supplies the same-snapshot ST, budget-matched random and single-candidate branches. Every candidate selected by ST is measured separately. Up to `--exploration-candidates` unselected eligible candidates are sampled per task, including tasks where ST keeps everything. Repeats use matched rollout seeds. The output `dynamic_team_utility.json` contains measured `Team U = R_keep - R_single_drop` and the corresponding drop gain. Bundle-drop effects are reported separately from single-candidate utility.

## Planning, resuming, and reporting

Use `--stage plan` with the same rollout arguments to validate the registered artifacts and review the task IDs. Repeat the identical evaluation command after interruption to resume from its last committed batch. Use `--stage report` to print completed results. For a smaller baseline pilot add `--task-limit 5` and use a separate output directory. For independent policy-run replicates, choose a new output directory and pass `--rollout-seed` or `--order-seed` consistently to the paired policies. The reported confidence intervals describe paired task variation within a run.
