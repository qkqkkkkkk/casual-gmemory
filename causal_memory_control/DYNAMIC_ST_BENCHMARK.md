# ALFWorld、HotpotQA、FEVER 动态训练 ST

这轮用原实验的 support 库、fit/dev 归属和测试集重新采动态反事实标签。每个数据集训练独立的 Semantic ST，再在动态部署中比较 Always Use 与 Dynamic ST。

| 数据集 | 默认来源 | 动态训练指标 | 测评指标 |
| --- | --- | --- | --- |
| ALFWorld | `alfworld_partial845_v1`，只在原 845 道已完成诊断任务中选 fit/dev | Success | 134 道 `valid_unseen` 内的 Success |
| HotpotQA | `all_trained_gates_with_old_st_retest_v2` 注册的旧 ST 任务划分，复用 `full_gate_benchmark_v1` 的冻结库 | Answer F1 | Answer F1 和 EM |
| FEVER | 同一统一重测根目录内 FEVER 的旧 ST 任务划分和冻结库 | 二分类 Accuracy | Accuracy |

默认对每个数据集按固定 seed 从原分区中选 40 fit、12 dev 和 24 test。`--stage plan` 会打印每个数据集实际使用的 ID、原分区人数和调度次数。`--full` 使用所有注册的 fit/dev 和主测试题。ALFWorld 的额外 500 道场景留出题继续与主测试区分。

1. 每个数据集从复制出的原 support 库开始。按固定顺序处理 fit，最后沿着同一采集流处理 dev。
2. 每题保留原生检索返回的候选列表。第一个 KEEP 分支执行并更新真实 G-Memory。其余 KEEP 重复和逐条 SINGLE DROP 从同一个任务前候选快照重放，使用配对 seed，不会写入在线库。
3. `Team Uᵢ = mean(KEEP) − mean(SINGLE DROPᵢ)`。fit 用来离线训练 MiniLM + 单 U 头 MLP + InfoNCE。dev 只校准 κ 与删除预算，每题最多删一条，dev 没有支持删除的收益时保留全部。默认 `--repeats 1` 是省时 pilot，正式重复采集可用 `--repeats 2` 和新目录。
4. 两个测试策略各自从原 support 库的独立副本开始。在相同测试题、顺序、模型和采样配置下各自追加实际轨迹。测试结果用于汇总，测试轨迹只供该策略后续测试题检索。

## 服务器运行

上传 `run_dynamic_st_benchmark.py`、`dynamic_st_stream.py` 和本文。可一并上传 `tests/test_dynamic_st_benchmark.py` 以运行本地回归测试。服务器使用现有 G-Memory Python 环境及模型缓存。

下面端口是示例。`11452` 可使用你为 PDDL 配好的 Ollama，其余两个改成各自实际可用、已加载相同历史模型 tag 的服务。不同端口只有在 Ollama 实例分别绑定空闲 GPU 时才会真正分摊生成负载。`--gpu 数据集=卡号` 只约束该数据集的 Python 进程（例如 `--gpu alfworld=2`）；训练小 MLP 默认使用 CPU。

```bash
cd /mnt/mydata/hjq/casual-gmemory
conda activate gmemory

dynamic_st=(
  python -u -m causal_memory_control.run_dynamic_st_benchmark
  --output-dir causal_memory_control/results/dynamic_st_three_pilot_v1
  --datasets alfworld,hotpotqa,fever
  --parallel 3
  --endpoint alfworld=http://127.0.0.1:11452/v1
  --endpoint hotpotqa=http://127.0.0.1:11454/v1
  --endpoint fever=http://127.0.0.1:11456/v1
)

"${dynamic_st[@]}" --stage plan
"${dynamic_st[@]}" --stage collect
"${dynamic_st[@]}" --stage train
"${dynamic_st[@]}" --stage evaluate
"${dynamic_st[@]}" --stage report
```

也可一次运行 `"${dynamic_st[@]}" --stage all`。`plan` 不写文件或连接模型服务。`train` 与 `report` 不连接 Ollama。三个任务共享一个 endpoint 时，单个 Ollama 服务可能串行排队，可用 `--parallel 1` 控制负载。若旧结果实际保存在其他目录，用 `--alfworld-source`、`--qa-source`、`--qa-retest` 指定对应根目录。

默认每个数据集最多 364 次诊断团队 episode 和 48 次评测 episode。每个 ALFWorld episode 包含多步代理交互。只有候选齐全时才达到采集上限。`--full` 会显著增加成本，建议另建目录并设 `--commit-every 25` 减少重启和复制记忆库开销。

中断后可用同一配置和阶段恢复。每个数据集有独立的进度、进程、回复缓存和批次提交。完整批次的结果和最新记忆快照用于续跑，未提交批次从上个快照重建，已缓存的命中仍可复用。其他数据集可以继续执行，即使一路报错。

## 给已经开始的采集换 GPU

当前安排为 ALFWorld 继续使用 GPU 2 和 `11452`，HotpotQA 移到 GPU 4 的 `11454`，FEVER 移到 GPU 7 的 `11456`。确认卡可以使用且两端口空闲后，在两个独立终端各启动一个 Ollama 服务。

```bash
# 终端 1，HotpotQA
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 4 --query-gpu=uuid --format=csv,noheader)" \
OLLAMA_HOST=127.0.0.1:11454 \
OLLAMA_MODELS=/mnt/mydata/hjq/ollama/models \
OLLAMA_NUM_PARALLEL=1 ollama serve
```

```bash
# 终端 2，FEVER
CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 7 --query-gpu=uuid --format=csv,noheader)" \
OLLAMA_HOST=127.0.0.1:11456 \
OLLAMA_MODELS=/mnt/mydata/hjq/ollama/models \
OLLAMA_NUM_PARALLEL=1 ollama serve
```

等要迁移的采集提交一批，再对原采集启动器按一次 Ctrl+C，等待它退出后更新代码。保留原数组中的 `--endpoint`、输出目录、任务划分和其他参数，通过 `--resume-endpoint` 指定续跑地址。

```bash
routed_st=(
  "${full_st[@]}"
  --resume-endpoint hotpotqa=http://127.0.0.1:11454/v1
  --resume-endpoint fever=http://127.0.0.1:11456/v1
)
"${routed_st[@]}" --stage collect
```

新服务必须提供同一个模型 digest 和 Ollama 模板、参数配置。通过校验后，续跑从最近一次提交恢复，每批记录使用过的实际地址。后续如果也想在这些卡上评测，沿用 `routed_st` 执行 `--stage evaluate`。

```text
last_run.json                最近各进程退出状态
comparison.json              三数据集结果（all/report）
logs/{dataset}.log           各数据集启动器输出
{dataset}/manifest.json      来源、任务 ID 和顺序、采集和训练配置
{dataset}/progress.json      各阶段状态
{dataset}/coverage.json      fit/dev 候选、非零 Team U 数
{dataset}/collect/batch-*/rows.json    候选和 KEEP/DROP 原始分数
{dataset}/dynamic_st/checkpoint.json  独立训练得到的 ST
{dataset}/dynamic_st/training_summary.json
{dataset}/evaluate/batch-*/rows.json   两个动态策略的逐题结果和实际 DROP
{dataset}/comparison.{json,md}
```

至少需要 8 个 fit 候选和一个 dev 候选才能训练。先看 `coverage.json` 的候选和非零 Team U 数，再看 `comparison.md` 中 Dynamic ST 减 Always Use 的百分点差值和实际删记忆的任务数。JSON 里的配对区间描述该次固定顺序下的问题或场景差异。动态历史会使任务表现彼此相关，复现实验时可用新目录预登记其他顺序。

本地验证命令：

```bash
python -m unittest causal_memory_control.tests.test_dynamic_st_benchmark -v
```
