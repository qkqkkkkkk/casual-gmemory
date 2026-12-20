# MacNet 的 Qwen3-4B 原生记忆评测

使用表 4 中 LatentMem 同一份 Qwen3-4B-Instruct-2507 权重和分词器，单卡 Transformers BF16、SDPA、关闭思考。MacNet 的 3 个求解节点、决策节点、摘要、重要性打分、规则生成和角色投影统一使用该模型。无需 Ollama 或对外服务端口。编码器沿用原清单。

## 在 czhpc 的原仓库运行

```bash
cd /mnt/mydata/hjq/casual-gmemory
export PATH="/home/hjq/.conda/envs/gmemory/bin:$PATH"
if [ ! -d memu_native_v1 ]; then tar -xzf memu_native_v1.tar.gz; fi
python -B scripts/qwen3_native_v1/test_offline.py -v
bash scripts/qwen3_native_v1/gpu7.sh plan
bash scripts/qwen3_native_v1/gpu7.sh start
bash scripts/qwen3_native_v1/gpu7.sh status
```

启动器创建 `macnet-qwen3-native-gpu7` 会话，先在 FEVER 拟合集上为 6 种方法各测 1 题，使用至多 2 条支持轨迹。所有短测通过后，依次运行 PDDL、FEVER、2Wiki、HotpotQA、ALFWorld。重新启动时检查原清单和批次摘要，完整批次不重复推理。若某一正式组合失败，继续其他组合，日志会列出失败项。短测与正式结果、不同方法的记忆库和缓存均隔离。

## 评测口径

- 读取原 `memu_native_v1.tar.gz` 解压后的代码，以及已完成的 `latentmem_v1` 中的 Qwen3 资源和正式元数据。核对原始清单、支持轨迹、测试顺序、初始任务状态、温度、种子、工作流和模型摘要。核验初始状态时仅使用任务编号和指纹，不将其他方法的答案或结果作为模型输入。
- 沿用 Qwen2.5 实验的任务划分、题序、宿主、检索数量、提示、温度 0.7、评测种子 2000、停止串、输出上限和评分。采样使用 Qwen3 模型的 generation_config 和 LatentMem 的 Transformers 生成路径，可能和旧 Ollama 量化模型的分词、上下文和抽样行为不同。
- 使用记录的同一批历史支持轨迹。Voyager、MemoryBank、Generative、MetaGPT-M、G-Memory 逐个重放建库，所有新的生成调用使用 Qwen3。G-Memory 重新生成关键步骤、洞察，再按原生 solver 角色投影。ChatDev-M 只有题内记忆，不建立跨题库。六种方法不启用 MemU、Oracle 或 LatentMem。没有用新模型重新作答历史支持题。
- 每组共 3,241 题。ALFWorld 为 134 题，PDDL 为第 0 折 12 题，HotpotQA 为 1,471 题，FEVER 为 1,324 题，2Wiki 为 300 题。正式结果共 30 组，19,446 个团队任务。使用百分制，PDDL 表中只列进度，JSON 另含成功率。
- 输出在 `causal_memory_control/results/macnet_qwen3_native_v1/`。查看 `run.log`、`comparison.csv` 和 `comparison.json`。只有完整的组合才有分数，结果按论文列序排列。待队列结束后，`bash scripts/qwen3_native_v1/gpu7.sh report` 可重新核验、汇总完整结果。该命令不调用模型。
