# PDDL 动态训练 ST：小规模探索实验

问题：在逐题更新的 G-Memory 上采集 Team Utility 标签，离线训练的 ST，是否比冻结记忆库上的 ST 更适合动态部署？此入口只运行 PDDL，不需要 CE、专家计划或 CSM。没有预设 Dynamic ST 会提高成绩。

源码入口为 `python -m causal_memory_control.run_pddl_dynamic_st`，使用现有环境、原生 MacNet Chain（3 solver + decision）、G-Memory 和单头 Semantic ST。模型仍是冻结 MiniLM 特征、MLP 单 U 头、原有 ST/InfoNCE 损失；不改变旧入口的 Success 监督或旧 checkpoint。

## 实验协议

默认使用仓库内 60 个 PDDL 问题中的固定留出划分，四个域按比例分配：

| 分区 | 单次 pilot | 五折中每一折 |
| --- | ---: | ---: |
| support | 8 | 8 |
| fit | 28 | 32 |
| dev | 12 | 8 |
| test | 12 | 12 |

`--folds 5` 时五折独立训练、独立维护记忆，最后汇总 60 个各测试一次的 out-of-fold 结果。默认只报告 12 题 pilot，不能称为全部 60 题成绩。沿用按问题内容分组的划分检查；support/fit/dev/test 不交叉。task order 在采集前由 `--order-seed` 固定，两个训练组使用相同任务顺序。

1. **Support**：只运行 support，逐题正常更新，得到共享初始库 M₀。
2. **Static 标签**：所有 fit/dev 问题从冻结的 M₀ 检索；KEEP 和逐候选 SINGLE DROP 分支均不写记忆。
3. **Dynamic fit 标签**：第 t 题从 Mₜ 检索。正常 Always Use 分支以 repeat 0 的 seed 运行一次，它既提供该 repeat 的 KEEP outcome，也生成 Mₜ₊₁。所有 DROP 分支及其他 repeat 从同一个任务前 Mₜ 的只读副本运行，不接触 Mₜ₊₁。完整题目标签成功提交后，下一题才使用 Mₜ₊₁。
4. **Dynamic dev 标签**：从 fit 完成时的记忆开始，运行独立的 dev 后续序列。之后不再采集 fit 标签，所以 dev 轨迹不会进入任何 fit 样本的上下文。
5. **离线训练**：两个组分别用 fit 数据训练，dev 只选择删除策略。网络、seed、训练轮数、InfoNCE 系数、ensemble 和校准规则相同。
6. **动态评测**：Always Use、Static ST、Dynamic ST 都从 M₀ 开始，在相同 test 顺序、seed、步数预算下各自维护独立记忆；只写入各自实际执行的轨迹。测试轨迹只用于后续测试任务，不进入训练或校准。

标签为 `Uᵢ = mean(Progress_KEEP) − mean(Progress_SINGLE_DROP_i)`；负值表示删除可能有利。Progress 使用现有 PDDL 环境的历史最大目标完成比例，范围为 0–1，不把无效动作的单步 -1 当成标签。Success 使用显式 `won`，只作为辅助报告指标。原生记忆自身的成功/失败标记仍沿用 Success。

两组 dev 均从 KEEP ALL 以及 κ=0/.5/1/1.96 的至多删除一条策略中选择。这样与 SINGLE DROP 的反事实监督一致，避免把单候选效应直接当成任意多条删除的效果。若 dev 没有支持删除的证据，策略会选择全部保留；结果中能看到实际删除量。

## 运行

在现有 G-Memory Python 环境中，从仓库根目录执行。运行需要已有可用的 Ollama 服务和本地缓存的 MiniLM；实际阶段强制 Hugging Face offline，不自动下载模型。无需启动新的服务，也不会停止已有服务。

先只读查看规模；这一步不写目录、不加载模型、不访问模型服务：

```bash
python -m causal_memory_control.run_pddl_dynamic_st --plan-only
```

默认 `repeats=2, successful_topk=3, insights_topk=3`，单折至多 1,164 次**团队 episode**。每个 episode 包含多 agent、多步、多次 LLM 调用，不是 1,164 次 API 调用。

时间紧时可以先预声明 `repeats=1, successful_topk=2, insights_topk=2`：单折至多 444 次团队 episode，代价是反事实标签更噪。不要因为测试成绩不理想，再在同一输出目录里改参数。

下面是 Bash 数组示例；把 endpoint 改为已有服务的真实地址。CPU 也可训练这个小 MLP；需要 GPU 时，将 `--train-device cpu` 改为 `cuda:0`，并按已有服务器分配设置可见 GPU。

```bash
experiment=(
  python -u -m causal_memory_control.run_pddl_dynamic_st
  --output-dir causal_memory_control/results/pddl_dynamic_st_pilot_v1
  --endpoint http://127.0.0.1:11434/v1
  --model qwen2.5:7b
  --embedding-model sentence-transformers/all-MiniLM-L6-v2
  --train-device cpu
  --max-steps 30
  --repeats 1
  --successful-topk 2
  --insights-topk 2
)

"${experiment[@]}" --plan-only
"${experiment[@]}" --stage support
"${experiment[@]}" --stage collect_static
"${experiment[@]}" --stage collect_dynamic
"${experiment[@]}" --stage train
"${experiment[@]}" --stage evaluate
"${experiment[@]}" --stage report
```

也可一次执行 `"${experiment[@]}" --stage all`。恢复时重复原命令，已提交任务会校验后复用。`train` 和 `report` 不访问 Ollama；其他阶段锁定并核对模型 digest。模型、输入数据、源码、包版本、划分或超参数变化会拒绝复用旧目录。

要评测全部 60 题，在**第一次运行前**改成 `--folds 5` 和新的输出目录；单折至多 444 个 episode 的配置，五折至多 2,220 个。五折不复用已跑的单折 pilot，划分也不同。不同 order 或 seed 的重复实验也用不同目录。

## 已采完动态标签时单独续跑 Dynamic ST

若静态组缺少候选，且只需要一项 Dynamic ST 的动态部署成绩，可以沿用同一输出目录中的动态 fit/dev 标签和初始库。先查看候选覆盖，再训练、评测和汇总。续跑入口读取已登记的模型、设备、划分和 seed。

```bash
run_dir=causal_memory_control/results/pddl_dynamic_st_gpu2_v1
python -m causal_memory_control.resume_pddl_dynamic_st_only --output-dir "$run_dir" --stage coverage
python -u -m causal_memory_control.resume_pddl_dynamic_st_only --output-dir "$run_dir" --stage all
```

每折需要至少 8 个动态 fit 候选和至少 1 个动态 dev 候选。`--stage coverage` 无需模型服务。执行阶段可拆成 `train`、`evaluate` 和 `report`，其中 `train` 和 `report` 可以离线运行。服务器如果通过 `CUDA_VISIBLE_DEVICES` 选择了单卡，沿用采集时的设置。

结果在 `dynamic_only_results.md` 和 `dynamic_only_results.json`，包括实际测试任务顺序、Progress、Success 和删除数量。与历史成绩比较时，先核对测试任务和顺序、初始记忆及删除规则。不同划分的均值只能做探索性参考。

## 动态候选为零时，用已验证轨迹初始化

如果动态 fit/dev 都显示 `candidates=0`，这批运行没有 KEEP/DROP 监督。默认 G-Memory 暴露成功轨迹和 Insight，失败记录本身不会成为候选。改用 `--support-source verified_expert` 可以从原划分的 support 题生成已通过原生环境回放的成功轨迹，并通过原生 G-Memory 写入路径建立 M₀。

这个选项只影响初始库。fit/dev 的 Progress 标签和 test 成绩仍来自正常的团队运行。起始候选变了，动态 fit/dev 需要重新采集。用新输出目录记录这项初始化条件，保留旧数据以便比较。默认划分的 8 道 support 题已在本地全部成功验证。Blockworld 和 Gripper 使用当前 Python 环境中的 `fast_downward`，Barman 和 Tyreworld 使用仓库已有的规划器。符号规划在 CPU 上执行，G-Memory 仍会使用已登记的 Ollama 模型生成记忆摘要和 Insight。

下面用采集时的 GPU 2、Ollama 地址和模型。只运行 support、动态标签采集和 Dynamic ST 部署：

```bash
python -c 'import fast_downward'

gpu2=$(nvidia-smi -i 2 --query-gpu=uuid --format=csv,noheader)
export CUDA_VISIBLE_DEVICES="$gpu2"
run_dir=causal_memory_control/results/pddl_dynamic_st_gpu2_expert_v1

experiment=(
  python -u -m causal_memory_control.run_pddl_dynamic_st
  --output-dir "$run_dir"
  --endpoint http://127.0.0.1:11452/v1
  --model qwen2.5:7b
  --train-device cuda:0
  --support-source verified_expert
  --repeats 1
  --successful-topk 2
  --insights-topk 2
)

"${experiment[@]}" --stage support &&
"${experiment[@]}" --stage collect_dynamic &&
python -u -m causal_memory_control.resume_pddl_dynamic_st_only --output-dir "$run_dir" --stage all
```

这条路径最多执行 200 次动态采集团队 episode 和 12 次测试 episode，另有 8 个 support 计划及记忆摘要调用。历史成绩若使用另一份 M₀，应把初始化来源差异一并写入结果说明。

## 结果和恢复

```text
experiment_manifest.json          所有超参数、划分、任务顺序、源码/模型/数据身份
progress.json                     当前阶段、fold、错误与 traceback
comparison.{json,md}              三策略 Progress/Success、配对差值与描述性区间
fold_00/
  manifest.json
  initial_memory.json             M₀ 的路径、support IDs 和哈希
  support/task-0000/               逐任务 support 事务
  collection/{static,dynamic}/
    {fit,dev}/task-0000/
      request.json                任务前快照路径及哈希、seed、所属分区
      row.json                    候选列表、Progress 样本、q_use/q_drop、Team U
      actions/parts/*.json        每个反事实分支的环境/agent 轨迹
      normal.json                 仅 dynamic：正常 KEEP 分支
      post_memory/g-memory/       仅 dynamic：下一题的完整记忆快照
      complete.json               事务输入、标签、分支和记忆哈希
  {static_st,dynamic_st}/
    checkpoint.json               独立的新 ST，不覆盖旧 checkpoint
    training_summary.json         覆盖率、dev 策略、实际 loss 和 InfoNCE pair 数
  evaluation/{always_use,static_st,dynamic_st}/task-0000/
    row.json                      真实部署决策、Progress、Success、前后记录数
    post_memory/g-memory/         每个策略独立发展的记忆
```

每题由独立进程持有 Chroma，在正常轨迹和全部分支成功落盘后，父进程原子发布事务。只完成正常轨迹就中断时，恢复会复用它，继续缺失的反事实分支，不会再往库里添加一次相同任务。DROP 分支失败不会发布下一题状态。失败留在 `.pending-*` 和对应 `logs/`，不能静默跳过失败任务或缩小评测分母。快照全部保留以便审计，需要预留磁盘。

主要看 `dynamic_st_minus_static_st.progress.delta_pp`，同时检查相对 Always Use 的差值、Success、分域表现和实际删除数。区间是固定顺序下按问题配对 bootstrap 的描述性区间；动态轨迹使任务存在依赖，单次 pilot 不能证明普遍提升。

如果 support 没有提供可检索的成功轨迹/insight，会如实保存空候选，不伪造 DROP 标签。训练要求两组各有至少 8 个 fit 候选及非空 dev 候选，否则明确停止。InfoNCE 还要求同一列表中有符合标签差距条件的正/负样本；候选过少或标签过平时，`contrastive_pairs=0` 会如实记录。基础规划能力、support 覆盖、标签噪声和 dev 校准到 KEEP ALL 都可能让实验没有提升。

本地验证命令（假 LLM，不访问正式服务；包含实际 PDDL/MacNet 过滤检查和真实小 ST 优化）：

```bash
python -m unittest causal_memory_control.tests.test_pddl_dynamic_st -v
```

上传至已有服务器仓库时，需要新增 `run_pddl_dynamic_st.py`、`pddl_dynamic_st.py`、本文和 `tests/test_pddl_dynamic_st.py`，并同步 `interactive_runtime.py` 中的可选 `select_drops` 检索边界回调。其余依赖复用当前仓库；不需要上传旧结果或本地虚拟环境。
