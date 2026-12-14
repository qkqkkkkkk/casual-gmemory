# 动态记忆主表测评

在原实验的服务器 checkout 中运行。同步本目录下的 `run_exposure_policies.py`、`exposure_baselines.py`、`run_native_gmemory_dynamic.py` 和 `run_autogen_retrained_st.py`，使用原 `gmemory` 环境。默认读取 `causal_memory_control/results/dynamic_st_three_full_v1` 和 `causal_memory_control/results/pddl_dynamic_st_gpu2_expert_v1`。路径不同时传 `--dynamic-source` 和 `--pddl-source`。`--previous-output`、`--autogen-retrained-output` 填旧命令的 `--output-dir`，即 `macnet`、`autogen` 或 `autogen_retrained` 子目录的上一级。`--macnet-hotpotqa-reeval` 直接填 HotpotQA 严格负效用重测的输出目录。

```bash
conda activate gmemory
table_run=(
  python -u -m causal_memory_control.experiments.run_exposure_policies
  --output-dir causal_memory_control/results/exposure_table_v1
)
new_baselines=always_drop,relevance_gate,llm_judge_gate,role_projection

"${table_run[@]}" --mas-type macnet --datasets alfworld,hotpotqa,fever,pddl \
  --policies "$new_baselines" --stage plan
"${table_run[@]}" --mas-type macnet --datasets alfworld,hotpotqa,fever,pddl \
  --policies "$new_baselines" --stage evaluate
"${table_run[@]}" --mas-type autogen --datasets alfworld,hotpotqa,fever,pddl \
  --policies "$new_baselines" --stage evaluate
"${table_run[@]}" --mas-type macnet --datasets fever \
  --policies generator_influence_gate --stage evaluate
```

`--stage plan` 检查注册数据和初始库，打印任务数和服务地址。可指定单个数据集和单个策略。`--endpoint` 可将本次选中数据集路由到模型及模板相同的 Ollama 实例。Generator-Influence 依赖该实例的 Chat Completions `top_logprobs`；可以先单独运行其他策略。如果某轮中断，使用同一组参数续跑，已提交批次保留。

每个策略从同一份初始库的独立副本出发，并按注册顺序处理同一批测试任务。每个任务只把该策略实际执行的一条轨迹追加到自己的库。

| 论文行 | `--policies` 值 | 执行方式 |
| --- | --- | --- |
| Always Use | `always_use` | 交付原生检索返回的全部候选。 |
| Always Drop | `always_drop` | 屏蔽全部检索候选。 |
| Random (Matched) | `random_matched` | 依照同宿主 In-host MemU 逐题实际丢弃数，从 Random 自己的候选中等概率采样。默认 seed 为 71。候选不够时最多丢弃现有候选，汇总记录目标和实际丢弃数。 |
| Relevance Gate | `relevance_gate` | 用原 G-Memory 嵌入模型计算余弦相似度。轨迹使用源任务文本，insight 使用规则文本。默认丢弃相似度低于 0.30 的候选，可用 `--relevance-threshold` 指定。 |
| LLM-Judge Gate | `llm_judge_gate` | 在注册 Ollama 模型上逐条判断 KEEP/DROP，使用任务描述及同一检索列表。 |
| Generator-Influence Gate | `generator_influence_gate` | 同一个生成器先在无记忆条件下生成答案或下一步动作，再比较完整列表和逐条移除时对这一固定输出的 A/B 支持 log-odds。丢弃贡献为负的候选。这个定义使用模型自己的输出，无须测试金标或新的团队效用标签。 |
| Role Projection | `role_projection` | 使用原生角色投影。旧结果缺少 Keep 所需的计数时，`evaluate` 会补跑此策略。 |
| MemU (In-host) | `memu_in_host` | 复用本宿主已训练的动态 ST。AutoGen 传 `--autogen-retrained-output`。 |
| MemU (Transfer) | `memu_transfer` | 用 MacNet 的动态 ST checkpoint 评估 AutoGen。 |
| Oracle | `oracle` | 只读取已完成的同宿主动态 Oracle。现有 AutoGen 产物用 `--autogen-retrained-output` 引入。 |

Random 可和 `memu_in_host` 一起选择，也可只运行 Random 并读取现成的 In-host 逐题日志。MacNet 会自动识别三数据集源目录里的已完成配对评测和 PDDL 各折的已完成评测。HotpotQA 的 In-host 采用严格负效用规则，传 `--macnet-hotpotqa-reeval` 复用这轮旧结果。AutoGen 的 Random 匹配 AutoGen 重训版。

```bash
"${table_run[@]}" --mas-type autogen --datasets fever \
  --autogen-retrained-output /path/to/autogen_retrained_run \
  --policies memu_in_host,random_matched,oracle --stage evaluate
```

Oracle 需要在其各题实际到达的记忆状态上测量 KEEP ALL、各 SINGLE DROP 和 DROP ALL，并把选中轨迹提交到自己的库。AutoGen 已完成的 Oracle 可直接读出分数与 Keep。缺少完整 Oracle 轨迹的宿主或数据集会在汇总里标为跳过。普通评测的逐题分数和训练期 fit/dev 反事实无法还原 Oracle 的状态序列。

服务器输出 `<output-dir>/<mas-type>/exposure_results.{csv,json,md}`。Keep 按各题候选与宿主指定接收者形成的槽位汇总；Role Projection 按每角色填充的原候选槽位计数，最多计入该角色原有槽位。已完成的 Always Use 会作为百分点差的参照。最后用 `--stage report` 配合要汇总的完整 `--policies` 列表一次输出所选行，保留同样的旧结果目录参数。`report` 只读取已完成的评测。

把两个宿主的 `exposure_results.json` 复制到本地后，在 `MemU_ACL` 中预览主表差异。生成汇总时把 `always_use` 加到策略列表，便于核对百分点差。核对后加 `--apply` 写入 `acl_latex.tex`。脚本保留未入表的缺失值和已有分数，遇到数值冲突会停止。

```bash
python3 scripts/fill_exposure_table.py /path/to/macnet/exposure_results.json /path/to/autogen/exposure_results.json
```
