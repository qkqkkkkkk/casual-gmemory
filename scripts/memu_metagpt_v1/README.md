# Table 4 · 原生 MetaGPT-M 与 MemU

仅在原 Linux 实验服务器上运行。方法来自 G-Memory 仓库的 `mas/memory/mas_memory/metagpt.py`。MacNet 和 AutoGen 各测 ALFWorld、PDDL、HotpotQA、FEVER、2WikiMultiHopQA。每个宿主、数据集和已注册的折分别重新采标签、拟合和校准。测试对照是本次配对重测的原生 MetaGPT-M。G-Memory、ChatDev-M 及其余方法均不调度。

## 一、在现有分支上同步源码

实验目录为 `scripts/memu_metagpt_v1/`。在 Mac 上使用原实验仓库和当前的 `pddl-dynamic-st` 分支。以下命令只将本目录纳入新提交。推送会包含该分支上所有尚未推送的提交，先核对 `git log` 输出。

```bash
cd "$HOME/gmemory" &&
test "$(git branch --show-current)" = pddl-dynamic-st &&
git add -- scripts/memu_metagpt_v1/ &&
git diff --cached --check -- scripts/memu_metagpt_v1/ &&
git commit --only -m "Retrain MemU on native MetaGPT-M for MacNet and AutoGen on GPU 0" -- scripts/memu_metagpt_v1/ &&
git log --oneline origin/pddl-dynamic-st..HEAD
```

```bash
git -C "$HOME/gmemory" push origin pddl-dynamic-st
```

在原 Linux 服务器上保持同一分支，只允许快进更新。若服务器的分支不同或存在冲突，先查看 `git status -sb`。不要覆盖原实验修改。

```bash
cd /mnt/mydata/hjq/casual-gmemory &&
test "$(git branch --show-current)" = pddl-dynamic-st &&
git pull --ff-only origin pddl-dynamic-st &&
nvidia-smi -i 0
```

## 二、在原服务器的 GPU 0 上运行

确认 GPU 0 可用后执行以下命令。启动器依照原服务器环境选用 `/home/hjq/.conda/envs/gmemory/bin/python`、`/usr/local/bin/ollama` 和 `/mnt/mydata/hjq/ollama/models`。请沿用原实验的上下文长度和服务配置。若曾自定义服务环境变量，请在 tmux 会话里手动用下文的 `run` 模式，保留相同设置。

```bash
cd /mnt/mydata/hjq/casual-gmemory &&
bash scripts/memu_metagpt_v1/gpu0.sh start
```

启动器新建后台 tmux 会话 `memu-meta-gpu0`，按物理 GPU 0 的 UUID 限制可见设备，并向训练程序传入 `--train-device cuda:0`。它依次检查 PyTorch 与任务清单、在空闲本机端口启动独立推理服务、核验监听 PID 和 GPU 设置、执行 FEVER 短测、运行两种架构和五个数据集、汇总结果。退出时只停止本次启动的服务。语义特征编码和在线门控沿用项目默认 CPU 实现。可在模型加载后用 `nvidia-smi -i 0` 和服务日志核查实际显存占用和卸载层数。

```bash
bash scripts/memu_metagpt_v1/gpu0.sh status
tmux attach -t memu-meta-gpu0
```

按 Ctrl+B 再按 D 离开会话。程序结束后会话自动关闭。日志为 `causal_memory_control/results/memu_metagpt_gpu0_v1/run.log` 和同目录的 `ollama.log`。若出现中断，在原仓库重复 `bash scripts/memu_metagpt_v1/gpu0.sh start` 续跑。无 tmux 时可用 `bash scripts/memu_metagpt_v1/gpu0.sh run` 前台执行。仅检查输入可用 `plan`，仅重新汇总用 `report`。

### 可选的手动分阶段运行

只在已有绑定 GPU 0 的服务且需要分阶段时使用。不要与上面的启动器重复执行。下面的 11466 需换成已验证的 GPU 0 服务端口。直接使用 Python 时，所有阶段都要传相同的训练设备和输出目录。

```bash
cd /mnt/mydata/hjq/casual-gmemory
conda activate gmemory
export CUDA_VISIBLE_DEVICES="$(nvidia-smi -i 0 --query-gpu=uuid --format=csv,noheader)"
export GATE_ENDPOINT=http://127.0.0.1:11466/v1
runner=(python -B -u scripts/memu_metagpt_v1/run.py --train-device cuda:0 --output-dir causal_memory_control/results/memu_metagpt_gpu0_v1)
"${runner[@]}" --stage plan &&
"${runner[@]}" --stage smoke --datasets fever &&
"${runner[@]}" --stage collect &&
"${runner[@]}" --stage train &&
"${runner[@]}" --stage evaluate &&
"${runner[@]}" --stage report
```

`plan` 只核验输入、统计样本量和采集开销上限。`smoke` 只在单独目录里用至多两条支持轨迹、两道拟合题和一道校准题检验配对流程，不用测试题作答、不产生论文分数。可用 `--hosts macnet` 或 `--hosts autogen` 选择宿主，也可用 `--datasets alfworld,pddl` 等指定数据集。分批跑完再执行完整汇总。

### 默认目录

下表目录相对于仓库的 `causal_memory_control/results/`。指定参数时请使用仓库相对路径或绝对路径。保留原始清单、支持任务日志、初始库和数据文件。

| 参数 | 默认目录 |
| --- | --- |
| `--dynamic-source` | `dynamic_st_three_full_v1`，含 alfworld、hotpotqa、fever |
| `--pddl-source` | `pddl_dynamic_st_gpu2_expert_v1` |
| `--wiki-source` | `twowiki_dynamic_gpu7_v1/dynamic`，含 2wiki |
| `--output-dir` | GPU 0 启动器使用 `memu_metagpt_gpu0_v1`，直接运行 Python 默认使用 `memu_metagpt_v1` |

若缺少注册输入或校验失败，核对对应路径和服务器实验版本。保留旧清单和哈希，避免覆盖或重建原数据。程序会核验模型摘要和模板，仍需沿用原上下文窗口、推理服务配置及嵌入模型。服务使用的 GPU 由对应服务决定。

## 三、测量口径

1. 读取原实验注册的支持轨迹和成败反馈，通过原生 MetaGPT-M 建立 Chroma 库。使用原生成功轨迹检索数量，失败轨迹返回数为零。保留原生查询、距离排序、提示格式和写回。不注入 G-Memory 的图、洞察、角色投影、效用标签或已训练权重。
2. 对每道拟合题和校准题冻结本次检索列表。每个重复种子比较全保留和逐条屏蔽，效用为平均全保留回报减去平均屏蔽回报。默认 `--repeats 2`，每题只让首个全保留分支更新诊断库。根据注册种子及提示缓存请求。空检索不产生标签，仍计入任务数量。
3. 每组独立使用 fit 数据训练项目的语义效用估计器。dev 在 0、0.5、1、1.96 中选择不确定性系数，阈值为零，每题最多屏蔽一条。若校准集未显示正收益则全保留。这一规则统一应用于五个数据集。fit 少于 8 条候选或 dev 无候选的组会标注缺失，其他组继续。若某一划分效用全零，日志会警告，请同时查看覆盖率和校准结果。
4. 全保留和 MemU 两组从相同支持库的独立副本出发，按照同一测试顺序和种子更新各自的库。采集库不会进入测试。核对任务 ID、初始环境指纹和种子。ALFWorld 用成功率，PDDL 用进度，FEVER 用准确率，两项问答用 F1 和 EM。差值以未舍入的逐题结果计算，单位为百分点。
5. PDDL 每个注册折独立训练，在互斥测试题上按题数汇总。若原清单含多折，核对后再与旧表中的单折成绩放在一起。五个数据集均有接入位置，实际候选数、非零标签数、校准预算和效果以服务器输出为准。

## 四、取回结果

```bash
cd /mnt/mydata/hjq/casual-gmemory
bash scripts/memu_metagpt_v1/gpu0.sh report
cd causal_memory_control/results/memu_metagpt_gpu0_v1
cat table4.csv
tar -czf table4_metagpt_results.tar.gz table4.csv table4.json table4.tex
```

`table4.csv` 按论文列序给出每个宿主的配对基线、MemU 得分及增幅。`table4.json` 含完整精度、覆盖率、折号、校准参数和屏蔽次数。`table4.tex` 是两个宿主的替换行，包含升降下标。请同时替换现有 MetaGPT-M 引用值和 MemU 待测行，按新结果复核最佳值粗体、引用归属和正文时态。其他原生基线包的 MetaGPT-M 不作本轮差值分母。子集报告带后缀，全部组完成后执行不带筛选的 `report` 生成总表。

审计文件在 `formal/<数据集>/[fold_XX/]<宿主>/` 下。检查 `coverage.json`、`train/training_summary.json`、`paired.json` 和各阶段 `worker.log`。逐题标签在 `collect/batch-*/rows.json`，权重在 `train/checkpoint.json`。回传汇总包即可，原始轨迹、响应缓存和模型留在服务器。
