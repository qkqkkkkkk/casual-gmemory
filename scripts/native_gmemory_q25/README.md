# 表 4 的原生 G-Memory 复跑

在服务器原仓库执行。仅评测 Qwen2.5-7B 的 MacNet 和 AutoGen。各自处理 ALFWorld 134 题、HotpotQA 1,471 题、FEVER 1,324 题、2Wiki 300 题，共 6,458 道题。PDDL 和训练均不在队列中。

## 监测

```bash
cd /mnt/mydata/hjq/casual-gmemory
bash scripts/native_gmemory_q25/server.sh status
tmux list-sessions | grep native-q25
```

`causal_memory_control/results/native_gmemory_q25_rerun_v1/` 下有每张卡的 GPU 和 Ollama 日志。每完成并校验一组，自动更新该组的 `summary.json` 及根目录下的 `comparison.csv`。进度日志含未提交的题目。断点以各组 `evaluate/batch-*` 的完整批次为准。每个宿主四项齐全后，按表内两位小数的 SR、两项 F1 和 Acc. 等权平均，EM 单列。

## 启动或续跑

```bash
cd /mnt/mydata/hjq/casual-gmemory
bash scripts/native_gmemory_q25/server.sh plan
bash scripts/native_gmemory_q25/server.sh start
bash scripts/native_gmemory_q25/standby.sh
```

仅使用物理卡 0、1、5、6、7。每卡一个 tmux 会话、一个独立回环端口及一个单请求 Ollama 服务。按照原服务使用 4096 token 上下文，长提示可能被截断。模型和嵌入进程合计约 6 GiB，启动时检查剩余显存至少 14,000 MiB。若 6 卡繁忙，standby 每 30 秒检查一次空闲显存和未分配任务，全部任务已被领取或完成后自动退出。服务由本卡脚本启动和回收。

每个宿主和数据集组合单独加锁。不同组可以并行，同组按原顺序更新自己的记忆库，沿用原生角色投影和每批 25 题的提交频率。脚本使用原始初始库和独立空缓存，续跑时只复用本轮的缓存及已提交批次。历史预测不会提供给模型。评测前核对模型摘要、工作流、初始库、原始清单和全部 spec 字段。历史 AutoGen 三组取自 autogen_retraining_v1，MacNet 三组取自 exposure_table_v1，2Wiki 分别取自 twowiki_autogen_calibrated_v1 和 twowiki_dynamic_gpu7_v1 的 table 目录。评测后核对任务 ID、初始状态、投影角色及每题记忆写回。

单组完整结束后可复核，不调用模型。下例复核 MacNet 的 HotpotQA，随后刷新汇总表。

```bash
bash scripts/native_gmemory_q25/server.sh verify --host macnet --dataset hotpotqa
bash scripts/native_gmemory_q25/server.sh report
```
