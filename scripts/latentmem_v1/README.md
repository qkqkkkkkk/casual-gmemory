# 表 4 的 LatentMem 适配评测

在原 Linux 实验服务器 czhpc 的 /mnt/mydata/hjq/casual-gmemory 下运行。使用已有 gmemory 环境和数据清单。推理直接使用 Transformers，无需 Ollama。代码不会更新论文、已有记忆库或已注册的分数。

## 查看运行

```bash
cd /mnt/mydata/hjq/casual-gmemory
bash scripts/latentmem_v1/server.sh status
tail -f causal_memory_control/results/latentmem_v1/run.log
```

后台 tmux 会话名为 table4-latentmem。启动器先检查输入，等待权重和单张空闲 GPU。每次间隔 60 秒，权重和空闲卡各最多检查 1,440 轮。显存占用低于 256 MiB、利用率为零且两次检查一致才使用该卡。启动器不会停止其他作业。中断后用同一命令续跑，已完成的行按顺序核对签名并重建记忆库。若启动时指定物理卡号，例如 `start 4`，仍需等该卡空闲。

```bash
bash scripts/latentmem_v1/server.sh plan
bash scripts/latentmem_v1/server.sh test
bash scripts/latentmem_v1/server.sh start
bash scripts/latentmem_v1/server.sh report
```

plan 只核验输入。test 在 CPU 上用随机小模型和模拟输出验证接口。start 在 FEVER 拟合集上用实际权重验证两个框架，再依次评测 FEVER、PDDL、2Wiki、HotpotQA、ALFWorld。report 只汇总已完成的正式记录。完整结果在 `causal_memory_control/results/latentmem_v1/evaluation/table4.csv` 和同目录的 JSON 中。CSV 保留两位小数，JSON 保存未舍入百分数。验证数据在 smoke，测试记录在 formal。未完成所有配对时不生成总表。如需查看已完成的子集，激活 gmemory 环境后用 `python -B scripts/latentmem_v1/run.py --stage report --datasets fever --hosts macnet`，输出文件带 subset 前缀。

## 方案与可比性

- 采用 Fu 等人在 EMNLP 2026 发表的 [LatentMem](https://aclanthology.org/2026.emnlp-main.457/)。上游代码版本 7173f64 来自本机 LatentMem 仓库。用论文作者发布的 [LMPO 权重](https://huggingface.co/KANABOON1/LatentMem-Qwen3-4B) 和 Qwen3-4B-Instruct-2507，分别固定为 50b4b56 和 cdbee75。权重和分词器通过摘要校验，记忆模块严格加载全部参数。
- 表四原生宿主的历史分数使用 Qwen2.5-7B。新测结果应明确标为 Qwen3-4B 上的适配评测。用同一 Qwen3 模型的无跨任务记忆对照估计差值，不能将与旧分数的差异完全归因于记忆方法。
- 复用原任务环境、宿主流程、提示、题目顺序、采样温度、种子规则与评分。保持 MacNet 的三个求解节点和决策节点、AutoGen 的求解和纠错流程。按当前节点名区分角色。没有替换为 LatentMem 自带的宿主拓扑。ALFWorld 134 题测 SR，PDDL 第 0 折 12 题测进度，HotpotQA 1,471 题和 2Wiki 300 题测 F1 与 EM，FEVER 1,324 题测准确率。
- 用 scripts/memu_metagpt_v1/memu_sources.py 读取各数据集原有支持轨迹。只使用初始任务描述、动作、观察与成功标记。缺少各角色历史回答时，沿用上游无角色回答的分支。每个宿主和任务流单独建库，完成一题才写入该题轨迹及角色回答。无记忆对照保留宿主原有固定示例，不注入向量。两组核验任务 ID 及初始环境指纹。
- 使用上游 ExperienceBank、生成式重排、Composer 和角色投影。默认 all-MiniLM-L6-v2，成功示例 1 条、失败示例 0 条，排除完全相同的任务。小规模库使用精确平方欧氏距离检索，生成式重排和宿主共享冻结的 Qwen3。将 8 个投影向量追加到聊天提示嵌入末尾，宿主看不到原文轨迹。结果逐题保存注入次数和重排命中数。这里测量迁移到现有协议的表现，不能直接复述为原论文复现值。

## 在新副本准备资源

从 gmemory 根目录执行 `python3 -B scripts/latentmem_v1/stage.py scripts/latentmem_v1/upstream`。该命令从 ~/LatentMem 的固定 Git 提交提取推理依赖，移除一个未使用的训练包导入，将 Composer 的注意力实现切换到 PyTorch SDPA。上游代码仅供本地和私人实验服务器复用，未发现仓库根目录的独立代码许可，勿将提取副本一并公开发布。将本目录连同 upstream 放入服务器同名目录。已准备过的实例无需重复下载。

```bash
cd /mnt/mydata/hjq/casual-gmemory
export PATH=/home/hjq/.conda/envs/gmemory/bin:$PATH
res=causal_memory_control/results/latentmem_v1/resources
mkdir -p "$res"
python -m pip install --target "$res/lib" --no-deps peft==0.17.1 accelerate==1.12.0
python -B -u scripts/latentmem_v1/fetch.py --domain hf-mirror.com >"$res/public-models.log" 2>&1
```

需要 aria2c、curl 及本地缓存的 all-MiniLM-L6-v2。CPU 单测还使用原环境缓存的 Qwen2.5-7B-Instruct 分词器。下载失败时先检查日志及剩余磁盘空间，确保没有其他进程写入同一文件后再续传。
