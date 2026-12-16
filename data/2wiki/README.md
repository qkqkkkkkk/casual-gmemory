# 2WikiMultiHopQA 数据下载与 Team-U 实验建议

数据集：[官方仓库](https://github.com/Alab-NII/2wikimultihop)；
论文：[COLING 2020](https://aclanthology.org/2020.coling-main.580/)。

## 是否适合 Team-U

适合用作现有多跳 QA 实验的补充。数据包含 `question`、`answer`、`context`、
`supporting_facts` 和 `evidences`；后两者分别提供句子级支持事实与关系三元组形式的推理路径。
可以用最终答案 F1 衡量团队结果，用支持事实 F1 分析局部证据质量，考察局部改善是否传递为团队收益。
这些标注来自数据集；上述 Team-U 用途是结合本仓库实验设计的建议。

建议保持现有定义：`U = E[G_team | KEEP] - E[G_team | DROP]`。固定题目、上下文、
冻结记忆、其余候选与匹配随机种子，仅改变目标记忆的暴露；Team-U 标签来自重复反事实运行，
不能直接把数据集的支持事实或推理路径当作 U 标签。答案和标注仅交给评分器，不能泄漏到回答提示或检索特征。

实验划分建议：

- 从官方 train 中划分互不重叠的记忆构建集、U 标签采集/门控训练集和策略校准集。
- 将有标注的官方 dev 留作最终评测；公开 test 不提供答案、支持事实与推理路径标注，不适合本地计算 U。
- 官方有 comparison、inference、compositional、bridge-comparison 四类题目。
  先做小规模 pilot，按实际 `type` 字段分层抽样、分别报告结果，再扩大规模。
- 除检查题目 ID 外，审计近重复问题、关系模板和实体/文章重叠，说明评测衡量哪种泛化。
  与 HotpotQA 同属多跳 QA，2Wiki 的结果更适合作为另一 QA 基准上的验证，跨领域结论需结合其他任务。

## 在服务器下载

脚本只需要 Python 3.9+，没有 pip 依赖，可以单独上传运行。
默认使用官方 2021-04-07 修复句子切分后的 `data_ids_april7.zip`，不是早期 `data.zip`。

在仓库根目录执行：

```bash
python3 scripts/download_2wiki.py --output-dir data/2wiki
```

也可以指定服务器的数据盘：

```bash
python3 scripts/download_2wiki.py --output-dir /mnt/mydata/hjq/datasets/2wiki
```

默认只解压有标注的 train/dev；下载的是官方完整 ZIP，所以减少解压 split 不会减少下载量。
如需同时保存公开 test：

```bash
python3 scripts/download_2wiki.py --output-dir data/2wiki --splits train dev test
```

中断后重跑同一命令即可。脚本重试失败请求、保留分 URL 的断点文件，并尝试两个官方 Dropbox 域名。
若服务器都无法访问 Dropbox，可在能联网的机器下载官方 ZIP 后上传，再离线执行：

```bash
python3 scripts/download_2wiki.py \
  --archive /path/to/data_ids_april7.zip \
  --output-dir data/2wiki
```

也可以用 `--url 'https://your-mirror/path/data_ids_april7.zip'` 指定同一版本 ZIP 的可访问副本。
不要将 Hugging Face 的 Parquet 文件或经过改写的数据直接传给这个 ZIP 下载器。
已有可信 ZIP 哈希时可追加 `--sha256 <64位哈希>`，在解压前验证。
若已有缓存 ZIP，脚本会复用它；更换下载源/版本时应使用新的输出目录。

## 输出与校验

```text
data/2wiki/
├── downloads/data_ids_april7.zip
├── raw/
│   ├── train.json
│   ├── dev.json
│   ├── test.json          # 仅 --splits 含 test 时解压
│   └── id_aliases.json    # 官方 ZIP 包含时保留
└── download_manifest.json
```

`--archive` 模式直接读取指定 ZIP，不额外复制到 `downloads/`。
保留 ZIP 和解压后的 JSON 需要数 GB 空间；验证逐条读取 JSON，不把完整训练集载入内存。
脚本检查 ZIP 格式、所提取文件 CRC、JSON 结构、必需标注、重复 ID、所选 split 的 ID 交集，
并记录实际样本数、题型分布及 ZIP/各文件 SHA-256。首次下载没有官方参考哈希时，
记录的 SHA-256 用于复现与后续一致性核对，不等同于来源认证。

若有支持事实引用了上下文之外的句子，脚本保留原始数据、警告并在 manifest 中记录数量与前 20 个 ID；
正式实验需显式处理并记录排除规则。其他结构错误导致非零退出。
已有 JSON 与 ZIP 不一致时脚本停止，避免覆盖；移走旧文件或使用新的输出目录。

## 2Wiki 动态主实验

在服务器原实验仓库根目录激活已有 gmemory 环境。需要 Python 3.10+、原有模型缓存和 Ollama 服务。
使用当前分支代码时直接执行 `bash scripts/run_2wiki.sh`。若使用独立压缩包，在原仓库根目录解压后执行以下命令。

```bash
conda activate gmemory
tar -xzf 2wiki_dynamic_v1.tar.gz
bash 2wiki_dynamic_v1/scripts/run_2wiki.sh
```

压缩包使用独立源码，链接原仓库的 configs 目录。启动后不要切换启动目录版本或移动运行文件。
默认读取原仓库的 `causal_memory_control/results/dynamic_st_three_full_v1/hotpotqa/manifest.json`。
只复用模型和宿主设置，重新建库和训练。服务地址或清单路径变化时在首次启动追加
`--endpoint http://127.0.0.1:11434/v1 --template /absolute/path/to/hotpotqa/manifest.json`。
若清单旁有 model_identity.json，Ollama 模型摘要和模板必须一致。
如服务器不能联网，使用 `--archive /absolute/path/to/data_ids_april7.zip`。
可通过 CUDA_VISIBLE_DEVICES 选择 Python 进程的 GPU，Ollama 独立配置。

默认先下载并核验数据，再以种子 71 按题型比例分层。排除无效支持事实和归一化重复问题，
去重保留 dev 优先。从 train 取 500 题建库、500 题拟合、100 题校准，从 dev 取 300 题评测。
MacNet 构建初始库。两套宿主按 MacNet、AutoGen 顺序独立采集反事实标签（K=2）并拟合。
部署统一在预测效用严格小于零时丢弃，无数量上限。训练保存校准结果，部署采用固定规则。
六个策略为 Always Use、MemU In-host、Always Drop、Relevance Gate、Role Projection 和 Random Matched。
各自复制同一初始库并按相同顺序每题追加一条实际轨迹。主指标为项目规范化答案 F1，另报 EM，
不使用官方别名扩展。没有迁移、Oracle 或额外 LLM 评判。

可选 `--stage sample` 只生成划分，`--stage prepare` 建好初始库后停止，`--stage macnet` 或
`--stage autogen` 只运行指定宿主。使用同一命令续跑，完整批次会复用。不能向同一输出目录并发写入。
输出根目录默认是原仓库的 `causal_memory_control/results/twowiki_dynamic_v1`，
其中 split.json 记录原始 ID 和分布，table/{macnet,autogen}/exposure_results.csv 为主表结果，
另有 JSON 与 Markdown。用 `--output /absolute/new/path` 隔离不同实验。

## Dropbox 超时时使用作者的 Parquet 镜像

在仓库根目录运行下列命令，沿用服务器的 gmemory 环境。

```bash
python -m pip install pyarrow -i https://pypi.tuna.tsinghua.edu.cn/simple
bash scripts/run_2wiki.sh --mirror --stage sample
bash scripts/run_2wiki.sh --mirror
```

从 hf-mirror.com 下载 [xanhho/2WikiMultihopQA](https://huggingface.co/datasets/xanhho/2WikiMultihopQA)
的 train 和 dev，使用 curl 和内置 SHA-256 校验。数据缓存在 data/2wiki/xanhho 中，和 Dropbox 缓存隔离。
该镜像提供答案和支持事实，未核实与 Dropbox 4 月 7 日版逐条一致，不能混用两者的结果目录。
若另一个版本已经生成划分，使用 --output 指向新目录。旧压缩包没有 --mirror 功能，请用 Git 更新后的入口。
