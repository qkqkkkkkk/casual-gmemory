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

## 与现有实验代码的边界

此脚本完成数据准备，不增加完整的 2Wiki 实验入口。
当前 `causal_memory_control.run_gate_matrix` 仅内置 FEVER/HotpotQA。
2Wiki 与 HotpotQA 的核心字段兼容，但正式比较仍需独立的 dataset adapter、
benchmark 身份、划分/记忆 manifest、checkpoint 校验及评分约定。
不能直接用 `--dataset hotpotqa --data .../2wiki/raw/dev.json` 把结果标成 2Wiki。

Team-U 主结果可以继续使用与现有实验一致的规范化答案 F1/EM，并明确这是项目的评分约定。
若要与 2Wiki 官方成绩比较，应接入官方 v1.1 评分器及 `id_aliases.json` 的别名处理；
支持事实、推理三元组和联合指标也应按各自定义实现，不能将 HotpotQA 分数当作完整官方 2Wiki 指标。
扩展接口见 [DATASET_GATE_MATRIX.md](../../causal_memory_control/DATASET_GATE_MATRIX.md)。
