# react-dpo-agent

基于 **DPO 偏好优化** 的 **ReAct 工具调用智能体**（多跳问答场景）。

核心目标：先跑出基础 ReAct 智能体的失败画像（工具幻觉 / 无效循环调用 / 参数填写错误），再把「成功轨迹」当正样本、「失败/幻觉轨迹」当负样本，用 DPO 对齐出更会选工具、更少乱调用工具的 Agent，并与「原始未对齐 ReAct」做基线对比、对 DPO 超参 **β** 做消融实验。

---

## 0. 推荐服务器配置（AutoDL，低成本够用版）

7B 模型用 QLoRA 做 DPO，24GB 显存即可，不需要 A100。

- **GPU：RTX 4090（24GB，约 1.5~2 元/小时）**，更省可选 **RTX 3090（24GB，约 1.1~1.4 元/小时）**。
  - 不要选 3080(10G)/2080Ti(11G)：7B 模型 QLoRA DPO 需约 12~16GB 显存，装不下；
  - 不要选 P40(24G)：Pascal 老架构，无 BF16、bitsandbytes 支持差、训练极慢。
- **内存：24GB+**（4090/3090 实例通常自带 40~48GB）。
- **CPU：12 核以上**。
- **磁盘：系统盘 30~50GB + 数据盘 100GB**（模型约 15GB + HotpotQA 约 46MB + 各 β 的 LoRA checkpoint，100GB 够用）。
- **镜像：PyTorch 2.1/2.3 + CUDA 12.x + Python 3.10**（AutoDL 平台里选带 PyTorch 的镜像即可）。

省钱建议：
- 先用「无卡模式」（几乎免费）上传代码、装依赖、下模型/数据、改配置；
- 跑实验再开 4090/3090，按小时计费，跑完立刻关机；
- 先 `--num 5` 冒烟测试跑通，再 `--num 200` 正式跑，避免开着 GPU 反复试错烧钱。

显存小坑预案：
- vLLM 报 OOM：把启动命令的 `--max-model-len 8192` 改成 `4096`，或把 config 的 `inference.backend` 改成 `transformers`；
- DPO 训练 OOM：把 config 的 `dpo.max_length` 从 2048 降到 1536。

---

## 1. 项目结构

```
react-dpo-agent/
├── README.md
├── requirements.txt
├── configs/
│   └── config.yaml            # 全局配置(路径/模型/推理/Agent/失败判定/偏好/DPO/评测/消融)
├── src/
│   ├── __init__.py
│   ├── utils.py               # 日志、EM/F1、JSON 读写、config 加载、路径解析
│   ├── prompts.py             # System Prompt + few-shot 示例
│   ├── tools.py               # 工具定义: search(检索) / calculator(计算器)
│   ├── retriever.py           # 单题 HotpotQA 段落的极简 BM25 检索器
│   ├── parser.py              # 解析 Thought/Action/Final Answer + 循环检测
│   ├── backend.py             # 推理后端: vLLM(OpenAI 兼容) / transformers(含 LoRA adapter)
│   ├── agent.py               # ReAct 主循环 + Trajectory 数据结构
│   ├── data/
│   │   ├── __init__.py
│   │   ├── load_hotpotqa.py   # 加载 HotpotQA distractor JSON
│   │   └── load_msagent.py    # 加载 MSAgent-Bench JSONL
│   ├── collect_trajectories.py# 采集轨迹(必做①)
│   ├── failure_analysis.py    # 失败分类与统计(必做①产出)
│   ├── build_preferences.py   # 构造 DPO 偏好对(必做②)
│   ├── train_dpo.py           # TRL DPO 训练(必做③)
│   ├── evaluate.py            # 评测 + 指标统计(必做③④)
│   └── ablation.py            # β 消融实验(必做④)
└── scripts/
    ├── setup.sh               # 建环境 + 装依赖
    ├── download_model.sh      # 下载模型(ModelScope 镜像)
    ├── download_data.py       # 下载数据集(HF/ModelScope 镜像)
    └── run_pipeline.sh        # 一键流水线
```

---

## 2. 两个数据集的角色（不用二选一）

| 数据集 | 角色 | 用途 |
|---|---|---|
| **HotpotQA** | **任务 + 评测** | 多跳问答题目，Agent 在上面跑，用 EM/F1 判成功；“评测规模”=从 HotpotQA 取多少条题 |
| **MSAgent-Bench** | **轨迹格式参考 + 补充正样本** | 通用工具调用对话轨迹，统一 action 格式；可选地作为 SFT 冷启动正样本 |

**必做阶段只依赖 HotpotQA**；MSAgent-Bench 用于格式参考和选做的 SFT 预热。

---

## 3. 安装与下载（AutoDL 服务器，走国内镜像）

```bash
# 1) 上传本目录到服务器后，cd 到项目根目录
cd react-dpo-agent

# 2) 建环境 + 装依赖
bash scripts/setup.sh
conda activate react-dpo    # 或 source activate react-dpo

# 3) 下载模型（ModelScope 镜像）
bash scripts/download_model.sh /mnt/models/Qwen2.5-7B-Instruct

# 4) 下载数据集（HotpotQA 走 HF 镜像；MSAgent-Bench 走 ModelScope 镜像，选做）
python scripts/download_data.py
# python scripts/download_data.py --msagent   # 选做时再加

# 5) 起 vLLM（推理后端）
vllm serve /mnt/models/Qwen2.5-7B-Instruct \
  --served-model-name Qwen2.5-7B-Instruct \
  --api-key token-abc123 \
  --max-model-len 8192
```

改 `configs/config.yaml`：把 `paths.hotpotqa_file` 指向 `data/hotpot_dev_distractor_v1.json`（默认已是），`paths.models_dir` 与 `model.name` 改成你的模型路径。

---

## 4. 跑实验（所有命令在项目根目录执行）

```bash
# 必做① 采集轨迹(先小规模 smoke test)
python -m src.collect_trajectories --config configs/config.yaml --num 5
python -m src.collect_trajectories --config configs/config.yaml --num 200   # 正式

# 必做① 失败分类统计(产出 CSV/MD + 各类失败案例)
python -m src.failure_analysis --config configs/config.yaml

# 必做② 构造偏好对
python -m src.build_preferences --config configs/config.yaml

# 必做③ DPO 训练
python -m src.train_dpo --config configs/config.yaml

# 必做③④ 评测(原始基线 vs DPO 后)
python -m src.evaluate --config configs/config.yaml --num 100                       # 原始 ReAct 基线
python -m src.evaluate --config configs/config.yaml --num 100 --adapter outputs/dpo_models/beta_0.1   # DPO 后

# 必做④ β 消融
python -m src.ablation --config configs/config.yaml

# 一键流水线
bash scripts/run_pipeline.sh
```

> 提示：评测「原始未对齐 ReAct」与「DPO 后 ReAct」必须用**同一套题目、同一套 prompt、同一套评测脚本**，只换模型权重。评测脚本已统一口径。

---

## 5. 跑完后需要提交给分析方的数据结果

跑完上面的实验后，`outputs/` 下会生成结果文件。请把以下文件**下载回本地并整理到一个文件夹**，把文件夹路径（或文件内容）交给分析方：

| 结果文件 | 用于生成什么 |
|---|---|
| `outputs/results/failure_stats.csv`（含 .md） | 失败案例统计 |
| `outputs/results/failure_examples.json` | 各类失败案例样例 |
| `outputs/results/summary_baseline.json` | 原始 ReAct 基线指标 |
| `outputs/results/summary_dpo.json` | DPO 后 ReAct 指标（基线对比） |
| `outputs/results/ablation_table.csv`（含 .md） | β 消融实验表 |
| `outputs/preferences/preferences.jsonl` | 偏好样本说明（数量/分布） |
| （可选）`outputs/trajectories/trajectories.jsonl` | 更细的轨迹分析 |

**如何取回本地**：在 AutoDL 上用 JupyterLab 的文件管理器下载这些文件，或用 `scp -P <端口> root@<实例域名>:/root/react-dpo-agent/outputs/... <本地目录>`、或用 `oss cp` 传对象存储再下载。文件都很小（几十 KB~几 MB），直接下载即可。

---

## 6. 关键设计说明

- **Action 格式**：`Action: tool_name[args]`（如 `Action: search[birth year of X]`、`Action: calculator[(2018-1990)*2]`），`Final Answer: ...` 结尾。
- **失败分类口径**（`agent.py` / `failure_analysis.py`）：
  - **幻觉 hallucination**：调用了不存在的工具；
  - **循环调用 repeated_call**：相同 `(tool, args)` 连续重复达到 `max_repeat` 次；
  - **参数错误 param_error**：工具名合法但参数非法（如计算器非算术表达式、检索空查询）；
  - **max_steps / no_final / wrong_answer**：步数用尽 / 无 Final Answer / 答案错误。
- **成功与「干净成功」**：`success`=答案正确；DPO 正样本只取**干净成功**（答案正确且全程无幻觉/循环/参数错误），避免把「蒙对答案但乱调用工具」的轨迹当正样本。
- **DPO 数据格式**：`{prompt:[system,user], chosen:[...], rejected:[...]}`，TRL 会自动套用 chat template。

---

## 7. 交付物对应关系

| 交付物 | 来源 |
|---|---|
| 完整 Agent + DPO 代码 | 本仓库全部源码 |
| 偏好样本说明 | `outputs/preferences/` + 报告中的构造规则说明 |
| 失败案例统计 | `outputs/results/failure_stats.csv/.md` + `failure_examples.json` |
| 消融实验表格 | `outputs/results/ablation_table.csv` |
| 报告 / PPT | 基于上述产出汇总撰写 |
