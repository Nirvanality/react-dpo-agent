# 基于 DPO 偏好优化的 ReAct 工具调用智能体

面向多跳问答的课程实验。Qwen2.5-7B-Instruct 在每题给定的维基百科候选段落内调用 BM25 检索或计算器。系统执行动作、写入 Observation 并记录完整轨迹。我们在同一题上采集成功与失败两种结果，优化模型下一轮的回复，再用独立题目检验准确率和工具使用。

## 实验总览

最终完整 ReAct 配置采用 Qwen2.5-7B-Instruct 和动作 DPO，β=0.1。预先锁定的 120 道新题上，成功率从 39.2% 提高到 51.7%，平均工具调用从 2.31 次降到 1.73 次。下表各行沿用各自实验的题目和推理流程。[14 页实验报告](deliverables/实验报告.pdf) · [21 页汇报 PPT](deliverables/课程汇报.pptx)

| 研究问题 | 同条件比较 | 记录与复现 |
|---|---|---|
| 如何从失败中学习工具动作？ | 早期 17 对同题成功／失败轨迹；主模型使用 292 对同状态动作偏好，含模型采样和实际工具执行。 | [偏好样本说明](deliverables/偏好样本说明.md) |
| 主模型对 β 是否敏感？ | 原始 7B、β=0.01、0.1、0.5 分别答对 47、49、62、56 题（各 120 题）。0.1 对 0.01 的 Holm p=0.0482，对 0.5 为 0.2379。四组未知工具调用均为零。 | [消融与失败统计](deliverables/主模型β消融.md) |
| 增大模型能否改善完整 ReAct？ | 另一组 60 题上，7B 原始／DPO 为 24／31，第二个训练种子为 30；14B 原始／DPO 为 10／24。 | [规模、种子与延迟](deliverables/模型规模对照.md) |
| 检索与阅读分别贡献多少？ | 同一组 60 题，14B 阅读全部 10 段答对 39 题；配 PRM 平均读 2.12 段答对 37 题。 | [选段与阅读器对照](experiments/scale/readers.csv) |
| 过程评分和 GRPO 有何作用？ | 在选段任务的另一组 120 题上，DPO 加 PRM 后取齐支撑文档从 80 题增至 97 题，答对从 65 增至 66；单用 GRPO 答对 63 题。 | [逐步评分与案例](deliverables/选做实验.md) |
| 能否迁移到其他工具？ | 审计 MSAgent-Bench dev 的 360 段对话，并从其中 24 段构造 72 项工具选择、参数修复与校验任务。 | [工具签名诊断](deliverables/四项改进实验.md) |

逐题结果、调用轨迹和训练配置在 `experiments/`。13 套最终 LoRA 权重按实验分组下载，解压到项目根目录即可恢复各组的相对路径。索引列出每套权重的字节数与 SHA-256。[下载 LoRA 权重](https://github.com/Nirvanality/react-dpo-agent/releases/tag/course-experiments-v1) · [权重索引](experiments/adapter_weights.json)

[基线与动作实验](deliverables/基线与动作实验.md)整理了五档 β、对齐前后的同流程比较，以及两批新增留出题上的动作 DPO、SFT、固定检索和全文阅读实验。实验代码和逐题结果均已收录。

[选做实验](deliverables/选做实验.md)给出逐步过程奖励模型（PRM）、实际训练的 GRPO adapter，以及与 DPO 在 120 道新题上的同条件对照。新题推理和原始轨迹逐步评分都可以单独运行。

## 交付物

[主模型 β 消融](deliverables/主模型β消融.md)在独立锁定的 120 道 HotpotQA 题上比较原始 7B 和三档动作 DPO。三档使用相同的 292 对偏好，β=0.1 复用原权重。表内同时列出成功率、工具幻觉、循环、参数错误和平均调用次数。[两套偏好数据的来源与实例](deliverables/偏好样本说明.md)

[模型规模对照](deliverables/模型规模对照.md)比较 Qwen2.5 的 7B 与 14B，包含相同偏好数据上的训练、随机种子复核、六种证据来源与两种阅读器的交叉评测，以及计算器、工具签名和单题时延。逐题结果、协议和资源测量位于 `experiments/scale/`。

[四项改进实验](deliverables/四项改进实验.md)包含同状态可执行动作偏好与新 ReAct 权重的对照、34 道错题的逐句审阅、固定 PRM 后的选段器对照，以及五档 β 在 ModelScope 工具选择、参数修复和草案校验上的表现。新增逐题记录和配对统计位于 `experiments/refinement/`。

- `deliverables/` 包含中文实验报告 PDF、可编辑汇报 PPTX 和偏好样本说明。
- `experiments/course/` 包含实验协议与题号、原始逐题轨迹、偏好对、实际训练样本、四组评测逐题答案、失败统计、消融表和训练日志。可在无 GPU 的环境重新计算结果。
- `results/` 保留[上游版本 8e47369](https://github.com/Nirvanality/react-dpo-agent/tree/8e47369be4e50478b54e5418b9ad49668b76857d)的历史结果。其 200 题失败画像和五档 β 汇总仅作背景。课程实验有自己的协议和逐题记录。

新增的[成功率改进实验](deliverables/成功率改进实验.md)比较了答案格式、选择性复核与补充检索，含独立的 64 题逐题对照、推理开销和运行命令。

## 继承与本次改动

上游已经实现 BM25、计算器、ReAct 循环、轨迹分类、DPOTrainer 和 β 扫描。本次保留这些实现与历史汇总，补齐缺失的数据加载器，把同一 ReAct 循环用于批量推理，并增加可核查的独立题号划分与同题重采样。先导实验的 7 条轨迹保留在提交目录中。

原始模型经常在输出 Action 后自行续写 Observation。课程实验保留这些采集原文以便审计，将偏好目标截到实际动作边界；四组留出评测均采用相同的严格轮次边界。MSAgent-Bench 的开发集用于核对 API 名与参数键，所有外部调用记录均按文本处理。

## 复核结果

在项目根目录运行。汇总脚本仅用 Python 3.10 标准库，核验题号分离、各组评测题顺序和偏好 ID 后，从原始 JSONL 重算各表。

```bash
python -m scripts.summarize_study experiments/course
```

| 文件 | 内容 |
|---|---|
| `protocol.json` | 训练、留出与先导题号，软件参数、数据指纹和实验源码指纹 |
| `training_trajectories.jsonl` | 用于筛选训练偏好的所有保留轨迹，含原始对话与分类 |
| `preferences.jsonl` / `decisions.jsonl` | 一题一对的完整偏好轨迹 / 首个分歧助手回复 |
| `baseline.jsonl` / `beta_*.jsonl` | 原始 ReAct 与各 adapter 的留出题轨迹 |
| `ablation.csv` / `paired_predictions.csv` | 正确率、工具行为指标与逐题配对比较 |
| `failures.csv` / `failure_examples.json` | 互斥主失败类型的计数、分母与真实对话案例 |
| `msagent_audit.json` | 第二数据集的调用结构审计 |
| `capture.log` / `study.log` | 采集进度、DPO 损失、训练参数更新和逐组评测记录 |
| `model_files.json` / `adapter_manifest.json` | 基座权重来源、文件指纹、各 β 的 17 步训练记录与 adapter SHA-256 |

## 从数据生成新实验

已验证环境为 Linux、RTX 3090 24 GB、Python 3.10、Torch 2.1.2+cu121、Transformers 4.46.3、TRL 0.12.1、PEFT 0.13.2。模型下载路径可自行选择。已有模型或数据的步骤可以跳过。

```bash
python -m pip install -r requirements.txt
bash scripts/download_model.sh /path/to/Qwen2.5-7B-Instruct
python scripts/download_data.py --msagent-dev
MODEL_DIR=/path/to/Qwen2.5-7B-Instruct STUDY_DIR=experiments/new_run \
  bash scripts/run_pipeline.sh configs/config.yaml \
  --collection-dir experiments/course
python -m unittest discover -s tests -v
```

上面的命令复用交付的整批训练轨迹，重新训练并评测。若要从采集开始，用 `--pilot experiments/course/pilot_trajectories.jsonl` 替换 `--collection-dir experiments/course`，仅复用覆盖 5 道题的 7 条先导轨迹。两个选项都省略则全部重新采样。MSAgent-Bench dev 与 HotpotQA validation 下载后核验 SHA-256。可用 `HOTPOT_FILE`、`MSAGENT_DEV` 覆盖路径。复现过程在同一进程依次加载各模型，评测均采用 4-bit Transformers 后端。服务器上的 adapter 位于项目的 `course_final/experiments/course/adapters/beta_*/`，提交目录包含训练代码与结果。模型权重单独保存在服务器。

默认从 HotpotQA distractor **验证集**随机排序后的题目中取 32 道采集题和 24 道内部留出题，排除早期已看过的 2 道评测题；这些题均有公开答案。种子为 42。使用 `--collect`、`--test`、`--batch` 和 `--betas` 可改变规模，例如 `--betas 0.01 0.1 0.5`。改变协议时使用新输出目录。每个阶段按批次落盘，中断后在输入、源码及参数一致时可沿用原输出目录继续。抽样及量化结果可能随软硬件变化。

## 方法与实现位置

| 模块 | 实现 |
|---|---|
| 检索、计算与交互 | `src/retriever.py`、`tools.py`、`parser.py`、`agent.py`。同一动作和参数在历史中出现三次即触发循环判定。重复调用未知工具会同时计入幻觉与循环，互斥主失败类型按现有优先级记为循环。每题最多 8 轮。 |
| 采样与配对 | `src/course_study.py` 复用同一 ReAct 状态机批量采集，使用温度 0、0.7、0.9 补齐同题轨迹；`src/build_preferences.py` 选择本题第一对干净成功与失败。 |
| DPO | `src/train_dpo.py` 通过 TRL 与 PEFT 训练 adapter。课程入口保留完整轨迹，把共同上下文后的首个不同助手回复作为训练目标，避免把检索器文本作为模型的生成目标。 |
| 评测与审计 | `src/failure_analysis.py` 汇总主失败类型。`scripts/summarize_study.py` 另算含任一缺陷事件的轨迹占比。`scripts/audit_msagent.py` 将记录中的调用与当前对话提供的工具签名核对。 |

`src.collect_trajectories`、`src.collect_pref_pairs`、`src.collect_pref_rejected`、`src.evaluate` 与 `src.ablation` 保留上游单阶段接口。上游脚本各自依赖配置中的数据路径；交付报告采用 `src.course_study` 的独立留出协议。单独使用旧接口时须自行分离采集题与评测题。

## 调研资料

- Yao 等，《ReAct: Synergizing Reasoning and Acting in Language Models》，ICLR 2023。[论文](https://arxiv.org/abs/2210.03629)
- Rafailov 等，《Direct Preference Optimization》，NeurIPS 2023。[论文](https://arxiv.org/abs/2305.18290) · [TRL 0.12.1 文档](https://huggingface.co/docs/trl/v0.12.1/en/dpo_trainer)
- Yang 等，《HotpotQA》，EMNLP 2018。[论文](https://arxiv.org/abs/1809.09600)
- ModelScope，《MSAgent-Bench》数据集说明。[数据卡](https://www.modelscope.cn/datasets/iic/MSAgent-Bench/summary)
