"""Create the Chinese course report section directly from verified study tables."""
import csv
from pathlib import Path
from scripts.summarize_controls import csvrows
from src.utils import read_json

OUT=Path("experiments/scale")
ARMS={"7base":"7B 原始","7dpo":"7B DPO（原种子）","7seed":"7B DPO（种子 37）","14base":"14B 原始","14dpo":"14B DPO"}
NAMES={"sel7dpo_prm":"7B 动作 DPO + PRM","sel7base_prm":"7B 未训练选段器 + PRM","sel14raw":"14B 未训练选段器",
       "sel14prm":"14B 未训练选段器 + PRM","bm25":"BM25 前三段","all":"全部候选段","empty":"空证据对照","oracle":"标注支撑文档对照"}
def md(head,rows):
    return "\n".join("| "+" | ".join(map(str,r))+" |" for r in [head,["---"]*len(head),*rows])
def num(s,n=3):
    return f"{float(s):.{n}f}"
def main():
    react=csvrows(OUT/"react.csv"); reader=csvrows(OUT/"readers.csv"); paired=csvrows(OUT/"paired.csv")
    diag=csvrows(OUT/"diagnostics.csv"); timing=csvrows(OUT/"latency.csv"); recovery=csvrows(OUT/"recovery.csv")
    rc={(r["split"],r["arm"]):r for r in react}
    rd={(r["split"],r["selector"],r["reader"]):r for r in reader}
    prim=[r for r in paired if r["primary"]=="True"]
    report=["# 7B 与 14B 的同题对照",
            "使用同系列 Qwen2.5-Instruct 和同一张 24 GiB RTX 3090。完整 ReAct 五组；六种取证方案与两种阅读器交叉十二组；空证据或标注证据诊断四组；缺失回答时重读观察四组。25 组覆盖两批各 60 题，共 3,000 条配置级答案记录。相同阅读输入和未触发补答的轨迹可复用，另有 7B 历史结果复用。两批分开呈现，新 60 题在运行前按历史题号和归一化题干排除重复。工具诊断与耗时另计。",
            "## 完整 ReAct",
            md(["配置","既有答对 / 60","新题答对 / 60","新题 F1","新题平均调用","循环 / 幻觉 / 参数错误（新题数）"],[
              [label,rc["prior60",a]["correct"],rc["new60",a]["correct"],num(rc["new60",a]["f1"]),num(rc["new60",a]["mean_calls"],2),
               " / ".join(rc["new60",a][k] for k in ["repeated","hallucination","parameter"])] for a,label in ARMS.items()]),
            "两种规模的 DPO 使用完全相同的 292 对动作偏好、β=0.1、rank 16、学习率 1e-5、一个 epoch 和 146 次更新。单卡训练 14B 时预计算冻结参考概率，在回答位置投影词表，使用分页 32 位 AdamW 和冻结的 BF16 词嵌入、输出层。数值路径和优化器实现与 7B 基线存在差异。新增 7B 将训练种子改为 37，使用相同偏好样本和原训练配置。",
            "## 缺少最终答案时，重读已有工具观察",
            "在原 60 题上观察到 14B 有较多轮次缺少有效动作后，追加四组探索性诊断。只对最终答案为空且已有成功工具观察的轨迹调用同一模型一次，使用已有片段和计算结果。额外生成次数单独计数，全部组新增实际工具调用为零。",
            md(["划分","配置","无法解析动作的轨迹","严格答对","补答后答对","挽回题数","额外生成次数"],[
             ["原60" if x["split"]=="prior60" else "新60",ARMS[x["arm"]],x["terminal_no_action"],x["strict_correct"],x["correct"],x["gained"],x["extra_generations"]] for x in recovery]),
            "## 阅读器与选段策略",
            "表中“7B 动作 DPO + PRM”使用前期独立训练的选段策略（96 次更新），负责打开候选段落或停止。完整 ReAct 表中的动作 DPO 使用 292 对偏好训练 146 次更新，负责检索、计算和最终回答。交叉实验的两个阅读器均使用各自未对齐的指令模型。",
            md(["证据来源","原 60 题 7B / 14B 答对","新 60 题 7B / 14B 答对","新题 F1（7B / 14B）","新题支撑文档齐全","平均读段"],[
             [label,*[" / ".join(rd[s,source,z]["correct"] for z in ["7","14"]) for s in ["prior60","new60"]],
              " / ".join(num(rd["new60",source,z]["f1"]) for z in ["7","14"]),rd["new60",source,"7"]["all_support"],
              num(rd["new60",source,"7"]["mean_opened"],2)] for source,label in NAMES.items()]),
            "每对阅读器接收完全相同的段落与顺序，使用相同证据提示和最多 144 个生成 token。选段最多决策四次，每段输入前 1,400 字符。BM25 和全文阅读是固定检索参照。另加两项解释性诊断：空证据组保留原提示但不提供段落，标注支撑文档组用金标准标题直接选段；后二者用于分析阅读行为，标注结果不进入实际推理策略，也不参与最佳可用系统评选。",
            "## 预设检验与案例",
            md(["新题对照","前 / 后答对","改对 / 改错","原始 p","Holm p"],[
               [title,r["before"]+" / "+r["after"],r["gained"]+" / "+r["lost"],num(r["p"],4),num(r["holm_p"],4)]
               for title,r in zip(["原始 ReAct，7B → 14B","14B，原始 → 动作 DPO","固定 7B DPO + PRM 证据，阅读器 7B → 14B"],prim,strict=True)]),
            "双侧精确 McNemar 检验按题配对，三项主要检验使用 Holm 校正。其余比较均作为探索性结果。60 题上每题约占 1.67 个百分点。"]
    def leaders(rows, label):
        high=max(int(r["correct"]) for r in rows)
        return "、".join(label(r) for r in rows if int(r["correct"])==high)+f"（{high}/60）"
    full=leaders([r for r in react if r["split"]=="new60"],lambda r:ARMS[r["arm"]])
    crossed=leaders([r for r in reader if r["split"]=="new60" and r["selector"] not in ("empty","oracle")],
                    lambda r:NAMES[r["selector"]]+" + "+r["reader"]+"B 阅读器")
    report[2:2]=["新 60 题上，完整 ReAct 中答对最多的是"+full+"。六种可实际取证的方案与两种阅读器交叉后，答对最多的是"+crossed+"。后一个结果从十二个配置中挑选，仍需独立数据验证。"]
    cases=read_json(OUT/"cases.json")
    for name,changes in cases.items():
        for direction,c in changes.items():
            label="改对" if direction=="gained" else "改错"
            report.append(f"- {name} 首个{label}案例：{c['question']} 参考答案为 {c['gold']}。前一配置输出 {c['before'] or '（空）'}，后一配置输出 {c['after'] or '（空）'}。")
    report.extend(["## 工具迁移与计算成本",
            md(["配置","算术严格 / 单一数值（各 12）","选择 / 修复 / 严格校验（各 24）","校验首词正确 / 24","误接收 / 12"],[
                [ARMS[r["arm"]],r["strict_arithmetic_12"]+" / "+r["single_number_12"],
                 " / ".join(r[k] for k in ["choose_24","repair_24","validate_24"]),r["leading_verdict_24"],r["false_accept_12"]] for r in diag]),
            "12 道受控算术题以单一数值和严格文本分别评分。ModelScope 工具签名诊断仍使用原 24 个对话的 72 个离线任务，严格校验要求只返回裁决词，另统计只读首个裁决词的结果。这批任务用于跨模型对照，不估计真实流量的错误率。",
            md(["配置","单题中位时间（秒）","平均时间（秒）","平均调用次数","峰值分配 / 保留显存（GiB）"],[
                [ARMS[r["arm"]],num(r["median_seconds"],1),num(r["mean_seconds"],1),num(r["mean_calls"],2),
                 " / ".join(num(float(r[k])/1024,2) for k in ["peak_allocated_mib","peak_reserved_mib"])] for r in timing]),
            "耗时在同六道开发题上单题运行，先预热再同步 CUDA 计时，包括完整 ReAct 和工具执行；排除模型加载与排队。峰值来自 PyTorch allocator。",
            "## 观察显卡与训练进度",
            "Windows 终端执行 `ssh lan-server` 登录。一个窗口运行 `watch -n 2 nvidia-smi` 查看显存、利用率与功耗。另一个窗口进入 `~/codex-projects/react-dpo-agent/course_final`，运行 `tail -f experiments/scale/fourteen.log` 查看本轮主实验。训练日志先显示 292 条偏好数据的参考概率计算进度，再显示 146 次优化器更新。训练结束后可查 [14B 训练曲线](../experiments/scale/training_curve.json)。",
            "## 复现",
            "从现有 LAN 项目根目录运行。基础 7B 目录为 ../model，14B 官方权重存于 models/Qwen2.5-14B-Instruct。下载程序按固定提交的文件指纹校验，基座权重单独下载。需先完成上轮四项改进，或恢复其逐题记录、PRM 和 7B adapter。",
            "\`\`\`bash\n../env/bin/python -m scripts.download_scale_model\n../env/bin/python -m scripts.scale_study prepare\n"+
            "for model in 7base 7dpo 14base; do ../env/bin/python -m scripts.scale_study react \"$model\"; done\n"+
            "../env/bin/python -m scripts.scale_seed\n../env/bin/python -m scripts.train_scale_dpo\n../env/bin/python -m scripts.scale_study react 14dpo\n"+
            "for s in 7base 7dpo 14; do ../env/bin/python -m scripts.scale_study selectors \"$s\"; done\n"+
            "for s in 7 14; do ../env/bin/python -m scripts.scale_study readers \"$s\"; done\n"+
            "for m in 7base 7dpo 14base 14dpo; do ../env/bin/python -m scripts.scale_recovery \"$m\"; done\n"+
            "../env/bin/python -m scripts.summarize_scale\n../env/bin/python -m scripts.report_scale\n../env/bin/python -m unittest discover -s tests -v\n\`\`\`",
            "[模型与数据划分](../experiments/scale/protocol.json) · [逐题答案](../experiments/scale/predictions.jsonl) · [配对检验](../experiments/scale/paired.csv) · [单题延迟](../experiments/scale/latency.csv) · [Qwen2.5-14B 模型卡](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/tree/cf98f3b3bbb457ad9e2bb7baf9a0125b6b88caa8)"])
    Path("deliverables/模型规模对照.md").write_text("\n\n".join(report).replace("\\\x60","\x60")+"\n",encoding="utf-8")

if __name__=="__main__":main()
