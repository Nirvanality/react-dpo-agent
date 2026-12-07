# -*- coding: utf-8 -*-
"""下载数据集（走国内镜像）并转成本项目需要的格式。

- HotpotQA(distractor)：经 HuggingFace 镜像 hf-mirror.com 下载，转成原始 JSON 格式。
- MSAgent-Bench(选做)：经 ModelScope 镜像下载。

用法（在项目根目录）：
  python scripts/download_data.py                     # 只下 HotpotQA dev distractor
  python scripts/download_data.py --include-train     # 额外下 train 集
  python scripts/download_data.py --msagent           # 额外下 MSAgent-Bench
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# HuggingFace 镜像站（国内可用）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def load_hotpot_split(split: str):
    """从 HF 镜像加载 HotpotQA distractor 的某个 split，带多仓库回退。"""
    from datasets import load_dataset

    # 官方仓库的源地址(curtis.ml.cmu.edu)已下线，优先用归档镜像仓库
    repos = ["hotpotqa/hotpot_qa", "vincentkoc/hotpot_qa_archive"]
    last_err = None
    for repo in repos:
        try:
            print(f"  -> 尝试 {repo} (config=distractor, split={split})")
            return load_dataset(repo, "distractor", split=split)
        except Exception as e:  # noqa: BLE001
            last_err = e
            print(f"    失败: {e}")
    raise RuntimeError(f"HotpotQA 下载失败：{last_err}")


def _context_to_list(ctx):
    """兼容 HF 数据集的两种 context 结构：
    - dict{"title": [...], "sentences": [[...], ...]}（当前版本常见）
    - list[{"title": str, "sentences": [...]}, ...]
    统一转成 [[title, [sentence, ...]], ...]，供 load_hotpotqa.py 使用。
    """
    if isinstance(ctx, dict):
        return [[t, list(s)] for t, s in zip(ctx["title"], ctx["sentences"])]
    return [[c["title"], list(c["sentences"])] for c in ctx]


def to_original_json(ds) -> list[dict]:
    """把 HF 数据集转成 HotpotQA 原始 JSON 的字段结构（本项目 load_hotpotqa.py 所期望的）。"""
    items = []
    for ex in ds:
        items.append(
            {
                "_id": ex["id"],
                "question": ex["question"],
                "answer": ex["answer"],
                "type": ex.get("type"),
                "level": ex.get("level"),
                "supporting_facts": ex.get("supporting_facts"),
                "context": _context_to_list(ex["context"]),
            }
        )
    return items


def download_hotpotqa(include_train: bool) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("==> 下载 HotpotQA (distractor) 开发集 ...")
    dev = to_original_json(load_hotpot_split("validation"))
    out_dev = DATA_DIR / "hotpot_dev_distractor_v1.json"
    with open(out_dev, "w", encoding="utf-8") as f:
        json.dump(dev, f, ensure_ascii=False)
    print(f"    已保存 {len(dev)} 条 -> {out_dev}")

    if include_train:
        print("==> 下载 HotpotQA (distractor) 训练集 ...")
        train = to_original_json(load_hotpot_split("train"))
        out_train = DATA_DIR / "hotpot_train_v1.1.json"
        with open(out_train, "w", encoding="utf-8") as f:
            json.dump(train, f, ensure_ascii=False)
        print(f"    已保存 {len(train)} 条 -> {out_train}")


def download_msagent() -> None:
    """经 ModelScope 镜像下载 MSAgent-Bench 的 train JSONL。"""
    from modelscope import snapshot_download

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print("==> 下载 MSAgent-Bench（ModelScope 镜像）...")
    repo_dir = snapshot_download("iic/MSAgent-Bench")
    repo_path = Path(repo_dir)
    candidates = list(repo_path.rglob("*.jsonl"))
    if not candidates:
        raise RuntimeError(f"MSAgent-Bench 中未找到 jsonl 文件：{repo_path}")
    # 优先 train
    train = next((p for p in candidates if "train" in p.name.lower()), candidates[0])
    out = DATA_DIR / "msagent_bench_train.jsonl"
    out.write_bytes(train.read_bytes())
    print(f"    已复制 {train.name} -> {out}")


def main() -> None:
    parser = argparse.ArgumentParser(description="下载数据集（国内镜像）")
    parser.add_argument("--include-train", action="store_true", help="额外下载 HotpotQA 训练集")
    parser.add_argument("--msagent", action="store_true", help="额外下载 MSAgent-Bench（选做）")
    args = parser.parse_args()

    download_hotpotqa(args.include_train)
    if args.msagent:
        download_msagent()
    print("全部完成。")


if __name__ == "__main__":
    main()
