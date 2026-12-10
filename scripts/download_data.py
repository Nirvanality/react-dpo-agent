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
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
from urllib.request import urlopen
from pathlib import Path

# HuggingFace 镜像站（国内可用）
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def fetch_verified(url, dest, expected):
    """Only publish the completed file after checking its SHA-256."""
    def checksum(path):
        sha = hashlib.sha256()
        with path.open("rb") as f:
            for block in iter(lambda: f.read(2**20), b""):
                sha.update(block)
        return sha.hexdigest()

    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and checksum(dest) == expected:
        return dest
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with urlopen(url, timeout=60) as source, pending.open("wb") as out:
            for block in iter(lambda: source.read(2**20), b""):
                out.write(block)
        if checksum(pending) != expected:
            raise ValueError(f"Unexpected checksum for {url}")
        pending.replace(dest)
    finally:
        pending.unlink(missing_ok=True)
    return dest


def load_hotpot_split(split: str):
    """从 HF 镜像加载 HotpotQA distractor 的某个 split，带多仓库回退。"""
    from datasets import load_dataset

    if split == "validation":
        import pyarrow.parquet as pq
        url = os.environ["HF_ENDPOINT"].rstrip("/") + "/datasets/hotpotqa/hotpot_qa/resolve/refs%2Fconvert%2Fparquet/distractor/validation/0000.parquet"
        path = fetch_verified(url, DATA_DIR / "validation.parquet",
                              "c20b638ca82b21d04fe12e14ff417ad05153d4d215a65de54497fca4e972f7c6")
        return pq.read_table(path).to_pylist()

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


def download_msagent(split="train") -> None:
    checksums = {"dev": "e74366586aac4655ae77c4284f5eb39f850ab354f7f9abb5f95521df9c677b49",
                 "train": "36fc3f76418cb41dc72c5c4a0ffed286f7859f1f79aa65b609b961849fd21911"}
    url = f"https://modelscope.cn/datasets/iic/MSAgent-Bench/resolve/master/{split}.jsonl"
    print(fetch_verified(url, DATA_DIR / f"msagent_bench_{split}.jsonl", checksums[split]))


def main() -> None:
    parser = argparse.ArgumentParser(description="下载数据集（国内镜像）")
    parser.add_argument("--include-train", action="store_true", help="额外下载 HotpotQA 训练集")
    parser.add_argument("--msagent", action="store_true", help="额外下载 MSAgent-Bench（选做）")
    parser.add_argument("--msagent-dev", action="store_true", help="下载课程实验使用的 MSAgent-Bench dev")
    args = parser.parse_args()

    download_hotpotqa(args.include_train)
    if args.msagent:
        download_msagent()
    if args.msagent_dev:
        download_msagent("dev")
    print("全部完成。")


if __name__ == "__main__":
    main()
