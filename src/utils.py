"""通用工具函数：日志、EM/F1、JSON 读写、config 加载、路径解析。"""
from __future__ import annotations

import json
import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


def setup_logging(level: int = logging.INFO) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def load_config(config_path: str | Path) -> dict:
    import yaml

    with open(config_path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_root(config_path: str | Path) -> Path:
    """config 位于 <root>/configs/config.yaml，root = 其父目录的父目录。"""
    return Path(config_path).resolve().parent.parent


def resolve_path(config_path: str | Path, cfg: dict, key: str) -> Path:
    """把 config.paths.<key> 解析为绝对路径（相对路径基于项目根目录）。"""
    p = Path(cfg["paths"][key])
    if not p.is_absolute():
        p = project_root(config_path) / p
    return p


def normalize_answer(s: str | None) -> str:
    """小写、去冠词/标点/多余空格，用于 EM/F1 判定。"""
    if s is None:
        return ""
    s = str(s).lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9]", " ", s)
    return " ".join(s.split())


def exact_match(pred: str | None, gold: str | None) -> bool:
    return normalize_answer(pred) == normalize_answer(gold)


def f1_score(pred: str | None, gold: str | None) -> float:
    p_tokens = normalize_answer(pred).split()
    g_tokens = normalize_answer(gold).split()
    if not p_tokens or not g_tokens:
        return 1.0 if p_tokens == g_tokens else 0.0
    common = sum((Counter(p_tokens) & Counter(g_tokens)).values())
    if common == 0:
        return 0.0
    precision = common / len(p_tokens)
    recall = common / len(g_tokens)
    return 2 * precision * recall / (precision + recall)


def read_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def write_json(path: str | Path, obj: Any, indent: int = 2) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent)


def read_jsonl(path: str | Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
