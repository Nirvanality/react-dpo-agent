#!/usr/bin/env bash
# 一键流水线：采集 -> 失败统计 -> 构造偏好对 -> DPO 训练 -> 评测
set -euo pipefail

CONFIG="${1:-configs/config.yaml}"

echo "==> 1/5 采集轨迹"
python -m src.collect_trajectories --config "$CONFIG"

echo "==> 2/5 失败分类统计"
python -m src.failure_analysis --config "$CONFIG"

echo "==> 3/5 构造偏好对"
python -m src.build_preferences --config "$CONFIG"

echo "==> 4/5 DPO 训练"
python -m src.train_dpo --config "$CONFIG"

echo "==> 5/5 评测（原始基线 vs DPO 后）"
python -m src.evaluate --config "$CONFIG" --tag baseline
python -m src.evaluate --config "$CONFIG" --adapter outputs/dpo_models/beta_0.1 --tag dpo

echo "完成。"
