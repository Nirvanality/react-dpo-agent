#!/usr/bin/env bash
# 下载基座模型 Qwen2.5-7B-Instruct（国内镜像）
set -euo pipefail

MODEL_DIR="${1:-/mnt/models/Qwen2.5-7B-Instruct}"

echo "==> 下载模型到: $MODEL_DIR"

# 方式一：ModelScope 镜像（国内推荐，速度快）
pip install -U modelscope
modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir "$MODEL_DIR"

# 方式二：HuggingFace 镜像（备选，二选一即可，取消注释使用）
# export HF_ENDPOINT=https://hf-mirror.com
# pip install -U huggingface_hub
# huggingface-cli download Qwen/Qwen2.5-7B-Instruct --local-dir "$MODEL_DIR"

echo "==> 完成：$MODEL_DIR"
ls -lh "$MODEL_DIR"
