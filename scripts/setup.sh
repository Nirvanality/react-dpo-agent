#!/usr/bin/env bash
# 在 AutoDL 服务器上首次运行：建环境 + 装依赖
set -euo pipefail

echo "==> 创建 conda 环境 react-dpo (python 3.10)"
conda create -n react-dpo python=3.10 -y || true

echo "==> 激活环境"
# AutoDL 上通常为 miniconda，需 source 激活
source activate react-dpo 2>/dev/null || conda activate react-dpo

echo "==> 安装依赖"
pip install -r requirements.txt
pip install -U modelscope datasets

echo "==> 完成。后续命令都请在 react-dpo 环境下运行。"
