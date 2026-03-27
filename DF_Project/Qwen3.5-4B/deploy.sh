#!/usr/bin/env bash
# Qwen3.5-9B 部署脚本（基于官方 Quickstart：Hugging Face Transformers Serving）
# 文档：https://github.com/QwenLM/Qwen 及模型 README (weight/README.md)

set -e

# 使用本地预训练权重目录
WEIGHT_DIR="${WEIGHT_DIR:-/data1/yangye/DF_Project/Qwen3.5-9B/weight}"
PORT="${PORT:-8000}"
# 指定使用的 GPU，不设置则使用全部可见 GPU
# 例如：CUDA_VISIBLE_DEVICES=3 ./deploy.sh
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

if [[ ! -d "$WEIGHT_DIR" ]]; then
  echo "错误：权重目录不存在: $WEIGHT_DIR"
  exit 1
fi

echo "使用权重目录: $WEIGHT_DIR"
echo "服务端口: $PORT"
echo "启动 transformers serve（OpenAI 兼容 API: http://localhost:${PORT}/v1）..."
echo ""

exec transformers serve --force-model "$WEIGHT_DIR" --port "$PORT" --continuous-batching
