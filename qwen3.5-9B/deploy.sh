#!/bin/bash

# Qwen3.5-9B vLLM Deployment Script
# Model: Qwen/Qwen3.5-9B (Vision-Language Model)
# Backend: vLLM with OpenAI-compatible API

set -e

# Configuration
MODEL_NAME="Qwen/Qwen3.5-9B"
PORT=8000
MAX_MODEL_LEN=8192
HOST="0.0.0.0"

# Activate conda environment
source /data1/yangye/miniconda3/etc/profile.d/conda.sh
conda activate qwen35

echo "========================================="
echo "Starting Qwen3.5-9B vLLM Service"
echo "========================================="
echo "Model: ${MODEL_NAME}"
echo "Host: ${HOST}"
echo "Port: ${PORT}"
echo "Max Model Length: ${MAX_MODEL_LEN}"
echo "========================================="

# Check GPU memory before starting
echo "Checking GPU memory..."
nvidia-smi --query-gpu=memory.total,memory.used,memory.free --format=csv,noheader

# Start vLLM server
# Using enforce_eager=True to reduce memory fluctuations for stable inference
# Trust remote code is required for Qwen models with custom architectures
python -m vllm.entrypoints.openai.api_server \
    --model "${MODEL_NAME}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --tensor-parallel-size 1 \
    --dtype half \
    --enforce-eager \
    --trust-remote-code \
    --enable-auto-tool-choice \
    --tool-call-parser qwen3 \
    --chat-template qwen

echo ""
echo "========================================="
echo "vLLM service stopped"
echo "========================================="
