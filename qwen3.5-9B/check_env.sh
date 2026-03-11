#!/bin/bash

# Environment Check Script for Qwen3.5-9B Deployment
# Run this script to verify all dependencies are installed correctly

echo "========================================="
echo "Qwen3.5-9B Environment Check"
echo "========================================="

# Check Python version
echo -e "\n[1] Python Version:"
python3 --version 2>/dev/null || echo "Python3 not found"

# Check Conda environment
echo -e "\n[2] Conda Environment:"
if command -v conda &> /dev/null; then
    source /data1/yangye/miniconda3/etc/profile.d/conda.sh
    conda activate qwen35 2>/dev/null && echo "✓ Conda environment 'qwen35' is active" || echo "✗ Failed to activate 'qwen35'"
else
    echo "✗ Conda not found"
fi

# Check GPU and CUDA
echo -e "\n[3] GPU Status:"
nvidia-smi --query-gpu=name,memory.total,memory.used,memory.free --format=csv,noheader 2>/dev/null || echo "✗ NVIDIA GPU not found"

echo -e "\n[4] CUDA Version:"
nvcc --version 2>/dev/null | head -1 || echo "CUDA not found (may use bundled CUDA)"

# Check Python packages
echo -e "\n[5] Python Packages:"
source /data1/yangye/miniconda3/etc/profile.d/conda.sh
conda activate qwen35 2>/dev/null

check_package() {
    pip show "$1" &>/dev/null && echo "✓ $1: $(pip show "$1" | grep Version | cut -d' ' -f2)" || echo "✗ $1: NOT INSTALLED"
}

check_package "vllm"
check_package "openai"
check_package "modelscope"
check_package "transformers"
check_package "torch"

# Check disk space
echo -e "\n[6] Disk Space:"
df -h /data1 | tail -1

# Check if model is downloaded
echo -e "\n[7] Model Status:"
if [ -d "$HOME/.cache/modelscope/hub/Qwen/Qwen3.5-9B" ]; then
    echo "✓ Model cached in ModelScope cache"
elif [ -d "$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B" ]; then
    echo "✓ Model cached in HuggingFace cache"
else
    echo "! Model will be downloaded on first run"
fi

echo -e "\n========================================="
echo "Environment check completed"
echo "========================================="

# Recommendations
echo -e "\n[Recommendations]:"
FREE_MEM=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
if [ -n "$FREE_MEM" ] && [ "$FREE_MEM" -lt 20000 ]; then
    echo "! WARNING: GPU memory is low (${FREE_MEM}MB < 20GB recommended)"
    echo "  Consider stopping other processes before running vLLM"
else
    echo "✓ GPU memory appears sufficient"
fi
