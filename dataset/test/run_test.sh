#!/bin/bash
# Qwen3.5 批量视频检测 - 一键运行脚本

set -e

echo "========================================"
echo "Qwen3.5 批量视频检测"
echo "========================================"

# 激活 conda 环境
source /data1/yangye/miniconda3/etc/profile.d/conda.sh
conda activate qwen35

# 设置 GPU
export CUDA_VISIBLE_DEVICES="2"

# 命令帮助
usage() {
    echo "Usage: $0 <command> [options]"
    echo ""
    echo "Commands:"
    echo "  gen [num]           - Generate test lists (default: 10 samples per class)"
    echo "  gen-all             - Generate ALL samples for all 6 datasets"
    echo "  test [dataset]      - Run test on specific dataset or all datasets"
    echo "  test-all            - Run test on all datasets"
    echo "  list                - List available datasets"
    echo ""
    echo "Examples:"
    echo "  $0 gen 5            - Generate 5 samples per class for all datasets"
    echo "  $0 gen-all          - Generate ALL samples for all datasets"
    echo "  $0 gen Celeb-DF-V1 100 - Generate 100 samples for Celeb-DF-V1"
    echo "  $0 test Celeb-DF-V1 - Test only Celeb-DF-V1 dataset"
    echo "  $0 test-all         - Test all available datasets"
    echo ""
}

case "${1:-help}" in
    gen)
        if [ -n "$2" ]; then
            if [ "$2" = "all" ]; then
                echo ""
                echo "Step 1: Generating ALL test lists..."
                python /data1/yangye/dataset/_code/qwen_test/generate_test_list.py --all
            else
                NUM=${3:-10}
                echo ""
                echo "Step 1: Generating test list for $2 ($NUM samples per class)..."
                python /data1/yangye/dataset/_code/qwen_test/generate_test_list.py --dataset "$2" --num "$NUM"
            fi
        else
            NUM=${2:-10}
            echo ""
            echo "Step 1: Generating test lists ($NUM samples per class)..."
            python /data1/yangye/dataset/_code/qwen_test/generate_test_list.py --num "$NUM"
        fi
        echo ""
        echo "Test lists generated in: /data1/yangye/dataset/_code/qwen_test/sample_list/"
        ls -la /data1/yangye/dataset/_code/qwen_test/sample_list/
        ;;
    gen-all)
        echo ""
        echo "Step 1: Generating ALL test lists..."
        python /data1/yangye/dataset/_code/qwen_test/generate_test_list.py --all
        echo ""
        echo "Test lists generated in: /data1/yangye/dataset/_code/qwen_test/sample_list/"
        ls -la /data1/yangye/dataset/_code/qwen_test/sample_list/
        ;;
    test)
        if [ -n "$2" ]; then
            echo ""
            echo "Step 2: Testing dataset: $2"
            python /data1/yangye/dataset/_code/qwen_test/run_batch_test.py --dataset "$2"
        else
            echo ""
            echo "Step 2: Testing all datasets..."
            python /data1/yangye/dataset/_code/qwen_test/run_batch_test.py
        fi
        ;;
    test-all)
        echo ""
        echo "Step 2: Testing all datasets..."
        python /data1/yangye/dataset/_code/qwen_test/run_batch_test.py
        ;;
    list)
        echo ""
        echo "Available datasets:"
        python /data1/yangye/dataset/_code/qwen_test/run_batch_test.py --list-datasets
        ;;
    help|--help|-h)
        usage
        ;;
    *)
        echo "Error: Unknown command '$1'"
        usage
        exit 1
        ;;
esac

echo ""
echo "========================================"
echo "Done!"
echo "========================================"
