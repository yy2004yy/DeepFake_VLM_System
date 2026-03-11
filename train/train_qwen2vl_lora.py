#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用 ModelScope SWIFT 对 Qwen2-VL 进行 LoRA 微调的脚本。

依赖：
  pip install modelscope ms-swift "torch>=2.1"

推荐配套的数据构建脚本：
  train/build_qwen2vl_dataset.py

示例用法（单卡，QLoRA，Celeb-DF + FF++）：

CUDA_VISIBLE_DEVICES=3 python train/train_qwen2vl_lora.py \
  --model_type qwen2_vl \
  --model_id_or_path /data1/yangye/DeepFake_VLM_System/weight/Qwen2-VL-7B-Instruct \
  --train_datasets \
    /data1/yangye/dataset/qwen2vl/qwen2vl_celebdf/celebdf_train.jsonl \
    /data1/yangye/dataset/qwen2vl/qwen2vl_ffpp/ffpp_train.jsonl \
  --val_datasets \
    /data1/yangye/dataset/qwen2vl/qwen2vl_celebdf/celebdf_val.jsonl \
    /data1/yangye/dataset/qwen2vl/qwen2vl_ffpp/ffpp_val.jsonl \
  --output_dir /data1/yangye/DeepFake_VLM_System/output/qwen2vl_lora \
  --per_device_train_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --num_train_epochs 3
"""

import argparse
from pathlib import Path

from swift import SftArguments, sft_main


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="使用 SWIFT 对 Qwen2-VL 进行 LoRA/QLoRA 微调。"
    )

    parser.add_argument(
        "--model_type",
        type=str,
        default="qwen2-vl",
        help="SWIFT 内置的模型类型标识，例如 qwen2-vl-7b-instruct。",
    )
    parser.add_argument(
        "--model_id_or_path",
        type=str,
        default="qwen/Qwen2-VL-7B-Instruct",
        help="modelscope 或本地的模型路径，例如 qwen/Qwen2-VL-7B-Instruct。",
    )
    parser.add_argument(
        "--train_datasets",
        type=str,
        nargs="+",
        required=True,
        help="一个或多个训练集 JSONL 路径。",
    )
    parser.add_argument(
        "--val_datasets",
        type=str,
        nargs="*",
        default=None,
        help="一个或多个验证集 JSONL 路径；可为空。",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="SWIFT 训练输出目录。",
    )

    # 训练与 QLoRA 相关参数
    parser.add_argument(
        "--sft_type",
        type=str,
        default="lora",
        choices=["lora", "full"],
        help="微调类型，默认为 lora；如需全参，可设为 full。",
    )
    parser.add_argument(
        "--quantization_bit",
        type=int,
        default=4,
        help="量化位数，设置为 4 即为 QLoRA；不想量化可设为 0 或不传。",
    )
    parser.add_argument(
        "--per_device_train_batch_size",
        type=int,
        default=1,
        help="单卡 batch size。",
    )
    parser.add_argument(
        "--gradient_accumulation_steps",
        type=int,
        default=16,
        help="梯度累积步数，用于模拟大 batch。",
    )
    parser.add_argument(
        "--learning_rate",
        type=float,
        default=1e-4,
        help="学习率。",
    )
    parser.add_argument(
        "--num_train_epochs",
        type=int,
        default=3,
        help="训练 epoch 数。",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=2048,
        help="最大序列长度。",
    )
    parser.add_argument(
        "--warmup_ratio",
        type=float,
        default=0.03,
        help="warmup 比例。",
    )
    parser.add_argument(
        "--bf16",
        action="store_true",
        help="使用 bfloat16（若硬件支持，推荐）。",
    )
    parser.add_argument(
        "--target_modules",
        type=str,
        default=None,
        help=(
            "LoRA 目标模块，字符串形式传给 SWIFT，例如 'ALL'；"
            "不指定则使用 SWIFT 的默认配置（通常只作用于 LLM 线性层）。"
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    train_datasets = [str(Path(p)) for p in args.train_datasets]
    val_datasets = [str(Path(p)) for p in (args.val_datasets or [])]

    # 构造 SftArguments（ms-swift 4.x 使用 `model` 字段而不是 `model_id_or_path`）
    sft_args = SftArguments(
        model=args.model_id_or_path,
        model_type=args.model_type,
        dataset=train_datasets,
        val_dataset=val_datasets if val_datasets else None,
        output_dir=args.output_dir,
        per_device_train_batch_size=args.per_device_train_batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        num_train_epochs=args.num_train_epochs,
        max_length=args.max_length,
        warmup_ratio=args.warmup_ratio,
    )

    # 直接调用 SWIFT 的 sft_main
    sft_main(sft_args)


if __name__ == "__main__":
    main()

