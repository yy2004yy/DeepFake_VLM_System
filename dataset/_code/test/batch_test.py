#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3.5 批量视频检测脚本
用于对数据集进行批量虚假说话人检测
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime

import torch
from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info


# ============== 配置区域 ==============
# GPU 配置
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# 模型路径
MODEL_PATH = "/data1/yangye/DF_Project/Qwen3.5-9B/weight"

# 分析 prompt
ANALYSIS_PROMPT = (
    "请分析这个视频是否为伪造。如果是伪造视频，请说明原因。"
)

# 输出目录
OUTPUT_BASE_DIR = "/data1/yangye/DF_Project/output"
# =====================================


def load_test_list(txt_path):
    """加载测试列表 txt 文件"""
    test_samples = []
    with open(txt_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                label = int(parts[0])
                video_path = parts[1]
                if os.path.exists(video_path):
                    test_samples.append({
                        'label': label,
                        'video_path': video_path
                    })
                else:
                    print(f"Warning: Video file not found: {video_path}")
    return test_samples


def init_model(model_path):
    """初始化模型和处理器"""
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    print("Loading model...")
    model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_path,
        device_map="auto",
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        low_cpu_mem_usage=True
    ).eval()

    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    return model, tokenizer, processor


def process_video(model, tokenizer, processor, video_path):
    """处理单个视频"""
    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": video_path,
                    "max_pixels": 768 * 768,
                    "nframes": 16,
                },
                {"type": "text", "text": ANALYSIS_PROMPT},
            ],
        }
    ]

    # 处理输入
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False
    )

    # 处理视频输入
    image_inputs, video_inputs = process_vision_info(messages)

    # 准备模型输入
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = inputs.to(model.device)

    # 生成回答
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=512,
        )

    # 解码输出
    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return output_text[0]


def extract_prediction(output_text):
    """从输出中提取预测结果 (0=fake, 1=real)"""
    text_lower = output_text.lower()

    # 简单的关键词匹配
    if "伪造" in output_text or "fake" in text_lower or "synthetic" in text_lower or "generated" in text_lower:
        return 0, "fake"
    elif "真实" in output_text or "real" in text_lower or "genuine" in text_lower or "authentic" in text_lower:
        return 1, "real"
    else:
        # 如果无法判断，返回 -1 表示不确定
        return -1, "uncertain"


def run_batch_test(test_samples, model, tokenizer, processor, output_dir):
    """运行批量测试"""
    results = []
    total = len(test_samples)

    for idx, sample in enumerate(test_samples):
        video_path = sample['video_path']
        true_label = sample['label']

        print(f"\n[{idx + 1}/{total}] Processing: {os.path.basename(video_path)}")

        try:
            output = process_video(model, tokenizer, processor, video_path)
            pred_label, pred_category = extract_prediction(output)

            result = {
                'video_path': video_path,
                'true_label': true_label,
                'true_category': 'real' if true_label == 1 else 'fake',
                'predicted_label': pred_label,
                'predicted_category': pred_category,
                'output': output,
                'correct': pred_label == true_label if pred_label != -1 else False
            }
            results.append(result)

            # 打印简要结果
            status = "✓" if result['correct'] else "✗"
            print(f"  {status} True: {'real' if true_label == 1 else 'fake'} | "
                  f"Pred: {pred_category}")

        except Exception as e:
            print(f"  Error processing {video_path}: {str(e)}")
            result = {
                'video_path': video_path,
                'true_label': true_label,
                'true_category': 'real' if true_label == 1 else 'fake',
                'predicted_label': -1,
                'predicted_category': 'error',
                'output': f"Error: {str(e)}",
                'correct': False
            }
            results.append(result)

    return results


def calculate_metrics(results):
    """计算评估指标"""
    valid_results = [r for r in results if r['predicted_label'] != -1]

    if not valid_results:
        return None

    total = len(valid_results)
    correct = sum(1 for r in valid_results if r['correct'])
    accuracy = correct / total if total > 0 else 0

    # 按类别统计
    real_samples = [r for r in valid_results if r['true_label'] == 1]
    fake_samples = [r for r in valid_results if r['true_label'] == 0]

    real_correct = sum(1 for r in real_samples if r['correct'])
    fake_correct = sum(1 for r in fake_samples if r['correct'])

    real_accuracy = real_correct / len(real_samples) if real_samples else 0
    fake_accuracy = fake_correct / len(fake_samples) if fake_samples else 0

    return {
        'total': total,
        'correct': correct,
        'accuracy': accuracy,
        'real_total': len(real_samples),
        'real_correct': real_correct,
        'real_accuracy': real_accuracy,
        'fake_total': len(fake_samples),
        'fake_correct': fake_correct,
        'fake_accuracy': fake_accuracy,
        'uncertain': len(results) - len(valid_results)
    }


def save_results(results, metrics, output_dir, dataset_name):
    """保存测试结果"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 创建输出目录
    dataset_output_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)

    # 保存详细结果 (JSON)
    json_path = os.path.join(dataset_output_dir, f"results_{timestamp}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'metrics': metrics,
            'results': results
        }, f, ensure_ascii=False, indent=2)
    print(f"\nDetailed results saved to: {json_path}")

    # 保存摘要结果 (TXT)
    txt_path = os.path.join(dataset_output_dir, f"summary_{timestamp}.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"Qwen3.5 Video Detection Results\n")
        f.write(f"=" * 50 + "\n\n")
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Timestamp: {timestamp}\n\n")

        f.write("Metrics:\n")
        f.write(f"  Total samples: {metrics['total']}\n")
        f.write(f"  Correct: {metrics['correct']}\n")
        f.write(f"  Accuracy: {metrics['accuracy']:.2%}\n")
        f.write(f"  Uncertain: {metrics['uncertain']}\n\n")

        f.write(f"  Real samples: {metrics['real_total']} (accuracy: {metrics['real_accuracy']:.2%})\n")
        f.write(f"  Fake samples: {metrics['fake_total']} (accuracy: {metrics['fake_accuracy']:.2%})\n\n")

        f.write("=" * 50 + "\n")
        f.write("Detailed Results:\n\n")

        for idx, r in enumerate(results, 1):
            f.write(f"[{idx}] {os.path.basename(r['video_path'])}\n")
            f.write(f"    True: {r['true_category']} | Pred: {r['predicted_category']} | "
                   f"{'✓' if r['correct'] else '✗'}\n")
            f.write(f"    Output: {r['output'][:200]}...\n\n")

    print(f"Summary saved to: {txt_path}")

    return dataset_output_dir


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5 Batch Video Detection")
    parser.add_argument("--test-list", type=str, required=True,
                        help="Path to test list txt file")
    parser.add_argument("--dataset-name", type=str, default="test",
                        help="Dataset name for output folder")
    parser.add_argument("--output-dir", type=str, default=OUTPUT_BASE_DIR,
                        help="Output directory")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="Limit number of samples to test (default: all)")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH,
                        help="Model path")

    args = parser.parse_args()

    # 加载测试列表
    print(f"Loading test list from: {args.test_list}")
    test_samples = load_test_list(args.test_list)

    if not test_samples:
        print("Error: No valid samples found in test list")
        sys.exit(1)

    # 限制样本数量
    if args.num_samples:
        test_samples = test_samples[:args.num_samples]

    print(f"Loaded {len(test_samples)} test samples")

    # 初始化模型
    print("\nInitializing model...")
    model, tokenizer, processor = init_model(args.model_path)

    # 运行批量测试
    print("\nStarting batch test...")
    results = run_batch_test(test_samples, model, tokenizer, processor, args.output_dir)

    # 计算指标
    metrics = calculate_metrics(results)

    # 打印统计结果
    print("\n" + "=" * 50)
    print("BATCH TEST RESULTS")
    print("=" * 50)
    print(f"Total samples: {metrics['total']}")
    print(f"Correct predictions: {metrics['correct']}")
    print(f"Overall Accuracy: {metrics['accuracy']:.2%}")
    print(f"Uncertain predictions: {metrics['uncertain']}")
    print(f"\nReal samples accuracy: {metrics['real_accuracy']:.2%} ({metrics['real_correct']}/{metrics['real_total']})")
    print(f"Fake samples accuracy: {metrics['fake_accuracy']:.2%} ({metrics['fake_correct']}/{metrics['fake_total']})")
    print("=" * 50)

    # 保存结果
    output_path = save_results(results, metrics, args.output_dir, args.dataset_name)

    print(f"\nResults saved to: {output_path}")
    print("Done!")


if __name__ == "__main__":
    main()
