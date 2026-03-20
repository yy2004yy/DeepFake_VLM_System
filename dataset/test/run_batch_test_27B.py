#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen3.5 批量视频检测 - 主控制脚本
自动读取 sample_list 目录下的所有 txt 文件进行批量测试
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from glob import glob

import torch
from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info


# ============== 配置区域 ==============
# GPU 配置：用 max_memory 明确限制只使用 GPU 2 和 GPU 3（各 ~48GB）
# GPU 0/1 被其他进程占用，设为 0GiB 防止 device_map="auto" 误用
GPU_MAX_MEMORY = {
    0: "0GiB",    # 物理 GPU 0（被其他进程占用）
    1: "0GiB",    # 物理 GPU 1（被其他进程占用）
    2: "45GiB",   # 物理 GPU 2（空闲）
    3: "45GiB",   # 物理 GPU 3（空闲）
    "cpu": "0GiB",
}

# 验证 GPU 是否可用
if torch.cuda.is_available():
    print(f"GPU is available: {torch.cuda.get_device_name(0)} (CUDA device 0, mapped from physical device)")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
    print(f"GPU count: {torch.cuda.device_count()}")
    for i in range(torch.cuda.device_count()):
        print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")

    # 检查显存
    total_memory = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"  Total GPU memory: {total_memory:.1f} GB")
else:
    print("WARNING: GPU is NOT available! Running on CPU.")

# 设置默认使用 CUDA
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

# 模型路径
MODEL_PATH = "/data1/yangye/DF_Project/Qwen3.5-27B/weight"
# MODEL_PATH = "/data1/yangye/DF_Project/Qwen3.5-9B/finetune/v4"

# 是否使用 4-bit 量化（推荐用于 27B 模型，可大幅减少显存占用）
USE_4BIT_QUANTIZATION = True

# 分析 prompt

ANALYSIS_PROMPT = (
    "You are a professional digital forensics expert. \n"
    "Analyze the video below to detect if it is a DeepFake. \n"
    "First, describe any visual anomalies you observe (e.g., skin texture, eye blinking, lip synchronization, or lighting). \n"
    "Then, based on your observations, classify the video as 'Real' or 'Fake'. \n"
    "Output your analysis in JSON format: {{\"reasoning\": \"...\", \"classification\": \"Real/Fake\"}}."
)

# 输出目录
OUTPUT_BASE_DIR = "/data1/yangye/DF_Project/output"

# 测试列表目录
SAMPLE_LIST_DIR = "/data1/yangye/dataset/_code/qwen_test/sample_list"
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
                    print(f"  Warning: Video file not found: {video_path}")
    return test_samples


def init_model(model_path):
    """初始化模型和处理器"""
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True
    )

    print("Loading model...")
    print(f"  Using 4-bit quantization: {USE_4BIT_QUANTIZATION}")

    if USE_4BIT_QUANTIZATION:
        # 4-bit 量化加载，大幅减少显存占用
        from transformers import BitsAndBytesConfig
        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            device_map="auto",  # 自动分配到多 GPU
            max_memory=GPU_MAX_MEMORY,
            trust_remote_code=True,
            quantization_config=quantization_config,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True
        ).eval()
    else:
        # 全精度加载
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path,
            device_map="auto",  # 自动分配到多 GPU
            max_memory=GPU_MAX_MEMORY,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True
        ).eval()

    # 打印模型设备信息
    model_device = next(model.parameters()).device
    print(f"  Model loaded on device: {model_device}")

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
            max_new_tokens=256,
            do_sample=False,        # 贪心解码，避免量化模型概率 NaN/inf
            temperature=None,
            top_p=None,
            top_k=None,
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

    # 检查是否为 fake 的关键词
    fake_keywords = ["fake", "synthetic", "generated", "artificial", "manipulated", "forged", "伪造", "虚假"]
    has_fake = any(kw in text_lower for kw in fake_keywords)

    # 检查是否为 real 的关键词
    real_keywords = ["real", "genuine", "authentic", "original", "true", "真实", "真实的"]
    has_real = any(kw in text_lower for kw in real_keywords)

    # 优先判断结论性语句
    if "conclusion" in text_lower and ("fake" in text_lower or "synthetic" in text_lower or "generated" in text_lower):
        return 0, "fake"
    if "conclusion" in text_lower and ("real" in text_lower or "genuine" in text_lower or "authentic" in text_lower):
        return 1, "real"

    # 根据关键词判断
    if has_fake and not has_real:
        return 0, "fake"
    elif has_real and not has_fake:
        return 1, "real"
    else:
        # 如果同时存在或都不存在，根据出现的先后顺序判断
        if has_fake:
            return 0, "fake"
        elif has_real:
            return 1, "real"
        else:
            return -1, "uncertain"


def run_batch_test(test_samples, model, tokenizer, processor):
    """运行批量测试"""
    results = []
    total = len(test_samples)

    for idx, sample in enumerate(test_samples):
        video_path = sample['video_path']
        true_label = sample['label']

        t0 = datetime.now()
        print(f"  [{idx + 1}/{total}] {os.path.basename(video_path)}...", flush=True)

        try:
            output = process_video(model, tokenizer, processor, video_path)
            pred_label, pred_category = extract_prediction(output)
            elapsed = (datetime.now() - t0).total_seconds()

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
            print(f"    {status} True:{'R' if true_label == 1 else 'F'} Pred:{pred_category[0].upper()} ({elapsed:.1f}s)", flush=True)

        except Exception as e:
            torch.cuda.empty_cache()  # 清理 CUDA 状态，防止错误传播到下一个样本
            print(f"    Error: {str(e)[:80]}", flush=True)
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


def save_results(results, metrics, output_dir, dataset_name, model_path):
    """保存测试结果"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    # 创建输出目录
    dataset_output_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)

    # 保存详细结果 (JSON)
    json_path = os.path.join(dataset_output_dir, f"results_{timestamp}.json")
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'model_path': model_path,
            'metrics': metrics,
            'results': results
        }, f, ensure_ascii=False, indent=2)

    # 保存摘要结果 (TXT)
    txt_path = os.path.join(dataset_output_dir, f"summary_{timestamp}.txt")
    with open(txt_path, 'w', encoding='utf-8') as f:
        f.write(f"Qwen3.5 Video Detection Results\n")
        f.write(f"=" * 50 + "\n\n")
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Model: {model_path}\n")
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

    return dataset_output_dir, json_path, txt_path


def list_available_datasets():
    """列出 sample_list 目录下所有可用的数据集"""
    txt_files = glob(os.path.join(SAMPLE_LIST_DIR, "*.txt"))
    datasets = []
    for f in txt_files:
        name = os.path.splitext(os.path.basename(f))[0]
        datasets.append(name)
    return datasets


def run_single_dataset(dataset_name, model, tokenizer, processor, num_samples=None, model_path=None):
    """测试单个数据集"""
    txt_path = os.path.join(SAMPLE_LIST_DIR, f"{dataset_name}.txt")

    if not os.path.exists(txt_path):
        print(f"Error: Dataset file not found: {txt_path}")
        return None

    print(f"\nLoading dataset: {dataset_name}")
    test_samples = load_test_list(txt_path)

    if not test_samples:
        print(f"Error: No valid samples found in {dataset_name}")
        return None

    if num_samples:
        test_samples = test_samples[:num_samples]

    print(f"Loaded {len(test_samples)} samples")
    results = run_batch_test(test_samples, model, tokenizer, processor)
    metrics = calculate_metrics(results)
    output_path, json_path, txt_path = save_results(results, metrics, OUTPUT_BASE_DIR, dataset_name, model_path or MODEL_PATH)

    return results, metrics, output_path


def run_all_datasets(num_samples_per_class=None):
    """测试所有数据集"""
    datasets = list_available_datasets()

    if not datasets:
        print(f"Error: No dataset files found in {SAMPLE_LIST_DIR}")
        return

    print("=" * 60)
    print(f"Available datasets: {len(datasets)}")
    print(f"  {', '.join(datasets)}")
    print("=" * 60)

    # 初始化模型
    print("\nInitializing model...")
    model, tokenizer, processor = init_model(MODEL_PATH)

    all_metrics = {}

    for dataset_name in datasets:
        print("\n" + "=" * 60)
        print(f"Testing: {dataset_name}")
        print("=" * 60)

        results, metrics, output_path = run_single_dataset(
            dataset_name, model, tokenizer, processor, num_samples_per_class
        )

        if metrics:
            all_metrics[dataset_name] = metrics

            # 打印统计结果
            print(f"\n  [{dataset_name}] Results:")
            print(f"    Accuracy: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
            print(f"    Real: {metrics['real_accuracy']:.2%} | Fake: {metrics['fake_accuracy']:.2%}")
            print(f"    Output: {output_path}")

    # 保存总汇总
    if all_metrics:
        save_global_summary(all_metrics, MODEL_PATH)

    return all_metrics


def save_global_summary(all_metrics, model_path):
    """保存所有数据集的汇总报告"""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    summary_path = os.path.join(OUTPUT_BASE_DIR, f"global_summary_{timestamp}.json")

    # 计算总体统计
    total_samples = sum(m['total'] for m in all_metrics.values())
    total_correct = sum(m['correct'] for m in all_metrics.values())
    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0

    report = {
        'timestamp': timestamp,
        'model_path': model_path,
        'num_datasets': len(all_metrics),
        'overall': {
            'total_samples': total_samples,
            'total_correct': total_correct,
            'overall_accuracy': overall_accuracy
        },
        'datasets': all_metrics
    }

    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    # 打印汇总
    print("\n" + "=" * 60)
    print("GLOBAL SUMMARY")
    print("=" * 60)
    print(f"Model: {model_path}")
    print(f"Datasets tested: {len(all_metrics)}")
    print(f"Total samples: {total_samples}")
    print(f"Overall accuracy: {overall_accuracy:.2%}")
    print(f"\nPer-dataset accuracy:")
    for name, metrics in all_metrics.items():
        print(f"  {name}: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
    print(f"\nGlobal summary saved to: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Qwen3.5 Batch Video Detection")
    parser.add_argument("--dataset", type=str, default=None,
                        help="Dataset name to test (default: all)")
    parser.add_argument("--num-samples", type=int, default=None,
                        help="Limit number of samples per dataset (default: all)")
    parser.add_argument("--list-datasets", action="store_true",
                        help="List available datasets and exit")
    parser.add_argument("--model-path", type=str, default=MODEL_PATH,
                        help="Model path")

    args = parser.parse_args()

    # 列出可用数据集
    if args.list_datasets:
        datasets = list_available_datasets()
        print(f"Available datasets in {SAMPLE_LIST_DIR}:")
        for d in datasets:
            print(f"  - {d}")
        return

    # 测试单个数据集
    if args.dataset:
        print(f"Initializing model...")
        model, tokenizer, processor = init_model(args.model_path)

        print(f"\nTesting dataset: {args.dataset}")
        results, metrics, output_path = run_single_dataset(
            args.dataset, model, tokenizer, processor, args.num_samples, args.model_path
        )

        if metrics:
            print("\n" + "=" * 50)
            print("TEST RESULTS")
            print("=" * 50)
            print(f"Dataset: {args.dataset}")
            print(f"Model: {args.model_path}")
            print(f"Total samples: {metrics['total']}")
            print(f"Correct: {metrics['correct']}")
            print(f"Accuracy: {metrics['accuracy']:.2%}")
            print(f"Real accuracy: {metrics['real_accuracy']:.2%}")
            print(f"Fake accuracy: {metrics['fake_accuracy']:.2%}")
            print(f"Results saved to: {output_path}")

    else:
        # 测试所有数据集
        run_all_datasets(args.num_samples)


if __name__ == "__main__":
    main()
