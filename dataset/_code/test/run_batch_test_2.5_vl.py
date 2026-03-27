#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Qwen2.5-VL 批量视频检测 - 主控制脚本
读取 sample_list 目录下的 txt 列表，逐条推理并统计 Accuracy / AUC 等。
"""

import os

# 须在 import torch / transformers 之前设置
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

import argparse
import json
import sys
from datetime import datetime
from glob import glob

import torch
from transformers import AutoProcessor, AutoTokenizer, Qwen2_5_VLForConditionalGeneration
from qwen_vl_utils import process_vision_info

# ============== 配置区域 ==============
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', 'not set')}")
    _mem = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"GPU memory: {_mem:.1f} GB")
else:
    print("WARNING: CUDA 不可用，将尝试 CPU（极慢）。")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

MODEL_PATH = "/data1/yangye/DF_Project/Qwen2.5-VL-7B-Instruct/weight"
USE_4BIT_QUANTIZATION = False  # 7B 通常可全精度；显存紧张时改为 True

# 与单条测试脚本一致：Qwen2.5-VL 用 fps + max_pixels（勿与 nframes 同时写）
VIDEO_MAX_PIXELS = 768 * 768
VIDEO_FPS = 1.0
MAX_NEW_TOKENS = 512

ANALYSIS_PROMPT = (
    "You are a professional digital forensics expert. \n"
    "Analyze the video below to detect if it is a DeepFake. \n"
    "First, describe any visual anomalies you observe (e.g., skin texture, eye blinking, lip synchronization, or lighting). \n"
    "Then, based on your observations, classify the video as 'Real' or 'Fake'. \n"
    "Output your analysis in JSON format: {{\"reasoning\": \"...\", \"classification\": \"Real/Fake\"}}."
)

OUTPUT_BASE_DIR = "/data1/yangye/DF_Project/output"
SAMPLE_LIST_DIR = "/data1/yangye/dataset/_code/qwen_test/sample_list"
# =====================================


def normalize_video_processor_kwargs(video_kwargs):
    """qwen-vl-utils 返回的 fps 可能是 list；新版 Processor 要求标量。"""
    _vk = dict(video_kwargs)
    if "fps" in _vk:
        _fps = _vk["fps"]
        if isinstance(_fps, (list, tuple)):
            if len(_fps) == 1:
                _vk["fps"] = float(_fps[0])
            else:
                _vk.pop("fps", None)
    return _vk


def load_test_list(txt_path):
    """加载测试列表：每行 `label video_path`，label 0=fake, 1=real"""
    test_samples = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) >= 2:
                label = int(parts[0])
                video_path = parts[1]
                if os.path.exists(video_path):
                    test_samples.append({"label": label, "video_path": video_path})
                else:
                    print(f"  Warning: 视频不存在: {video_path}")
    return test_samples


def init_model(model_path):
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    print("Loading model...")
    print(f"  4-bit 量化: {USE_4BIT_QUANTIZATION}")

    if USE_4BIT_QUANTIZATION:
        from transformers import BitsAndBytesConfig

        quantization_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            device_map="cuda:0" if torch.cuda.is_available() else "cpu",
            trust_remote_code=True,
            quantization_config=quantization_config,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).eval()
    else:
        model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
            model_path,
            device_map="cuda:0" if torch.cuda.is_available() else "cpu",
            trust_remote_code=True,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            attn_implementation="sdpa",
            low_cpu_mem_usage=True,
        ).eval()

    print(f"  Model device: {next(model.parameters()).device}")

    print("Loading processor...")
    processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

    return model, tokenizer, processor


def compute_fake_confidence(tokenizer, generated_ids, scores):
    """
    从生成 token 的 logits 估计 P(fake)，用于 AUC。
    generated_ids: 1D tensor；scores: tuple，每项 (1, vocab_size)
    """
    fake_token_ids = set()
    real_token_ids = set()

    for word in ["Fake", "fake"]:
        ids = tokenizer.encode(word, add_special_tokens=False)
        if len(ids) == 1:
            fake_token_ids.add(ids[0])

    for word in ["Real", "real"]:
        ids = tokenizer.encode(word, add_special_tokens=False)
        if len(ids) == 1:
            real_token_ids.add(ids[0])

    if not fake_token_ids or not real_token_ids:
        return None

    gen_ids_list = generated_ids.tolist()
    target_pos = None
    for i in range(len(gen_ids_list) - 1, -1, -1):
        if gen_ids_list[i] in fake_token_ids or gen_ids_list[i] in real_token_ids:
            target_pos = i
            break

    if target_pos is None or target_pos >= len(scores):
        return None

    logits = scores[target_pos][0].float()
    all_ids = list(fake_token_ids | real_token_ids)
    probs = torch.nn.functional.softmax(logits[all_ids], dim=0)
    fake_prob = sum(
        probs[i].item() for i, tid in enumerate(all_ids) if tid in fake_token_ids
    )
    return fake_prob


def process_video(model, tokenizer, processor, video_path):
    """单视频推理，返回 (output_text, confidence_score)"""
    v_uri = video_path if video_path.startswith("file:") else "file://" + video_path

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "video",
                    "video": v_uri,
                    "max_pixels": VIDEO_MAX_PIXELS,
                    "fps": VIDEO_FPS,
                },
                {"type": "text", "text": ANALYSIS_PROMPT},
            ],
        }
    ]

    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    image_inputs, video_inputs, video_kwargs = process_vision_info(
        messages, return_video_kwargs=True
    )
    video_kwargs = normalize_video_processor_kwargs(video_kwargs)

    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    )
    inputs = inputs.to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW_TOKENS,
            output_scores=True,
            return_dict_in_generate=True,
        )

    generated_ids = outputs.sequences
    scores = outputs.scores

    generated_ids_trimmed = [
        out_ids[len(in_ids) :]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )

    confidence_score = compute_fake_confidence(
        tokenizer, generated_ids_trimmed[0], scores
    )
    return output_text[0], confidence_score


def extract_prediction(output_text):
    """从输出提取预测：0=fake, 1=real, -1=不确定"""
    text_lower = output_text.lower()

    fake_keywords = [
        "fake",
        "synthetic",
        "generated",
        "artificial",
        "manipulated",
        "forged",
        "伪造",
        "虚假",
    ]
    real_keywords = [
        "real",
        "genuine",
        "authentic",
        "original",
        "true",
        "真实",
        "真实的",
    ]
    has_fake = any(kw in text_lower for kw in fake_keywords)
    has_real = any(kw in text_lower for kw in real_keywords)

    if "conclusion" in text_lower and (
        "fake" in text_lower or "synthetic" in text_lower or "generated" in text_lower
    ):
        return 0, "fake"
    if "conclusion" in text_lower and (
        "real" in text_lower or "genuine" in text_lower or "authentic" in text_lower
    ):
        return 1, "real"

    if has_fake and not has_real:
        return 0, "fake"
    if has_real and not has_fake:
        return 1, "real"
    if has_fake:
        return 0, "fake"
    if has_real:
        return 1, "real"
    return -1, "uncertain"


def run_batch_test(test_samples, model, tokenizer, processor):
    results = []
    total = len(test_samples)

    for idx, sample in enumerate(test_samples):
        video_path = sample["video_path"]
        true_label = sample["label"]

        print(f"  [{idx + 1}/{total}] {os.path.basename(video_path)}...", end=" ", flush=True)

        try:
            output, confidence_score = process_video(
                model, tokenizer, processor, video_path
            )
            pred_label, pred_category = extract_prediction(output)

            result = {
                "video_path": video_path,
                "true_label": true_label,
                "true_category": "real" if true_label == 1 else "fake",
                "predicted_label": pred_label,
                "predicted_category": pred_category,
                "confidence_score": confidence_score,
                "output": output,
                "correct": pred_label == true_label if pred_label != -1 else False,
            }
            results.append(result)

            status = "✓" if result["correct"] else "✗"
            conf_str = (
                f" conf:{confidence_score:.3f}" if confidence_score is not None else ""
            )
            print(
                f"{status} True:{'R' if true_label == 1 else 'F'} Pred:{pred_category[0].upper()}{conf_str}"
            )

        except Exception as e:
            print(f"Error: {str(e)[:80]}")
            results.append(
                {
                    "video_path": video_path,
                    "true_label": true_label,
                    "true_category": "real" if true_label == 1 else "fake",
                    "predicted_label": -1,
                    "predicted_category": "error",
                    "confidence_score": None,
                    "output": f"Error: {str(e)}",
                    "correct": False,
                }
            )

    return results


def calculate_metrics(results):
    valid_results = [r for r in results if r["predicted_label"] != -1]
    if not valid_results:
        return None

    total = len(valid_results)
    correct = sum(1 for r in valid_results if r["correct"])
    accuracy = correct / total if total > 0 else 0

    real_samples = [r for r in valid_results if r["true_label"] == 1]
    fake_samples = [r for r in valid_results if r["true_label"] == 0]

    real_correct = sum(1 for r in real_samples if r["correct"])
    fake_correct = sum(1 for r in fake_samples if r["correct"])

    real_accuracy = real_correct / len(real_samples) if real_samples else 0
    fake_accuracy = fake_correct / len(fake_samples) if fake_samples else 0

    auc = None
    scored_results = [r for r in valid_results if r.get("confidence_score") is not None]
    if len(scored_results) >= 2:
        try:
            from sklearn.metrics import roc_auc_score

            y_true = [1 - r["true_label"] for r in scored_results]
            y_score = [r["confidence_score"] for r in scored_results]
            if len(set(y_true)) > 1:
                auc = roc_auc_score(y_true, y_score)
        except Exception as e:
            print(f"  Warning: AUC 计算失败: {e}")

    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
        "real_total": len(real_samples),
        "real_correct": real_correct,
        "real_accuracy": real_accuracy,
        "fake_total": len(fake_samples),
        "fake_correct": fake_correct,
        "fake_accuracy": fake_accuracy,
        "uncertain": len(results) - len(valid_results),
        "auc": auc,
    }


def save_results(results, metrics, output_dir, dataset_name, model_path):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    dataset_output_dir = os.path.join(output_dir, dataset_name)
    os.makedirs(dataset_output_dir, exist_ok=True)

    if metrics is None:
        metrics = {
            "total": 0,
            "correct": 0,
            "accuracy": 0.0,
            "real_total": 0,
            "real_correct": 0,
            "real_accuracy": 0.0,
            "fake_total": 0,
            "fake_correct": 0,
            "fake_accuracy": 0.0,
            "uncertain": len(results),
            "auc": None,
        }

    json_path = os.path.join(dataset_output_dir, f"results_qwen25vl_{timestamp}.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "model_path": model_path,
                "metrics": metrics,
                "results": results,
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    txt_path = os.path.join(dataset_output_dir, f"summary_qwen25vl_{timestamp}.txt")
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write("Qwen2.5-VL Video Detection Results\n")
        f.write("=" * 50 + "\n\n")
        f.write(f"Dataset: {dataset_name}\n")
        f.write(f"Model: {model_path}\n")
        f.write(f"Timestamp: {timestamp}\n\n")

        f.write("Metrics:\n")
        f.write(f"  Total samples: {metrics['total']}\n")
        f.write(f"  Correct: {metrics['correct']}\n")
        f.write(f"  Accuracy: {metrics['accuracy']:.2%}\n")
        f.write(f"  Uncertain: {metrics['uncertain']}\n")
        auc_str = f"{metrics['auc']:.4f}" if metrics.get("auc") is not None else "N/A"
        f.write(f"  AUC: {auc_str}\n\n")

        f.write(
            f"  Real samples: {metrics['real_total']} (accuracy: {metrics['real_accuracy']:.2%})\n"
        )
        f.write(
            f"  Fake samples: {metrics['fake_total']} (accuracy: {metrics['fake_accuracy']:.2%})\n\n"
        )

        f.write("=" * 50 + "\n")
        f.write("Detailed Results:\n\n")

        for idx, r in enumerate(results, 1):
            conf_str = (
                f"{r['confidence_score']:.4f}"
                if r.get("confidence_score") is not None
                else "N/A"
            )
            f.write(f"[{idx}] {os.path.basename(r['video_path'])}\n")
            f.write(
                f"    True: {r['true_category']} | Pred: {r['predicted_category']} | "
                f"Conf(fake): {conf_str} | {'✓' if r['correct'] else '✗'}\n"
            )
            out_preview = r["output"][:200] if r["output"] else ""
            f.write(f"    Output: {out_preview}...\n\n")

    return dataset_output_dir, json_path, txt_path


def list_available_datasets():
    txt_files = glob(os.path.join(SAMPLE_LIST_DIR, "*.txt"))
    return [os.path.splitext(os.path.basename(f))[0] for f in txt_files]


def run_single_dataset(dataset_name, model, tokenizer, processor, num_samples=None, model_path=None):
    txt_path = os.path.join(SAMPLE_LIST_DIR, f"{dataset_name}.txt")
    if not os.path.exists(txt_path):
        print(f"Error: 未找到列表文件: {txt_path}")
        return None

    print(f"\n加载数据集: {dataset_name}")
    test_samples = load_test_list(txt_path)
    if not test_samples:
        print(f"Error: {dataset_name} 中没有有效样本")
        return None

    if num_samples:
        test_samples = test_samples[:num_samples]

    print(f"共 {len(test_samples)} 条")
    results = run_batch_test(test_samples, model, tokenizer, processor)
    metrics = calculate_metrics(results)
    output_path, _, _ = save_results(
        results,
        metrics,
        OUTPUT_BASE_DIR,
        dataset_name,
        model_path or MODEL_PATH,
    )

    return results, metrics, output_path


def run_all_datasets(num_samples=None):
    datasets = list_available_datasets()
    if not datasets:
        print(f"Error: {SAMPLE_LIST_DIR} 下没有 .txt 列表")
        return

    print("=" * 60)
    print(f"可用数据集 ({len(datasets)}): {', '.join(datasets)}")
    print("=" * 60)

    print("\n初始化模型...")
    model, tokenizer, processor = init_model(MODEL_PATH)

    all_metrics = {}
    for dataset_name in datasets:
        print("\n" + "=" * 60)
        print(f"测试: {dataset_name}")
        print("=" * 60)

        out = run_single_dataset(
            dataset_name, model, tokenizer, processor, num_samples, MODEL_PATH
        )
        if out is None:
            continue
        _, metrics, output_path = out
        if metrics:
            all_metrics[dataset_name] = metrics
            print(f"\n  [{dataset_name}] Accuracy: {metrics['accuracy']:.2%} "
                  f"({metrics['correct']}/{metrics['total']})")
            auc_str = f"{metrics['auc']:.4f}" if metrics.get("auc") is not None else "N/A"
            print(f"    AUC: {auc_str}")
            print(f"    输出目录: {output_path}")

    if all_metrics:
        save_global_summary(all_metrics, MODEL_PATH)

    return all_metrics


def save_global_summary(all_metrics, model_path):
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    os.makedirs(OUTPUT_BASE_DIR, exist_ok=True)
    summary_path = os.path.join(
        OUTPUT_BASE_DIR, f"global_summary_qwen25vl_{timestamp}.json"
    )

    total_samples = sum(m["total"] for m in all_metrics.values())
    total_correct = sum(m["correct"] for m in all_metrics.values())
    overall_accuracy = total_correct / total_samples if total_samples > 0 else 0

    report = {
        "timestamp": timestamp,
        "model_path": model_path,
        "num_datasets": len(all_metrics),
        "overall": {
            "total_samples": total_samples,
            "total_correct": total_correct,
            "overall_accuracy": overall_accuracy,
        },
        "datasets": all_metrics,
    }

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\n" + "=" * 60)
    print("GLOBAL SUMMARY (Qwen2.5-VL)")
    print("=" * 60)
    print(f"总样本: {total_samples}, 总体准确率: {overall_accuracy:.2%}")
    for name, m in all_metrics.items():
        print(f"  {name}: {m['accuracy']:.2%} ({m['correct']}/{m['total']})")
    print(f"\n已写入: {summary_path}")


def main():
    parser = argparse.ArgumentParser(description="Qwen2.5-VL 批量视频检测")
    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help="只测该数据集（sample_list 下文件名不含 .txt）",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=None,
        help="每个数据集最多跑前 N 条（调试用）",
    )
    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="列出 sample_list 下全部数据集并退出",
    )
    parser.add_argument(
        "--model-path",
        type=str,
        default=MODEL_PATH,
        help="模型权重目录",
    )

    args = parser.parse_args()

    if args.list_datasets:
        print(f"列表目录: {SAMPLE_LIST_DIR}")
        for d in list_available_datasets():
            print(f"  - {d}")
        return

    if args.dataset:
        print("初始化模型...")
        model, tokenizer, processor = init_model(args.model_path)
        print(f"\n测试数据集: {args.dataset}")
        out = run_single_dataset(
            args.dataset,
            model,
            tokenizer,
            processor,
            args.num_samples,
            args.model_path,
        )
        if out is None:
            sys.exit(1)
        _, metrics, output_path = out
        if metrics:
            print("\n" + "=" * 50)
            print("TEST RESULTS (Qwen2.5-VL)")
            print("=" * 50)
            print(f"Dataset: {args.dataset}")
            print(f"Model: {args.model_path}")
            print(f"Accuracy: {metrics['accuracy']:.2%} ({metrics['correct']}/{metrics['total']})")
            print(f"Real acc: {metrics['real_accuracy']:.2%} | Fake acc: {metrics['fake_accuracy']:.2%}")
            auc_str = f"{metrics['auc']:.4f}" if metrics.get("auc") is not None else "N/A"
            print(f"AUC: {auc_str}")
            print(f"结果目录: {output_path}")
        return

    run_all_datasets(args.num_samples)


if __name__ == "__main__":
    main()
