"""
使用 LLaVA-NeXT-Video-7B-DPO 模型对指定数据集进行批量鉴伪评估。
- 读取数据集视频列表与真实标签（real/fake）
- 调用 LLaVA 推理，解析回答中的 Real/Fake
- 统计正确率、精确率、召回率、F1，并写入 results 目录
"""

import sys
import re
import argparse
import json
from pathlib import Path
from datetime import datetime

# 项目根目录与 test 目录（保证从任意工作目录运行都能导入 dataset_registry）
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(TEST_DIR))

import yaml

from dataset_registry import SUPPORTED_DATASETS, get_video_label_list

# 默认 prompt（与 Qwen 批测一致）
DEFAULT_PROMPT = "Is this video a DeepFake? Answer: Real or Fake"

# 结果输出目录
RESULT_DIR = PROJECT_ROOT / "results"

# 结果子目录名（与 qwen_batch_eval 并列）
EVAL_SUBDIR = "llava_batch_eval"


def parse_prediction(response: str) -> str:
    """
    从模型回答中解析出 Real 或 Fake。
    返回 "real" 或 "fake"；若无法解析则返回 "unknown"。
    """
    if not response or not isinstance(response, str):
        return "unknown"
    text = response.strip().lower()
    if re.search(r"\bfake\b", text):
        if re.search(r"\breal\b", text):
            last_fake = text.rfind("fake")
            last_real = text.rfind("real")
            return "fake" if last_fake > last_real else "real"
        return "fake"
    if re.search(r"\breal\b", text):
        return "real"
    if "fake" in text and "real" not in text:
        return "fake"
    if "real" in text:
        return "real"
    return "unknown"


def compute_metrics(gt_list: list[str], pred_list: list[str]) -> dict:
    """
    二分类指标：正类为 fake，负类为 real。
    忽略 pred 为 "unknown" 的样本（不参与 TP/FP/TN/FN）。
    """
    assert len(gt_list) == len(pred_list)
    tp = fp = tn = fn = 0
    unknown_count = 0
    for gt, pred in zip(gt_list, pred_list):
        if pred == "unknown":
            unknown_count += 1
            continue
        gt_pos = gt == "fake"
        pr_pos = pred == "fake"
        if gt_pos and pr_pos:
            tp += 1
        elif not gt_pos and pr_pos:
            fp += 1
        elif not gt_pos and not pr_pos:
            tn += 1
        else:
            fn += 1
    n_valid = len(gt_list) - unknown_count
    accuracy = (tp + tn) / n_valid if n_valid else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "total": len(gt_list),
        "valid_predictions": n_valid,
        "unknown_predictions": unknown_count,
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "accuracy": round(accuracy, 4),
        "precision_fake": round(precision, 4),
        "recall_fake": round(recall, 4),
        "f1_fake": round(f1, 4),
    }


def main():
    parser = argparse.ArgumentParser(
        description="LLaVA-NeXT-Video 批量鉴伪：指定数据集，输出准确率等指标到 results/"
    )
    parser.add_argument("--dataset", type=str, required=True, choices=SUPPORTED_DATASETS, help="数据集名称")
    parser.add_argument("--max_samples", type=int, default=None, help="最多评估样本数（默认全部）")
    parser.add_argument("--prompt", type=str, default=DEFAULT_PROMPT, help="鉴伪 prompt")
    parser.add_argument("--result_dir", type=str, default=None, help="结果目录，默认 PROJECT_ROOT/results")
    parser.add_argument("--dry_run", action="store_true", help="仅加载数据集并打印样本数，不加载模型、不推理")
    args = parser.parse_args()

    if args.dry_run:
        try:
            video_label_list = get_video_label_list(args.dataset)
        except Exception as e:
            print(f"❌ 加载数据集失败: {e}")
            sys.exit(1)
        n_real = sum(1 for _, l in video_label_list if l == "real")
        n_fake = sum(1 for _, l in video_label_list if l == "fake")
        print(f"数据集: {args.dataset}, 总样本: {len(video_label_list)}, real: {n_real}, fake: {n_fake}")
        if args.max_samples:
            print(f"  (--max_samples {args.max_samples} 时将取前 {min(args.max_samples, len(video_label_list))} 条)")
        return

    result_dir = Path(args.result_dir) if args.result_dir else RESULT_DIR
    result_dir.mkdir(parents=True, exist_ok=True)

    # 加载配置
    config_path = PROJECT_ROOT / "configs" / "models.yaml"
    if not config_path.exists():
        print(f"❌ 配置文件不存在: {config_path}")
        sys.exit(1)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if "llava" not in cfg.get("models", {}):
        print("❌ 配置中未找到 llava 模型")
        sys.exit(1)
    llava_cfg = cfg["models"]["llava"]

    # 获取视频与标签
    print(f"📂 数据集: {args.dataset}")
    try:
        video_label_list = get_video_label_list(args.dataset)
    except Exception as e:
        print(f"❌ 加载数据集失败: {e}")
        sys.exit(1)
    if not video_label_list:
        print("❌ 未找到任何视频样本")
        sys.exit(1)
    if args.max_samples:
        video_label_list = video_label_list[: args.max_samples]
    print(f"   样本数: {len(video_label_list)}")

    # 加载 LLaVA-NeXT-Video-7B-DPO
    from src.models import LlavaHandler

    handler = LlavaHandler(llava_cfg["path"], llava_cfg["device"], **cfg)
    handler.load_model()

    gt_list = []
    pred_list = []
    raw_responses = []

    for i, (video_path, label) in enumerate(video_label_list):
        gt_list.append(label)
        try:
            response = handler.generate_response(video_path, args.prompt)
            raw_responses.append(response)
            pred = parse_prediction(response)
            pred_list.append(pred)
            ok = "✓" if pred == label else "✗"
            print(f"   [{i+1}/{len(video_label_list)}] {Path(video_path).name} | GT={label} | Pred={pred} {ok}")
        except Exception as e:
            print(f"   [{i+1}/{len(video_label_list)}] {Path(video_path).name} | 推理异常: {e}")
            raw_responses.append("")
            pred_list.append("unknown")

    handler.unload_model()

    # 指标
    metrics = compute_metrics(gt_list, pred_list)

    # 打印汇总
    print("\n" + "=" * 60)
    print("📊 评估结果 (LLaVA-NeXT-Video-7B-DPO)")
    print("=" * 60)
    print(f"  数据集: {args.dataset}")
    print(f"  总样本: {metrics['total']}  有效预测: {metrics['valid_predictions']}  未知: {metrics['unknown_predictions']}")
    print(f"  TP={metrics['TP']}  FP={metrics['FP']}  TN={metrics['TN']}  FN={metrics['FN']}")
    print(f"  准确率 Accuracy:       {metrics['accuracy']:.4f}")
    print(f"  精确率 Precision(Fake): {metrics['precision_fake']:.4f}")
    print(f"  召回率 Recall(Fake):    {metrics['recall_fake']:.4f}")
    print(f"  F1 (Fake):             {metrics['f1_fake']:.4f}")
    print("=" * 60)

    # 写入 results 目录（与 Qwen 并列：results/llava_batch_eval/<数据集>/）
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    subdir = result_dir / EVAL_SUBDIR / args.dataset
    subdir.mkdir(parents=True, exist_ok=True)
    prefix = subdir / f"run_{stamp}"

    # 1) 汇总 JSON
    summary = {
        "model": "LLaVA-NeXT-Video-7B-DPO",
        "dataset": args.dataset,
        "timestamp": stamp,
        "total": metrics["total"],
        "metrics": metrics,
        "prompt": args.prompt,
    }
    with open(f"{prefix}_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    # 2) 逐条结果 CSV（便于复查）
    with open(f"{prefix}_details.csv", "w", encoding="utf-8") as f:
        f.write("video_path,ground_truth,prediction,response\n")
        for (path, gt), pred, resp in zip(video_label_list, pred_list, raw_responses):
            safe_resp = (resp or "").replace('"', '""')
            f.write(f'"{path}","{gt}","{pred}","{safe_resp}"\n')

    # 3) 文本报告
    with open(f"{prefix}_report.txt", "w", encoding="utf-8") as f:
        f.write("LLaVA-NeXT-Video-7B-DPO 批量鉴伪报告\n")
        f.write(f"数据集: {args.dataset}\n")
        f.write(f"时间: {stamp}\n")
        f.write(f"Prompt: {args.prompt}\n\n")
        f.write(f"总样本: {metrics['total']}\n")
        f.write(f"有效预测: {metrics['valid_predictions']}\n")
        f.write(f"Accuracy: {metrics['accuracy']:.4f}\n")
        f.write(f"Precision(Fake): {metrics['precision_fake']:.4f}\n")
        f.write(f"Recall(Fake): {metrics['recall_fake']:.4f}\n")
        f.write(f"F1(Fake): {metrics['f1_fake']:.4f}\n")

    print(f"\n✅ 结果已保存到: {prefix}_summary.json, {prefix}_details.csv, {prefix}_report.txt")


if __name__ == "__main__":
    main()
