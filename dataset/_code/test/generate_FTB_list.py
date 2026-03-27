#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 FairTalking-Bench 数据集的批量测试 txt 文件
基于 /data1/yangye/dataset/FairTalking-Bench/list/ 下的 train/val/test CSV 文件

输出格式：
  第一列：标签 (0=fake, 1=real)
  第二列：视频绝对路径

输出目录：/data1/yangye/dataset/_code/qwen_test/sample_list/
"""

import os
import csv
import glob

# ============ 配置 ============
FAKE_DIR = "/data1/yangye/dataset/FairTalking-Bench/Fake"
REAL_DIR = "/data1/yangye/dataset/FairTalking-Bench/Real"
LIST_DIR = "/data1/yangye/dataset/FairTalking-Bench/list"
OUTPUT_DIR = "/data1/yangye/dataset/_code/qwen_test/sample_list"

SPLITS = {
    "train": "train.csv",
    "test":  "test.csv",
    "val":   "val.csv",
}
# ==============================


def find_video_file(basename, source):
    """
    根据 basename 和 source 找到对应的视频文件。
    文件名格式：{basename}_{extra}.mp4，存放在 Fake/ 或 Real/ 目录中。
    """
    if source == "fake":
        search_dir = FAKE_DIR
    else:
        search_dir = REAL_DIR

    # 用 glob 前缀匹配（例如 0022_Fake_*.mp4 或 直接 0022_Fake.mp4）
    pattern = os.path.join(search_dir, f"{basename}*.mp4")
    matches = glob.glob(pattern)

    if matches:
        return matches[0]
    return None


def generate_split(split_name, csv_filename):
    """生成单个 split 的 txt 文件"""
    csv_path = os.path.join(LIST_DIR, csv_filename)
    output_path = os.path.join(OUTPUT_DIR, f"FairTalking-Bench-{split_name}.txt")

    if not os.path.exists(csv_path):
        print(f"  Warning: CSV not found: {csv_path}")
        return 0

    lines = []
    missing = []

    with open(csv_path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            basename = row["basename"].strip()
            source = row["source"].strip().lower()   # "fake" or "real"

            # txt 格式：0=fake, 1=real
            label = 1 if source == "real" else 0

            video_path = find_video_file(basename, source)

            if video_path is None:
                missing.append(basename)
                continue

            lines.append(f"{label} {video_path}")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    real_count = sum(1 for l in lines if l.startswith("1 "))
    fake_count = sum(1 for l in lines if l.startswith("0 "))
    print(f"  [{split_name}] {len(lines)} samples (real: {real_count}, fake: {fake_count}) -> {output_path}")

    if missing:
        print(f"  Warning: {len(missing)} files not found: {missing[:5]}{'...' if len(missing) > 5 else ''}")

    return len(lines)


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print("Generating FairTalking-Bench txt lists")
    print(f"  Fake dir : {FAKE_DIR}")
    print(f"  Real dir : {REAL_DIR}")
    print(f"  List dir : {LIST_DIR}")
    print(f"  Output   : {OUTPUT_DIR}")
    print("=" * 60)

    total = 0
    for split_name, csv_filename in SPLITS.items():
        count = generate_split(split_name, csv_filename)
        total += count

    print("=" * 60)
    print(f"Done. Total samples generated: {total}")


if __name__ == "__main__":
    main()
