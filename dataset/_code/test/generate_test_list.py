#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
生成 6 个数据集的批量测试 txt 文件
第一列：标签 (0=fake, 1=real)
第二列：视频路径

输出到：/data1/yangye/dataset/_code/qwen_test/sample_list/
"""

import os
import argparse
import re
from pathlib import Path

# 输出目录
OUTPUT_DIR = "/data1/yangye/dataset/_code/qwen_test/sample_list"

# 6 个数据集的配置 (根据实际目录结构)
DATASETS = {
    "Celeb-DF-V1": {
        "real": "/data1/yangye/dataset/Celeb-DF-V1/Celeb-real",
        "fake": "/data1/yangye/dataset/Celeb-DF-V1/Celeb-synthesis"
    },
    "Celeb-DF-V2": {
        "real": "/data1/yangye/dataset/Celeb-DF-V2/Celeb-real",
        "fake": "/data1/yangye/dataset/Celeb-DF-V2/Celeb-synthesis"
    },
    "DFDCP": {
        "real": "/data1/yangye/dataset/DFDCP/DFDCP/original_videos",
        "fake": "/data1/yangye/dataset/DFDCP/DFDCP/method_A"
    },
    "FF++": {
        "real": "/data1/yangye/dataset/FF++/c23/original_sequences",
        "fake": "/data1/yangye/dataset/FF++/c23/manipulated_sequences"
    },
    "FakeAVCeleb": {
        "real": "/data1/yangye/dataset/FakeAVCeleb/FakeAVCeleb_v1.2/RealVideo-RealAudio",
        "fake": "/data1/yangye/dataset/FakeAVCeleb/FakeAVCeleb_v1.2/FakeVideo-FakeAudio"
    },
    "TalkingHeadBench": {
        # TalkingHeadBench 本身只有 fake 视频，real 使用 FF++ original 作为对照
        "real": "/data1/yangye/dataset/FF++/c23/original_sequences/actors",
        "fake": "/data1/yangye/dataset/TalkingHeadBench/fake/Hallo"
    }
}

# 官方测试列表文件配置
OFFICIAL_TEST_LISTS = {
    "Celeb-DF-V1": "/data1/yangye/dataset/Celeb-DF-V1/List_of_testing_videos.txt",
    "Celeb-DF-V2": "/data1/yangye/dataset/Celeb-DF-V2/List_of_testing_videos.txt"
}

# DFDCP dataset.json 配置
DFDCP_DATASET_JSON = "/data1/yangye/dataset/DFDCP/DFDCP/dataset.json"

# 数据集根目录（用于转换官方测试列表中的相对路径为绝对路径）
DATASET_ROOTS = {
    "Celeb-DF-V1": "/data1/yangye/dataset/Celeb-DF-V1",
    "Celeb-DF-V2": "/data1/yangye/dataset/Celeb-DF-V2",
    "DFDCP": "/data1/yangye/dataset/DFDCP/DFDCP"
}


def get_video_files(directory, recursive=True):
    """获取目录下所有视频文件"""
    video_files = []
    if not os.path.exists(directory):
        return video_files

    if recursive:
        for root, dirs, files in os.walk(directory):
            for f in files:
                if f.endswith('.mp4'):
                    video_files.append(os.path.join(root, f))
    else:
        video_files = [os.path.join(directory, f) for f in os.listdir(directory) if f.endswith('.mp4')]

    return sorted(video_files)


def parse_official_test_list(list_path, dataset_root):
    """解析官方测试列表文件，转换为绝对路径"""
    lines = []
    if not os.path.exists(list_path):
        return lines

    with open(list_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(maxsplit=1)
            if len(parts) == 2:
                label, rel_path = parts
                # 转换为绝对路径
                abs_path = os.path.join(dataset_root, rel_path)
                lines.append(f"{label} {abs_path}")

    return lines


def generate_dataset_list_from_official(output_path, list_path, dataset_root):
    """使用官方测试列表生成数据集"""
    lines = parse_official_test_list(list_path, dataset_root)

    if not lines:
        print(f"  Warning: No entries found in official list: {list_path}")
        return 0

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    real_count = sum(1 for l in lines if l.startswith('1 '))
    fake_count = sum(1 for l in lines if l.startswith('0 '))
    print(f"  Generated {len(lines)} samples (real: {real_count}, fake: {fake_count}) to {output_path}")
    return len(lines)


def parse_dfdcp_dataset_json(json_path, dataset_root):
    """解析 DFDCP dataset.json 文件，提取 test 集"""
    lines = []
    if not os.path.exists(json_path):
        return lines

    with open(json_path, 'r') as f:
        content = f.read()

    # 使用正则表达式提取 test 集的条目
    blocks = content.split('},\n')
    for block in blocks:
        if '"set": "test"' in block:
            # 提取路径（key）
            match = re.match(r'\s*"([^"]+)":\s*{', block)
            if match:
                path = match.group(1)
                # 转换为绝对路径
                abs_path = os.path.join(dataset_root, path)
                if '"label": "real"' in block:
                    lines.append(f"1 {abs_path}")
                elif '"label": "fake"' in block:
                    lines.append(f"0 {abs_path}")

    return lines


def generate_dfdcp_from_json(output_path, json_path, dataset_root):
    """使用 DFDCP dataset.json 生成测试集"""
    lines = parse_dfdcp_dataset_json(json_path, dataset_root)

    if not lines:
        print(f"  Warning: No test entries found in dataset.json: {json_path}")
        return 0

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    real_count = sum(1 for l in lines if l.startswith('1 '))
    fake_count = sum(1 for l in lines if l.startswith('0 '))
    print(f"  Generated {len(lines)} samples (real: {real_count}, fake: {fake_count}) to {output_path}")
    return len(lines)


def generate_dataset_list(output_path, real_dir, fake_dir, num_real=10, num_fake=10):
    """生成单个数据集的测试列表"""
    lines = []

    # Real videos
    real_videos = get_video_files(real_dir, recursive=True)
    if real_videos:
        for video in real_videos[:num_real]:
            lines.append(f"1 {video}")
        print(f"  Real: found {len(real_videos)} videos, selected {min(num_real, len(real_videos))}")
    else:
        print(f"  Warning: No videos found in real directory: {real_dir}")

    # Fake videos
    fake_videos = get_video_files(fake_dir, recursive=True)
    if fake_videos:
        for video in fake_videos[:num_fake]:
            lines.append(f"0 {video}")
        print(f"  Fake: found {len(fake_videos)} videos, selected {min(num_fake, len(fake_videos))}")
    else:
        print(f"  Warning: No videos found in fake directory: {fake_dir}")

    with open(output_path, 'w') as f:
        f.write('\n'.join(lines))

    print(f"  Generated {len(lines)} samples to {output_path}")
    return len(lines)


def generate_all_datasets(num_real=10, num_fake=10):
    """一次性生成所有 6 个数据集的 txt 文件"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("=" * 60)
    print(f"Generating test lists for 6 datasets")
    print(f"  Celeb-DF-V1/V2: using official test lists")
    print(f"  DFDCP: using dataset.json (test set)")
    print(f"  Other datasets: real: {num_real}, fake: {num_fake}")
    print("=" * 60)

    results = {}

    # 首先处理使用官方测试列表的数据集
    for dataset_name in ["Celeb-DF-V1", "Celeb-DF-V2"]:
        print(f"\n{dataset_name} (using official test list):")
        output_path = os.path.join(OUTPUT_DIR, f"{dataset_name}.txt")
        list_path = OFFICIAL_TEST_LISTS[dataset_name]
        dataset_root = DATASET_ROOTS[dataset_name]
        count = generate_dataset_list_from_official(output_path, list_path, dataset_root)
        results[dataset_name] = count

    # DFDCP 使用 dataset.json
    print(f"\nDFDCP (using dataset.json):")
    output_path = os.path.join(OUTPUT_DIR, "DFDCP.txt")
    json_path = DFDCP_DATASET_JSON
    dataset_root = DATASET_ROOTS["DFDCP"]
    count = generate_dfdcp_from_json(output_path, json_path, dataset_root)
    results["DFDCP"] = count

    # 然后处理其他使用采样方式的数据集
    for dataset_name, paths in DATASETS.items():
        if dataset_name in ["Celeb-DF-V1", "Celeb-DF-V2", "DFDCP"]:
            continue
        print(f"\n{dataset_name}:")
        output_path = os.path.join(OUTPUT_DIR, f"{dataset_name}.txt")
        count = generate_dataset_list(output_path, paths["real"], paths["fake"], num_real, num_fake)
        results[dataset_name] = count

    print("\n" + "=" * 60)
    print("Summary:")
    print("=" * 60)
    for name, count in results.items():
        print(f"  {name}: {count} samples -> {OUTPUT_DIR}/{name}.txt")

    return results


def generate_single_dataset(dataset_name, num_real=10, num_fake=10):
    """生成单个数据集的 txt 文件"""
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    if dataset_name not in DATASETS:
        print(f"Error: Unknown dataset '{dataset_name}'")
        print(f"Available datasets: {', '.join(DATASETS.keys())}")
        return None

    # Celeb-DF-V1 和 Celeb-DF-V2 使用官方测试列表
    if dataset_name in OFFICIAL_TEST_LISTS:
        output_path = os.path.join(OUTPUT_DIR, f"{dataset_name}.txt")
        list_path = OFFICIAL_TEST_LISTS[dataset_name]
        dataset_root = DATASET_ROOTS[dataset_name]
        print(f"Generating {dataset_name} test list (using official test list):")
        count = generate_dataset_list_from_official(output_path, list_path, dataset_root)
    # DFDCP 使用 dataset.json
    elif dataset_name == "DFDCP":
        output_path = os.path.join(OUTPUT_DIR, "DFDCP.txt")
        json_path = DFDCP_DATASET_JSON
        dataset_root = DATASET_ROOTS["DFDCP"]
        print(f"Generating {dataset_name} test list (using dataset.json):")
        count = generate_dfdcp_from_json(output_path, json_path, dataset_root)
    else:
        paths = DATASETS[dataset_name]
        output_path = os.path.join(OUTPUT_DIR, f"{dataset_name}.txt")
        print(f"Generating {dataset_name} test list:")
        count = generate_dataset_list(output_path, paths["real"], paths["fake"], num_real, num_fake)

    return output_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate test dataset lists")
    parser.add_argument("--real", type=int, default=175,
                        help="Number of real samples")
    parser.add_argument("--fake", type=int, default=325,
                        help="Number of fake samples")
    parser.add_argument("--num", type=int, default=None,
                        help="Number of samples per class (real/fake), deprecated, use --real and --fake instead")
    parser.add_argument("--all", action="store_true",
                        help="Generate ALL samples (ignore --real and --fake)")
    parser.add_argument("--dataset", type=str, default=None,
                        choices=list(DATASETS.keys()) + ["all"],
                        help="Dataset to generate (default: all)")

    args = parser.parse_args()

    # 如果指定了 --all，使用一个很大的数字
    if args.all:
        num_real = num_fake = 9999999
    elif args.num is not None:
        # 兼容旧的 --num 参数
        num_real = num_fake = args.num
    else:
        num_real = args.real
        num_fake = args.fake

    if args.dataset is None or args.dataset == "all":
        # 生成所有 6 个数据集
        generate_all_datasets(num_real, num_fake)
    else:
        # 生成单个数据集
        generate_single_dataset(args.dataset, num_real, num_fake)
