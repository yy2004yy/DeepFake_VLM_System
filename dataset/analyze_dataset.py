#!/usr/bin/env python3
"""
数据集分析脚本 - 8 个数据集完整统计
用于视频检测 API 调用优化
"""

import json
import csv
from pathlib import Path
from collections import defaultdict
import subprocess

BASE_DIR = Path("/data1/yangye/dataset")

# 8 个目标数据集
TARGET_DATASETS = [
    "Celeb-DF-V1",
    "Celeb-DF-V2",
    "LAV-DF",
    "FakeAVCeleb",
    "DFDC",
    "DFDCP",
    "FF++",
    "TalkingHeadBench",  # 选择 TalkingHeadBench 而非 ForgeryNet
]

def get_video_count(path):
    """统计目录中的视频文件数量"""
    video_exts = {'.mp4', '.avi', '.mov', '.mkv', '.webm'}
    count = 0
    for ext in video_exts:
        count += len(list(Path(path).rglob(f"*{ext}")))
    return count

def get_total_size(path):
    """获取目录总大小 (字节)"""
    result = subprocess.run(
        ["du", "-sb", str(path)],
        capture_output=True, text=True
    )
    if result.returncode == 0:
        return int(result.stdout.split()[0])
    return 0

def analyze_celeb_df(version):
    """分析 Celeb-DF 数据集"""
    dataset_path = BASE_DIR / version
    list_file = dataset_path / "List_of_testing_videos.txt"

    stats = {
        "name": version,
        "total_videos": get_video_count(dataset_path),
        "total_size_gb": get_total_size(dataset_path) / (1024**3),
        "test_list_exists": list_file.exists(),
    }

    if list_file.exists():
        with open(list_file, 'r') as f:
            lines = [l.strip() for l in f if l.strip()]

        real_count = sum(1 for l in lines if l.startswith("1 "))
        fake_count = sum(1 for l in lines if l.startswith("0 "))

        stats["test_videos"] = len(lines)
        stats["test_real"] = real_count
        stats["test_fake"] = fake_count

    return stats

def analyze_lav_df():
    """分析 LAV-DF 数据集"""
    dataset_path = BASE_DIR / "LAV-DF" / "LAV-DF"

    stats = {
        "name": "LAV-DF",
        "total_videos": get_video_count(BASE_DIR / "LAV-DF"),
        "total_size_gb": get_total_size(BASE_DIR / "LAV-DF") / (1024**3),
    }

    # 分析 real.txt
    real_file = dataset_path / "real.txt"
    if real_file.exists():
        with open(real_file, 'r') as f:
            real_videos = [l.strip() for l in f if l.strip()]
        stats["real_videos"] = len(real_videos)

    # 分析 metadata.min.json
    metadata_file = dataset_path / "metadata.min.json"
    if metadata_file.exists():
        try:
            with open(metadata_file, 'r') as f:
                metadata = json.load(f)
            if isinstance(metadata, list):
                fake_videos = [item["file"] for item in metadata if item.get("n_fakes", 0) > 0]
                stats["fake_videos"] = len(fake_videos)
            stats["metadata_loaded"] = True
        except Exception as e:
            stats["metadata_loaded"] = False
            stats["metadata_error"] = str(e)

    return stats

def analyze_fakeavceleb():
    """分析 FakeAVCeleb 数据集"""
    dataset_path = BASE_DIR / "FakeAVCeleb"
    meta_file = dataset_path / "FakeAVCeleb_v1.2" / "meta_data.csv"

    stats = {
        "name": "FakeAVCeleb",
        "total_videos": get_video_count(dataset_path),
        "total_size_gb": get_total_size(dataset_path) / (1024**3),
    }

    if meta_file.exists():
        categories = defaultdict(int)
        with open(meta_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                cat = row.get('category', 'Unknown')
                categories[cat] += 1

        stats["total_entries"] = sum(categories.values())
        stats["categories"] = dict(categories)

    return stats

def analyze_dfdc():
    """分析 DFDC 数据集"""
    dataset_path = BASE_DIR / "DFDC"

    stats = {
        "name": "DFDC",
        "total_videos": get_video_count(dataset_path),
        "total_size_gb": get_total_size(dataset_path) / (1024**3),
    }

    # 分析 test_frames/metadata.json
    meta_file = dataset_path / "test_frames" / "metadata.json"
    if meta_file.exists():
        try:
            with open(meta_file, 'r') as f:
                metadata = json.load(f)
            real = sum(1 for v in metadata.values() if v.get('is_fake', 0) == 0)
            fake = sum(1 for v in metadata.values() if v.get('is_fake', 0) == 1)
            stats["test_videos"] = len(metadata)
            stats["test_real"] = real
            stats["test_fake"] = fake
        except Exception as e:
            stats["metadata_error"] = str(e)

    return stats

def analyze_dfdcp():
    """分析 DFDCP 数据集"""
    dataset_path = BASE_DIR / "DFDCP"

    stats = {
        "name": "DFDCP",
        "total_videos": get_video_count(dataset_path),
        "total_size_gb": get_total_size(dataset_path) / (1024**3),
    }

    # 统计 original 和 manipulated
    orig_path = dataset_path / "original_sequences"
    manip_path = dataset_path / "manipulated_sequences"

    if orig_path.exists():
        stats["original_videos"] = get_video_count(orig_path)
    if manip_path.exists():
        stats["manipulated_videos"] = get_video_count(manip_path)

    return stats

def analyze_ffpp():
    """分析 FF++ 数据集"""
    dataset_path = BASE_DIR / "FF++"

    stats = {
        "name": "FF++",
        "total_videos": get_video_count(dataset_path),
        "total_size_gb": get_total_size(dataset_path) / (1024**3),
    }

    # 检查目录结构
    for subdir in ['c0', 'c23']:
        sub_path = dataset_path / subdir
        if sub_path.exists():
            count = get_video_count(sub_path)
            stats[f"{subdir}_videos"] = count

    return stats

def analyze_talkingheadbench():
    """分析 TalkingHeadBench 数据集"""
    dataset_path = BASE_DIR / "TalkingHeadBench"

    stats = {
        "name": "TalkingHeadBench",
        "total_videos": get_video_count(dataset_path),
        "total_size_gb": get_total_size(dataset_path) / (1024**3),
    }

    # 按生成方法统计
    fake_path = dataset_path / "fake"
    if fake_path.exists():
        methods = {}
        for method_dir in fake_path.iterdir():
            if method_dir.is_dir():
                count = get_video_count(method_dir)
                methods[method_dir.name] = count
        stats["methods"] = methods
        stats["total_fake_methods"] = len(methods)

    # 商业数据集
    commercial = fake_path / "commercial_dataset"
    if commercial.exists():
        stats["commercial_videos"] = get_video_count(commercial)

    return stats

def print_summary(all_stats):
    """打印汇总统计"""
    print("\n" + "="*80)
    print("8 个数据集统计汇总")
    print("="*80)

    total_videos = 0
    total_size = 0

    for stat in all_stats:
        print(f"\n{stat['name']}:")
        videos = stat.get('total_videos', 0)
        size_gb = stat.get('total_size_gb', 0)
        print(f"  视频总数：{videos:,}")
        print(f"  总大小：{size_gb:.2f} GB")

        total_videos += videos
        total_size += size_gb

        # 打印额外信息
        for key, value in stat.items():
            if key not in ['name', 'total_videos', 'total_size_gb']:
                print(f"  {key}: {value}")

    print("\n" + "="*80)
    print(f"总计：{total_videos:,} 个视频，{total_size:.2f} GB ({total_size/1024:.2f} TB)")
    print("="*80)

    return total_videos, total_size

def main():
    print("正在分析 8 个目标数据集...")

    all_stats = []

    # 分析各个数据集
    analyzers = {
        "Celeb-DF-V1": lambda: analyze_celeb_df("Celeb-DF-V1"),
        "Celeb-DF-V2": lambda: analyze_celeb_df("Celeb-DF-V2"),
        "LAV-DF": analyze_lav_df,
        "FakeAVCeleb": analyze_fakeavceleb,
        "DFDC": analyze_dfdc,
        "DFDCP": analyze_dfdcp,
        "FF++": analyze_ffpp,
        "TalkingHeadBench": analyze_talkingheadbench,
    }

    for name in TARGET_DATASETS:
        print(f"分析 {name}...")
        try:
            stats = analyzers[name]()
            all_stats.append(stats)
        except Exception as e:
            print(f"  错误：{e}")
            all_stats.append({"name": name, "error": str(e)})

    # 打印汇总
    print_summary(all_stats)

    # 保存结果
    output_file = BASE_DIR / "_code" / "dataset_analysis_8datasets.json"
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_stats, f, indent=2, ensure_ascii=False)

    print(f"\n结果已保存到：{output_file}")

    return all_stats

if __name__ == "__main__":
    main()
