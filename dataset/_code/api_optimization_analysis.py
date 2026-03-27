#!/usr/bin/env python3
"""
8 个数据集的 API 调用优化分析 + 采样列表生成
视频检测 API 测试 - 分层采样策略
"""

import os
import json
import csv
import random
from pathlib import Path
from collections import defaultdict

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
    "TalkingHeadBench",
]

# 每个数据集的采样数量配置
SAMPLE_CONFIG = {
    "Celeb-DF-V1": {"all": 100},  # 全部使用
    "Celeb-DF-V2": {"real": 50, "fake": 100},  # 分层采样
    "LAV-DF": {"real": 100, "fake": 100},
    "FakeAVCeleb": {"per_category": 50},  # 每个类别
    "DFDC": {"real": 50, "fake": 50},
    "DFDCP": {"original": 50, "manipulated": 50},
    "FF++": {"c0": 50, "c23": 50},
    "TalkingHeadBench": {"per_method": 30, "commercial": 20},
}

def create_sample_lists():
    """为 8 个数据集创建采样列表"""
    print("\n" + "="*80)
    print("正在创建 8 个数据集的采样视频列表...")
    print("="*80)

    sample_dir = BASE_DIR / "_code" / "api_test_samples"
    sample_dir.mkdir(exist_ok=True)

    # 清空旧文件
    for f in sample_dir.glob("*.txt"):
        f.unlink()

    samples_summary = {}

    # ========== 1. Celeb-DF-V1 ==========
    print("\n1. Celeb-DF-V1 (全部使用)...")
    v1_list = BASE_DIR / "Celeb-DF-V1/List_of_testing_videos.txt"
    if v1_list.exists():
        with open(v1_list) as f:
            videos = [l.strip() for l in f if l.strip()]
        with open(sample_dir / "01_celeb_df_v1_all.txt", 'w') as f:
            f.write('\n'.join(videos))
        samples_summary["Celeb-DF-V1"] = len(videos)
        print(f"   ✓ {len(videos)} 个视频")

    # ========== 2. Celeb-DF-V2 ==========
    print("\n2. Celeb-DF-V2 (分层采样)...")
    v2_list = BASE_DIR / "Celeb-DF-V2/List_of_testing_videos.txt"
    if v2_list.exists():
        with open(v2_list) as f:
            videos = [l.strip() for l in f if l.strip()]
        real = [v for v in videos if v.startswith("1 ")]
        fake = [v for v in videos if v.startswith("0 ")]
        real_sample = random.sample(real, min(SAMPLE_CONFIG["Celeb-DF-V2"]["real"], len(real)))
        fake_sample = random.sample(fake, min(SAMPLE_CONFIG["Celeb-DF-V2"]["fake"], len(fake)))
        sampled = real_sample + fake_sample
        random.shuffle(sampled)
        with open(sample_dir / "02_celeb_df_v2_sampled.txt", 'w') as f:
            f.write('\n'.join(sampled))
        samples_summary["Celeb-DF-V2"] = len(sampled)
        print(f"   ✓ {len(sampled)} 个视频 (real: {len(real_sample)}, fake: {len(fake_sample)})")

    # ========== 3. LAV-DF ==========
    print("\n3. LAV-DF (real/fake 各 100)...")
    lavdf_real = BASE_DIR / "LAV-DF/LAV-DF/real.txt"
    lavdf_meta = BASE_DIR / "LAV-DF/LAV-DF/metadata.min.json"

    if lavdf_real.exists():
        with open(lavdf_real) as f:
            real_videos = [l.strip() for l in f if l.strip()]
        real_sample = random.sample(real_videos, min(100, len(real_videos)))

        with open(lavdf_meta) as f:
            metadata = json.load(f)
        if isinstance(metadata, list):
            fake_videos = [item["file"] for item in metadata if item.get("n_fakes", 0) > 0]
        fake_sample = random.sample(fake_videos, min(100, len(fake_videos)))

        with open(sample_dir / "03_lavdf_sampled.txt", 'w') as f:
            f.write('# Real videos\n')
            f.write('\n'.join(real_sample))
            f.write('\n# Fake videos\n')
            f.write('\n'.join(fake_sample))
        samples_summary["LAV-DF"] = len(real_sample) + len(fake_sample)
        print(f"   ✓ {len(real_sample) + len(fake_sample)} 个视频 (real: {len(real_sample)}, fake: {len(fake_sample)})")

    # ========== 4. FakeAVCeleb ==========
    print("\n4. FakeAVCeleb (按类别采样)...")
    meta_file = BASE_DIR / "FakeAVCeleb/FakeAVCeleb_v1.2/meta_data.csv"
    if meta_file.exists():
        categories = defaultdict(list)
        with open(meta_file, 'r') as f:
            reader = csv.DictReader(f)
            for row in reader:
                cat = row.get('category', 'Unknown')
                path = row.get('path', '')
                if path:
                    categories[cat].append(f"{cat}/{path}")

        fauc_sample = []
        for cat, videos in sorted(categories.items()):
            sample = random.sample(videos, min(SAMPLE_CONFIG["FakeAVCeleb"]["per_category"], len(videos)))
            fauc_sample.extend(sample)

        with open(sample_dir / "04_fakeavceleb_sampled.txt", 'w') as f:
            f.write('\n'.join(fauc_sample))
        samples_summary["FakeAVCeleb"] = len(fauc_sample)
        print(f"   ✓ {len(fauc_sample)} 个视频 (类别：{len(categories)}, 每类别：{SAMPLE_CONFIG['FakeAVCeleb']['per_category']})")

    # ========== 5. DFDC ==========
    print("\n5. DFDC (real/fake 各 50)...")
    dfdc_meta = BASE_DIR / "DFDC/test_frames/metadata.json"
    if dfdc_meta.exists():
        with open(dfdc_meta) as f:
            metadata = json.load(f)

        real_videos = [k for k, v in metadata.items() if v.get('is_fake', 0) == 0]
        fake_videos = [k for k, v in metadata.items() if v.get('is_fake', 0) == 1]

        real_sample = random.sample(real_videos, min(50, len(real_videos)))
        fake_sample = random.sample(fake_videos, min(50, len(fake_videos)))

        with open(sample_dir / "05_dfdc_sampled.txt", 'w') as f:
            f.write('# Real videos\n')
            f.write('\n'.join(real_sample))
            f.write('\n# Fake videos\n')
            f.write('\n'.join(fake_sample))
        samples_summary["DFDC"] = len(real_sample) + len(fake_sample)
        print(f"   ✓ {len(real_sample) + len(fake_sample)} 个视频 (real: {len(real_sample)}, fake: {len(fake_sample)})")

    # ========== 6. DFDCP ==========
    print("\n6. DFDCP (original/manipulated 各 50)...")
    # DFDCP 结构：DFDCP/DFDCP/original_videos, method_A, method_B
    dfdcp_orig = BASE_DIR / "DFDCP/DFDCP/original_videos"
    dfdcp_method_a = BASE_DIR / "DFDCP/DFDCP/method_A"
    dfdcp_method_b = BASE_DIR / "DFDCP/DFDCP/method_B"

    orig_videos = []
    manip_videos = []

    if dfdcp_orig.exists():
        orig_videos = [str(p.relative_to(BASE_DIR)) for p in dfdcp_orig.rglob("*.mp4")]
    # method_A 和 method_B 都是 fake
    if dfdcp_method_a.exists():
        manip_videos.extend([str(p.relative_to(BASE_DIR)) for p in dfdcp_method_a.rglob("*.mp4")])
    if dfdcp_method_b.exists():
        manip_videos.extend([str(p.relative_to(BASE_DIR)) for p in dfdcp_method_b.rglob("*.mp4")])

    orig_sample = random.sample(orig_videos, min(50, len(orig_videos))) if orig_videos else []
    manip_sample = random.sample(manip_videos, min(50, len(manip_videos))) if manip_videos else []

    with open(sample_dir / "06_dfdcp_sampled.txt", 'w') as f:
        f.write('# Original videos\n')
        f.write('\n'.join(orig_sample))
        f.write('\n# Manipulated videos\n')
        f.write('\n'.join(manip_sample))
    samples_summary["DFDCP"] = len(orig_sample) + len(manip_sample)
    print(f"   ✓ {len(orig_sample) + len(manip_sample)} 个视频 (original: {len(orig_sample)}, manipulated: {len(manip_sample)})")

    # ========== 7. FF++ ==========
    print("\n7. FF++ (c0/c23 各 50)...")
    ffpp_c0 = BASE_DIR / "FF++/c0"
    ffpp_c23 = BASE_DIR / "FF++/c23"

    c0_videos = []
    c23_videos = []

    # c0: original_sequences 下的所有视频
    if ffpp_c0.exists():
        for p in ffpp_c0.rglob("*.mp4"):
            c0_videos.append(str(p.relative_to(BASE_DIR / "FF++")))

    # c23: original_sequences 下的所有视频
    if ffpp_c23.exists():
        for p in ffpp_c23.rglob("*.mp4"):
            c23_videos.append(str(p.relative_to(BASE_DIR / "FF++")))

    # 如果 c0 没有视频，从 c23 中抽样两部分
    if not c0_videos and c23_videos:
        print("   (注意：c0 目录为空，将只从 c23 采样)")

    c0_sample = random.sample(c0_videos, min(50, len(c0_videos))) if c0_videos else []
    c23_sample = random.sample(c23_videos, min(50, len(c23_videos))) if c23_videos else []

    with open(sample_dir / "07_ffpp_sampled.txt", 'w') as f:
        f.write('# c0 (low quality) videos\n')
        f.write('\n'.join(c0_sample))
        f.write('\n# c23 (high quality) videos\n')
        f.write('\n'.join(c23_sample))
    samples_summary["FF++"] = len(c0_sample) + len(c23_sample)
    print(f"   ✓ {len(c0_sample) + len(c23_sample)} 个视频 (c0: {len(c0_sample)}, c23: {len(c23_sample)})")

    # ========== 8. TalkingHeadBench ==========
    print("\n8. TalkingHeadBench (按方法采样)...")
    thb_fake = BASE_DIR / "TalkingHeadBench/fake"

    thb_sample = []
    methods_found = []

    if thb_fake.exists():
        for method_dir in sorted(thb_fake.iterdir()):
            if method_dir.is_dir():
                method_name = method_dir.name
                if method_name == "commercial_dataset":
                    # 商业数据集单独处理
                    videos = [str(p.relative_to(BASE_DIR / "TalkingHeadBench")) for p in method_dir.rglob("*.mp4")]
                    sample = random.sample(videos, min(20, len(videos))) if videos else []
                else:
                    methods_found.append(method_name)
                    videos = [str(p.relative_to(BASE_DIR / "TalkingHeadBench")) for p in method_dir.rglob("*.mp4")]
                    sample = random.sample(videos, min(30, len(videos))) if videos else []
                thb_sample.extend(sample)

    with open(sample_dir / "08_talkingheadbench_sampled.txt", 'w') as f:
        f.write('# TalkingHeadBench sampled videos\n')
        f.write('# Methods: ' + ', '.join(methods_found) + ', commercial_dataset\n')
        f.write('\n'.join(thb_sample))
    samples_summary["TalkingHeadBench"] = len(thb_sample)
    print(f"   ✓ {len(thb_sample)} 个视频 (方法数：{len(methods_found)} + commercial)")

    # ========== 汇总 ==========
    print("\n" + "="*80)
    print("采样完成！各数据集样本数量汇总:")
    print("="*80)

    total_samples = 0
    for ds, count in samples_summary.items():
        print(f"  {ds}: {count}")
        total_samples += count

    print("-" * 40)
    print(f"  总计：{total_samples} 个视频")
    print("="*80)

    print(f"\n采样文件已保存到：{sample_dir}/")

    # 保存汇总信息
    summary_file = sample_dir / "sampling_summary.json"
    with open(summary_file, 'w') as f:
        json.dump({
            "datasets": samples_summary,
            "total_samples": total_samples,
            "config": SAMPLE_CONFIG
        }, f, indent=2)

    return samples_summary

def print_optimization_analysis():
    """打印优化分析建议"""
    print("\n" + "="*80)
    print("API 调用优化建议")
    print("="*80)

    print("""
┌─────────────────────────────────────────────────────────────────────────────┐
│  8 个数据集分层采样方案                                                       │
├─────────────────────────────────────────────────────────────────────────────┤
│  数据集              │ 采样策略              │ 样本数  │ 说明                  │
│  ─────────────────────────────────────────────────────────────────────────  │
│  Celeb-DF-V1        │ 全部使用              │ ~100    │ 测试集已很小          │
│  Celeb-DF-V2        │ real 50 + fake 100    │ ~150    │ 按比例分层            │
│  LAV-DF             │ real 100 + fake 100   │ ~200    │ 平衡采样              │
│  FakeAVCeleb        │ 4 类 × 50             │ ~200    │ 按类别均匀采样         │
│  DFDC               │ real 50 + fake 50     │ ~100    │ 平衡采样              │
│  DFDCP              │ orig 50 + manip 50    │ ~100    │ 平衡采样              │
│  FF++               │ c0 50 + c23 50        │ ~100    │ 按压缩率采样           │
│  TalkingHeadBench   │ 7 方法×30 + 商业 20    │ ~230    │ 按生成方法采样         │
├─────────────────────────────────────────────────────────────────────────────┤
│  预计总样本数：~1,180 个视频                                                    │
│  Token 节省：99.35% (相比全量 18 万+ 视频)                                        │
└─────────────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────────────┐
│  三阶段测试建议                                                               │
├─────────────────────────────────────────────────────────────────────────────┤
│  阶段 1 - 快速验证 (~200 视频):                                                │
│    - Celeb-DF-V1: 全部 100                                                   │
│    - Celeb-DF-V2: 50                                                         │
│    - LAV-DF: 50                                                              │
│                                                                             │
│  阶段 2 - 扩展测试 (~600 视频):                                                │
│    - 增加 FakeAVCeleb, DFDC, DFDCP                                           │
│                                                                             │
│  阶段 3 - 全面评估 (~1,180 视频):                                              │
│    - 增加 FF++, TalkingHeadBench                                             │
│    - 跨数据集泛化能力分析                                                     │
└─────────────────────────────────────────────────────────────────────────────┘
""")

def main():
    random.seed(42)  # 固定随机种子，保证结果可复现

    # 打印优化分析
    print_optimization_analysis()

    # 创建采样列表
    samples = create_sample_lists()

    print("\n" + "="*80)
    print("8 个数据集分析完成!")
    print("="*80)

if __name__ == "__main__":
    main()
