#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
将 Celeb-DF / FF++ 转换为适配 Qwen2-VL 的 JSONL 数据集。

推荐目录结构：
- 原始数据：
  - /data1/yangye/dataset/Celeb-DF-V1
  - /data1/yangye/dataset/FF++
- 转换后 JSONL：
  - /data1/yangye/dataset/qwen2vl/qwen2vl_celebdf/*.jsonl
  - /data1/yangye/dataset/qwen2vl/qwen2vl_ffpp/*.jsonl

用法示例：
python train/build_qwen2vl_dataset.py celebdf \
  --root /data1/yangye/dataset/Celeb-DF-V1_short \
  --test_list /data1/yangye/dataset/Celeb-DF-V1_short/List_of_testing_videos.txt \
  --output_dir /data1/yangye/dataset/qwen2vl/qwen2vl_celebdf \
  --val_ratio 0.2

# 重新生成 FF++
python train/build_qwen2vl_dataset.py ffpp \
  --root /data1/yangye/dataset/FF++_short \
  --output_dir /data1/yangye/dataset/qwen2vl/qwen2vl_ffpp \
  --val_ratio 0.2
"""

import argparse
import json
import random
from pathlib import Path
from typing import Dict, List, Tuple

# 为了防止将来 query/response 被替换成很长的文本，这里增加一个安全截断上限（按字符数）
MAX_TEXT_CHARS = 2048

QUERY_TEMPLATE = (
    "<video>请你作为深度伪造取证专家，判断这段人脸视频是真实拍摄(REAL)还是深度伪造(FAKE)。"
    "第一行只输出“LABEL: REAL”或“LABEL: FAKE”，第二行开始用中文简要说明依据的视觉线索。"
)


def _truncate_text(text: str, max_chars: int = MAX_TEXT_CHARS) -> str:
    """对文本做安全截断，避免极端长文本进入下游模板。"""
    if len(text) <= max_chars:
        return text
    return text[:max_chars]


def make_response(label: str) -> str:
    """根据标签生成占位解释文本，后续可替换为人工标注。"""
    if label.upper() == "REAL":
        reason = (
            "根据整体时序连续性和纹理一致性，该视频被标注为真实。"
            "实际训练建议替换为更具体的真实依据描述。"
        )
        label = "REAL"
    else:
        reason = (
            "根据标注，该视频为深度伪造样本。"
            "实际训练建议替换为更具体的伪造痕迹描述。"
        )
        label = "FAKE"
    text = f"LABEL: {label}\n理由：{reason}"
    return _truncate_text(text)


def write_jsonl(path: Path, samples: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for obj in samples:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")


def normalize_relpath(root: Path, full_path: Path) -> str:
    """将绝对路径转为 root 相对路径，并统一为 posix 风格。"""
    return full_path.relative_to(root).as_posix()


# ------------------------ Celeb-DF 部分 ------------------------ #

def extract_celebdf_identity(rel_path: str) -> str:
    """
    简单的身份 ID 提取规则：
    - 假设文件名类似：id1_0001.mp4 或 000_001.mp4
    - 取去掉扩展名后的第一段：id1 或 000
    """
    stem = Path(rel_path).stem
    return stem.split("_")[0]


def load_celebdf_testing_list(test_list_file: Path) -> List[str]:
    """
    读取 List_of_testing_videos.txt，返回标准化后的相对路径列表（posix 风格）。
    文件中一般是诸如：
      Celeb-real/id1_0001.mp4
      Celeb-synthesis/id1_id0_0007.mp4
      YouTube-real/00063.mp4
    """
    lines: List[str] = []
    with test_list_file.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 统一将反斜杠替换为正斜杠
            line = line.replace("\\", "/")
            lines.append(line)
    return lines


def infer_celebdf_label_from_path(rel_path: str) -> str:
    """
    根据路径中包含的关键字推断 REAL/FAKE。
    这里的规则可根据你实际目录名调整：
      - 包含 'real' (不区分大小写) => REAL
      - 否则 => FAKE
    """
    lower = rel_path.lower()
    if "real" in lower:
        return "REAL"
    return "FAKE"


def build_celebdf(
    root: Path,
    test_list_file: Path,
    output_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> None:
    random.seed(seed)

    root = root.resolve()
    output_dir = output_dir.resolve()

    print(f"[Celeb-DF] root={root}")
    print(f"[Celeb-DF] test_list={test_list_file}")
    print(f"[Celeb-DF] output_dir={output_dir}")

    # 1. 读取测试集文件列表（相对 root 的路径）
    test_rel_paths = set(load_celebdf_testing_list(test_list_file))
    print(f"[Celeb-DF] 测试集视频数（由列表决定）：{len(test_rel_paths)}")

    # 2. 枚举 root 下所有 mp4 文件
    all_video_files = sorted(root.rglob("*.mp4"))
    print(f"[Celeb-DF] 共发现视频文件数：{len(all_video_files)}")

    # 3. 生成样本信息：相对路径、标签
    samples: List[Tuple[str, str]] = []
    for full_path in all_video_files:
        rel = normalize_relpath(root, full_path)
        label = infer_celebdf_label_from_path(rel)
        samples.append((rel, label))

    # 4. 按 split 划分：test 由官方列表决定，其余做 train/val
    #    为了更合理，train/val 仍然按“身份 ID”划分，防止人脸泄漏。
    identity_to_items: Dict[str, List[Tuple[str, str]]] = {}
    test_samples: List[Dict] = []
    trainval_identity_to_items: Dict[str, List[Tuple[str, str]]] = {}

    for rel, label in samples:
        if rel in test_rel_paths:
            query = _truncate_text(QUERY_TEMPLATE)
            obj = {
                "query": query,
                "response": make_response(label),
                # 这里使用绝对路径，方便直接训练；如需相对路径可改为 rel
                "videos": [str(root / rel)],
            }
            test_samples.append(obj)
        else:
            identity = extract_celebdf_identity(rel)
            trainval_identity_to_items.setdefault(identity, []).append((rel, label))

    print(f"[Celeb-DF] train/val 身份数：{len(trainval_identity_to_items)}")

    # 5. 对身份做随机划分 train / val
    identities = list(trainval_identity_to_items.keys())
    random.shuffle(identities)
    val_count = int(len(identities) * val_ratio)
    val_identities = set(identities[:val_count])
    train_identities = set(identities[val_count:])

    train_samples: List[Dict] = []
    val_samples: List[Dict] = []

    for identity, items in trainval_identity_to_items.items():
        target_list = val_samples if identity in val_identities else train_samples
        for rel, label in items:
            query = _truncate_text(QUERY_TEMPLATE)
            obj = {
                "query": query,
                "response": make_response(label),
                "videos": [str(root / rel)],
            }
            target_list.append(obj)

    print(f"[Celeb-DF] train 样本数：{len(train_samples)}")
    print(f"[Celeb-DF] val   样本数：{len(val_samples)}")
    print(f"[Celeb-DF] test  样本数：{len(test_samples)}")

    # 6. 写出 jsonl（放在你指定的 qwen2vl 子目录下）
    write_jsonl(output_dir / "celebdf_train.jsonl", train_samples)
    write_jsonl(output_dir / "celebdf_val.jsonl", val_samples)
    write_jsonl(output_dir / "celebdf_test.jsonl", test_samples)


# ------------------------ FF++ 部分 ------------------------ #

def extract_ffpp_identity(rel_path: str) -> str:
    """
    简单的 FF++ 身份 ID 提取规则：
    - 假设文件名类似：000_003.mp4，则身份 ID=000
    - 如需更精细，可按你自己的命名规则修改。
    """
    stem = Path(rel_path).stem
    return stem.split("_")[0]


def infer_ffpp_label_and_attack(rel_path: str) -> Tuple[str, str]:
    """
    根据路径中包含的关键字推断 REAL/FAKE 及攻击类型。
    - 若路径中包含 'Original' 或 'original_sequences' => REAL, attack='Original'
    - 若包含 'Deepfakes' / 'FaceSwap' / 'Face2Face' / 'NeuralTextures' => FAKE, attack 相应设置
    - 否则默认 REAL（可根据自己数据结构调整）。
    """
    lower = rel_path.lower()
    if "original" in lower:
        return "REAL", "Original"
    for name in ["deepfakes", "faceswap", "face2face", "neuraltextures"]:
        if name in lower:
            return "FAKE", name
    # 默认 REAL
    return "REAL", "Unknown"


def build_ffpp(
    root: Path,
    output_dir: Path,
    val_ratio: float = 0.2,
    seed: int = 42,
) -> None:
    random.seed(seed)

    root = root.resolve()
    output_dir = output_dir.resolve()

    print(f"[FF++] root={root}")
    print(f"[FF++] output_dir={output_dir}")

    # 1. 枚举所有 mp4
    all_video_files = sorted(root.rglob("*.mp4"))
    print(f"[FF++] 共发现视频文件数：{len(all_video_files)}")

    # 2. 生成 (rel_path, label, attack_type)，并按身份聚合，用于 train/val 划分
    identity_to_items: Dict[str, List[Tuple[str, str, str]]] = {}

    for full_path in all_video_files:
        rel = normalize_relpath(root, full_path)
        label, attack = infer_ffpp_label_and_attack(rel)
        identity = extract_ffpp_identity(rel)
        identity_to_items.setdefault(identity, []).append((rel, label, attack))

    print(f"[FF++] 身份数：{len(identity_to_items)}")

    identities = list(identity_to_items.keys())
    random.shuffle(identities)
    val_count = int(len(identities) * val_ratio)
    val_identities = set(identities[:val_count])
    train_identities = set(identities[val_count:])

    train_samples: List[Dict] = []
    val_samples: List[Dict] = []

    for identity, items in identity_to_items.items():
        target_list = val_samples if identity in val_identities else train_samples
        for rel, label, attack in items:
            query = _truncate_text(QUERY_TEMPLATE)
            sample = {
                "query": query,
                "response": make_response(label),
                "videos": [str(root / rel)],
            }
            target_list.append(sample)

    print(f"[FF++] train 样本数：{len(train_samples)}")
    print(f"[FF++] val   样本数：{len(val_samples)}")

    write_jsonl(output_dir / "ffpp_train.jsonl", train_samples)
    write_jsonl(output_dir / "ffpp_val.jsonl", val_samples)


# ------------------------ CLI ------------------------ #

def main():
    parser = argparse.ArgumentParser(
        description="将 Celeb-DF / FaceForensics++ 转换为 Qwen2-VL LoRA 微调用 JSONL 数据集。"
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Celeb-DF 子命令
    celebf_parser = subparsers.add_parser("celebdf", help="处理 Celeb-DF 数据集")
    celebf_parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="Celeb-DF 根目录（包含视频子目录的上级目录）",
    )
    celebf_parser.add_argument(
        "--test_list",
        type=str,
        required=True,
        help="官方 List_of_testing_videos.txt 文件路径",
    )
    celebf_parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出 JSONL 的目录（建议例如 /data1/yangye/dataset/qwen2vl/qwen2vl_celebdf）",
    )
    celebf_parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="train/val 身份级划分中 val 所占比例（默认 0.2）",
    )
    celebf_parser.add_argument(
        "--seed", type=int, default=42, help="随机种子（用于划分）"
    )

    # FF++ 子命令
    ffpp_parser = subparsers.add_parser("ffpp", help="处理 FaceForensics++ 数据集")
    ffpp_parser.add_argument(
        "--root", type=str, required=True, help="FaceForensics++ 根目录"
    )
    ffpp_parser.add_argument(
        "--output_dir",
        type=str,
        required=True,
        help="输出 JSONL 的目录（建议例如 /data1/yangye/dataset/qwen2vl/qwen2vl_ffpp）",
    )
    ffpp_parser.add_argument(
        "--val_ratio",
        type=float,
        default=0.2,
        help="train/val 身份级划分中 val 所占比例（默认 0.2）",
    )
    ffpp_parser.add_argument(
        "--seed", type=int, default=42, help="随机种子（用于划分）"
    )

    args = parser.parse_args()

    if args.command == "celebdf":
        build_celebdf(
            root=Path(args.root),
            test_list_file=Path(args.test_list),
            output_dir=Path(args.output_dir),
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    elif args.command == "ffpp":
        build_ffpp(
            root=Path(args.root),
            output_dir=Path(args.output_dir),
            val_ratio=args.val_ratio,
            seed=args.seed,
        )
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

