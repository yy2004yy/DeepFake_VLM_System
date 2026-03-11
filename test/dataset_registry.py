"""
数据集注册表：/data1/yangye/dataset 下各数据集（除 _My_Test）的文件结构与标签规则。
用于批量鉴伪时枚举视频并获取真实标签（real / fake）。
"""
from pathlib import Path
import json

# 数据集根目录（与 dataset 文件夹对应）
DATASET_ROOT = Path("/data1/yangye/dataset")

# 支持的数据集名称（不含 _My_Test）
SUPPORTED_DATASETS = [
    "Celeb-DF-V1",
    "Celeb-DF-V2",
    "DFDC",
    "DFDCP",
    "FakeAVCeleb",
    "FF++",
    "LAV-DF",
    "TalkingHeadBench",
]

# 视频扩展名
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv"}


def _collect_mp4(parent: Path) -> list[Path]:
    """在目录下递归收集所有 mp4 文件。"""
    out = []
    for p in parent.rglob("*"):
        if p.suffix.lower() == ".mp4":
            out.append(p)
    return out


def get_video_label_list(dataset_name: str, root: Path | None = None) -> list[tuple[str, str]]:
    """
    根据数据集名称返回 [(视频绝对路径, 标签), ...]，标签为 "real" 或 "fake"。

    Args:
        dataset_name: 如 "Celeb-DF-V1", "DFDC" 等
        root: 数据集根目录，默认使用 DATASET_ROOT

    Returns:
        [(path_str, "real"|"fake"), ...]
    """
    root = root or DATASET_ROOT
    base = root / dataset_name

    if not base.exists():
        raise FileNotFoundError(f"数据集目录不存在: {base}")

    if dataset_name == "Celeb-DF-V1" or dataset_name == "Celeb-DF-V2":
        # Celeb-synthesis = fake; YouTube-real + Celeb-real = real
        real_dirs = [base / "YouTube-real", base / "Celeb-real"]
        fake_dirs = [base / "Celeb-synthesis"]
        pairs = []
        for d in real_dirs:
            if d.exists():
                for p in _collect_mp4(d):
                    pairs.append((str(p.resolve()), "real"))
        for d in fake_dirs:
            if d.exists():
                for p in _collect_mp4(d):
                    pairs.append((str(p.resolve()), "fake"))
        return pairs

    if dataset_name == "DFDC":
        # 使用 train_sample_videos：视频在 train_sample_videos/，标签在 metadata.json (label: REAL/FAKE)
        meta_path = base / "train_sample_videos" / "metadata.json"
        vid_dir = base / "train_sample_videos"
        if not meta_path.exists() or not vid_dir.exists():
            return []
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        pairs = []
        for fname, info in meta.items():
            path = vid_dir / fname
            if path.exists():
                label = (info.get("label") or "REAL").strip().upper()
                pairs.append((str(path.resolve()), "real" if label == "REAL" else "fake"))
        return pairs

    if dataset_name == "DFDCP":
        # original_videos = real; method_A / method_B = fake
        orig = base / "DFDCP" / "original_videos"
        fake_roots = [base / "DFDCP" / "method_A", base / "DFDCP" / "method_B"]
        pairs = []
        if orig.exists():
            for p in _collect_mp4(orig):
                pairs.append((str(p.resolve()), "real"))
        for r in fake_roots:
            if r.exists():
                for p in _collect_mp4(r):
                    pairs.append((str(p.resolve()), "fake"))
        return pairs

    if dataset_name == "FakeAVCeleb":
        # RealVideo-RealAudio = real; 其余 (FakeVideo-*) = fake
        v1 = base / "FakeAVCeleb_v1.2"
        if not v1.exists():
            return []
        real_dir = v1 / "RealVideo-RealAudio"
        pairs = []
        if real_dir.exists():
            for p in _collect_mp4(real_dir):
                pairs.append((str(p.resolve()), "real"))
        for sub in v1.iterdir():
            if sub.is_dir() and sub.name != "RealVideo-RealAudio":
                for p in _collect_mp4(sub):
                    pairs.append((str(p.resolve()), "fake"))
        return pairs

    if dataset_name == "FF++":
        # original_sequences = real; manipulated_sequences = fake（按目录名）
        pairs = []
        for top in base.iterdir():
            if not top.is_dir():
                continue
            orig = top / "original_sequences"
            manip = top / "manipulated_sequences"
            if orig.exists():
                for p in _collect_mp4(orig):
                    pairs.append((str(p.resolve()), "real"))
            if manip.exists():
                for p in _collect_mp4(manip):
                    pairs.append((str(p.resolve()), "fake"))
        return pairs

    if dataset_name == "LAV-DF":
        # metadata.min.json: file 如 "test/000001.mp4", n_fakes==0 为 real，否则 fake
        meta_path = base / "LAV-DF" / "metadata.min.json"
        vid_root = base / "LAV-DF"
        if not meta_path.exists():
            return []
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        pairs = []
        for item in meta:
            rel = item.get("file") or ""
            n_fakes = item.get("n_fakes", 0)
            path = vid_root / rel
            if path.exists():
                label = "real" if n_fakes == 0 else "fake"
                pairs.append((str(path.resolve()), label))
        return pairs

    if dataset_name == "TalkingHeadBench":
        # 仅有 fake 子目录（fake/* 下均为 fake）
        fake_root = base / "fake"
        if not fake_root.exists():
            return []
        pairs = []
        for p in _collect_mp4(fake_root):
            pairs.append((str(p.resolve()), "fake"))
        return pairs

    raise ValueError(f"未支持的数据集: {dataset_name}，支持: {SUPPORTED_DATASETS}")
