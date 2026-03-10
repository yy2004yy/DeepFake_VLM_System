#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
使用 ffmpeg 对 Celeb-DF / FF++ 视频做预处理：
- 对每个视频截取「中间的若干秒」（默认 4 秒）
- 将帧率降到固定 fps（默认 4fps）
- 保留原有目录结构，输出到新的根目录

示例：

Celeb-DF:
  python train/preprocess_videos_ffmpeg.py \
    --src_root /data1/yangye/dataset/Celeb-DF-V1 \
    --dst_root /data1/yangye/dataset/Celeb-DF-V1_short \
    --seconds 4 \
    --fps 4

FF++:
  python train/preprocess_videos_ffmpeg.py \
    --src_root /data1/yangye/dataset/FF++ \
    --dst_root /data1/yangye/dataset/FF++_short \
    --seconds 4 \
    --fps 4

预处理完成后，再用 build_qwen2vl_dataset.py 里的 root 指向新的 *_short 目录即可。
"""

import argparse
import subprocess
from pathlib import Path
from typing import List


def run_cmd(cmd: List[str]) -> None:
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{result.stderr}")


def get_duration_seconds(video_path: Path) -> float:
    """使用 ffprobe 获取视频总时长（秒）。"""
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format:stream=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(video_path),
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path}:\n{result.stderr}")
    # 取第一行非空作为 duration
    for line in result.stdout.strip().splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            return float(line)
        except ValueError:
            continue
    raise RuntimeError(f"Cannot parse duration from ffprobe output for {video_path}:\n{result.stdout}")


def process_one_video(src: Path, dst: Path, seconds: float, fps: int) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)

    # 获取总时长，用于计算中间 4 秒
    try:
        duration = get_duration_seconds(src)
    except Exception as e:
        print(f"[WARN] ffprobe 获取时长失败，跳过文件: {src} ({e})")
        return

    if duration <= 0:
        print(f"[WARN] 时长异常，跳过文件: {src} (duration={duration})")
        return

    clip_len = min(seconds, duration)
    # 中间片段起点
    start = max((duration - clip_len) / 2.0, 0.0)

    # 使用 ffmpeg 截取 + 降帧；这里不保留音频，主要用于视觉任务
    cmd = [
        "ffmpeg",
        "-y",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(src),
        "-t",
        f"{clip_len:.3f}",
        "-r",
        str(fps),
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        str(dst),
    ]

    try:
        run_cmd(cmd)
        print(f"[OK] {src} -> {dst} (start={start:.2f}s, len={clip_len:.2f}s, fps={fps})")
    except Exception as e:
        print(f"[WARN] 处理失败，跳过: {src} ({e})")


def process_videos(src_root: Path, dst_root: Path, seconds: float, fps: int, exts=None) -> None:
    if exts is None:
        exts = [".mp4", ".avi", ".mov", ".mkv"]

    src_root = src_root.resolve()
    dst_root = dst_root.resolve()

    print(f"[INFO] src_root={src_root}")
    print(f"[INFO] dst_root={dst_root}")
    print(f"[INFO] seconds={seconds}, fps={fps}")

    video_files = [p for p in src_root.rglob("*") if p.suffix.lower() in exts]
    print(f"[INFO] 共发现视频文件数：{len(video_files)}")

    for src in video_files:
        rel = src.relative_to(src_root)
        dst = dst_root / rel
        process_one_video(src, dst, seconds=seconds, fps=fps)


def main():
    parser = argparse.ArgumentParser(description="使用 ffmpeg 对视频做裁剪+降帧预处理。")
    parser.add_argument("--src_root", type=str, required=True, help="原始视频根目录，例如 dataset/Celeb-DF-V1")
    parser.add_argument("--dst_root", type=str, required=True, help="输出短视频根目录，例如 dataset/Celeb-DF-V1_short")
    parser.add_argument(
        "--seconds", type=float, default=4.0, help="截取的时长（秒），默认为 4 秒（从视频中间截取）。"
    )
    parser.add_argument("--fps", type=int, default=4, help="目标帧率，默认为 4fps。")

    args = parser.parse_args()

    process_videos(
        src_root=Path(args.src_root),
        dst_root=Path(args.dst_root),
        seconds=args.seconds,
        fps=args.fps,
    )


if __name__ == "__main__":
    main()

