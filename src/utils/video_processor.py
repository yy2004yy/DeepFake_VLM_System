"""
视频处理工具函数
用于从视频中提取关键帧
"""
import cv2
import numpy as np
from PIL import Image
from typing import List, Optional
import os


def extract_frames_from_video(
    video_path: str,
    max_frames: int = 8,
    method: str = "uniform"
) -> List[Image.Image]:
    """
    从视频中提取关键帧
    
    Args:
        video_path: 视频文件路径
        max_frames: 最大提取帧数
        method: 提取方法 ("uniform"均匀采样, "keyframe"关键帧)
        
    Returns:
        提取的帧列表 (PIL.Image格式)
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"视频文件不存在: {video_path}")
    
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    frames = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    
    if total_frames == 0:
        cap.release()
        raise ValueError(f"视频文件无效或为空: {video_path}")
    
    if method == "uniform":
        # 均匀采样
        frame_indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
    else:
        # 默认均匀采样
        frame_indices = np.linspace(0, total_frames - 1, max_frames, dtype=int)
    
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if ret:
            # 转换BGR到RGB
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # 转换为PIL Image
            pil_image = Image.fromarray(frame_rgb)
            frames.append(pil_image)
        else:
            # 如果读取失败，尝试读取下一帧
            continue
    
    cap.release()
    
    if len(frames) == 0:
        raise ValueError(f"无法从视频中提取任何帧: {video_path}")
    
    return frames


def get_video_info(video_path: str) -> dict:
    """
    获取视频信息
    
    Args:
        video_path: 视频文件路径
        
    Returns:
        包含视频信息的字典
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    info = {
        'width': int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
        'height': int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        'fps': cap.get(cv2.CAP_PROP_FPS),
        'frame_count': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
        'duration': int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) / cap.get(cv2.CAP_PROP_FPS) if cap.get(cv2.CAP_PROP_FPS) > 0 else 0
    }
    
    cap.release()
    return info

