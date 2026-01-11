"""
评估指标计算工具
用于计算准确率、精确率、召回率等指标
"""
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import re


def parse_model_response(response: str) -> str:
    """
    从模型回答中提取 "Real" 或 "Fake"
    
    Args:
        response: 模型的原始回答
        
    Returns:
        "Real" 或 "Fake"
    """
    response_lower = response.lower().strip()
    
    # 检查是否包含 "fake" 或 "deepfake"
    if any(keyword in response_lower for keyword in ['fake', 'deepfake', 'false', '虚假', '伪造']):
        return "Fake"
    
    # 检查是否包含 "real" 或 "authentic"
    if any(keyword in response_lower for keyword in ['real', 'authentic', 'genuine', '真实', '原版']):
        return "Real"
    
    # 如果无法判断，返回 "Unknown"
    return "Unknown"


def calculate_accuracy(predictions: List[str], ground_truth: List[str]) -> float:
    """
    计算准确率
    
    Args:
        predictions: 预测结果列表
        ground_truth: 真实标签列表
        
    Returns:
        准确率 (0-1之间)
    """
    if len(predictions) != len(ground_truth):
        raise ValueError("预测结果和真实标签数量不匹配")
    
    correct = sum(1 for p, g in zip(predictions, ground_truth) if p == g)
    return correct / len(predictions) if len(predictions) > 0 else 0.0


def calculate_metrics(
    predictions: List[str],
    ground_truth: List[str],
    positive_label: str = "Fake"
) -> Dict[str, float]:
    """
    计算完整的评估指标
    
    Args:
        predictions: 预测结果列表
        ground_truth: 真实标签列表
        positive_label: 正类标签 (默认 "Fake")
        
    Returns:
        包含各种指标的字典
    """
    if len(predictions) != len(ground_truth):
        raise ValueError("预测结果和真实标签数量不匹配")
    
    # 转换为二进制分类
    y_pred = [1 if p == positive_label else 0 for p in predictions]
    y_true = [1 if g == positive_label else 0 for g in ground_truth]
    
    # 计算混淆矩阵
    tp = sum(1 for p, t in zip(y_pred, y_true) if p == 1 and t == 1)
    fp = sum(1 for p, t in zip(y_pred, y_true) if p == 1 and t == 0)
    fn = sum(1 for p, t in zip(y_pred, y_true) if p == 0 and t == 1)
    tn = sum(1 for p, t in zip(y_pred, y_true) if p == 0 and t == 0)
    
    # 计算指标
    accuracy = (tp + tn) / (tp + tn + fp + fn) if (tp + tn + fp + fn) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'tn': tn
    }


def save_results_to_csv(
    results: List[Dict],
    output_path: str
):
    """
    将结果保存到CSV文件
    
    Args:
        results: 结果列表，每个元素包含 video_path, model_name, prediction, ground_truth 等
        output_path: 输出文件路径
    """
    df = pd.DataFrame(results)
    df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"✅ 结果已保存到: {output_path}")

