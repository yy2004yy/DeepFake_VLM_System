"""
主评估脚本
一键评测所有模型
"""
import yaml
import os
import sys
import torch
from datetime import datetime
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from src.models import (
    QwenHandler,
    LlavaHandler,
    InternVLHandler,
    VideoLLaMAHandler,
    CogVLMHandler,
    MiniCPMHandler
)
from src.utils.metrics import parse_model_response, save_results_to_csv


def get_project_root():
    """获取项目根目录"""
    # 获取当前脚本所在目录（项目根目录）
    return Path(__file__).resolve().parent


def load_config(config_path: str = None):
    """加载模型配置"""
    if config_path is None:
        project_root = get_project_root()
        config_path = project_root / "configs" / "models.yaml"
    else:
        # 如果是相对路径，转换为绝对路径
        if not Path(config_path).is_absolute():
            project_root = get_project_root()
            config_path = project_root / config_path
    
    if not Path(config_path).exists():
        raise FileNotFoundError(
            f"配置文件不存在: {config_path}\n"
            f"请确保在项目根目录运行此脚本，或配置文件存在。\n"
            f"当前工作目录: {os.getcwd()}\n"
            f"脚本位置: {Path(__file__).resolve()}"
        )
    
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_prompt_config(prompt_path: str = None):
    """加载Prompt配置"""
    if prompt_path is None:
        project_root = get_project_root()
        prompt_path = project_root / "configs" / "prompt.yaml"
    else:
        # 如果是相对路径，转换为绝对路径
        if not Path(prompt_path).is_absolute():
            project_root = get_project_root()
            prompt_path = project_root / prompt_path
    
    if not Path(prompt_path).exists():
        raise FileNotFoundError(
            f"Prompt配置文件不存在: {prompt_path}\n"
            f"请确保在项目根目录运行此脚本，或配置文件存在。"
        )
    
    with open(prompt_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_model_handler(model_name: str, model_cfg: dict, global_cfg: dict):
    """
    工厂函数：根据模型名称返回对应的处理器
    
    Args:
        model_name: 模型名称 (qwen, llava, internvl等)
        model_cfg: 模型特定配置
        global_cfg: 全局配置
        
    Returns:
        模型处理器实例
    """
    # 合并全局配置和模型特定配置
    # 注意：需要排除 path 和 device，因为它们会作为位置参数传递
    config = {
        **global_cfg,
        **{k: v for k, v in model_cfg.items() if k not in ['path', 'device']}
    }
    
    if model_name == 'qwen':
        return QwenHandler(model_cfg['path'], model_cfg['device'], **config)
    elif model_name == 'llava':
        return LlavaHandler(model_cfg['path'], model_cfg['device'], **config)
    elif model_name == 'internvl':
        return InternVLHandler(model_cfg['path'], model_cfg['device'], **config)
    elif model_name == 'videollama':
        return VideoLLaMAHandler(model_cfg['path'], model_cfg['device'], **config)
    elif model_name == 'cogvlm':
        return CogVLMHandler(model_cfg['path'], model_cfg['device'], **config)
    elif model_name == 'minicpm':
        return MiniCPMHandler(model_cfg['path'], model_cfg['device'], **config)
    else:
        raise ValueError(f"未知的模型名称: {model_name}")


def evaluate_models(
    video_path: str,
    target_models: list = None,
    prompt: str = None,
    output_dir: str = "results"
):
    """
    评估多个模型
    
    Args:
        video_path: 测试视频路径
        target_models: 要评估的模型列表，如果为None则评估所有模型
        prompt: 提示词，如果为None则使用默认prompt
        output_dir: 结果输出目录
    """
    # 加载配置
    cfg = load_config()
    prompt_cfg = load_prompt_config()
    
    # 使用默认prompt
    if prompt is None:
        prompt = prompt_cfg.get('default_prompt', "Is this video a DeepFake? Answer: Real or Fake")
    
    # 确定要评估的模型
    if target_models is None:
        target_models = list(cfg['models'].keys())
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 存储结果
    all_results = []
    
    print(f"\n{'='*60}")
    print(f"🚀 开始批量评估模型")
    print(f"📹 测试视频: {video_path}")
    print(f"📝 Prompt: {prompt}")
    print(f"🎯 目标模型: {target_models}")
    print(f"{'='*60}\n")
    
    for model_name in target_models:
        if model_name not in cfg['models']:
            print(f"⚠️ 跳过未知模型: {model_name}")
            continue
        
        print(f"\n{'='*60}")
        print(f"🔍 正在评估模型: {model_name}")
        print(f"{'='*60}")
        
        try:
            # 1. 实例化并加载模型
            handler = get_model_handler(model_name, cfg['models'][model_name], cfg)
            handler.load_model()
            
            # 2. 推理
            print(f"⏳ 正在推理...")
            response = handler.generate_response(video_path, prompt)
            parsed_response = parse_model_response(response)
            
            print(f"📊 {model_name} 原始回答: {response}")
            print(f"📊 {model_name} 解析结果: {parsed_response}")
            
            # 3. 记录结果
            result = {
                'model_name': model_name,
                'video_path': video_path,
                'prompt': prompt,
                'raw_response': response,
                'parsed_response': parsed_response,
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            all_results.append(result)
            
            # 4. 释放显存
            handler.unload_model()
            del handler
            torch.cuda.empty_cache()
            
            print(f"✅ {model_name} 评估完成\n")
            
        except Exception as e:
            print(f"❌ {model_name} 评估失败: {e}")
            import traceback
            traceback.print_exc()
            
            # 记录错误
            result = {
                'model_name': model_name,
                'video_path': video_path,
                'prompt': prompt,
                'raw_response': f"ERROR: {str(e)}",
                'parsed_response': "Unknown",
                'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            }
            all_results.append(result)
            
            # 确保释放显存
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            continue
    
    # 保存结果
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_file = os.path.join(output_dir, f"eval_results_{timestamp}.csv")
    save_results_to_csv(all_results, output_file)
    
    print(f"\n{'='*60}")
    print(f"✅ 所有模型评估完成！")
    print(f"📁 结果已保存到: {output_file}")
    print(f"{'='*60}\n")
    
    return all_results


if __name__ == "__main__":
    # 示例用法
    test_video = "data/test_videos/test.mp4"  # 请替换为实际的测试视频路径
    
    # 可以指定要评估的模型，或者设置为None评估所有模型
    target_models = ['qwen', 'llava']  # 或者 None 评估所有模型
    
    # 运行评估
    evaluate_models(
        video_path=test_video,
        target_models=target_models,
        prompt=None,  # 使用默认prompt
        output_dir="results"
    )

