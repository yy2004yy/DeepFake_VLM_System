"""
快速演示脚本
用于快速测试单个模型和视频（给导师演示用）
"""
import sys
from pathlib import Path
import yaml

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from src.models import QwenHandler
from src.utils.metrics import parse_model_response


def get_project_root():
    """获取项目根目录"""
    return Path(__file__).resolve().parent


def load_config(config_path: str = None):
    """加载配置"""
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
            f"请确保在项目根目录运行此脚本，或配置文件存在。"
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


def quick_demo(video_path: str, model_name: str = "internvl"):
    """
    快速演示单个模型
    
    Args:
        video_path: 视频文件路径
        model_name: 模型名称
    """
    print(f"\n{'='*60}")
    print(f"🎬 快速演示模式")
    print(f"{'='*60}\n")
    
    # 加载配置
    cfg = load_config()
    prompt_cfg = load_prompt_config()
    
    if model_name not in cfg['models']:
        print(f"❌ 未知的模型名称: {model_name}")
        print(f"可用的模型: {list(cfg['models'].keys())}")
        return
    
    model_cfg = cfg['models'][model_name]
    prompt = prompt_cfg.get('prompt_templates', "Is this video a DeepFake? Answer: Real or Fake")
    
    print(f"📹 视频路径: {video_path}")
    print(f"🤖 模型: {model_name} ({model_cfg['path']})")
    print(f"📝 Prompt: {prompt}\n")
    
    try:
        # 根据模型名称选择处理器
        if model_name == 'qwen':
            from src.models import QwenHandler
            handler = QwenHandler(model_cfg['path'], model_cfg['device'], **cfg)
        elif model_name == 'llava':
            from src.models import LlavaHandler
            handler = LlavaHandler(model_cfg['path'], model_cfg['device'], **cfg)
        elif model_name == 'internvl':
            from src.models import InternVLHandler
            handler = InternVLHandler(model_cfg['path'], model_cfg['device'], **cfg)
        elif model_name == 'videollama':
            from src.models import VideoLLaMAHandler
            handler = VideoLLaMAHandler(model_cfg['path'], model_cfg['device'], **cfg)
        elif model_name == 'cogvlm':
            from src.models import CogVLMHandler
            handler = CogVLMHandler(model_cfg['path'], model_cfg['device'], **cfg)
        elif model_name == 'minicpm':
            from src.models import MiniCPMHandler
            handler = MiniCPMHandler(model_cfg['path'], model_cfg['device'], **cfg)
        else:
            print(f"❌ 不支持的模型: {model_name}")
            return
        
        # 加载模型
        print("⏳ 正在加载模型...")
        handler.load_model()
        
        # 推理
        print("⏳ 正在推理...")
        response = handler.generate_response(video_path, prompt)
        parsed_response = parse_model_response(response)
        
        # 显示结果
        print(f"\n{'='*60}")
        print(f"📊 模型原始回答:")
        print(f"{response}")
        print(f"\n📊 解析结果: {parsed_response}")
        print(f"{'='*60}\n")
        
        # 清理
        handler.unload_model()
        
    except Exception as e:
        print(f"❌ 演示失败: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # 示例用法
    test_video = "/data1/yangye/dataset/_My_Test/video/set4_00298--QgedeMGTh5E_12--AniPortraitAudio.mp4"  # 请替换为实际的测试视频路径
    model_name = "internvl"  # 可以改为其他模型名称
    
    quick_demo(test_video, model_name)

