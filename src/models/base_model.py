"""
基础模型接口定义
所有多模态大模型必须继承此基类并实现抽象方法
"""
from abc import ABC, abstractmethod
from typing import Optional, Dict, Any
import torch


class BaseVLM(ABC):
    """多模态视觉语言模型的基类"""
    
    def __init__(self, model_path: str, device: str, **kwargs):
        """
        初始化模型
        
        Args:
            model_path: Hugging Face模型路径
            device: 设备 (cuda:0, cuda:1, cpu等)
            **kwargs: 其他配置参数
        """
        self.model_path = model_path
        self.device = device
        self.model = None
        self.processor = None
        self.config = kwargs
        print(f"🛠️ 初始化模型: {model_path} on {device}")
    
    @abstractmethod
    def load_model(self):
        """
        加载模型和处理器
        每个子类必须实现自己的加载逻辑
        """
        pass
    
    @abstractmethod
    def generate_response(self, video_path: str, prompt: str) -> str:
        """
        处理视频并生成回答
        
        Args:
            video_path: 视频文件路径
            prompt: 提示词
            
        Returns:
            模型的回答文本
        """
        pass
    
    def unload_model(self):
        """
        释放模型资源，清理显存
        """
        # 检查属性是否存在，避免在初始化失败时出错
        if hasattr(self, 'model') and self.model is not None:
            del self.model
            self.model = None
        if hasattr(self, 'processor') and self.processor is not None:
            del self.processor
            self.processor = None
        
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(self, 'device'):
                print(f"✅ 已释放 {self.device} 的显存")
    
    def __del__(self):
        """析构函数，确保资源被释放"""
        try:
            self.unload_model()
        except:
            pass  # 忽略析构时的错误

