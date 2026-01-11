"""
Qwen2-VL-7B-Instruct 模型处理器
使用 transformers 库加载模型
"""
import torch
from transformers import AutoProcessor, AutoModelForVision2Seq
from typing import Optional
import os

from .base_model import BaseVLM
from ..utils.video_processor import extract_frames_from_video


class QwenHandler(BaseVLM):
    """Qwen2-VL模型处理器"""
    
    def load_model(self):
        """加载Qwen2-VL模型和处理器"""
        print("⏳ Loading Qwen2-VL-7B-Instruct...")
        
        try:
            # 检查是否是本地路径
            is_local_path = os.path.exists(self.model_path) and os.path.isdir(self.model_path)
            
            if is_local_path:
                print(f"📂 使用本地模型路径: {self.model_path}")
                # 本地路径：强制只使用本地文件，避免网络请求
                processor_kwargs = {'local_files_only': True}
                model_kwargs = {
                    'local_files_only': True,
                    'torch_dtype': torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                }
            else:
                # HuggingFace路径：使用缓存目录
                processor_kwargs = {'cache_dir': self.config.get('cache_dir', './pretrained_weights')}
                model_kwargs = {
                    'cache_dir': self.config.get('cache_dir', './pretrained_weights'),
                    'torch_dtype': torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                }
            
            # 加载处理器
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                **processor_kwargs
            )
            
            # 如果支持flash attention
            if self.config.get('use_flash_attention', False) and torch.cuda.is_available():
                try:
                    model_kwargs['attn_implementation'] = 'flash_attention_2'
                except:
                    print("⚠️ Flash Attention 2 不可用，使用默认attention")
            
            # 加载模型
            self.model = AutoModelForVision2Seq.from_pretrained(
                self.model_path,
                **model_kwargs
            )
            
            # 移动到指定设备
            if torch.cuda.is_available():
                self.model = self.model.to(self.device)
            self.model.eval()
            
            print("✅ Qwen2-VL 加载完成")
            
        except Exception as e:
            print(f"❌ 加载Qwen2-VL失败: {e}")
            raise
    
    def generate_response(self, video_path: str, prompt: str) -> str:
        """
        处理视频并生成回答
        
        Args:
            video_path: 视频文件路径
            prompt: 提示词
            
        Returns:
            模型的回答文本
        """
        if self.model is None or self.processor is None:
            raise ValueError("模型未加载，请先调用 load_model()")
        
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        try:
            # 从视频中提取关键帧
            frames = extract_frames_from_video(video_path, max_frames=8)
            
            # 构建消息格式
            messages = [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image", "image": frame} for frame in frames],
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            
            # 应用chat template并处理
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device)
            
            # 生成回答
            max_new_tokens = self.config.get('max_new_tokens', 128)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=self.config.get('temperature', 0.7),
                    do_sample=True,
                )
            
            # 解码输出
            generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
            response = self.processor.decode(generated_ids, skip_special_tokens=True)
            
            return response.strip()
            
        except Exception as e:
            print(f"❌ Qwen2-VL推理失败: {e}")
            raise

