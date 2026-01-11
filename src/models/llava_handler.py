"""
LLaVA-NeXT-Video-7B-DPO 模型处理器
使用 AutoModelForCausalLM 和 AutoProcessor 加载
"""
import torch
from transformers import AutoProcessor, AutoModelForCausalLM
from typing import Optional
import os

from .base_model import BaseVLM
from ..utils.video_processor import extract_frames_from_video


class LlavaHandler(BaseVLM):
    """LLaVA-NeXT-Video模型处理器"""
    
    def load_model(self):
        """加载LLaVA模型和处理器"""
        print("⏳ Loading LLaVA-NeXT-Video-7B-DPO...")
        
        try:
            self.processor = AutoProcessor.from_pretrained(
                self.model_path,
                cache_dir=self.config.get('cache_dir', './pretrained_weights')
            )
            
            model_kwargs = {
                'cache_dir': self.config.get('cache_dir', './pretrained_weights'),
                'torch_dtype': torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            }
            
            if self.config.get('use_flash_attention', False) and torch.cuda.is_available():
                try:
                    model_kwargs['attn_implementation'] = 'flash_attention_2'
                except:
                    print("⚠️ Flash Attention 2 不可用，使用默认attention")
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                **model_kwargs
            )
            
            if torch.cuda.is_available():
                self.model = self.model.to(self.device)
            self.model.eval()
            
            print("✅ LLaVA-NeXT-Video 加载完成")
            
        except Exception as e:
            print(f"❌ 加载LLaVA失败: {e}")
            raise
    
    def generate_response(self, video_path: str, prompt: str) -> str:
        """处理视频并生成回答"""
        if self.model is None or self.processor is None:
            raise ValueError("模型未加载，请先调用 load_model()")
        
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"视频文件不存在: {video_path}")
        
        try:
            # 提取视频帧
            frames = extract_frames_from_video(video_path, max_frames=8)
            
            # 构建消息
            messages = [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image", "image": frame} for frame in frames],
                        {"type": "text", "text": prompt}
                    ]
                }
            ]
            
            # 处理输入
            inputs = self.processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
            ).to(self.device)
            
            # 生成
            max_new_tokens = self.config.get('max_new_tokens', 128)
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=self.config.get('temperature', 0.7),
                    do_sample=True,
                )
            
            # 解码
            generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
            response = self.processor.decode(generated_ids, skip_special_tokens=True)
            
            return response.strip()
            
        except Exception as e:
            print(f"❌ LLaVA推理失败: {e}")
            raise

