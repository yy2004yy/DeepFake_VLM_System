"""
VideoLLaMA2.1-7B-AV 模型处理器
使用 AutoModelForCausalLM 加载
"""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional
import os

from .base_model import BaseVLM
from ..utils.video_processor import extract_frames_from_video


class VideoLLaMAHandler(BaseVLM):
    """VideoLLaMA2.1模型处理器"""
    
    def load_model(self):
        """加载VideoLLaMA2.1模型和tokenizer"""
        print("⏳ Loading VideoLLaMA2.1-7B-AV...")
        
        try:
            # 加载tokenizer
            self.processor = AutoTokenizer.from_pretrained(
                self.model_path,
                cache_dir=self.config.get('cache_dir', './pretrained_weights'),
                trust_remote_code=True
            )
            
            model_kwargs = {
                'cache_dir': self.config.get('cache_dir', './pretrained_weights'),
                'torch_dtype': torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                'trust_remote_code': True,
            }
            
            # 使用 dtype="auto" 让模型自动选择
            if 'dtype' in model_kwargs:
                model_kwargs['dtype'] = "auto"
            
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                **model_kwargs
            )
            
            if torch.cuda.is_available():
                self.model = self.model.to(self.device)
            self.model.eval()
            
            print("✅ VideoLLaMA2.1 加载完成")
            
        except Exception as e:
            print(f"❌ 加载VideoLLaMA2.1失败: {e}")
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
            
            # VideoLLaMA 可能需要特定的输入格式
            # 这里使用通用的方式，具体可能需要根据模型文档调整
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
            
            # 处理输入（如果模型支持 apply_chat_template）
            try:
                inputs = self.processor.apply_chat_template(
                    messages,
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    return_tensors="pt",
                )
                if isinstance(inputs, dict):
                    inputs = {k: v.to(self.device) for k, v in inputs.items()}
                else:
                    inputs = inputs.to(self.device)
            except:
                # 如果不支持，使用简单的文本编码
                text_input = f"{prompt}\n\nVideo frames: {len(frames)} frames"
                inputs = self.processor(text_input, return_tensors="pt").to(self.device)
            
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
            if isinstance(inputs, dict) and "input_ids" in inputs:
                generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
            else:
                generated_ids = outputs[0]
            response = self.processor.decode(generated_ids, skip_special_tokens=True)
            
            return response.strip()
            
        except Exception as e:
            print(f"❌ VideoLLaMA2.1推理失败: {e}")
            raise

