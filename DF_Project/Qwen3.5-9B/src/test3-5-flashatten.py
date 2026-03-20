from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "2"

# 加载模型和处理器
# model_name = "/data1/yangye/DF_Project/Qwen3.5-27B/weight"
model_name = "/data1/yangye/DF_Project/Qwen3.5-9B/weight"

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# 加载模型
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    model_name, 
    device_map="auto", 
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    attn_implementation="sdpa", # attn_implementation="flash_attention_2" 或者 attn_implementation="sdpa"
    low_cpu_mem_usage=True  # 降低CPU内存使用
).eval()

# 加载处理器
processor = AutoProcessor.from_pretrained(
    model_name,
    trust_remote_code=True
)

# 将 Prompt 封装成变量
analysis_prompt = (
        "You are a professional digital forensics expert. \n"
        "Analyze the video below to detect if it is a DeepFake. \n"
        "First, describe any visual anomalies you observe (e.g., skin texture, eye blinking, lip synchronization, or lighting). \n"
        "Then, based on your observations, classify the video as 'Real' or 'Fake'. \n"
)

# 准备视频消息
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "video",
                "video": "/data1/yangye/dataset/_My_Test/video/ff++/561_998.mp4",
                "max_pixels": 768 * 768,
                "nframes": 16,
            },
            {"type": "text", "text": analysis_prompt},
        ],
    }
]

# 处理输入
text = processor.apply_chat_template(
    messages, 
    tokenize=False, 
    add_generation_prompt=True
    # enable_thinking=False # 禁用思考模式
)

# 处理视频输入
image_inputs, video_inputs = process_vision_info(messages)

# 准备模型输入
inputs = processor(
    text=[text],
    images=image_inputs,
    videos=video_inputs,
    padding=True,
    return_tensors="pt",
)
inputs = inputs.to(model.device)

# 生成回答
generated_ids = model.generate(
    **inputs,
    max_new_tokens=1024,
)

# 解码输出
generated_ids_trimmed = [
    out_ids[len(in_ids):] 
    for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, 
    skip_special_tokens=True, 
    clean_up_tokenization_spaces=False
)

print(output_text[0])

