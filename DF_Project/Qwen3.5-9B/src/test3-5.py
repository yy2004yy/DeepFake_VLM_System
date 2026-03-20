# from transformers import AutoModelForCausalLM, AutoTokenizer
# import torch

# model_name = "/data1/yangye/DF_Project/Qwen3.5-9B/weight"  # 或使用本地路径

# tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

# model = AutoModelForCausalLM.from_pretrained(model_name, device_map="auto", trust_remote_code=True, torch_dtype=torch.bfloat16).eval()

# inputs = tokenizer('埃塞俄比亚的首都是', return_tensors='pt')
# inputs = inputs.to(model.device)
# # 修改后：设置 max_new_tokens=512，意味着让模型最多生成 512 个新字符/词
# pred = model.generate(
#     **inputs, 
#     max_new_tokens=512,
#     do_sample=True,      # 开启随机采样，让回答更自然
#     temperature=0.7      # 设置创造力参数
# )
# print(tokenizer.decode(pred.cpu()[0], skip_special_tokens=True))



from transformers import Qwen3_5ForConditionalGeneration, AutoTokenizer, AutoProcessor
from qwen_vl_utils import process_vision_info
import torch

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

model_name = "/data1/yangye/DF_Project/Qwen3.5-9B/weight"  # 或使用本地路径

tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
model = Qwen3_5ForConditionalGeneration.from_pretrained(
    model_name, 
    device_map="auto", 
    trust_remote_code=True,
    torch_dtype=torch.bfloat16,
    low_cpu_mem_usage=True  # 降低CPU内存使用
).eval()

processor = AutoProcessor.from_pretrained(
    model_name,
    trust_remote_code=True
)

# 将 Prompt 封装成变量
analysis_prompt = (
    "Please carefully analyze this video to determine if it is a DeepFake or authentic.\n"
    "Pay attention to:\n"
    "1. Facial inconsistencies or artifacts\n"
    "2. Lip-sync issues\n"
    "3. Unnatural movements\n"
    "4. Lighting inconsistencies\n"
    "5. Any other suspicious signs\n\n"
    "Respond with only 'Real' or 'Fake'."
)

# 准备视频消息
messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "video",
                "video": "/data1/yangye/dataset/_My_Test/video/set4_00298--QgedeMGTh5E_12--AniPortraitAudio.mp4",
                "max_pixels": 768 * 768,
                "nframes": 32,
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

