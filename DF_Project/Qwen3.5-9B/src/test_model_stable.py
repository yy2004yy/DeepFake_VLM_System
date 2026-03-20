import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# 1. 明确路径：确保这里的路径是你存放 model.safetensors 的文件夹
MODEL_PATH = "/data1/yangye/DF_Project/Qwen3.5-9B/weight"

def check_weights(path):
    """校验权重文件是否存在且非空"""
    files = os.listdir(path)
    if "model.safetensors" not in files and "model.safetensors.index.json" not in files:
        raise FileNotFoundError(f"未在 {path} 找到模型权重文件！请检查下载是否完整。")
    print(f"权重路径校验成功，包含文件: {len(files)} 个。")

# 2. 执行校验
check_weights(MODEL_PATH)

# 3. 规范加载
print("正在加载模型...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
# 设置 Pad Token 以消除警告
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    MODEL_PATH, 
    device_map="auto", 
    trust_remote_code=True,
    dtype=torch.float16,  # 规范：使用 float16 提升稳定性
    low_cpu_mem_usage=True
).eval()

# 4. 规范输入
prompt = "埃塞俄比亚的首都是"
inputs = tokenizer(prompt, return_tensors='pt').to(model.device)

# 5. 规范生成 (添加了详细参数，防止 CUDA 异常)
print("正在生成...")
with torch.no_grad():
    pred = model.generate(
        **inputs,
        max_new_tokens=128,    # 显式指定长度
        do_sample=False,       # 使用贪婪搜索，防止数值溢出/NaN
        pad_token_id=tokenizer.pad_token_id
    )

# 6. 规范解码
output_ids = pred[0][inputs.input_ids.shape[1]:]
print("-" * 30)
print(f"回答: {tokenizer.decode(output_ids, skip_special_tokens=True)}")
print("-" * 30)