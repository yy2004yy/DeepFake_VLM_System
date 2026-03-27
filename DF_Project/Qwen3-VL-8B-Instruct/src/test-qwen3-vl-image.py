from modelscope import Qwen3VLForConditionalGeneration, AutoProcessor

import os
os.environ["CUDA_VISIBLE_DEVICES"] = "3"

# 将这里的路径替换为你本地存放模型配置和权重的文件夹路径
model_path = "/data1/yangye/DF_Project/Qwen3-VL-8B-Instruct/weight" 

# 1. 修改模型加载路径
model = Qwen3VLForConditionalGeneration.from_pretrained(
    model_path,                # 使用本地路径变量
    dtype="auto", 
    device_map="auto",
    trust_remote_code=True      # 如果是本地自定义加载，通常建议加上这个
)

# processor = AutoProcessor.from_pretrained("Qwen/Qwen3-VL-8B-Instruct")
processor = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)

messages = [
    {
        "role": "user",
        "content": [
            {
                "type": "image",
                "image": "/data1/yangye/dataset/_My_Test/cat.jpg",
            },
            {"type": "text", "text": "Describe this image."},
        ],
    }
]

# Preparation for inference
inputs = processor.apply_chat_template(
    messages,
    tokenize=True,
    add_generation_prompt=True,
    return_dict=True,
    return_tensors="pt"
)
inputs = inputs.to(model.device)

# Inference: Generation of the output
generated_ids = model.generate(**inputs, max_new_tokens=128)
generated_ids_trimmed = [
    out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
]
output_text = processor.batch_decode(
    generated_ids_trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
)
print(output_text)