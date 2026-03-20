import torch

print(f"CUDA 可用性: {torch.cuda.is_available()}")
print(f"显卡总数: {torch.cuda.device_count()}")
print(f"当前选中的 GPU 索引: {torch.cuda.current_device()}")
print(f"当前 GPU 名称: {torch.cuda.get_device_name(torch.cuda.current_device())}")