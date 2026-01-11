# Qwen 模型部署指南

## 步骤 1: 安装依赖

### 1.1 进入项目目录
```bash
cd /data1/yangye/DeepFake_VLM_System
```

### 1.2 安装基础依赖
```bash
pip install -r requirements.txt
```

### 1.3 安装 PyTorch（如果还没有）
根据你的 CUDA 版本安装对应的 PyTorch：

**CUDA 11.8:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

**CUDA 12.1:**
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
```

**CPU 版本:**
```bash
pip install torch torchvision torchaudio
```

### 1.4 验证安装
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA可用: {torch.cuda.is_available()}')"
```

## 步骤 2: 准备测试视频

### 2.1 创建测试视频目录（如果还没有）
```bash
mkdir -p data/test_videos
```

### 2.2 放置测试视频
将你的测试视频（mp4格式）放到 `data/test_videos/` 目录下

例如：
```bash
# 假设你有一个测试视频
cp /path/to/your/video.mp4 data/test_videos/test.mp4
```

## 步骤 3: 配置检查

### 3.1 检查配置文件
确认 `configs/models.yaml` 中 Qwen 的配置：

```yaml
qwen:
  path: "Qwen/Qwen2-VL-7B-Instruct"
  device: "cuda:0"  # 根据你的GPU情况调整
```

### 3.2 检查 Prompt 配置
确认 `configs/prompt.yaml` 中的 prompt 设置

## 步骤 4: 运行测试

### 方法 1: 使用 quick_demo.py（推荐）

编辑 `quick_demo.py`，修改视频路径：

```python
test_video = "data/test_videos/your_video.mp4"  # 改为你的视频路径
model_name = "qwen"
```

然后运行：
```bash
python quick_demo.py
```

### 方法 2: 使用 Python 交互式测试

```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path.cwd()))

from src.models import QwenHandler
import yaml

# 加载配置
with open("configs/models.yaml", "r") as f:
    cfg = yaml.safe_load(f)

# 创建处理器
qwen_cfg = cfg['models']['qwen']
handler = QwenHandler(
    qwen_cfg['path'],
    qwen_cfg['device'],
    **cfg
)

# 加载模型（首次运行会下载，需要一些时间）
print("正在加载模型...")
handler.load_model()

# 测试推理
video_path = "data/test_videos/test.mp4"
prompt = "Is this video a DeepFake? Answer: Real or Fake"

print("正在推理...")
response = handler.generate_response(video_path, prompt)
print(f"回答: {response}")

# 清理
handler.unload_model()
```

## 步骤 5: 常见问题

### 问题 1: 显存不足
如果遇到 CUDA out of memory：
- 减小 `max_frames` 参数（在 `video_processor.py` 中）
- 使用 `torch_dtype=torch.float16` 而不是 `bfloat16`
- 使用更小的 batch size

### 问题 2: 模型下载慢
- 确保网络连接正常
- 可以考虑使用镜像站点
- 首次下载需要下载约 14GB 的模型文件

### 问题 3: 找不到视频文件
- 检查视频路径是否正确
- 确保视频文件存在且可读
- 检查视频格式是否支持（建议使用 mp4）

## 步骤 6: 验证部署

运行以下命令验证部署是否成功：

```bash
python -c "
from src.models import QwenHandler
import yaml

with open('configs/models.yaml', 'r') as f:
    cfg = yaml.safe_load(f)

qwen_cfg = cfg['models']['qwen']
handler = QwenHandler(qwen_cfg['path'], qwen_cfg['device'], **cfg)
print('✅ 模型处理器创建成功')
print(f'模型路径: {qwen_cfg[\"path\"]}')
print(f'设备: {qwen_cfg[\"device\"]}')
"
```

## 预期结果

成功部署后，你应该能够：
1. ✅ 加载 Qwen2-VL-7B-Instruct 模型
2. ✅ 处理视频文件
3. ✅ 获得模型的回答

模型首次加载可能需要：
- 下载时间：取决于网络速度（约 14GB）
- 加载时间：约 1-2 分钟
- 显存占用：约 14-16GB（取决于配置）

