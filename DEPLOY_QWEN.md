# 🚀 Qwen 模型快速部署指南

## 📋 部署步骤

### 步骤 1: 安装依赖

```bash
# 进入项目目录
cd /data1/yangye/DeepFake_VLM_System

# 安装基础依赖
pip install -r requirements.txt
```

如果遇到 PyTorch 未安装，根据你的 CUDA 版本安装：

```bash
# 检查 CUDA 版本
nvidia-smi

# CUDA 11.8
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# CUDA 12.1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121

# CPU 版本（不推荐，会很慢）
pip install torch torchvision torchaudio
```

### 步骤 2: 准备测试视频

```bash
# 确保测试视频目录存在
mkdir -p data/test_videos

# 将你的测试视频放到该目录
# 例如：cp /path/to/your/video.mp4 data/test_videos/test.mp4
```

### 步骤 3: 运行测试脚本

```bash
# 运行测试脚本（会自动检查环境、加载模型、测试推理）
python test_qwen_simple.py
```

### 步骤 4: 或者使用快速演示

编辑 `quick_demo.py`，修改视频路径：

```python
test_video = "data/test_videos/your_video.mp4"  # 改为你的视频路径
model_name = "qwen"
```

然后运行：

```bash
python quick_demo.py
```

## ⚠️ 注意事项

1. **首次运行会下载模型**（约 14GB），需要：
   - 稳定的网络连接
   - 足够的磁盘空间（至少 20GB）
   - 耐心等待（取决于网速）

2. **显存要求**：
   - 至少 16GB GPU 显存（推荐 24GB+）
   - 如果显存不足，可以尝试：
     - 使用 `torch_dtype=torch.float16`
     - 减少视频帧数

3. **模型缓存位置**：
   - 默认在 `./pretrained_weights/` 目录
   - 首次下载后，后续运行会直接使用缓存

## 🔍 验证部署

运行测试脚本会自动检查：
- ✅ 配置文件是否正确
- ✅ 依赖是否安装
- ✅ 模型是否能加载
- ✅ 推理是否正常

## 📊 预期输出

成功部署后，你会看到：

```
🚀 Qwen 模型部署测试
======================================================================
📋 步骤 1: 加载配置...
✅ 配置加载成功
   模型路径: Qwen/Qwen2-VL-7B-Instruct
   设备: cuda:0

📋 步骤 2: 检查依赖...
✅ PyTorch 版本: 2.x.x
   CUDA 可用: True
   GPU 数量: 1

📋 步骤 3: 创建模型处理器...
✅ 模型处理器创建成功

📋 步骤 4: 加载模型...
⏳ Loading Qwen2-VL-7B-Instruct...
✅ 模型加载成功！

📋 步骤 5: 检查测试视频...
✅ 找到测试视频: data/test_videos/test.mp4

📋 步骤 6: 测试推理...
⏳ 正在推理...
✅ 推理成功！
📊 模型回答: [模型的回答内容]

✅ Qwen 模型部署测试完成！
```

## 🆘 遇到问题？

1. **ModuleNotFoundError**: 运行 `pip install -r requirements.txt`
2. **CUDA out of memory**: 检查显存，可能需要使用更小的模型或减少帧数
3. **下载失败**: 检查网络连接，或使用 Hugging Face 镜像
4. **找不到视频**: 确保视频文件路径正确

