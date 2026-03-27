# Qwen3.5-9B 部署说明

基于 [Qwen 官方文档](https://github.com/QwenLM/Qwen) 与模型 [Quickstart](https://huggingface.co/Qwen/Qwen3.5-9B)（Hugging Face Transformers Serving）部署，使用**本地预训练权重**，不依赖 OpenAI 接口，本地提供 **OpenAI 兼容 API**（`/v1`）。

## 环境概述

- **模型**: Qwen3.5-9B (Vision-Language 多模态模型)
- **推理方式**: Hugging Face `transformers serve`（官方推荐 Quickstart）
- **本地权重**: `weight/`（路径：`/data1/yangye/DF_Project/Qwen3.5-9B/weight`）
- **API**: OpenAI 兼容，base_url=`http://localhost:8000/v1`

## 一、环境准备（按官方 Quickstart）

Qwen3.5 需要较新的 `transformers`，需安装带 serving 的版本：

```bash
pip install "transformers[serving] @ git+https://github.com/huggingface/transformers.git@main"
```

并确保已安装 `torch`、`torchvision`、`pillow`（多模态需要）。

可选：使用 conda 环境（如 `qwen35`）：

```bash
conda activate qwen35
pip install "transformers[serving] @ git+https://github.com/huggingface/transformers.git@main"
```

## 二、快速开始

### 1. 启动服务（使用本地 weight）

```bash
# 默认使用 weight/，端口 8000
./deploy.sh
```

或指定 GPU 与端口：

```bash
CUDA_VISIBLE_DEVICES=3 PORT=8000 ./deploy.sh
```

或直接使用命令行（与 README 底部一致）：

```bash
CUDA_VISIBLE_DEVICES=3 transformers serve --force-model /data1/yangye/DF_Project/Qwen3.5-9B/weight --port 8000 --continuous-batching
```

服务启动后，OpenAI 兼容 API 地址为：**http://localhost:8000/v1**。

### 2. 测试

在另一终端运行：

```bash
# 激活环境后执行
python src/test_text.py    # 若为直接加载模型推理，需在项目根目录运行
# 或使用 API 测试（推荐）
python src/test_image.py   # 图像多模态
python src/test_video.py   # 视频多模态
```

API 测试时，脚本内已配置 `base_url="http://localhost:8000/v1"`、`api_key="EMPTY"`。

### 3. 使用 OpenAI SDK 调用

```python
from openai import OpenAI

client = OpenAI(
    api_key="EMPTY",
    base_url="http://localhost:8000/v1"
)

response = client.chat.completions.create(
    model="Qwen/Qwen3.5-9B",  # 或服务返回的 model 名
    messages=[{"role": "user", "content": "你好，请介绍一下自己"}],
    stream=True
)
for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### 4. 使用 curl

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-9B",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": true
  }'
```

## 配置说明

| 项 | 说明 |
|----|------|
| 权重目录 | 默认 `WEIGHT_DIR=/data1/yangye/DF_Project/Qwen3.5-9B/weight`，可通过环境变量覆盖 |
| 端口 | 默认 `PORT=8000` |
| GPU | 通过 `CUDA_VISIBLE_DEVICES` 指定，例如 `CUDA_VISIBLE_DEVICES=3` |

## 显存与要求

- 建议单卡显存 **≥20GB**（FP16 约 18GB）。
- 多模态（图像/视频）需已安装 `torchvision`、`pillow`。

## 故障排除

- **显存不足**：用 `nvidia-smi` 查看占用，通过 `CUDA_VISIBLE_DEVICES` 指定空闲 GPU 或释放其他进程。
- **transformers 版本**：Qwen3.5 需较新 transformers，务必按上面安装 `transformers[serving] @ git+...@main`。
- **模型路径**：确保 `weight/` 下包含 `config.json`、`tokenizer.json`、`model.safetensors.*` 等完整文件。

## 文件说明

| 文件 | 描述 |
|------|------|
| `deploy.sh` | 使用本地 weight 的 transformers serve 启动脚本 |
| `src/test_text.py` | 纯文本推理示例（可改为调用 API） |
| `src/test_image.py` | 图像多模态 API 测试 |
| `src/test_video.py` | 视频多模态 API 测试 |
| `weight/` | 预训练权重与配置文件（Hugging Face 格式） |

更多参数与说明见 `weight/README.md`（模型官方说明）。
