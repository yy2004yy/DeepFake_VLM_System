# Qwen3.5-9B 部署说明

## 环境概述

- **模型**: Qwen3.5-9B (Vision-Language 多模态模型)
- **推理后端**: vLLM 0.17.0
- **Python 版本**: 3.10 (Conda 环境：qwen35)
- **CUDA 版本**: 12.x

## 文件说明

| 文件 | 描述 |
|------|------|
| `deploy.sh` | vLLM 服务启动脚本 |
| `test_client.py` | OpenAI 兼容 API 测试客户端 |
| `check_env.sh` | 环境检查脚本 |

## 快速开始

### 1. 检查环境

```bash
./check_env.sh
```

### 2. 启动 vLLM 服务

```bash
./deploy.sh
```

服务将在 `http://localhost:8000` 启动，提供 OpenAI 兼容的 API 接口。

### 3. 测试模型

在另一个终端运行：

```bash
source /data1/yangye/miniconda3/etc/profile.d/conda.sh
conda activate qwen35
python test_client.py
```

## API 使用示例

### 使用 OpenAI Python SDK

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-",
    base_url="http://localhost:8000/v1"
)

response = client.chat.completions.create(
    model="Qwen/Qwen3.5-9B",
    messages=[
        {"role": "user", "content": "你好，请介绍一下自己"}
    ],
    stream=True
)

for chunk in response:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

### 使用 curl

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3.5-9B",
    "messages": [{"role": "user", "content": "你好"}],
    "stream": true
  }'
```

## 配置参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `PORT` | 8000 | 服务端口 |
| `MAX_MODEL_LEN` | 8192 | 最大序列长度 |
| `enforce_eager` | True | 启用 eagerly 模式，减少显存波动 |
| `tensor_parallel_size` | 1 | 张量并行 GPU 数量 |
| `dtype` | half | 数据类型 (FP16) |

## 显存要求

- **最小显存**: 20GB (单卡)
- **推荐显存**: 24GB+ (单卡)
- **多卡支持**: 可设置 `tensor_parallel_size` 进行多卡推理

## 注意事项

1. **GPU 显存**: 当前环境 GPU 显存被其他进程占用，请先释放显存后再运行
2. **模型下载**: 首次运行会自动从 ModelScope 下载模型 (约 18GB)
3. **网络要求**: 需要访问 HuggingFace/ModelScope 下载模型权重

## 手动下载模型

如果自动下载失败，可手动下载：

```python
from modelscope import snapshot_download
model_dir = snapshot_download('Qwen/Qwen3.5-9B')
```

## 故障排除

### 显存不足

```bash
# 查看占用显存的进程
nvidia-smi

# 停止无关进程后重启 deploy.sh
```

### 模型加载失败

检查 `~/.cache/modelscope` 或 `~/.cache/huggingface` 目录是否有足够空间
