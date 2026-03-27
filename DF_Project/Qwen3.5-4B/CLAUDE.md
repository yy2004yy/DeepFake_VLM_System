# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Qwen3.5-9B deployment repository for running the Qwen3.5-9B vision-language model using vLLM with OpenAI-compatible API.

- **Model**: Qwen/Qwen3.5-9B (Vision-Language multimodal model)
- **Backend**: vLLM 0.17.0 with OpenAI-compatible API
- **Python Environment**: Conda environment `qwen35` (Python 3.10)
- **CUDA**: 12.x

## Commands

```bash
# Check environment and dependencies
./check_env.sh

# Start vLLM service (http://localhost:8000)
./deploy.sh

# Test text/image deployment
source /data1/yangye/miniconda3/etc/profile.d/conda.sh
conda activate qwen35
python test_client.py

# Test video input
python test_video_client.py

# Test video with local file
python test_video_client.py --video /path/to/video.mp4
```

## Architecture

```
├── deploy.sh              # vLLM server startup script
├── check_env.sh           # Environment validation script
├── test_client.py         # OpenAI SDK test client with streaming
├── weight/                # Model weights and configs (Qwen3.5-9B)
└── 参考文档/               # Reference documentation
```

## Key Configuration

The vLLM server (`deploy.sh`) uses:
- Port: 8000
- Max model length: 262144 (256K context for video support)
- `enforce_eager=True` for stable memory usage
- `trust_remote_code=True` (required for Qwen models)
- `tool-call-parser=qwen3` and `chat-template=qwen` for tool support
- `--media-io-kwargs '{"video": {"num_frames": -1}}'` for video input support

Video preprocessor config (`weight/video_preprocessor_config.json`):
- `longest_edge: 469762048` - supports up to 224k video tokens for hour-long videos

## API Usage

```python
from openai import OpenAI

client = OpenAI(
    api_key="sk-",  # vLLM doesn't require real key
    base_url="http://localhost:8000/v1"
)

# Streaming
response = client.chat.completions.create(
    model="Qwen/Qwen3.5-9B",
    messages=[{"role": "user", "content": "你好"}],
    stream=True
)

# Multimodal (Image)
response = client.chat.completions.create(
    model="Qwen/Qwen3.5-9B",
    messages=[{
        "role": "user",
        "content": [
            {"type": "text", "text": "描述这张图片"},
            {"type": "image_url", "image_url": {"url": "..."}}
        ]
    }]
)

# Video (URL)
response = client.chat.completions.create(
    model="Qwen/Qwen3.5-9B",
    messages=[{
        "role": "user",
        "content": [
            {"type": "video_url", "video_url": {"url": "https://example.com/video.mp4"}},
            {"type": "text", "text": "请总结这个视频的内容。"}
        ]
    }],
    stream=True,
    extra_body={"fps": 2}  # Sample at 2 fps
)

# Video (Base64 local file)
import base64
with open("video.mp4", "rb") as f:
    video_b64 = base64.b64encode(f.read()).decode()

response = client.chat.completions.create(
    model="Qwen/Qwen3.5-9B",
    messages=[{
        "role": "user",
        "content": [
            {"type": "video_url", "video_url": {"url": f"data:video/mp4;base64,{video_b64}"}},
            {"type": "text", "text": "这个视频中发生了什么？"}
        ]
    }],
    stream=True
)
```

## GPU Requirements

- Minimum: 20GB VRAM (single GPU)
- Recommended: 24GB+ VRAM
- Multi-GPU: Set `tensor_parallel_size` in deploy.sh
