# DeepFake VLM System

基于多模态大模型的虚假说话人视频检测系统

## 项目结构

```
DeepFake_VLM_System/
│
├── 📂 configs/                  # 配置文件
│   ├── models.yaml              # 模型配置（HF路径、显存分配）
│   └── prompt.yaml              # Prompt配置
│
├── 📂 data/                     # 数据目录
│   ├── test_videos/             # 测试视频
│   └── dfdc_subset/             # 数据集
│
├── 📂 logs/                     # 日志目录
│
├── 📂 results/                  # 结果输出目录
│
├── 📂 src/                      # 源代码
│   ├── models/                  # 模型处理器
│   │   ├── base_model.py        # 基类接口
│   │   ├── qwen_handler.py      # Qwen处理器
│   │   ├── llava_handler.py     # LLaVA处理器
│   │   ├── internvl_handler.py  # InternVL处理器
│   │   ├── videollama_handler.py # VideoLLaMA处理器
│   │   ├── cogvlm_handler.py    # CogVLM处理器
│   │   └── minicpm_handler.py   # MiniCPM处理器
│   └── utils/                   # 工具函数
│       ├── video_processor.py   # 视频处理
│       └── metrics.py           # 评估指标
│
├── main_eval.py                 # 主评估脚本
├── quick_demo.py                # 快速演示脚本
└── requirements.txt             # 依赖包
```

## 支持的模型

1. **Qwen2-VL-7B-Instruct** (`Qwen/Qwen2-VL-7B-Instruct`)
2. **LLaVA-NeXT-Video-7B-DPO** (`lmms-lab/LLaVA-NeXT-Video-7B-DPO`)
3. **InternVL2-8B** (`OpenGVLab/InternVL2-8B`)
4. **VideoLLaMA2.1-7B-AV** (`LanguageBind/VideoLLaMA2.1-7B-AV`)
5. **cogvlm2-video-llama3-chat** (`THUDM/cogvlm2-video-llama3-chat`)
6. **MiniCPM-V-2** (`openbmb/MiniCPM-V-2`)

## 安装

1. 克隆或下载项目

2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. (可选) 安装 Flash Attention 2 以加速推理：
```bash
pip install flash-attn --no-build-isolation
```

## 使用方法

### 快速演示

测试单个模型和视频：

```bash
python quick_demo.py
```

修改 `quick_demo.py` 中的 `test_video` 和 `model_name` 参数。

### 批量评估

评估多个模型：

```bash
python main_eval.py
```

在 `main_eval.py` 中修改：
- `test_video`: 测试视频路径
- `target_models`: 要评估的模型列表（或 `None` 评估所有模型）

## 配置说明

### models.yaml

配置模型路径和设备分配：

```yaml
models:
  qwen:
    path: "Qwen/Qwen2-VL-7B-Instruct"
    device: "cuda:0"
```

### prompt.yaml

配置提示词模板：

```yaml
default_prompt: "Is this video a DeepFake? Answer: Real or Fake"
```

## 注意事项

1. **显存管理**: 每个模型评估完成后会自动释放显存，避免显存溢出
2. **模型下载**: 首次运行会自动从 Hugging Face 下载模型，请确保网络连接正常
3. **设备分配**: 根据你的GPU数量在 `models.yaml` 中合理分配设备
4. **视频格式**: 支持常见的视频格式（mp4, avi等）

## 结果输出

评估结果会保存在 `results/` 目录下，格式为 CSV 文件，包含：
- 模型名称
- 视频路径
- 原始回答
- 解析结果
- 时间戳

## 许可证

本项目仅用于学术研究。

