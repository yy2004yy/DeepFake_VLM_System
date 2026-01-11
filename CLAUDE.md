# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

DeepFake VLM System is a Vision-Language Model based system for detecting deepfake videos using multiple state-of-the-art multimodal large language models. The system evaluates videos to determine if they are authentic (Real) or AI-generated/fake (Fake).

**Language:** Python with Chinese comments and documentation

## Architecture

### Model Handler Pattern

All VLM implementations follow the **Strategy Pattern** with a factory function:

1. **Base Class:** `src/models/base_model.py` defines `BaseVLM` with abstract methods:
   - `load_model()` - Load model and processor from Hugging Face or local path
   - `generate_response(video_path, prompt)` - Process video and return response
   - `unload_model()` - Explicit GPU memory cleanup

2. **Concrete Handlers:** Each model has a dedicated handler in `src/models/`:
   - `qwen_handler.py` - Qwen2-VL
   - `llava_handler.py` - LLaVA-NeXT-Video
   - `internvl_handler.py` - InternVL2
   - `videollama_handler.py` - VideoLLaMA2
   - `cogvlm_handler.py` - CogVLM
   - `minicpm_handler.py` - MiniCPM-V

3. **Factory Function:** `main_eval.py:get_model_handler()` instantiates handlers based on model name string from `models.yaml`

### Data Flow

```
Video File → extract_frames_from_video() → PIL Images (uniform sampling, max 8 frames)
    ↓
Model Handler loads from HF Hub/local path → GPU
    ↓
Processor applies chat template → Tokenization
    ↓
Model.generate() → Response
    ↓
parse_model_response() → "Real" or "Fake"
    ↓
Results saved to CSV
```

### Configuration-Driven Design

- `configs/models.yaml` - Model paths, device assignments (cuda:0, cuda:1, etc.), global settings
- `configs/prompt.yaml` - Prompt templates for model queries
- Supports both Hugging Face Hub paths and local paths (e.g., `/data1/yangye/DeepFake_VLM_System/weight/`)

### Memory Management

Critical for multi-model evaluation on limited GPUs:
- Automatic GPU memory cleanup after each model evaluation
- `unload_model()` with explicit `torch.cuda.empty_cache()`
- Destructor (`__del__`) ensures resource cleanup

## Common Commands

### Setup
```bash
pip install -r requirements.txt
# Optional: Install Flash Attention 2 for acceleration (match CUDA version)
pip install flash-attn --no-build-isolation
```

### Testing
```bash
# Test model configuration (without loading models)
python test_local_model.py

# Test Qwen model deployment
python test_qwen_simple.py

# Quick demo - single model + single video
python quick_demo.py

# Check model cache
python check_model_cache.py
```

### Evaluation
```bash
# Batch evaluation - evaluate all models or specific models
python main_eval.py
```

Edit `main_eval.py` to configure:
- `test_video` - Path to test video
- `target_models` - List of models to evaluate (e.g., `['qwen', 'llava']`) or `None` for all

## Supported Models

1. Qwen2-VL-7B-Instruct (`Qwen/Qwen2-VL-7B-Instruct`)
2. LLaVA-NeXT-Video-7B-DPO (`lmms-lab/LLaVA-NeXT-Video-7B-DPO`)
3. InternVL2-8B (`OpenGVLab/InternVL2-8B`)
4. VideoLLaMA2.1-7B-AV (`LanguageBind/VideoLLaMA2.1-7B-AV`)
5. cogvlm2-video-llama3-chat (`THUDM/cogvlm2-video-llama3-chat`)
6. MiniCPM-V-2_6 (`openbmb/MiniCPM-V-2_6`)

## Adding a New Model

1. Create new handler in `src/models/<new>_handler.py`:
   - Inherit from `BaseVLM`
   - Implement `load_model()` and `generate_response()`
   - Follow the pattern in existing handlers

2. Add import to `src/models/__init__.py`

3. Add entry in `configs/models.yaml`:
   ```yaml
   newmodel:
     path: "org/model-name"
     device: "cuda:0"
     model_type: "newmodel"
   ```

4. Add case to `get_model_handler()` factory in `main_eval.py`

## Key Utilities

### Video Processing (`src/utils/video_processor.py`)
- `extract_frames_from_video(video_path, max_frames=8)` - Uniform frame sampling
- `get_video_info(video_path)` - Video metadata (fps, resolution, duration)

### Metrics (`src/utils/metrics.py`)
- `parse_model_response(response)` - Extract "Real"/"Fake" from model output
- `calculate_accuracy()` - Classification accuracy
- `calculate_metrics()` - Precision, recall, F1, confusion matrix
- `save_results_to_csv(results, output_file)` - Export to CSV

## Important Notes

1. **GPU Requirements:** 16GB+ VRAM per model recommended
2. **Model Weights:** First run downloads models from Hugging Face Hub (~14GB per model)
3. **Model Cache:** Models cached in `./pretrained_weights/` or `~/.cache/huggingface/hub/`
4. **Device Assignment:** Configure GPU device (cuda:0, cuda:1, etc.) in `models.yaml` per model
5. **No Build System:** Pure Python scripts - no package installation needed
6. **Chinese Comments:** Code contains Chinese comments - understand basic Chinese or use translation
