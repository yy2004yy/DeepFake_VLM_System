# 批量鉴伪测试

本目录用于在指定数据集上使用多模态大模型进行批量鉴伪评估，支持 **Qwen2-VL-7B-Instruct**、**LLaVA-NeXT-Video-7B-DPO**、**MiniCPM-V-2_6**。

## 数据集

- 数据根目录：`/data1/yangye/dataset`（除 `_My_Test` 外）
- 支持的数据集名称：`Celeb-DF-V1`, `Celeb-DF-V2`, `DFDC`, `DFDCP`, `FakeAVCeleb`, `FF++`, `LAV-DF`, `TalkingHeadBench`
- 各数据集结构与标签规则见 `dataset_registry.py`。

## 运行方式

在项目根目录下执行（推荐）：

**Qwen 批量鉴伪：**

```bash
cd /data1/yangye/DeepFake_VLM_System
python test/run_qwen_batch_eval.py --dataset <数据集名> [--max_samples N] [--prompt "自定义 prompt"]
```

**LLaVA-NeXT-Video-7B-DPO 批量鉴伪：**

```bash
python test/run_llava_batch_eval.py --dataset <数据集名> [--max_samples N] [--prompt "自定义 prompt"]
```

**MiniCPM-V-2_6 批量鉴伪：**

```bash
python test/run_minicpm_batch_eval.py --dataset <数据集名> [--max_samples N] [--prompt "自定义 prompt"]
```

示例：

```bash
# Qwen 在 Celeb-DF-V1 上全量评估
python test/run_qwen_batch_eval.py --dataset Celeb-DF-V1

# LLaVA 只跑前 20 个样本（调试用）
python test/run_llava_batch_eval.py --dataset Celeb-DF-V1 --max_samples 20

# 仅检查数据集样本数（不加载模型）
python test/run_llava_batch_eval.py --dataset DFDC --dry_run

# MiniCPM 只跑前 20 个样本
python test/run_minicpm_batch_eval.py --dataset Celeb-DF-V1 --max_samples 20

# 指定结果输出目录
python test/run_minicpm_batch_eval.py --dataset DFDC --result_dir ./my_results
```

## 输出

- 控制台：逐条推理结果与最终准确率、精确率、召回率、F1。
- 结果目录（默认 `results/`）：
  - **Qwen**：`results/qwen_batch_eval/<数据集名>/`
  - **LLaVA**：`results/llava_batch_eval/<数据集名>/`
  - **MiniCPM**：`results/minicpm_batch_eval/<数据集名>/`
- 每次运行生成：
  - `run_<时间戳>_summary.json`：汇总指标与配置（含模型名）
  - `run_<时间戳>_details.csv`：每条视频的路径、真实标签、预测、模型原始回答
  - `run_<时间戳>_report.txt`：简要文本报告
