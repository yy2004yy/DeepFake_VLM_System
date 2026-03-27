# Qwen3.5 批量视频检测使用说明

## 目录结构

```
/data1/yangye/dataset/_code/qwen_test/
├── generate_test_list.py      # 生成 6 个数据集的测试列表
├── run_batch_test.py          # 批量测试主脚本（支持单数据集/全部）
├── batch_test.py              # 批量测试脚本（单数据集，保留兼容）
├── run_test.sh                # 一键运行脚本
├── README.md                  # 使用说明
└── sample_list/               # 生成的测试列表文件
    ├── Celeb-DF-V1.txt
    ├── Celeb-DF-V2.txt
    ├── DFDCP.txt
    ├── FF++.txt
    ├── FakeAVCeleb.txt
    └── TalkingHeadBench.txt
```

## 支持的 6 个数据集

| 数据集名称 | 真实视频路径 | 伪造视频路径 | 备注 |
|-----------|------------|------------|------|
| Celeb-DF-V1 | Celeb-DF-V1/Celeb-real | Celeb-DF-V1/Celeb-synthesis | - |
| Celeb-DF-V2 | Celeb-DF-V2/Celeb-real | Celeb-DF-V2/Celeb-synthesis | - |
| DFDCP | DFDCP/DFDCP/original_videos | DFDCP/DFDCP/method_A | - |
| FF++ | FF++/c23/original_sequences | FF++/c23/manipulated_sequences | Deepfakes 方法 |
| FakeAVCeleb | FakeAVCeleb/.../RealVideo-RealAudio | FakeAVCeleb/.../FakeVideo-FakeAudio | - |
| TalkingHeadBench | FF++/c23/original_sequences/actors | TalkingHeadBench/fake/Hallo | 使用 FF++ 作为 real 对照 |

# V1.1

## 快速开始

### 方式一：一键运行脚本（推荐）

```bash
# 1. 生成所有 6 个数据集的测试列表（每类 10 个样本）
./run_test.sh gen 10

# 2. 生成单个数据集的测试列表
./run_test.sh gen Celeb-DF-V1 100

# 3. 生成所有数据集的全部视频
./run_test.sh gen-all

# 4. 测试单个数据集
./run_test.sh test Celeb-DF-V1

# 5. 测试所有数据集
./run_test.sh test-all

# 6. 查看可用的数据集列表
./run_test.sh list
```

### 方式二：Python 脚本

```bash
# 激活环境
conda activate qwen35

# 步骤 1: 生成测试列表
python generate_test_list.py --num 10

# 步骤 2: 测试单个数据集
python run_batch_test.py --dataset Celeb-DF-V1

# 步骤 3: 测试所有数据集
python run_batch_test.py

# 查看可用的数据集
python run_batch_test.py --list-datasets
```

## 命令详解

### 1. 生成测试列表

```bash
# 生成所有 6 个数据集的测试列表（每类 10 个样本）
python generate_test_list.py --num 10

# 生成单个数据集的测试列表
python generate_test_list.py --dataset Celeb-DF-V1 --num 5

# 生成单个数据集的全部视频
python generate_test_list.py --dataset Celeb-DF-V1 --all

# 生成所有 6 个数据集的全部视频
python generate_test_list.py --all
```

**参数:**
- `--num`: 每类样本数量 (real 和 fake 各多少个)
- `--dataset`: 指定单个数据集 (可选，默认生成全部 6 个)
- `--all`: 生成全部视频，不限制数量

### 2. 运行批量测试

```bash
# 测试所有数据集
python run_batch_test.py

# 测试单个数据集
python run_batch_test.py --dataset Celeb-DF-V1

# 限制样本数量测试
python run_batch_test.py --num-samples 20

# 测试单个数据集并限制样本数
python run_batch_test.py --dataset FF++ --num-samples 10
```

**参数:**
- `--dataset`: 指定要测试的数据集 (可选，默认测试全部)
- `--num-samples`: 限制每个数据集的测试样本数 (可选)
- `--list-datasets`: 列出可用的数据集

## 输出结果

测试结果保存在 `/data1/yangye/DF_Project/output/` 目录下：

```
/data1/yangye/DF_Project/output/
├── Celeb-DF-V1/
│   ├── results_20260315_140000.json
│   └── summary_20260315_140000.txt
├── Celeb-DF-V2/
│   ├── results_20260315_141000.json
│   └── summary_20260315_141000.txt
├── ...
└── global_summary_20260315_150000.json  # 所有数据集的汇总报告
```

### 输出文件格式

#### summary_*.txt (摘要文件)
```
Qwen3.5 Video Detection Results
==================================================

Dataset: Celeb-DF-V1
Timestamp: 20260315_140000

Metrics:
  Total samples: 20
  Correct: 16
  Accuracy: 80.00%
  Uncertain: 1

  Real samples: 10 (accuracy: 90.00%)
  Fake samples: 10 (accuracy: 70.00%)

==================================================
Detailed Results:
...
```

#### global_summary_*.json (全局汇总)
包含所有数据集的测试结果汇总，可用于生成对比表格。

## 配置选项

### 修改 GPU

编辑 `run_batch_test.py` 或 `generate_test_list.py`:
```python
os.environ["CUDA_VISIBLE_DEVICES"] = "2"  # 改为其他 GPU ID
```

### 修改 Prompt

编辑 `run_batch_test.py`:
```python
ANALYSIS_PROMPT = (
    "请分析这个视频是否为伪造。如果是伪造视频，请说明原因。"
)
```

可改为英文或其他 prompt:
```python
ANALYSIS_PROMPT = "Is this video real or AI-generated? Explain your reasoning."
```

### 修改模型路径

```python
MODEL_PATH = "/data1/yangye/DF_Project/Qwen3.5-9B/weight"
```

## 完整测试流程示例

```bash
# 1. 生成测试列表 (每类 10 个样本)
./run_test.sh gen 10

# 2. 查看所有可用的数据集
./run_test.sh list

# 3. 先测试一个数据集看看效果
./run_test.sh test Celeb-DF-V1

# 4. 如果效果正常，测试所有数据集
./run_test.sh test-all
```

## 注意事项

1. **确保数据集路径正确**: 如果数据集路径与默认配置不同，请修改 `generate_test_list.py` 中的 `DATASETS` 配置

2. **视频文件验证**: 脚本会自动跳过不存在的视频文件

3. **内存占用**: 批量测试会加载完整模型，确保 GPU 有足够显存 (推荐 20GB+)

4. **测试时间**: 每个视频约需数秒到数十秒，完整测试 6 个数据集可能需要较长时间


# V1.2

生成全部数据的方法

  方法 1: 使用 --all 参数

  # 生成所有 6 个数据集的全部视频
  python generate_test_list.py --all

  # 生成单个数据集的全部视频
  python generate_test_list.py --dataset Celeb-DF-V1 --all

  方法 2: 使用 shell 脚本

  # 生成所有数据集的全部视频
  ./run_test.sh gen-all

  # 生成单个数据集的全部视频
  ./run_test.sh gen Celeb-DF-V1 99999

  各数据集的视频总数

  根据之前的统计：

  ┌──────────────────┬───────────┬───────────┬────────┐
  │      数据集      │ Real 数量 │ Fake 数量 │  总计  │
  ├──────────────────┼───────────┼───────────┼────────┤
  │ Celeb-DF-V1      │ 158       │ 795       │ 953    │
  ├──────────────────┼───────────┼───────────┼────────┤
  │ Celeb-DF-V2      │ 590       │ 5,639     │ 6,229  │
  ├──────────────────┼───────────┼───────────┼────────┤
  │ DFDCP            │ 1,131     │ 3,975     │ 5,106  │
  ├──────────────────┼───────────┼───────────┼────────┤
  │ FF++             │ 1,363     │ 8,068     │ 9,431  │
  ├──────────────────┼───────────┼───────────┼────────┤
  │ FakeAVCeleb      │ 500       │ 10,835    │ 11,335 │
  ├──────────────────┼───────────┼───────────┼────────┤
  │ TalkingHeadBench │ 363       │ 420       │ 783    │
  └──────────────────┴───────────┴───────────┴────────┘

  注意: 生成全部数据后，批量测试会需要很长时间。建议先用少量样本（如 10
  个）测试流程，确认无误后再生成全部数据进行完整测试。


# V1.3

● 已完成修改。现在你可以分别指定 real 和 fake 的样本数量了：

  使用方法：                                                                                               
   
  # 分别指定 real 和 fake 数量                                                                             
  python generate_test_list.py --real 20 --fake 30                                                       

  # 生成单个数据集，分别指定数量
  python generate_test_list.py --dataset Celeb-DF-V1 --real 20 --fake 30

  # 兼容旧用法，--num 仍然可用（同时设置 real 和 fake）
  python generate_test_list.py --num 15

  # 生成所有样本
  python generate_test_list.py --all

  主要改动：
  1. generate_dataset_list 函数现在接受 num_real 和 num_fake 两个参数
  2. generate_all_datasets 和 generate_single_dataset 也相应更新
  3. 命令行参数新增 --real 和 --fake，保留 --num 用于向后兼容


  # V1.4

  ● 已完成！现在脚本的功能如下：                                                                             
                                                            
  主要改动：                                                                                               
                                                                                                           
  1. Celeb-DF-V1 和 Celeb-DF-V2 现在默认使用官方的 List_of_testing_videos.txt
  测试列表文件，自动生成完整路径                                                                           
    - Celeb-DF-V1: 100 个样本 (38 real, 62 fake)            
    - Celeb-DF-V2: 518 个样本 (178 real, 340 fake)
  2. 其他 4 个数据集 (DFDCP, FF++, FakeAVCeleb, TalkingHeadBench) 仍然保持原有功能，可以通过 --real 和
  --fake 参数指定样本数量

  使用方法：

  # 生成所有 6 个数据集（Celeb-DF-V1/V2 用官方列表，其他用采样）
  python generate_test_list.py

  # 生成单个 Celeb-DF 数据集（自动使用官方测试列表）
  python generate_test_list.py --dataset Celeb-DF-V1
  python generate_test_list.py --dataset Celeb-DF-V2

  # 生成其他数据集（可指定 real/fake 数量）
  python generate_test_list.py --dataset FF++ --real 20 --fake 30
  python generate_test_list.py --dataset DFDCP --real 15 --fake 15


  # V1.5
  ● 完成！代码已修改完成。现在：

  DFDCP 数据集：
  - 使用 dataset.json 中的 test 集合（735 个样本：261 real, 474 fake）
  - 运行 python generate_test_list.py --dataset DFDCP 即可生成

  其他数据集保持不变：
  - Celeb-DF-V1, Celeb-DF-V2: 使用官方测试列表
  - FF++, FakeAVCeleb, TalkingHeadBench: 可通过 --real 和 --fake 参数指定样本数量

  使用方法：
  # 生成 DFDCP（使用 dataset.json 的 test 集）
  python generate_test_list.py --dataset DFDCP

  # 生成其他数据集（可指定 real/fake 数量）
  python generate_test_list.py --dataset FF++ --real 20 --fake 30

  # 生成所有 6 个数据集
  python generate_test_list.py